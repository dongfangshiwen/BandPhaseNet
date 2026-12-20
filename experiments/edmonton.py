"""Reconstruct the three Table 10 input scales using the same road validation cutoff."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

from bandphasenet.data import rows
from bandphasenet.inference import probabilities
from bandphasenet.runtime import environment, load_checkpoint

from .design import MODELS, MODES, PROTOCOL

PLAN = json.loads((PROTOCOL / "scale.json").read_text())
GRID = PLAN["grid"]  # (top, left) in row-major order
SIZE = (1080, 1920)


def frames(archive):
    """Yield only the 593 retained frames in ID order, including native masks."""

    def gray(z, name):
        with Image.open(io.BytesIO(z.read(name))) as im:
            return np.asarray(im.convert("L"))

    with ZipFile(archive) as z:
        images = {
            Path(k).stem: k
            for k in z.namelist()
            if k.endswith(".png") and Path(k).parent.name == "images"
        }
        labels = {
            Path(k).stem: k
            for k in z.namelist()
            if k.endswith(".png") and Path(k).parent.name == "annotations"
        }
        for r in rows(PROTOCOL / "edmonton.csv"):
            if not int(r["keep"]):
                continue
            k = r["id"]
            image = gray(z, images[k])
            mask = gray(z, labels[k]) > 127
            if image.shape != SIZE or mask.shape != SIZE or mask.sum() != int(r["gt"]):
                raise ValueError(f"Unexpected dimensions or mask for frame {k}")
            if hashlib.sha256(image.tobytes()).hexdigest() != r["sha"]:
                raise ValueError(f"Unexpected grayscale pixels for frame {k}")
            yield {"id": k, "group": k}, image, mask


def resize(image, mode):
    if mode == "direct":
        return cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
    if mode == "aspect":
        short = cv2.resize(image, (256, 144), interpolation=cv2.INTER_AREA)
        return np.pad(short, ((56, 56), (0, 0)), mode="reflect")
    raise ValueError(mode)


def restore(prob, mode):
    valid = prob[56:200] if mode == "aspect" else prob
    return cv2.resize(valid, SIZE[::-1], interpolation=cv2.INTER_LINEAR)


def windows(image):
    return np.stack([image[y : y + 256, x : x + 256] for y, x in GRID])


def fuse(fields):
    total = np.zeros(SIZE, dtype=np.float32)
    cover = np.zeros_like(total)
    for (y, x), p in zip(GRID, fields, strict=True):
        total[y : y + 256, x : x + 256] += p
        cover[y : y + 256, x : x + 256] += 1
    if cover.min() != 1 or cover.max() != 4:
        raise ValueError("Unexpected tile coverage")
    return total / cover


def chunks(iterator, n):
    buf = []
    for item in iterator:
        buf.append(item)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def score(info, gt, prob, cut):
    if (
        prob.shape != gt.shape
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
    ):
        raise ValueError("Expected native probabilities in [0, 1]")
    mask = np.rint(prob * 255) >= cut
    return {
        "id": info["id"],
        "gt": int(gt.sum()),
        "pred": int(mask.sum()),
        "tp": int((gt & mask).sum()),
        "pixels": gt.size,
    }


def evaluate(model, archive, mode, cut, device, name="own"):
    """Model accepts raw N x 1 x 256 x 256 intensities and returns single-channel logits."""
    if name not in MODELS or mode not in MODES or not 1 <= cut <= 255:
        raise ValueError("Invalid model, scale or cutoff")
    model.eval()
    data = frames(archive)
    if mode == "tiles":
        batch = {"own": 10, "linknet18": 20, "snake": 4}[name]
        for info, img, gt in data:
            fields = probabilities(model, windows(img), device, batch)
            yield score(info, gt, fuse(fields), cut)
    else:
        batch = 1 if name == "snake" else 6
        for group in chunks(data, batch):
            inputs = np.stack([resize(img, mode) for _, img, _ in group])
            predictions = probabilities(model, inputs, device, batch)
            for (info, _, gt), pred in zip(group, predictions, strict=True):
                yield score(info, gt, restore(pred, mode), cut)


def save(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    net, record = load_checkpoint(args.weights, args.device)
    if record is None or record["stage"] != "road":
        cli.error("Use a road checkpoint indexed in protocol/checkpoints.json")
    seed = record["seed"]
    environment(seed)
    if [record["cut"], record["sha256"]] != PLAN["weights"][f"own_{seed}"]:
        raise ValueError("Road checkpoint does not match the recorded scale protocol")
    for mode in args.modes:
        result = list(evaluate(net, args.archive, mode, record["cut"], args.device))
        if len(result) != 593:
            raise ValueError("Incomplete evaluation")
        save(args.out / f"own_{seed}_{mode}.csv", result)
        totals = {key: sum(r[key] for r in result) for key in ("gt", "pred", "tp")}
        print(
            mode,
            "Dice (%)",
            200 * totals["tp"] / (totals["gt"] + totals["pred"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
