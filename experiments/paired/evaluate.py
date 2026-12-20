"""Evaluate one locked full-network fit on native masks using its source cutoff."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from bandphasenet.data import rows
from bandphasenet.runtime import environment, autocast, checksum
from ..design import PROTOCOL, ROADS, RESULTS
from ..edmonton import chunks, save
from ..evaluate import samples, geometry, recovery, label_info, order_score
from .train import load_weights, ARMS

DISK = (np.add.outer(np.arange(-2, 3) ** 2, np.arange(-2, 3) ** 2) <= 4).astype("uint8")


def cracktrans(archive):
    """Use the recorded exclusions. The archive checksum covers both images and masks."""
    expected = json.loads((PROTOCOL / "paired.json").read_text(encoding="utf8"))[
        "cracktrans_zip"
    ]
    if checksum(archive) != expected:
        raise ValueError("Supply the original CrackTrans ZIP with Img/ and GT/ intact.")
    with ZipFile(archive) as z:

        def gray(name):
            with Image.open(io.BytesIO(z.read(name))) as im:
                return np.asarray(im.convert("L"))

        for row in rows(PROTOCOL / "cracktrans.csv"):
            if row["keep"] != "1":
                continue
            key = row["id"]
            im = gray(f"Img/{key}.jpg")
            gt = gray(f"GT/{key}.png") > 127
            if hashlib.sha256(im.tobytes()).hexdigest() != row[
                "sha"
            ] or gt.sum() != int(row["gt"]):
                raise ValueError(f"Data mismatch for {key}")
            yield dict(id=key, group=key), cv2.resize(
                im, (256, 256), interpolation=cv2.INTER_AREA
            ), gt


def boundary(mask):
    return mask & ~cv2.erode(mask.astype("uint8"), np.ones((3, 3), "uint8")).astype(
        bool
    )


def counts(info, gt, prob, cut, rank=None):
    mask = (
        np.rint(cv2.resize(prob, gt.shape[::-1], interpolation=cv2.INTER_LINEAR) * 255)
        >= cut
    )
    r = dict(
        id=info["id"],
        group=info["group"],
        gt=int(gt.sum()),
        pred=int(mask.sum()),
        tp=int((gt & mask).sum()),
        pixels=gt.size,
    )
    if rank is not None:
        phases = rank.reshape(128, 2, 128, 2).transpose(1, 3, 0, 2)
        pairs, correct2 = order_score(phases, label_info(gt))
        segments, recovered = recovery(mask, geometry(gt))
        # Pixel coverage includes branch points. Recovery uses nonbranching segments.
        thin = skeletonize(np.ascontiguousarray(gt)) & (distance_transform_edt(gt) <= 1)
        label_edge = boundary(gt)
        pred_edge = boundary(mask)
        r.update(
            pairs=pairs,
            correct2=correct2,
            segments=segments,
            recovered=recovered,
            thin=int(thin.sum()),
            hits=int((thin & mask).sum()),
            nb=int(label_edge.sum()),
            pred_b=int(pred_edge.sum()),
            bhit=int(
                (
                    label_edge
                    & cv2.dilate(pred_edge.astype("uint8"), DISK).astype(bool)
                ).sum()
            ),
            phit=int(
                (
                    pred_edge
                    & cv2.dilate(label_edge.astype("uint8"), DISK).astype(bool)
                ).sum()
            ),
        )
    return r


@torch.inference_mode()
def evaluate(net, archive, cohort, arm, seed, cut, device, mean_only=False):
    """Return native counts. The mean-only intervention never recalibrates the threshold."""
    if not 1 <= cut <= 255:
        raise ValueError("Expected an inclusive 8-bit validation cutoff.")
    if mean_only and (cohort not in ROADS or arm not in ("own", "joint")):
        raise ValueError(
            "Mean substitution was defined only for own and joint on the three roads."
        )
    stream = cracktrans(archive) if cohort == "trans" else samples(archive, cohort)
    records = []
    before = []

    def capture(module, args):
        before.append(args[1].float())

    handle = net.net.guide.register_forward_pre_hook(capture)
    try:
        for batch in chunks(stream, 6):
            raw = torch.from_numpy(np.stack([x for _, x, _ in batch]))[:, None].to(
                device
            )
            before.clear()
            with autocast(device):
                after = net(raw).float()
            (z,) = before
            if mean_only:
                after = z + F.interpolate(
                    F.avg_pool2d(after - z, 2), scale_factor=2, mode="nearest"
                )
            if not torch.isfinite(after).all():
                raise FloatingPointError("Nonfinite prediction")
            probs = after.sigmoid()[:, 0].cpu().numpy()
            ranks = (
                (z if mean_only or arm in ("shared", "broadcast") else after)[:, 0]
                .cpu()
                .numpy()
            )
            for (r, _, gt), p, rank in zip(batch, probs, ranks, strict=True):
                obs = counts(r, gt, p, cut, rank if cohort in ROADS else None)
                records.append(
                    dict(arm=arm + ("_mean" if mean_only else ""), seed=seed, **obs)
                )
    finally:
        handle.remove()
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--cohort", choices=(*ROADS, "edm", "trans"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mean-only", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    digest = checksum(args.weights)
    recorded = next(
        (r for r in rows(RESULTS / "paired/fits.csv") if r["sha256"] == digest), None
    )
    if recorded is None:
        path = args.weights.with_name("choice.json")
        if not path.exists():
            parser.error(
                "Unregistered weights require choice.json from the paired trainer in the same directory."
            )
        recorded = json.loads(path.read_text(encoding="utf8"))
    arm = recorded["arm"]
    if arm not in ARMS:
        parser.error("Unknown training condition")
    seed = int(recorded["seed"])
    cut = int(recorded["cut"])
    environment(seed)
    net = load_weights(args.weights, arm, seed, args.device)
    data = evaluate(
        net, args.archive, args.cohort, arm, seed, cut, args.device, args.mean_only
    )
    save(args.out, data)
    print(f"{len(data)} images, {arm}, seed {seed}, inclusive validation cutoff {cut}")


if __name__ == "__main__":
    main()
