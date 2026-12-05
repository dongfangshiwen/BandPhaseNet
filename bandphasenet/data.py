"""Read archive members in the recorded order; keep native annotations for scoring."""

import csv, io, json
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
from PIL import Image
from scipy.io import loadmat
from .runtime import PROTOCOL


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def load_road(archive, cohort="deep", partition="test"):
    folder = (
        PROTOCOL
        / {"deep": "deepcrack", "crack500": "crack500_processed", "cfd": "cfd"}[cohort]
    )
    records = rows(folder / "manifest.csv")
    if cohort == "deep":
        split = {r["id"]: r["partition"] for r in rows(folder / "splits.csv")}
        records = [r for r in records if split.get(r["id"]) == partition]
    elif partition != "test":
        raise ValueError(
            "CRACK500 and CFD are evaluation-only cohorts in this protocol."
        )
    if partition == "test":
        excluded = json.loads((PROTOCOL / "test_overlap.json").read_text())[cohort][
            "exclude"
        ]
        records = [r for r in records if r["id"] not in excluded]
    images = []
    masks = []
    native = []
    with ZipFile(archive) as z:
        for r in records:
            with Image.open(io.BytesIO(z.read(r["image"]))) as im:
                raw = np.asarray(im.convert("L"))
            buf = io.BytesIO(z.read(r["mask"]))
            if cohort == "cfd":
                gt = loadmat(buf)["groundTruth"][0, 0]["Segmentation"] == 2
            else:
                with Image.open(buf) as im:
                    gt = np.asarray(im.convert("L")) > 127
            if raw.shape != gt.shape or int(gt.sum()) != int(r["native_pos"]):
                raise ValueError(
                    f"Image or annotation does not match the published manifest: {r['id']}"
                )
            images.append(cv2.resize(raw, (256, 256), interpolation=cv2.INTER_AREA))
            masks.append(
                cv2.resize(
                    gt.astype(np.uint8),
                    (256, 256),
                    interpolation=cv2.INTER_NEAREST_EXACT,
                )
            )
            native.append(gt)
    return records, np.stack(images), np.stack(masks), native


def order(seed, epoch, count):
    rng = np.random.default_rng(np.random.SeedSequence([42041, seed, epoch]))
    return rng.permutation(count), rng.integers(0, 8, size=count)


def augment(bank, indices, transforms):
    samples = []
    for i, t in zip(indices, transforms):
        sample = np.rot90(bank[i], int(t) % 4)
        samples.append(sample[:, ::-1] if t >= 4 else sample)
    return np.stack(samples)
