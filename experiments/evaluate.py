"""Compute native overlap, mixed-cell order and thin-segment recovery for a fitted head."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, label
from skimage.morphology import skeletonize
from torch.nn import functional as F

from bandphasenet.data import load_road
from bandphasenet.runtime import autocast, checksum, environment

from .design import ROADS
from .edmonton import chunks, frames, resize, save
from .fit import collect, parent
from .heads import Head


def label_info(g):
    t = cv2.resize(g.astype("uint8"), (256, 256), interpolation=cv2.INTER_NEAREST_EXACT)
    z = t.reshape(128, 2, 128, 2).transpose(1, 3, 0, 2).reshape(4, -1)
    cells = np.flatnonzero((z.sum(0) > 0) & (z.sum(0) < 4))
    i, j, c = np.nonzero(z[:, None, cells] > z[None, :, cells])
    return i, j, cells[c]


def order_score(phase, ij):
    i, j, c = ij
    v = phase.reshape(4, -1)
    a = v[i, c]
    b = v[j, c]
    return len(a), int(2 * (a > b).sum() + (a == b).sum())


def mask_row(r, y, pr, cut):
    mask = np.rint(cv2.resize(pr, y.shape[::-1]) * 255) >= cut
    return {
        "id": r["id"],
        "group": r["group"],
        "pixels": y.size,
        "gt": int(y.sum()),
        "pred": int(mask.sum()),
        "tp": int((mask & y).sum()),
    }


def geometry(gt):
    """Nonbranching skeleton components with diameter <= 2 and at least 5 pixels."""
    sk = skeletonize(np.ascontiguousarray(gt))
    kernel = np.ones((3, 3), np.int16)
    degree = cv2.filter2D(
        sk.astype(np.uint8), cv2.CV_16S, kernel, borderType=cv2.BORDER_CONSTANT
    ) - sk.astype(np.int16)
    thin = sk & (2 * distance_transform_edt(gt) <= 2) & (degree <= 2)
    groups, n = label(thin, structure=kernel)
    sizes = np.bincount(groups.ravel(), minlength=n + 1)
    keep = np.flatnonzero(sizes[1:] >= 5) + 1
    return groups, sizes, keep


def recovery(mask, geo):
    groups, sizes, keep = geo
    hits = np.bincount(groups[mask], minlength=len(sizes))
    return len(keep), int(np.count_nonzero(2 * hits[keep] >= sizes[keep]))


def samples(archive, cohort):
    if cohort == "edm":
        for r, raw, gt in frames(archive):
            yield r, resize(raw, "direct"), gt
    else:
        records, x, _, native = load_road(archive, cohort)
        yield from zip(records, x, native, strict=True)


@torch.inference_mode()
def evaluate(net, head, archive, cohort, cut):
    for group in chunks(samples(archive, cohort), 6):
        a, p, _ = collect(net, np.stack([x for _, x, _ in group]))
        with autocast(p.device):
            q = head(a, p)
        if not torch.isfinite(q).all():
            raise FloatingPointError("Nonfinite logits")
        probs = F.pixel_shuffle(q, 2)[:, 0].sigmoid().cpu().numpy()
        # A shared shift cannot change ordering. Use p to avoid artificial ties from rounding.
        ranks = (p if head.name == "shared" else q).cpu().numpy()
        for (r, _, gt), prob, rank in zip(group, probs, ranks, strict=True):
            row = mask_row(r, gt, prob, cut)
            if cohort != "edm":
                mask = np.rint(cv2.resize(prob, gt.shape[::-1]) * 255) >= cut
                pairs, correct = order_score(rank, label_info(gt))
                segments, hits = recovery(mask, geometry(gt))
                row.update(
                    pairs=pairs, correct2=correct, segments=segments, recovered=hits
                )
            yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--cohort", choices=(*ROADS, "edm"), required=True)
    cli.add_argument("--parent", type=Path, required=True)
    cli.add_argument(
        "--fit",
        type=Path,
        required=True,
        help="Directory with weights.pt and complete.json",
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    meta = json.loads((args.fit / "complete.json").read_text())
    weights = args.fit / "weights.pt"
    if (
        checksum(weights) != meta["sha"]
        or checksum(args.parent) != meta["parent_sha256"]
    ):
        cli.error("Parent and fitted-head files must match this run's selection record")
    arm, seed = meta["arm"], meta["seed"]
    environment(seed)
    net = parent(args.parent, seed, args.device)
    head = Head(arm).to(args.device, memory_format=torch.channels_last)
    head.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    data = list(
        evaluate(net, head.eval(), args.archive, args.cohort, meta["choice"]["cut"])
    )
    save(args.out / f"{args.cohort}_{arm}_{seed}.csv", data)
    print(f"{len(data)} fields scored with validation cutoff {meta['choice']['cut']}")


if __name__ == "__main__":
    main()
