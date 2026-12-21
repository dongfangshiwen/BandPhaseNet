"""Calibrate on source validation first. Diagnostic target ranks are never transferred."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from bandphasenet.data import load_road, rows
from bandphasenet.runtime import autocast, checksum, environment

from ..design import RESULTS
from ..evaluate import geometry, recovery
from ..fit import collect, parent
from ..heads import Head
from . import ARMS, BPS, COHORTS, SEEDS
from .ranks import sufficient


def cuts(scores, masks):
    bg = np.concatenate([v[~g] for v, g in zip(scores, masks, strict=True)])
    if not len(bg) or not np.isfinite(bg).all():
        raise ValueError("Invalid background scores")
    idx = [len(bg) - 1 - len(bg) * bp // 10000 for bp in BPS]
    bg.partition(idx)
    return bg[idx].tolist()


def save(path, records):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def inputs(config, seed):
    p = Path(config["parents"][str(seed)])
    if checksum(p) != config["parent_sha"][str(seed)]:
        raise ValueError("Changed parent")
    net = parent(p, seed, "cuda")
    models = {}
    for arm in ARMS:
        name = f"{arm}_{seed}"
        f = Path(config["weights"][name])
        if checksum(f) != config["sha"][name]:
            raise ValueError(f"Changed checkpoint: {name}")
        model = Head(arm).to("cuda", memory_format=torch.channels_last)
        model.load_state_dict(torch.load(f, map_location="cpu", weights_only=True))
        models[arm] = model.eval()
    return net, models


@torch.inference_mode()
def score(net, models, x):
    result = {a: [] for a in ARMS}
    for j in range(0, len(x), 6):
        h, p, _ = collect(net, x[j : j + 6])
        for a, m in models.items():
            with autocast(p.device):
                q = m(h, p)
            if not torch.isfinite(q).all():
                raise ValueError("Invalid logits")
            y = F.pixel_shuffle(q, 2)[:, 0]
            result[a].extend(
                zip(
                    (-torch.sigmoid(-y.double())).cpu().numpy(),
                    y.sigmoid().cpu().numpy(),
                    strict=True,
                )
            )
    return result


def cohort(data, c):
    items, x, _, gt = load_road(
        data["archives"]["deep" if c == "val" else c],
        "deep" if c == "val" else c,
        "val" if c == "val" else "test",
    )
    size = {"val": 49, "deep": 236, "crack500": 200, "cfd": 118}[c]
    if len(items) != size:
        raise ValueError("Unexpected cohort size")
    return items, x, gt


def native(pairs, gt):
    return [cv2.resize(a, g.shape[::-1]) for (a, _), g in zip(pairs, gt, strict=True)]


def measure(v, g, geo, t):
    mask = v > t
    tp = int(np.count_nonzero(mask & g))
    n, hits = recovery(mask, geo)
    return {
        "tp": tp,
        "fp": int(np.count_nonzero(mask)) - tp,
        "segments": n,
        "recovered": hits,
    }


def validation(config, out):
    _records, x, gt = cohort(config, "val")
    bg = sum(g.size - int(g.sum()) for g in gt)
    locked = []
    for seed in SEEDS:
        environment(seed)
        net, models = inputs(config, seed)
        v = score(net, models, x)
        for a in ARMS:
            scores = native(v[a], gt)
            for b, t in zip(BPS, cuts(scores, gt), strict=True):
                fp = sum(
                    np.count_nonzero((p > t) & ~g)
                    for p, g in zip(scores, gt, strict=True)
                )
                if fp > bg * b // 10000:
                    raise ValueError("Validation cap exceeded")
                locked.append(
                    {
                        "seed": seed,
                        "arm": a,
                        "bp": b,
                        "cut": t,
                        "background": bg,
                        "fp": fp,
                        "parent_sha": config["parent_sha"][str(seed)],
                        "head_sha": config["sha"][f"{a}_{seed}"],
                    }
                )
        print("calibrated", seed, flush=True)
        del net, models, v
    save(out / "validation.csv", locked)
    return {(r["seed"], r["arm"], r["bp"]): r["cut"] for r in locked}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("config", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument(
        "--verify-original",
        action="store_true",
        help="Require archived checkpoint hashes and reproduce original Dice-cut counts.",
    )
    args = ap.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    original = {(int(r["seed"]), r["arm"]): r for r in rows(RESULTS / "head_fits.csv")}
    locked = validation(config, out)
    data = {}
    archive = {}
    checks = []
    for c in COHORTS:
        records, x, gt = cohort(config, c)
        data[c] = (records, x, gt, [geometry(g) for g in gt])
        archive[c] = {
            (int(r["seed"]), r["arm"], r["id"]): r
            for r in rows(RESULTS / "counts" / (c + ".csv"))
        }
    for seed in SEEDS:
        environment(seed)
        net, models = inputs(config, seed)
        batch = []
        for c in COHORTS:
            records, x, gt, geo = data[c]
            v = score(net, models, x)
            for a in ARMS:
                scores = native(v[a], gt)
                if args.verify_original:
                    spec = original[seed, a]
                    if config["sha"][f"{a}_{seed}"] != spec["sha256"]:
                        raise ValueError("Expected original head")
                    mismatch = 0
                    for rec, g, gg, (_, pr) in zip(records, gt, geo, v[a], strict=True):
                        ref = archive[c][seed, a, rec["id"]]
                        m = np.rint(cv2.resize(pr, g.shape[::-1]) * 255) >= int(
                            spec["cut"]
                        )
                        got = [int(m.sum()), int((m & g).sum()), *recovery(m, gg)]
                        mismatch += int(
                            got
                            != [
                                int(ref[k])
                                for k in ("pred", "tp", "segments", "recovered")
                            ]
                        )
                    checks.append(
                        {
                            "seed": seed,
                            "cohort": c,
                            "arm": a,
                            "n": len(gt),
                            "mismatch": mismatch,
                        }
                    )
                    print(seed, c, a, "archival mismatches", mismatch, flush=True)
                diagnostic = cuts(scores, gt)
                directory = out / "ranks"
                directory.mkdir(exist_ok=True)
                np.savez_compressed(
                    directory / f"{c}_{seed}_{a}.npz",
                    **sufficient(records, geo, gt, scores),
                )
                for b, rank in zip(BPS, diagnostic, strict=True):
                    for mode, t in (
                        ("transfer", locked[seed, a, b]),
                        ("test_rank", rank),
                    ):
                        for r, g, gg, p in zip(records, gt, geo, scores, strict=True):
                            batch.append(
                                dict(
                                    cohort=c,
                                    seed=seed,
                                    arm=a,
                                    mode=mode,
                                    bp=b,
                                    cut=t,
                                    id=r["id"],
                                    group=r["group"],
                                    pixels=g.size,
                                    gt=int(g.sum()),
                                    **measure(p, g, gg, t),
                                )
                            )
                del scores
            del v
        save(out / f"counts_{seed}.csv", batch)
        del net, models
    if checks:
        save(out / "checks.csv", checks)
        if any(r["mismatch"] for r in checks):
            raise ValueError("Check original-count mismatch before reporting")


if __name__ == "__main__":
    main()
