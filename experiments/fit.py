"""Fit the heads in Table 8 on DeepCrack with the neutral parent frozen."""

import argparse
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from bandphasenet.data import augment, load_road, rows
from bandphasenet.metrics import validation_cut
from bandphasenet.model import BandPhaseNet, FusedOnly
from bandphasenet.runtime import autocast, checksum, environment
from bandphasenet.training import save_state

from .design import ARMS, CENTERED, PROTOCOL, SEEDS
from .heads import Head, feature_maps, losses

STEPS = 1200


def training_fields(archive):
    records, x, y, native = load_road(archive, partition="train")
    schedule = rows(PROTOCOL / "training.csv")
    if (
        len(records) != 239
        or [r["id"] for r in schedule] != [r["id"] for r in records] * 2
    ):
        raise ValueError("Unexpected training order")
    crops, masks = [], []
    with ZipFile(archive) as z:
        for record, gt, spec in zip(records, native, schedule[239:], strict=True):
            with Image.open(io.BytesIO(z.read(record["image"]))) as im:
                image = np.asarray(im.convert("L"))
            i, j, k = (int(spec[key]) for key in ("top", "left", "transform"))
            for bank, src in ((crops, image), (masks, gt.astype(np.uint8))):
                bank.append(augment([src[i : i + 256, j : j + 256]], [0], [k])[0])
    labels = np.concatenate((y, masks))
    np.testing.assert_array_equal(
        labels.sum((1, 2)), [int(r["count"]) for r in schedule]
    )
    return np.concatenate((x, crops)), labels


def parent(path, seed, device):
    net = BandPhaseNet(seed)
    net.net.guide = FusedOnly()
    state = torch.load(path, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    if sum(p.numel() for p in net.parameters()) != 9102966:
        raise ValueError("The frozen backbone must retain the native decoder.")
    # The original frozen runs kept the newly initialized ViT patch projection
    # contiguous. Forcing the entire parent to channels_last changes BF16 scores.
    net.net.core.encoder.vit.to(memory_format=torch.contiguous_format)
    return net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def collect(net, x, labels=None):
    device = next(net.parameters()).device
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    features = torch.empty(
        len(x),
        56,
        128,
        128,
        dtype=dtype,
        device=device,
        memory_format=torch.channels_last,
    )
    phases = torch.empty(len(x), 4, 128, 128, dtype=torch.float32, device=device)
    for i in range(0, len(x), 6):
        raw = torch.from_numpy(x[i : i + 6]).to(device)[:, None]
        with autocast(device):
            z, _, fine = net.forward_features(raw)
        features[i : i + 6], phases[i : i + 6] = feature_maps(raw, z, fine)
    if not torch.isfinite(features.amax()) or not torch.isfinite(features.amin()):
        raise FloatingPointError("Nonfinite cached features")
    target = (
        None
        if labels is None
        else F.pixel_unshuffle(torch.from_numpy(labels).to(device)[:, None], 2)
    )
    return features, phases, target


def batches(seed):
    rng = np.random.default_rng(692100 + seed)
    return rng.integers(0, 239, (STEPS, 8)) + np.array([0, 0, 0, 0, 239, 239, 239, 239])


@torch.no_grad()
def validate(head, val, gold):
    a, p, _ = val
    head.eval()
    hist = np.zeros((2, 256), np.int64)
    for i in range(0, len(gold), 16):
        with autocast(p.device):
            probs = (
                F.pixel_shuffle(head(a[i : i + 16], p[i : i + 16]), 2)
                .sigmoid()[:, 0]
                .cpu()
                .numpy()
            )
        for prob, g in zip(probs, gold[i : i + 16], strict=True):
            scores = np.rint(cv2.resize(prob, g.shape[::-1]) * 255).astype(np.uint8)
            hist[0] += np.bincount(scores.ravel(), minlength=256)
            hist[1] += np.bincount(scores[g], minlength=256)
    return validation_cut(hist)


def fit(seed, arm, train, val, gold, out, parent_sha):
    out.mkdir(parents=True, exist_ok=False)
    a, p, y = train
    torch.manual_seed(69000 + seed)
    m = Head(arm).to(p.device).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(
        m.parameters(), lr=0.003, weight_decay=0.0001, fused=p.is_cuda
    )
    indices = torch.as_tensor(batches(seed), dtype=torch.long, device=p.device)
    best = -1
    log = []
    running = torch.zeros((), device=p.device)
    for j in range(STEPS):
        m.train()
        opt.param_groups[0]["lr"] = 0.0003 + 0.0027 * 0.5 * (
            1 + math.cos(math.pi * j / STEPS)
        )
        ix = indices[j]
        opt.zero_grad(set_to_none=True)
        with autocast(p.device):
            logits = m(a[ix].contiguous(memory_format=torch.channels_last), p[ix])
        loss = losses(logits, y[ix].float(), arm in CENTERED)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        running += loss.detach()
        if (j + 1) % 100 == 0:
            item = {"step": j + 1, "loss": running.item() / 100}
            running.zero_()
            if (j + 1) % 300 == 0:
                cut, dice = validate(m, val, gold)
                item.update(cut=cut, validation=dice)
                if dice > best:
                    best, choice = dice, item.copy()
                    save_state(out / "weights.pt", m)
            log.append(item)
            print(seed, arm, item, flush=True)
    summary = {
        "seed": seed,
        "arm": arm,
        "size": m.size,
        "updates": STEPS,
        "choice": choice,
        "trajectory": log,
        "sha": checksum(out / "weights.pt"),
        "parent_sha256": parent_sha,
    }
    (out / "complete.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument(
        "--parent", type=Path, required=True, help="best.pt from train --no-head"
    )
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cli.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS[:4])
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    environment(args.seed)
    net = parent(args.parent, args.seed, args.device)
    x, y = training_fields(args.archive)
    _, v, _, truth = load_road(args.archive, partition="val")
    train, val = collect(net, x, y), collect(net, v)
    for arm in args.arms:
        fit(
            args.seed,
            arm,
            train,
            val,
            truth,
            args.out / arm / f"s{args.seed}",
            checksum(args.parent),
        )


if __name__ == "__main__":
    main()
