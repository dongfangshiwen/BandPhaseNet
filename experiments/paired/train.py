"""Fit one mixed-cell or scale-consistency variant, or reproduce a control."""

import argparse, json, math
from pathlib import Path
import torch
from bandphasenet.model import BandPhaseNet
from bandphasenet.training import region_loss
from torch.nn import functional as F
from bandphasenet.data import load_road, order, augment
from bandphasenet.metrics import histogram, validation_cut
from bandphasenet.training import save_state
from bandphasenet.runtime import environment, autocast

ARMS = ("own", "shared", "mixed", "scale", "joint", "broadcast", "view", "mixedview")


def mixed(z, y):
    # Uncentered mixed-cell BCE. Train both variants at their actual scores.
    q = F.pixel_unshuffle(z.float(), 2)
    labels = F.pixel_unshuffle(y.float(), 2)
    count = labels.sum(1)
    valid = ((count > 0) & (count < 4)).float()
    local = F.binary_cross_entropy_with_logits(q, labels, reduction="none").mean(1)
    return (valid * local).sum() / valid.sum().clamp_min(1)


def zoom(x):
    x = F.avg_pool2d(x.float(), 2).round()
    return F.pad(x, (64, 64, 64, 64), mode="reflect")


def consistency(z, small, y):
    # At half size each output stands for exactly one original 2x2 cell.
    target = F.avg_pool2d(z.detach().float().sigmoid(), 2)
    weight = 1 + 8 * F.avg_pool2d(y, 2)
    reduced = small.float().sigmoid()[:, :, 64:192, 64:192]
    return (weight * (reduced - target).abs()).sum() / weight.sum()


def objective(a, n, x, y):
    k = len(x) // 3 if a in ("scale", "joint", "broadcast", "view", "mixedview") else 0
    raw = torch.cat((x, zoom(x[:k]).to(x.dtype)), 0) if k else x
    out = n(raw).float()
    z = out[: len(x)]
    loss = region_loss(z, y)
    if a in ("mixed", "joint", "broadcast", "mixedview"):
        loss = loss + 0.08 * mixed(z, y)
    if k and a not in ("view", "mixedview"):
        loss = loss + 0.25 * consistency(z[:k], out[len(x) :], y[:k])
    return loss


def make(arm, seed, device):
    model = BandPhaseNet(seed).to(device)
    model.prepare_training(seed)
    if arm not in ARMS:
        raise ValueError(arm)
    model.net.guide.shared = arm in ("broadcast", "shared")
    return model


def load_weights(weights, arm, seed=17, device="cpu"):
    """The shared-forward control needs its matching arm even though all keys match."""
    net = make(arm, seed, device)
    net.load_state_dict(
        torch.load(weights, map_location="cpu", weights_only=True), strict=True
    )
    assert sum(p.numel() for p in net.parameters()) == 9_104_190
    return net.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--arm", choices=ARMS, required=True)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Choose a new, empty output directory for each fit.")
    environment(args.seed)
    train, images, masks, _ = load_road(args.archive, partition="train")
    val, vx, _, truth = load_road(args.archive, partition="val")
    if {r["group"] for r in train} & {r["group"] for r in val}:
        raise ValueError("Training and validation groups overlap.")
    net = make(args.arm, args.seed, args.device)
    optim = torch.optim.AdamW(
        net.parameters(),
        lr=0.0003,
        weight_decay=0.0001,
        fused=torch.device(args.device).type == "cuda",
    )
    steps = math.ceil(len(train) / 6)
    best = -1.0
    trace = []
    for e in range(args.epochs):
        net.train()
        idx, transform = order(args.seed, e, len(train))
        cumulative = 0.0
        for j in range(0, len(idx), 6):
            k = e * steps + j // 6
            factor = min(1.0, (k + 1) / steps) * (
                0.1
                + 0.45 * (1 + math.cos(math.pi * k / max(1, args.epochs * steps - 1)))
            )
            optim.param_groups[0]["lr"] = 0.0003 * factor
            group, augs = idx[j : j + 6], transform[j : j + 6]
            x = torch.from_numpy(augment(images, group, augs)).to(args.device)[:, None]
            y = (
                torch.from_numpy(augment(masks, group, augs))
                .to(args.device)[:, None]
                .float()
            )
            optim.zero_grad(set_to_none=True)
            with autocast(args.device):
                loss = objective(args.arm, net, x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 3.0, error_if_nonfinite=True
            )
            optim.step()
            cumulative += loss.item()
        row = dict(
            epoch=e + 1,
            arm=args.arm,
            seed=args.seed,
            steps=(e + 1) * steps,
            loss=cumulative / steps,
        )
        if (e + 1) % 5 == 0 or e + 1 == args.epochs:
            net.eval()
            cut, dice = validation_cut(histogram(net, vx, truth, args.device))
            row.update(cut=cut, validation_dice=dice)
            if dice > best:
                best = dice
                save_state(args.out / "best.pt", net)
                (args.out / "choice.json").write_text(json.dumps(row, indent=2))
        trace.append(row)
        (args.out / "curve.json").write_text(json.dumps(trace, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
