"""Train the road model from scratch on the released training and validation partitions."""

import argparse, json, math
from pathlib import Path
import torch
from .model import BandPhaseNet, FusedOnly
from .data import load_road, order, augment
from .metrics import histogram, validation_cut
from .training import region_loss, save_state
from .runtime import environment, autocast


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--no-head",
        action="store_true",
        help="Train the 9,102,966-parameter parent for frozen-head experiments.",
    )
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
    net = BandPhaseNet(args.seed).to(args.device)
    net.prepare_training(args.seed)
    if args.no_head:
        # Keep the original RNG order and the native decoder's first correction.
        net.net.guide = FusedOnly()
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
                loss = region_loss(net(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 3.0, error_if_nonfinite=True
            )
            optim.step()
            cumulative += loss.item()
        row = dict(epoch=e + 1, loss=cumulative / steps)
        if (e + 1) % 5 == 0 or e + 1 == args.epochs:
            net.eval()
            cut, dice = validation_cut(histogram(net, vx, truth, args.device))
            row.update(cut=cut, validation_dice=dice)
            if args.no_head:
                row["no_head"] = True
            if dice > best:
                best = dice
                save_state(args.out / "best.pt", net)
                (args.out / "choice.json").write_text(json.dumps(row, indent=2))
        trace.append(row)
        (args.out / "curve.json").write_text(json.dumps(trace, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
