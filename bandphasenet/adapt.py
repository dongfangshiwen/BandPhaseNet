"""Fine-tune a road checkpoint on ordered, six-crop industrial batches."""

import argparse, json, math
from pathlib import Path
import cv2, numpy as np, torch
from . import SpatialBandPhaseNet
from .runtime import load_checkpoint, environment, autocast
from .training import region_loss, support_loss, save_state


def load_batch(bank, step):
    size = (512, 256, 256, 512)[step % 4]
    index = step // 4 * 2 + int(step % 4 >= 2)
    image = bank[size, "raw"][index]
    mask = np.unpackbits(bank[size, "bits"][index], axis=-1)
    if size == 512:
        image = np.stack(
            [cv2.resize(a, (256, 256), interpolation=cv2.INTER_AREA) for a in image]
        )
        mask = np.stack(
            [
                cv2.resize(a, (256, 256), interpolation=cv2.INTER_NEAREST_EXACT)
                for a in mask
            ]
        )
    return np.array(image, copy=True), np.array(mask, copy=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--stage", choices=("industrial", "spatial", "blockwise"), required=True
    )
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Choose an empty directory for this fit.")
    environment(args.seed)
    base, info = load_checkpoint(args.weights, args.device)
    if isinstance(base, SpatialBandPhaseNet) or (
        info and (info["stage"] != "road" or info["seed"] != args.seed)
    ):
        p.error("Select the road parent for the same seed.")
    net = base
    groups = [{"params": base.parameters(), "peak": 0.0001}]
    if args.stage != "industrial":
        net = SpatialBandPhaseNet(
            base=base, seed=args.seed, spatial=args.stage == "spatial"
        ).to(args.device)
        groups.append(
            {
                "params": [
                    v for n, v in net.named_parameters() if not n.startswith("base.")
                ],
                "peak": 0.001,
            }
        )
    net.train()
    opt = torch.optim.AdamW(
        groups,
        lr=0.0001,
        weight_decay=0.0001,
        fused=torch.device(args.device).type == "cuda",
    )
    bank = {
        (s, k): np.load(args.bank / f"{s}_{k}.npy", mmap_mode="r")
        for s in (256, 512)
        for k in ("raw", "bits")
    }
    trace = []
    for step in range(240):
        raw, mask = load_batch(bank, step)
        x = torch.from_numpy(raw).to(args.device)[:, None]
        y = torch.from_numpy(mask).to(args.device)[:, None].float()
        lr = min(1, (step + 1) / 16) * (
            0.15 + 0.425 * (1 + math.cos(math.pi * step / 239))
        )
        for g in opt.param_groups:
            g["lr"] = lr * g["peak"]
        opt.zero_grad(set_to_none=True)
        total = 0.0
        for xx, yy in zip(x.split(2), y.split(2)):
            with autocast(args.device):
                if args.stage == "industrial":
                    loss = region_loss(net(xx), yy)
                else:
                    z, c = net(xx, aux=True)
                    loss = region_loss(z, yy) + 0.1 * support_loss(c, yy)
            (loss / 3).backward()
            total += loss.item() / 3
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0, error_if_nonfinite=True)
        opt.step()
        trace.append({"update": step + 1, "loss": total})
        if (step + 1) % 40 == 0:
            print(json.dumps(trace[-1]), flush=True)
    save_state(args.out / "weights.pt", net)
    (args.out / "curve.json").write_text(json.dumps(trace, indent=2))


if __name__ == "__main__":
    main()
