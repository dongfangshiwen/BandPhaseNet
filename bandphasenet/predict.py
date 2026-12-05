"""Write an 8-bit probability image and a binary mask for an input photograph."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .runtime import environment, load_checkpoint, resolve_cut
from .inference import native_probability, codes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--tiles",
        action="store_true",
        help="Use native 512-pixel windows with stride 384.",
    )
    p.add_argument("--cut", type=int)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    environment(17)
    model, record = load_checkpoint(args.weights, args.device)
    cutoff = resolve_cut(args.cut, record)
    with Image.open(args.image) as im:
        gray = np.asarray(im.convert("L"))
    prob = codes(native_probability(model, gray, args.device, args.tiles))
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prob).save(args.out / (args.image.stem + "_probability.png"))
    Image.fromarray(np.uint8(prob >= cutoff) * 255).save(
        args.out / (args.image.stem + "_mask.png")
    )
    print(f"Threshold {cutoff}/255; {int((prob>=cutoff).sum())} foreground pixels.")


if __name__ == "__main__":
    main()
