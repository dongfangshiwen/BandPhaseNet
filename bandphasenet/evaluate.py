"""Evaluate a road checkpoint with the locked cutoff on the manuscript's test fields."""

import argparse, json
from pathlib import Path
import torch
from .data import load_road
from .metrics import histogram, scores
from .runtime import load_checkpoint, resolve_cut, environment


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--cohort", choices=("deep", "crack500", "cfd"), required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cut", type=int)
    args = p.parse_args()
    environment(17)
    model, record = load_checkpoint(args.weights, args.device)
    cut = resolve_cut(args.cut, record)
    _, x, _, gt = load_road(args.archive, args.cohort, "test")
    print(
        json.dumps(
            dict(
                cohort=args.cohort,
                fields=len(x),
                **scores(histogram(model, x, gt, args.device), cut)
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
