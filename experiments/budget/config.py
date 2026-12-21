"""Generate a local inference manifest from parent and replacement-head runs."""

import argparse
import hashlib
import json
from pathlib import Path

from . import ARMS, SEEDS


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configure(data, runs):
    parents = {}
    weights = {}
    digests = {}
    heads = {}
    for s in SEEDS:
        p = runs / f"parent{s}" / "best.pt"
        parents[s] = str(p)
        digests[s] = sha(p)
        for a in ARMS:
            key = f"{a}_{s}"
            folder = runs / "heads" / a / f"s{s}"
            meta = json.loads((folder / "complete.json").read_text(encoding="utf8"))
            f = folder / "weights.pt"
            if (meta["arm"], meta["seed"], meta["parent_sha256"], meta["sha"]) != (
                a,
                s,
                digests[s],
                sha(f),
            ):
                raise ValueError("Wrong arm, parent or checkpoint for " + key)
            weights[key] = str(f)
            heads[key] = meta["sha"]
    return {
        "archives": {
            k: str(data / f"{v}.zip")
            for k, v in [
                ("deep", "deepcrack"),
                ("crack500", "crack500_processed"),
                ("cfd", "cfd"),
            ]
        },
        "parents": parents,
        "weights": weights,
        "parent_sha": digests,
        "sha": heads,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("runs/budget.json"))
    args = ap.parse_args()
    args.out.write_text(
        json.dumps(configure(args.data, args.runs), indent=2) + "\n", encoding="utf8"
    )
