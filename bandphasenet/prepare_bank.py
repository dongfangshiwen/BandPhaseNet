"""Rebuild the ordered training crops from source photographs and binary crack masks."""

import argparse
from itertools import groupby
from pathlib import Path
import cv2, numpy as np
from PIL import Image
from .data import rows
from .runtime import PROTOCOL, checksum
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--sources",
        type=Path,
        required=True,
        help="CSV with domain,id,image,mask. File paths are relative to this CSV.",
    )
    p.add_argument("--seed", type=int, choices=(17, 29, 47), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Choose an empty directory for the crop bank.")
    records = rows(PROTOCOL / "industrial" / f"s{args.seed}.csv")
    sources = {(r["domain"], r["id"]): r for r in rows(args.sources)}
    key = lambda r: (r["domain"], r["id"])
    missing = set(map(key, records)) - set(sources)
    if missing:
        raise ValueError(
            f"{len(missing)} source photographs missing, including {sorted(missing)[:3]}"
        )
    arrays = {}
    for n in (256, 512):
        for k, width in (("raw", n), ("bits", n // 8)):
            arrays[n, k] = np.lib.format.open_memmap(
                args.out / f"{n}_{k}.npy", "w+", np.uint8, (120, 6, n, width)
            )
    for k, group in groupby(sorted(records, key=key), key=key):
        with Image.open(args.sources.parent / sources[k]["image"]) as im:
            gray = np.array(im.convert("L"))
        with Image.open(args.sources.parent / sources[k]["mask"]) as im:
            mask = np.array(im.convert("L")) > 0
        if gray.shape != mask.shape:
            raise ValueError(f"Mismatched mask dimensions for {k}")
        for r in group:
            step, slot, n, span, y, x, rot, flip = [
                int(r[v])
                for v in ("step", "slot", "n", "span", "y", "x", "rotate", "flip")
            ]
            photo = Image.fromarray(gray[y : y + span, x : x + span]).resize(
                (n, n), Image.Resampling.BILINEAR
            )
            gold = cv2.resize(
                np.uint8(mask[y : y + span, x : x + span]),
                (n, n),
                interpolation=cv2.INTER_NEAREST_EXACT,
            )
            if gold.sum() != int(r["foreground"]):
                raise ValueError(
                    f"Annotation mismatch for {k}, step {step}, slot {slot}"
                )

            def transform(a):
                a = np.rot90(np.asarray(a), rot)
                return a[:, ::-1] if flip else a

            j = step // 4 * 2 + int(step % 4 >= 2)
            arrays[n, "raw"][j, slot] = transform(photo)
            arrays[n, "bits"][j, slot] = np.packbits(transform(gold), axis=-1)
    for arr in arrays.values():
        arr.flush()
    expected = json.loads((PROTOCOL / "industrial" / "banks.json").read_text())[
        str(args.seed)
    ]
    for filename, digest in expected.items():
        if checksum(args.out / filename) != digest:
            raise ValueError(
                f"{filename} differs from the original crop bank; check source conversion and masks."
            )
    print("Verified all four arrays against the recorded SHA-256 digests.")


if __name__ == "__main__":
    main()
