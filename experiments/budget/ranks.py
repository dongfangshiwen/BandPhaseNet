"""Aggregate the background ranks needed to recalibrate the test-only diagnostic."""

import numpy as np


def sufficient(records, geo, gt, scores):
    # At least half of a segment must exceed the cut. For a segment of
    # length L, its critical score is the ceil(L/2)-th highest pixel value.
    groups, ix = np.unique([r["group"] for r in records], return_inverse=True)
    critical = []
    owner = []
    bg = np.zeros(len(groups), dtype=np.int64)
    for g, p, (labels, sizes, keep), j in zip(gt, scores, geo, ix, strict=True):
        bg[j] += int(g.size - g.sum())
        y, x = np.nonzero(labels)
        order = labels[y, x].argsort()
        pixels = p[y[order], x[order]]
        bounds = np.cumsum(sizes[1:])
        for k in keep:
            count = sizes[k]
            end = bounds[k - 1]
            vals = pixels[end - count : end]
            critical.append(np.partition(vals, count // 2)[count // 2])
            owner.append(j)
    # Store counts, never images, logits or segment coordinates. Columns
    # run from high to low critical score. Ties change eligibility together.
    keys, index = np.unique(-np.array(critical), return_inverse=True)
    pos = np.zeros((len(groups), len(keys)), dtype=np.int32)
    np.add.at(pos, (owner, index), 1)
    fail = np.zeros_like(pos)
    for g, p, j in zip(gt, scores, ix, strict=True):
        # A tie belongs to the background values >= the critical score.
        # Equivalently histogram each background at its first eligible column.
        bins = keys.searchsorted(-p[~g], side="left")
        fail[j] += np.bincount(bins, minlength=len(keys) + 1)[:-1].astype(np.int32)
    return {"background": bg, "below": fail, "segments": pos}
