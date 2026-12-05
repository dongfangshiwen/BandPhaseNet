"""Shared region and prototype supervision with atomic checkpoint writes."""

from pathlib import Path
from tempfile import NamedTemporaryFile
import os
import torch
from torch.nn import functional as F


def region_loss(z, y):
    p = z.sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (p * y).sum(axes) + 1) / (p.sum(axes) + y.sum(axes) + 1)
    return 0.5 * F.binary_cross_entropy_with_logits(z, y) + 0.5 * (1 - dice.mean())


def support_loss(c, y):
    positive = F.max_pool2d(y, 9, 4, 4)
    far = 1 - F.max_pool2d(y, 17, 4, 8)

    def balanced(loss, mask):
        n = mask.sum((1, 2, 3))
        valid = n > 0
        return (
            (loss * mask).sum((1, 2, 3)) / n.clamp_min(1) * valid
        ).sum() / valid.sum().clamp_min(1)

    return 0.5 * (balanced(F.softplus(-c), positive) + balanced(F.softplus(c), far))


def save_state(path, model):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
