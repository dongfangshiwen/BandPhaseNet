"""Matched four-position and shared-residual heads for Tables 7–9."""

import torch
import torch.nn.functional as F
from torch import nn

from bandphasenet.refinement import ridge_cues

from .design import ARCH, ARMS, SIZES


def directions(x):
    """Signed line response. Three samples along a line, both adjacent flanks."""
    h, w = x.shape[-2:]
    p = F.pad(x, (2, 2, 2, 2), mode="replicate")

    def at(y, u):
        return p[:, :, 2 + y : 2 + y + h, 2 + u : 2 + u + w]

    feat = []
    for y, u in ((1, 0), (0, 1), (1, 1), (1, -1)):

        def mean(i, y=y, u=u):
            return (
                at(i * y - u, i * u + y) + at(i * y, i * u) + at(i * y + u, i * u - y)
            ) / 3

        c = mean(0)
        a = mean(1) - c
        b = mean(-1) - c
        feat.append(
            (torch.minimum(a, b).relu() - torch.minimum(-a, -b).relu()).clamp(-3, 3)
        )
    return F.pixel_unshuffle(torch.cat(feat, 1), 2)


def feature_maps(raw, z, fine):
    p = F.pixel_unshuffle(z.float(), 2)
    r = ridge_cues(raw).float()
    d = directions(F.pixel_shuffle(r[:, :4], 2))
    return torch.cat((fine.float(), p.clamp(-10, 10) / 4, r, d), 1), p


def neighbors(p):
    """Center, up, down, left and right relative to the central cell mean."""
    c = p.mean(1, keepdim=True)
    b = F.pad(c, (1, 1, 1, 1), mode="replicate")
    return (
        torch.cat(
            (
                c,
                b[:, :, :-2, 1:-1],
                b[:, :, 2:, 1:-1],
                b[:, :, 1:-1, :-2],
                b[:, :, 1:-1, 2:],
            ),
            1,
        )
        - c
    )


class Head(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.name = ARCH.get(arm, arm)
        k, c, out = (
            (40, 16, 24)
            if self.name == "classic"
            else ((40, 22, 4) if self.name == "plain" else (56, 13, 24))
        )
        self.project = nn.Sequential(
            nn.Conv2d(k, c, 1),
            nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1, groups=c),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(c, out, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        if self.name == "plain":
            self.neighbour = nn.Conv2d(4, 4, 1, bias=False)
            nn.init.zeros_(self.neighbour.weight)
        self.size = sum(p.numel() for p in self.parameters())
        assert self.size == SIZES.get(self.name, 1207)

    def forward(self, features, p):
        if self.name in ("plain", "classic"):
            features = features[:, :40]
        if self.name == "no_dir":
            features = torch.cat(
                (features[:, :40], torch.zeros_like(features[:, 40:])), 1
            )
        v = self.out(self.project(features)).float()
        nb = neighbors(p)
        offsets = 4 * (v[:, -4:] / 4).tanh()
        if self.name == "plain":
            r = offsets + self.neighbour(nb[:, 1:]).float()
        else:
            weights = v[:, :20].unflatten(1, (4, 5)).softmax(2) - 0.2
            r = offsets + (weights * nb[:, None]).sum(2)
        if self.name == "shared":
            r = r.mean(1, keepdim=True)
        return p + r


def losses(logits, y, rank=True):
    # Per-image foreground Dice plus BCE, augmented by a mixed-cell centered-logit term.
    p = logits.sigmoid()
    dim = (1, 2, 3)
    dice = (2 * (p * y).sum(dim) + 1) / (p.sum(dim) + y.sum(dim) + 1)
    loss = 0.5 * F.binary_cross_entropy_with_logits(logits, y) + 0.5 * (1 - dice.mean())
    if not rank:
        return loss
    k = y.sum(1)
    sel = ((k > 0) & (k < 4)).float()
    centered = logits - logits.mean(1, keepdim=True)
    loc = F.binary_cross_entropy_with_logits(centered, y, reduction="none").mean(1)
    return loss + 0.15 * (sel * loc).sum() / sel.sum().clamp_min(1)
