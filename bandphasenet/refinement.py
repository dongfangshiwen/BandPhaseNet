"""Band-wise output fusion and four residuals for the original pixel positions."""

import torch
from torch import nn
from torch.nn import functional as F
from .features import SpatialEncoder, block, up
from .native import NativeDecoder


class BandFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.native = NativeDecoder()
        self.encoder = SpatialEncoder()
        self.decoder = nn.Sequential(
            block(64, 64), nn.Conv2d(64, 16, 1), nn.PixelShuffle(4)
        )
        self.token_regions = nn.Sequential(block(64, 32), nn.Conv2d(32, 2, 1))
        self.token_strength = nn.Parameter(torch.tensor(-0.6))
        self.gate = nn.Sequential(nn.Conv2d(8, 12, 1), nn.SiLU(), nn.Conv2d(12, 2, 1))

    def forward(self, raw, wide):
        features = self.encoder(raw, wide)
        native, occ, joint, fine = self.native(raw, features)
        tok, region = self.token_regions(features).float().chunk(2, 1)
        coarse = tok - F.softplus(self.token_strength) * region.sigmoid()
        h = self.decoder(features).float()
        semantic = up(h + up(coarse, h.shape[-2:]), raw.shape[-2:])
        # Mean over physical 16x16 raw cells. Linear reconstruction keeps both bands summing to native.
        low = up(F.avg_pool2d(native, 16, 16), raw.shape[-2:])
        detail = native - low
        q, p = native.sigmoid(), semantic.sigmoid()
        hi = raw.float() / 255
        contrast = (
            hi - F.avg_pool2d(F.pad(hi, (1,) * 4, mode="replicate"), 3, 1)
        ).abs()
        cues = torch.cat(
            (
                q,
                p,
                q - p,
                (q - p).abs(),
                detail.tanh(),
                up(occ.sigmoid(), q.shape[-2:]),
                up(joint.sigmoid(), q.shape[-2:]),
                contrast,
            ),
            1,
        )
        g = self.gate(cues).float()
        a, b = g.sigmoid().chunk(2, 1)
        return semantic + a * (low - semantic) + b * detail, features, fine


def ridge_cues(raw):
    x = raw.float() / 255.0
    sd, mean = torch.std_mean(x, dim=(-2, -1), unbiased=False, keepdim=True)
    x = ((x - mean) / sd.clamp_min(0.045)).clamp(-5, 5)
    cues = [x]
    h, w = x.shape[-2:]
    for r in (1, 4):
        pad = F.pad(x, (r,) * 4, mode="replicate")
        darker = brighter = None
        for dy, dx in ((0, r), (r, 0), (r, r), (r, -r)):
            l = pad[:, :, r - dy : r - dy + h, r - dx : r - dx + w] - x
            t = pad[:, :, r + dy : r + dy + h, r + dx : r + dx + w] - x
            dark = torch.minimum(l, t)
            bright = -torch.maximum(l, t)
            darker = dark if darker is None else torch.maximum(darker, dark)
            brighter = bright if brighter is None else torch.maximum(brighter, bright)
        cues.extend((darker.clamp(0, 3), brighter.clamp(0, 3)))
    return F.pixel_unshuffle(torch.cat(cues, 1), 2)


class PhaseDecoder(nn.Module):
    # The paired control has identical weights. Its forward rule is not in state_dict.
    shared = False

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(40, 16, 1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, padding=1, groups=16),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(16, 24, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, raw, z, fine):
        phases = F.pixel_unshuffle(z.float(), 2)
        guide = self.project(
            torch.cat((fine, phases.clamp(-10, 10) / 4, ridge_cues(raw)), 1)
        )
        v = self.out(guide).float()
        b, _, h, w = v.shape
        cells = phases.mean(1, keepdim=True)
        p = F.pad(cells, (1, 1, 1, 1), mode="replicate")
        neighbors = (
            torch.cat(
                [
                    cells,
                    p[:, :, :h, 1 : w + 1],
                    p[:, :, 2:, 1 : w + 1],
                    p[:, :, 1 : h + 1, :w],
                    p[:, :, 1 : h + 1, 2:],
                ],
                1,
            )
            - cells
        )
        weights = v[:, :20].reshape(b, 4, 5, h, w).softmax(2) - 0.2
        transport = (weights * neighbors[:, None]).sum(2)
        signed = 4 * (v[:, 20:] / 4).tanh()
        residual = transport + signed
        if self.shared:
            return z + F.interpolate(
                residual.mean(1, keepdim=True), scale_factor=2, mode="nearest"
            )
        return z + F.pixel_shuffle(residual, 2)
