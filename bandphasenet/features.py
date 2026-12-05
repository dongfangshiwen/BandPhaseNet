"""Two-view transformer features and directional image cues."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def block(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


def center_field(x):
    # Boundaries at 1/4 and 3/4 of the wider window, including for an even 14-cell grid.
    n = x.shape[-1]
    return up(x, (2 * n, 2 * n))[:, :, n // 2 : 3 * n // 2, n // 2 : 3 * n // 2]


def normalized_rgb(raw, size, mode):
    gray = F.interpolate(
        raw.float() / 255,
        size=(size, size),
        mode=mode,
        align_corners=False,
        antialias=True,
    ).clamp(0, 1)
    mean = gray.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = gray.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (gray - mean) / std


def normalized(low, high):
    low, high = low.float(), high.float()
    sd, mu = torch.std_mean(low, (-2, -1), unbiased=False, keepdim=True)
    sd = sd.clamp_min(1)
    return ((low - mu) / sd).clamp(-5, 5), ((high - mu) / sd).clamp(-5, 5)


@torch.no_grad()
def structural_inputs(x, single):
    def local(k):
        pad = k // 2
        mean = F.avg_pool2d(F.pad(x, (pad,) * 4, mode="replicate"), k, 1)
        sq = F.avg_pool2d(F.pad(x.square(), (pad,) * 4, mode="replicate"), k, 1)
        scale = (sq - mean.square()).clamp_min(0).add(0.12).sqrt()
        return ((x - mean) / scale).clamp(-4, 4), scale

    z, noise = local(7)
    broad, _ = local(15)
    h, w = x.shape[-2:]
    border = 5
    pad = F.pad(x, (border,) * 4, mode="replicate")

    def at(dy, dx):
        return pad[:, :, border + dy : border + dy + h, border + dx : border + dx + w]

    all_scales = []
    for radius in ((3,) if single else (1, 3, 5)):
        dark = []
        bright = []
        for dy, dx in ((1, 0), (0, 1), (1, 1), (1, -1)):
            a = (at(dx * radius, -dy * radius) - x) / noise
            b = (at(-dx * radius, dy * radius) - x) / noise
            # A coherent line has flanks of the same polarity and supporting tangents.
            tang = (at(dy, dx) - at(-dy, -dx)).abs() / noise
            continuity = (1 + 0.5 * tang).reciprocal()
            dark.append(F.relu(torch.minimum(a, b)) * continuity)
            bright.append(F.relu(torch.minimum(-a, -b)) * continuity)
        all_scales.append(
            torch.cat(
                [torch.stack(dark).amax(0), torch.stack(bright).amax(0)], 1
            ).clamp_max(4)
        )
    if single:
        all_scales = all_scales * 3
    return torch.cat([x, z, broad, *all_scales], 1).contiguous(
        memory_format=torch.channels_last
    )


class LocalContrast(nn.Module):
    def __init__(self):
        super().__init__()
        self.weights = nn.Sequential(nn.Conv2d(5, 8, 1), nn.SiLU(), nn.Conv2d(8, 2, 1))
        nn.init.zeros_(self.weights[-1].weight)
        nn.init.zeros_(self.weights[-1].bias)

    def forward(self, low, high, spatial):
        block = F.avg_pool2d(torch.cat((high.float(), high.float().square()), 1), 8, 8)

        def moments(radius):
            z = F.avg_pool2d(
                F.pad(block, (radius,) * 4, mode="replicate"), 2 * radius + 1, 1
            )
            mean, second = z.chunk(2, 1)
            return mean, (second - mean.square()).clamp_min(0).add(0.0225).sqrt()

        near, ns = moments(1)
        wide, ws = moments(4)
        features = torch.cat(
            (
                near.tanh(),
                wide.tanh(),
                ns.log().tanh(),
                ws.log().tanh(),
                (near - wide).tanh(),
            ),
            1,
        )
        if not spatial:
            features = features.mean((2, 3), keepdim=True)
        strength = 0.65 * self.weights(features).float().tanh()
        material = torch.cat(
            (near, wide, ns, ws, strength.expand(-1, -1, *near.shape[-2:])), 1
        )

        def apply(x):
            m1, m2, s1, s2, a, b = F.interpolate(
                material, size=x.shape[-2:], mode="bilinear", align_corners=False
            ).chunk(6, 1)
            d1 = 2 * ((((x - m1) / s1) - x) * 0.5).tanh()
            d2 = 2 * ((((x - m2) / s2) - x) * 0.5).tanh()
            return x + a * d1 + b * d2

        return apply(low), apply(high)


class SpatialEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        cfg = ViTConfig(
            hidden_size=192,
            intermediate_size=768,
            num_hidden_layers=12,
            num_attention_heads=3,
            layer_norm_eps=1e-12,
            image_size=224,
            patch_size=16,
        )
        cfg._attn_implementation = "sdpa"
        self.vit = ViTModel(cfg, add_pooling_layer=False)
        self.taps = nn.ModuleList(block(192, 32, 1) for _ in range(3))
        self.mix = nn.Sequential(block(128, 64, 1), block(64, 64))

    def patches(self, raw, size):
        hidden = self.vit(
            normalized_rgb(raw, size, "bilinear"),
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        ).hidden_states
        result = []
        side = size // 16
        for i, project in zip((4, 8, 12), self.taps):
            x = hidden[i][:, 1:]
            x = self.vit.layernorm(x) if i == 12 else F.layer_norm(x, (192,))
            result.append(project(x.transpose(1, 2).reshape(len(x), 192, side, side)))
        return result

    def forward(self, raw, wide):
        local = self.patches(raw, 448)
        # Only the final, geographically corresponding surround features enter local segmentation.
        token = self.vit(normalized_rgb(wide, 224, "bilinear")).last_hidden_state[:, 1:]
        outer = self.taps[-1](token.transpose(1, 2).reshape(len(raw), 192, 14, 14))
        return self.mix(
            torch.cat([*local, up(center_field(outer), local[0].shape[-2:])], 1)
        )
