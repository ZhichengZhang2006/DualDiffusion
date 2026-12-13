"""Learn a colour Jacobian for overlapping spatial scales on a quarter-size grid."""
import torch
from torch.nn import functional as F

from palette import describe
from scene_clip import regions
from spectral_detail import OffsetDetail, TextureMatrix, context, inputs


def resize(x, shape):
    return F.interpolate(x, size=shape, mode='bilinear', align_corners=False)


def pyramid(x):
    # All three bands live on the same lattice. Their sum telescopes to
    # the difference between the 4-pixel and 32-pixel approximations.
    low = F.avg_pool2d(x, 4)
    levels = [low]
    for _ in range(3):
        low = F.avg_pool2d(low, 2)
        levels.append(resize(low, levels[0].shape[-2:]))
    return levels[0], torch.stack([a-b for a, b in zip(levels, levels[1:])], 1)


def statistics(bands):
    n, levels, c, h, w = bands.shape
    blocks = bands.reshape(n, levels, c, h//8, 8, w//8, 8)
    v = blocks.permute(0, 3, 5, 1, 2, 4, 6).reshape(n, -1, levels, c, 64)
    return (v @ v.transpose(-1, -2))/64


class PyramidDetail(OffsetDetail):
    def __init__(self):
        super().__init__()
        self.middle = TextureMatrix()
        self.register_buffer('blend', torch.zeros(3))

    def transport(self, x):
        base = super().forward(x).clamp(0, 1)
        image, raw = pyramid(x)
        _, current = pyramid(base)
        scene = context(self, describe(x), regions(x))
        features = inputs(image, statistics(raw))
        matrices = self.middle(features, scene)
        n, _, _, h, w = raw.shape
        grid = matrices.flatten(2).transpose(1, 2).reshape(n, 27, h//8, w//8)
        field = resize(grid, (h, w)).reshape(n, 3, 3, 3, h, w)
        pred = (field*raw.unsqueeze(2)).sum(3)
        return base, pred-current, features, scene

    def bands(self, x):
        base, delta, _, _ = self.transport(x)
        residual = resize(delta.flatten(1, 2), x.shape[-2:])
        residual = residual-residual.mean((2, 3), keepdim=True)
        return base, residual.chunk(3, 1)

    def forward(self, x):
        base, changes = self.bands(x)
        return base+sum(w*d for w, d in zip(self.blend.unbind(), changes))
