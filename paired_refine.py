"""Restore aligned structure from raw and enhanced neighbourhoods."""
import torch
from torch import nn
from torch.nn import functional as F

from pyramid_detail import PyramidDetail
from palette import describe
from scene_clip import regions
from spectral_detail import context


class PatchCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(18, 32, 3)
        self.local = nn.Sequential(nn.SiLU(), nn.Conv2d(32, 32, 3, groups=4),
                                   nn.SiLU(), nn.Conv2d(32, 24, 1), nn.SiLU(),
                                   nn.Conv2d(24, 3, 3))
        self.scene = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 64))
        nn.init.zeros_(self.local[-1].bias)
        nn.init.normal_(self.local[-1].weight, std=.001)

    def forward(self, pair, scene):
        # Two scales of signed detail give a 15x15 input for a 5x5 prediction.
        interior = pair[:, :, 2:-2, 2:-2]
        mid = F.avg_pool2d(pair, 3, 1)[:, :, 1:-1, 1:-1]
        coarse = F.avg_pool2d(pair, 5, 1)
        f = torch.cat([3*(interior-.45), 16*(interior-mid), 16*(mid-coarse)], dim=1)
        gain, bias = self.scene(scene).chunk(2, 1)
        z = self.stem(f)*(1+.4*gain.tanh()[:, :, None, None])+.3*bias[:, :, None, None]
        return .08*self.local(z).tanh()


class PairedRefine(PyramidDetail):
    def __init__(self):
        super().__init__()
        self.patch = PatchCorrection()
        self.register_buffer('amount', torch.ones(1))

    def forward(self, x):
        base = super().forward(x).clamp(0, 1)
        scene = context(self, describe(x), regions(x))
        pair = F.pad(torch.cat([x, base], 1), (5, 5, 5, 5), mode='reflect')
        return base+self.amount*self.patch(pair, scene)


def errors(out, target):
    # Unbiased sample covariance on the exact 5x5 RGB windows.
    mx = out.mean((-1, -2), keepdim=True)
    my = target.mean((-1, -2), keepdim=True)
    a, b = out-mx, target-my
    energy = (a.square()+b.square()).sum((-1, -2))
    variation = (a-b).square().sum((-1, -2))
    contrast = 1-variation/(energy+24*.0009)
    light = 1-(mx-my).square()/(mx.square()+my.square()+.0001)
    ssim = (contrast*light.flatten(1)).mean(1)
    mse = (out-target).square().mean((1, 2, 3))
    return mse, ssim
