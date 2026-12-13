"""Compress both global conditioning networks while preserving local restoration."""
import torch
from torch import nn

from bounded_path import BoundedPath
from factor_detail import FactorHead, project


class RGBContext(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(86, 24, bias=False), nn.Linear(24, 96))
        self.decode = nn.Sequential(nn.Linear(96, 19, bias=False), nn.Linear(19, 172))
        self.act = nn.SiLU()

    def forward(self, summary):
        return self.decode(self.act(self.encode(summary)))

    @torch.no_grad()
    def initialize(self, context, x):
        project(x, context[0].weight, context[0].bias, *self.encode)
        hidden = self.act(context[0](x))
        project(hidden, context[2].weight, context[2].bias, *self.decode)


class LeanPath(BoundedPath):
    def __init__(self):
        super().__init__()
        del self.palette.layers
        del self.scene
        self.shared = FactorHead()
        self.base.rgb.context = RGBContext()

    def conditioning(self, descriptor):
        x = ((descriptor-self.palette.center)/self.palette.scale).clamp(-4, 4)
        mu, std, code = self.shared(x).split((3, 3, 96), 1)
        return (.43+.1*mu, .19+.06*std), code


@torch.no_grad()
def summary(rgb, x):
    # Same packed RGB image and image statistics as Student.forward.
    c = rgb.bottom(rgb.second(rgb.first(x-.5)))
    sd = (x.var((2, 3), unbiased=False)+.0025).sqrt()
    return torch.cat([c.mean((2, 3)), x.mean((2, 3)), sd], 1)
