"""Compress global conditioning while preserving separate nonlinear colour paths."""
import torch
from torch import nn

from compact_detail import CompactDetail


@torch.no_grad()
def project(x, weight, bias, first, second):
    # Minimize output error on the distribution of input activations.
    mean = x.mean(0)
    z = (x-mean).double()
    cov = z.T @ z/len(x)
    lower = torch.linalg.cholesky(cov+1.e-5*torch.eye(cov.size(0), dtype=z.dtype))
    u, s, vh = torch.linalg.svd(weight.double() @ lower, full_matrices=False)
    k = first.out_features
    a = torch.linalg.solve(lower.T, vh[:k].T).T
    first.weight.copy_(a*s[:k, None].sqrt())
    second.weight.copy_(u[:, :k]*s[:k].sqrt())
    second.bias.copy_(bias+weight@mean-second.weight@first(mean))


class FactorHead(nn.Module):
    def __init__(self):
        super().__init__()
        def block(a, r, b):
            return nn.Sequential(nn.Linear(a, r, bias=False), nn.Linear(r, b))
        self.input = block(138, 35, 224)
        self.colour = block(128, 25, 96)
        self.condition = block(96, 24, 96)
        self.readout = nn.Linear(96, 6)
        self.act = nn.SiLU()

    def forward(self, x):
        p, s = self.act(self.input(x)).split([128, 96], dim=1)
        return torch.cat([self.readout(self.act(self.colour(p))), self.condition(s)], dim=1)

    @torch.no_grad()
    def initialize(self, teacher, x):
        pal, scene = teacher.palette.layers, teacher.scene
        def combine(name):
            return torch.cat([getattr(m, name) for m in (pal[0], scene[0])], dim=0)
        project(x, combine('weight'), combine('bias'), *self.input)
        project(self.act(pal[0](x)), pal[3].weight, pal[3].bias, *self.colour)
        project(self.act(scene[0](x)), scene[2].weight, scene[2].bias, *self.condition)
        self.readout.load_state_dict(pal[5].state_dict())


class FactorDetail(CompactDetail):
    def __init__(self):
        super().__init__()
        self.shared = FactorHead()
