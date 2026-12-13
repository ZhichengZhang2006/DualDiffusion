"""Estimate the reliability of the frozen mid-scale transforms from paired moments."""
import torch
from torch import nn

from pyramid_detail import PyramidDetail, resize


def descriptors(features, scene):
    return torch.cat([features, scene[:, None].expand(-1, features.size(1), -1)], 2)


class RiskDetail(PyramidDetail):
    def __init__(self):
        super().__init__()
        self.risk = nn.Linear(72, 3)
        self.register_buffer('levels', torch.zeros(2, 3))

    def bands(self, x):
        base, delta, features, scene = self.transport(x)
        estimate = self.risk(descriptors(features, scene))
        median, high = self.levels.unbind()
        doubt = ((estimate-median)/(high-median).clamp_min(.05)).clamp(0, 1)
        gate = 1-.85*doubt.square()*(3-2*doubt)
        n, _, _, h, w = delta.shape
        grid = gate.transpose(1, 2).reshape(n, 3, h//8, w//8)
        filtered = delta*resize(grid, (h, w)).unsqueeze(2)
        residual = resize(filtered.flatten(1, 2), x.shape[-2:])
        residual = residual-residual.mean((2, 3), keepdim=True)
        return base, residual.chunk(3, 1)


@torch.no_grad()
def targets(model, data):
    features, scene, stats = data
    estimates = []
    for f, c, s in zip(features.split(32), scene.split(32), stats.split(32)):
        t = model.middle(f, c)
        xx, xy, yy = s[..., :3, :3], s[..., :3, 3:], s[..., 3:, 3:]
        pred = ((t @ xx)*t).sum((-1, -2))
        cross = (t*xy.transpose(-1, -2)).sum((-1, -2))
        ref = yy.diagonal(dim1=-1, dim2=-2).sum(-1)
        # Estimate relative error without mistaking large edges for low reliability.
        relative = (pred+ref-2*cross).clamp_min(0)/(pred+ref+.0009)
        estimates.append((relative+.005).log())
    return descriptors(features, scene).flatten(0, 1), torch.cat(estimates).flatten(0, 1)


@torch.no_grad()
def fit_risk(model, root):
    from fit import load
    x, y = targets(model, load(root/'pyramid_fit/train.pt'))
    mean, std = x.mean(0), x.std(0).clamp_min(.01)
    z = ((x-mean)/std).double()
    ridge = .03*len(x)*torch.eye(z.size(1), dtype=z.dtype)
    w = torch.linalg.solve(z.T @ z+ridge, z.T @ (y-y.mean(0)).double()).float()
    coef = w/std[:, None]
    model.risk.weight.copy_(coef.T)
    model.risk.bias.copy_(y.mean(0)-mean @ coef)
    pred = model.risk(x)
    model.levels.copy_(torch.quantile(pred, torch.tensor([.50, .90]), dim=0))
    vx, vy = targets(model, load(root/'pyramid_fit/val.pt'))
    val = model.risk(vx)
    def errors(a):
        return (a-vy).square().mean(0).tolist()
    return dict(training_cells=len(x), levels=model.levels.tolist(), validation_cells=len(vx),
                constant_mse=errors(y.mean(0)), estimated_mse=errors(val),
                validation_high_fraction=(val >= model.levels[1]).float().mean(0).tolist())
