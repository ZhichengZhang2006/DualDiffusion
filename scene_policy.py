"""Fit image-specific tone coefficients using the observed cost of each edit."""
import torch
from torch import nn
from torch.nn import functional as F

from paired_refine import PairedRefine
from palette import describe
from pyramid_detail import PyramidDetail
from scene_clip import regions
from spectral_detail import context
from tone_projection import ToneProjection, WIDTH


class ScenePolicy(PairedRefine):
    def __init__(self):
        super().__init__()
        self.register_buffer('policy_center', torch.zeros(55))
        self.register_buffer('policy_scale', torch.ones(55))
        self.policy = nn.Linear(55, WIDTH)

    def features(self, desc, scene):
        moments = desc.reshape(-1, 3, 46)[:, :, :2].flatten(1)
        return torch.cat([scene, moments, self.distance(desc)[:, None]], 1)

    def normalize(self, f):
        return ((f-self.policy_center)/self.policy_scale).clamp(-3, 3)

    def forward(self, x):
        base = PyramidDetail.forward(self, x).clamp(0, 1)
        desc = describe(x)
        scene = context(self, desc, regions(x))
        coeff = self.policy(self.normalize(self.features(desc, scene))).clamp(-.65, 1.)
        fields = ToneProjection.directions(self, x, base)
        edit = (coeff[:, :, None, None, None]*fields).sum(1)
        pair = F.pad(torch.cat([x, base], 1), (5, 5, 5, 5), mode='reflect')
        return base+self.amount*self.patch(pair, scene)+edit


def solve(x, gram, texture, benefit):
    # For each training image, the linear term measures the alignment
    # with the actual target error. The quadratic term charges overlapping
    # corrections jointly. Use the first-order PSNR cost around the base.
    scale = 4.343/(gram[:, 0, 0]+.0001)+.004*65025
    cost = scale[:, None, None]*gram + 22*texture
    q = cost[:, 1:, 1:]+.035*torch.eye(WIDTH, dtype=x.dtype)
    levels = x.new_tensor([0., .05, .12, .25, .5, 1., 2., 4.])
    linear = -cost[:, None, 1:, 0]+.5*levels[None, :, None]*benefit[:, None, :]
    rhs = torch.einsum('nf,nki->fik', x, linear).flatten(0, 1)
    # Assemble the normal matrix in blocks to bound peak CPU memory.
    lhs = x.new_zeros((rhs.size(0), rhs.size(0)))
    for f, a in zip(x.split(128), q.split(128)):
        block = torch.einsum('nf,ng,nij->figj', f, f, a)
        lhs += block.reshape_as(lhs)
    reg = x.new_full((rhs.size(0),), .22)
    reg[-WIDTH:] = .005
    lhs.diagonal().add_(reg*len(x))
    return torch.linalg.solve(lhs, rhs).T.reshape(len(levels), -1, WIDTH), levels


def choose(weights, levels, x, gram, texture, benefit):
    choices = torch.cat([torch.zeros_like(weights[:1]), weights])
    c = (x @ choices).clamp(-.65, 1.)
    v = F.pad(c, (1, 0), value=1.)
    def delta(a):
        return torch.einsum('kni,nij,knj->kn', v, a, v)-a[:, 0, 0]
    dm = delta(gram)
    dp = -10*(1+dm/gram[:, 0, 0].clamp_min(1.e-9)).clamp_min(1.e-6).log10().mean(1)
    ds = delta(texture).mean(1)
    dm = 65025*dm.mean(1)
    merit = (c*benefit).sum(2).mean(1)
    feasible = (dp >= -.05) & (dm <= 3.) & (ds <= .0009)
    index = int((merit+.75*dp-12*ds).masked_fill(~feasible, -torch.inf).argmax())
    rows = [dict(level=None if i == 0 else float(levels[i-1]), delta_psnr=float(dp[i]),
                 delta_mse=float(dm[i]), structure_cost=float(ds[i]),
                 alignment=float(merit[i]), eligible=bool(feasible[i]))
            for i in range(len(choices))]
    return choices[index], dict(index=index, selected=rows[index], candidates=rows,
                                basis='pyramid_detail before patch correction and clipping')
