"""Jointly train colour diffusion and the backbone with local gradient supervision."""
import torch
from torch import nn
from torch.nn import functional as F

from grid_clip import GridClip
from palette import describe
from region_diffusion import RegionDiffusion
from scene_clip import tiles, regions


class EdgeClip(RegionDiffusion):
    def __init__(self):
        super().__init__()
        # Two shared reliabilities per tile, conditioned on scene and local evidence.
        self.gate = nn.Linear(16, 2)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x, descriptor=None, target=None, clip_change=None):
        desc = describe(x) if descriptor is None else descriptor
        result = GridClip.forward(self, x, desc, target, clip_change)
        if target is not None:
            result, velocity, semantic = result
        base = result.clamp(0, 1)
        patches = regions(x)
        dc, spatial, code = self.scene_head(desc, patches)
        current = tiles(base)
        mean = current.mean(1, keepdim=True)
        bias = (dc-mean).clamp(-.12, .12)
        delta = (spatial-current+mean).clamp(-.09, .09)
        evidence = torch.cat([code[:, None].expand(-1, 64, -1), delta.abs()*12,
                              patches[:, :, 3:6], current.mean(2, keepdim=True),
                              bias.abs().mean(2, keepdim=True).expand(-1, 64, -1)*12], 2)
        logits = self.gate(evidence)+torch.logit(self.mix.clamp(.01, .99))
        global_gate = logits[:, :, :1].mean(1, keepdim=True).sigmoid()
        spatial_gate = logits[:, :, 1:].sigmoid()
        field = (delta*spatial_gate).transpose(1, 2).reshape(len(x), 3, 8, 8)
        field = F.interpolate(field, size=x.shape[-2:], mode='bilinear', align_corners=False)
        pred = base+(bias*global_gate).transpose(1, 2).unsqueeze(-1)
        pred = pred+field-field.mean((2, 3), keepdim=True)
        d = self.distance(desc)
        t = ((d-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01)).clamp(0, 1)
        strength = (t.square()*(3-2*t))[:, None, None, None]
        restored = pred.clamp(0, 1)
        output = pred+strength*(self.adjusted(x, restored)-restored)
        if target is None:
            return output
        return output, velocity, semantic


def build(root):
    from fit import load
    model = EdgeClip()
    parent = load(root/'region_diff/best.pt')
    model.load_state_dict(dict(parent['net'], **{'gate.'+k: v for k, v in
                                                 model.gate.state_dict().items()}))
    return model, parent['step']


def edge_loss(pred, ref):
    # Compare local directional gradients and their energy at two resolutions.
    def moments(z):
        return F.avg_pool2d(z, 4, stride=4)
    rgb = torch.cat([pred, ref], 0)
    loss = 0.
    for _ in range(2):
        center = rgb[:, :, :-1, :-1]
        dx = rgb[:, :, :-1, 1:]-center
        dy = rgb[:, :, 1:, :-1]-center
        a, b = moments(dx.square()+dy.square()).chunk(2, 0)
        ux, vx = dx.chunk(2, 0)
        uy, vy = dy.chunk(2, 0)
        dot = moments(ux*vx+uy*vy)
        corr = (2*dot+.0008)/(a+b+.0008)
        energy = ((a+.0008).log()-(b+.0008).log()).abs()
        loss = loss+(1-corr+.15*energy).mean()
        rgb = F.avg_pool2d(rgb, 2)
    return .5*loss
