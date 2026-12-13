"""Conditional velocity diffusion of global and regional colour residuals."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from scene_clip import SceneClip


class RegionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center', torch.zeros(138))
        self.register_buffer('scale', torch.ones(138))
        self.local = nn.Sequential(nn.Linear(18, 16), nn.SiLU())
        self.hist = nn.Sequential(nn.Linear(46, 8), nn.SiLU())
        self.colour = nn.Linear(24, 8)
        self.semantic = nn.Linear(40, 8)
        self.velocity = nn.Sequential(nn.Linear(46, 24), nn.SiLU(), nn.Linear(24, 3))

    def condition(self, desc, patches):
        f = ((desc-self.center)/self.scale).clamp(-4, 4).reshape(-1, 3, 46)
        hist = self.hist(f).flatten(1)
        tokens = self.local(patches)
        code = self.semantic(torch.cat([tokens.mean(1), hist], 1))
        context = torch.cat([self.colour(hist), code], 1)
        rgb = patches[:, :, :3]
        grid = rgb.transpose(1, 2).reshape(-1, 3, 8, 8)
        near = F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False).flatten(2).transpose(1, 2)
        cond = torch.cat([tokens, rgb, rgb-near, context[:, None].expand(-1, 64, -1)], 2)
        return cond, code

    def predict(self, cond, z, a, b):
        info = torch.cat([z.mean(1, keepdim=True), a, b], 2)
        return self.velocity(torch.cat([cond, z, info.expand(-1, 64, -1)], 2))

    def forward(self, desc, patches, target=None):
        cond, code = self.condition(desc, patches)
        raw = patches[:, :, :3]/3+.45
        z = torch.zeros_like(raw)
        ones = torch.ones_like(raw[:, :1, :1])
        # Two fixed pi/4 rotations starting at the prior mean.
        c = math.sqrt(.5)
        mid = -c*self.predict(cond, z, ones*0, ones)
        clean = c*(mid-self.predict(cond, mid, ones*c, ones*c))
        avg = clean.mean(1, keepdim=True)
        image = raw+.15*avg+.06*(clean-avg)
        dc = image.mean(1, keepdim=True)
        spatial = image-dc
        if target is None:
            return dc, spatial, code
        diff = target-raw
        bias = diff.mean(1, keepdim=True)
        x0 = bias/.15+(diff-bias)/.06
        theta = torch.rand_like(ones)*(math.pi/2)
        a, b = theta.cos(), theta.sin()
        noise = torch.randn_like(x0)
        v = self.predict(cond, a*x0+b*noise, a, b)
        return dc, spatial, code, F.mse_loss(v, a*noise-b*x0)


class RegionDiffusion(SceneClip):
    def __init__(self):
        super().__init__()
        self.scene_head = RegionHead()
