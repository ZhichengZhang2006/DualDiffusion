"""Conditional velocity diffusion of global and regional colour residuals."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from anchors import smooth
from grid_clip import GridClip
from palette import describe
from image_features import once
from scene_clip import SceneClip, regions, tiles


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

    def neighbours(self, rgb):
        grid = rgb.transpose(1, 2).reshape(-1, 3, 8, 8)
        return F.avg_pool2d(grid, 3, 1, 1, count_include_pad=False).flatten(2).transpose(1, 2)

    @once
    def condition(self, desc, patches):
        f = ((desc-self.center)/self.scale).clamp(-4, 4).reshape(-1, 3, 46)
        hist = self.hist(f).flatten(1)
        tokens = self.local(patches)
        code = self.semantic(torch.cat([tokens.mean(1), hist], 1))
        context = torch.cat([self.colour(hist), code], 1)
        rgb = patches[:, :, :3]
        near = self.neighbours(rgb)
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


class RegionGuard(RegionDiffusion):
    """Project coarse colour edits onto image edges and protect extreme tones."""
    def forward(self, x):
        desc = describe(x)
        base = GridClip.forward(self, x, desc).clamp(0, 1)
        dc, spatial, _ = self.scene_head(desc, regions(x))
        current = tiles(base)
        avg = current.mean(1, keepdim=True)
        offset = (dc-avg).clamp(-.12, .12).transpose(1, 2).unsqueeze(-1)
        change = (spatial-current+avg).clamp(-.09, .09)

        def grid(t):
            return t.transpose(1, 2).reshape(len(x), 3, 8, 8)

        def full(t):
            return F.interpolate(t, size=x.shape[-2:], mode='bilinear', align_corners=False)

        # Locally regress the requested edit against the restored colour.
        u, v = grid(current), grid(change)
        mu, mv, uv, uu = smooth(torch.cat([u, v, u*v, u*u], 1), 3).chunk(4, 1)
        slope = ((uv-mu*mv)/((uu-mu.square()).clamp_min(0)+.0036)).clamp(-.35, .35)
        guide = smooth(base, 5)
        field = full(v)+full(slope)*(guide-full(u))
        field = field-field.mean((2, 3), keepdim=True)
        # Spread the mean correction over nonsaturated pixels. Renormalization
        # preserves the requested mean before clipping unless support is tiny.
        room = guide*(1-guide)
        window = room/(room+.06)
        support = window.mean((2, 3), keepdim=True).clamp_min(.4)
        local = field*window
        local = local-window*local.mean((2, 3), keepdim=True)/support
        edit = self.mix[0]*offset*window/support+self.mix[1]*local
        d = self.distance(desc)
        t = ((d-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01)).clamp(0, 1)
        novel = (t.square()*(3-2*t))[:, None, None, None]
        # Fall back to the training reference contrast when extrapolating.
        restored = (base+(1-.65*novel)*edit).clamp(0, 1)
        return restored+novel.sqrt()*(self.adjusted(x, restored)-restored)
