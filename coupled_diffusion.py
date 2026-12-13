"""Shared diffusion on spatial and luminance partitions of the same photograph."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from luma_diffusion import groups, interpolate
from palette import describe
from region_diffusion import RegionHead
from scale_clip import AdaptiveAnchor
from scene_clip import regions, tiles


def project(v):
    # Both partitions contain equal-size bins. Their mean is one RGB value.
    means = v.mean(2, keepdim=True)
    return v-means+means.mean(1, keepdim=True)


class CoupledHead(RegionHead):
    def __init__(self):
        super().__init__()
        self.partition = nn.Parameter(torch.zeros(1, 2, 1, 16))

    def forward(self, desc, patches, target=None):
        f = ((desc-self.center)/self.scale).clamp(-4, 4).reshape(-1, 3, 46)
        hist = self.hist(f).flatten(1)
        tokens = self.local(patches)+self.partition
        code = self.semantic(torch.cat([tokens.mean((1, 2)), hist], 1))
        context = torch.cat([self.colour(hist), code], 1)
        rgb = patches[..., :3]
        by_area = self.neighbours(rgb[:, 0])
        by_value = F.avg_pool1d(rgb[:, 1].transpose(1, 2), 5, 1, 2,
                                count_include_pad=False).transpose(1, 2)
        near = torch.stack([by_area, by_value], 1)
        cond = torch.cat([tokens, rgb, rgb-near, context[:, None, None].expand(-1, 2, 64, -1)], 3)

        def velocity(z, a, b):
            info = torch.cat([z.mean(2, keepdim=True), a.expand(-1, 2, -1, -1),
                              b.expand(-1, 2, -1, -1)], 3)
            features = torch.cat([cond, z, info.expand(-1, -1, 64, -1)], 3)
            return project(self.velocity(features))

        raw = rgb/3+.45
        c = math.sqrt(.5)
        one = torch.ones_like(raw[:, :1, :1, :1])
        half = -c*velocity(torch.zeros_like(raw), one*0, one)
        clean = c*(half-velocity(half, one*c, one*c))
        avg = clean.mean((1, 2), keepdim=True)
        image = raw+.15*avg+.06*(clean-avg)
        dc = image.mean((1, 2), keepdim=True)
        local = image-image.mean(2, keepdim=True)
        if target is None:
            return dc, local, code
        diff = target-raw
        bias = diff.mean((1, 2), keepdim=True)
        x0 = project(bias/.15+(diff-bias)/.06)
        angle = torch.rand_like(one)*(math.pi/2)
        a, b = angle.cos(), angle.sin()
        noise = project(torch.randn_like(x0))
        v = velocity(a*x0+b*noise, a, b)
        return dc, local, code, F.mse_loss(v, a*noise-b*x0)


class CoupledDiffusion(AdaptiveAnchor):
    def __init__(self):
        super().__init__()
        self.scene_head = CoupledHead()
        self.register_buffer('mix', torch.zeros(3))

    def parts(self, x):
        base = super().forward(x).clamp(0, 1)
        agg = groups(x)
        patches = torch.stack([regions(x), regions(x, agg)], 1)
        dc, local, _ = self.scene_head(describe(x), patches)
        mean = base.mean((2, 3), keepdim=True)
        offset = (dc.transpose(1, 3)-mean).clamp(-.12, .12)
        current = torch.stack([tiles(base), agg(base)], 1)
        a, b = (local-current+mean.transpose(1, 3)).clamp(-.09, .09).unbind(1)
        coarse = F.interpolate(a.transpose(1, 2).reshape(len(x), 3, 8, 8),
                               size=x.shape[-2:], mode='bilinear', align_corners=False)
        spatial = coarse-coarse.mean((2, 3), keepdim=True)
        curve = interpolate(x, patches[:, 1, :, :3]/3+.45, b)
        return base, offset, spatial, curve

    def forward(self, x):
        base, dc, spatial, curve = self.parts(x)
        return base+self.mix[0]*dc+self.mix[1]*spatial+self.mix[2]*curve


@torch.inference_mode()
def select_coupled(net, dataset):
    # Include the covariance of the two zero-mean edits. A second Gram
    # matrix measures detail error after removing the local 5x5 average.
    rows = []
    def gram(v):
        z = v.flatten(2)
        return (z @ z.transpose(1, 2))/z.size(-1)
    for batch in dataset.split(4):
        x, y = batch.float().div_(255).unbind(1)
        base, dc, spatial, curve = net.parts(x)
        v = torch.stack([base-y, dc.expand_as(base), spatial, curve], 1)
        smooth = F.avg_pool2d(v.flatten(0, 1), 5, 1, 2, count_include_pad=False)
        rows.append(torch.stack([gram(v), gram(v-smooth.reshape_as(v))], 1))
    values = torch.cat(rows)
    levels = torch.tensor([0., .05, .1, .2, .35, .5, .7, .9])
    choices = torch.cartesian_prod(levels, levels, levels)
    factors = F.pad(choices, (1, 0), value=1.)
    errors = torch.einsum('ki,ncij,kj->knc', factors, values, factors).clamp_min(1.e-12)
    mse, detail = errors.unbind(2)
    psnr = -10*mse.log10().mean(1)
    gain = 10*(detail[0]/detail).log10().mean(1)
    score = psnr-.004*65025*mse.mean(1)+.35*gain
    best = int(score.argmax())
    net.mix.copy_(choices[best])
    def row(k):
        u, v, w = choices[k].tolist()
        return dict(shift=u, spatial=v, curve=w, psnr=float(psnr[k]), score=float(score[k]),
                    mse=float(65025*mse[k].mean()), detail_gain_db=float(gain[k]))
    return dict(parent=row(0), selected_before_clip=row(best))
