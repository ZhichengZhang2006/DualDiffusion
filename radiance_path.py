"""Use CLIP-ranked reference luminance distributions for contrast recovery."""
import torch
from torch.nn import functional as F
from anchors import smooth
from edge_budget import gray, center, rms
from lean_path import LeanPath
from scene_clip import tiles
from trajectory_patch import TrajectoryPatch


def histogram(y):
    idx = (y.flatten(1)*255).round().long().clamp(0, 255)
    bins = y.new_zeros(len(y), 256)
    bins.scatter_add_(1, idx, torch.ones_like(idx, dtype=y.dtype))
    return bins/idx.size(1)


class RadiancePath(LeanPath):
    def __init__(self):
        super().__init__()
        self.register_buffer('light_curves', torch.zeros(5, 257))

    @torch.no_grad()
    def learn(self, root):
        data = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        scores = data['clip'][:, 1].float() @ data['text'].float().T
        clarity = scores[:, 0]-scores[:, 1:].amax(1)
        hist = torch.cat([histogram(gray(batch.float()/255))
                          for batch in data['images'][:, 1].split(12)])
        entropy = -(hist*hist.clamp_min(1.e-9).log()).sum(1)
        rank = clarity.argsort().argsort()+entropy.argsort().argsort()
        chosen = rank.topk(len(rank)//3).indices
        h = hist[chosen]
        axis = torch.linspace(0, 1, 257)
        cdf = (.975*h+.025/256).cumsum(1)
        curves = torch.searchsorted(cdf, axis.expand(len(h), -1).contiguous()).clamp_max(255)/255.
        mu = h @ torch.linspace(0, 1, 256)
        for i, knot in enumerate(torch.linspace(.2, .8, 5)):
            weight = (-(mu-knot).square()/.018).softmax(0)
            self.light_curves[i].copy_(weight @ curves)
        return dict(n=len(chosen), mean_light=float(mu.mean()), entropy_nats=float(entropy[chosen].mean()))

    def light_edit(self, y):
        h = histogram(y)
        exposure = ((y.mean((1, 2, 3))-.2)/.15).clamp(0, 4)
        k = exposure.long().clamp_max(3)
        curve = torch.lerp(self.light_curves[k], self.light_curves[k+1], (exposure-k)[:, None])
        # Transport each occupied luminance bin by its midrank. Mixing a
        # uniform distribution into the source prevents jumps on flat water.
        h = .90*h+.10/256
        rank = (h.cumsum(1)-.5*h)*256
        i = rank.long().clamp(0, 255)
        target = torch.lerp(curve.gather(1, i), curve.gather(1, i+1), rank-i)
        axis = torch.linspace(0, 1, 256, device=y.device, dtype=y.dtype)
        delta = (.75*target+.25*rank/256-axis).clamp(-.18, .18)
        delta = F.avg_pool1d(delta[:, None], 11, 1, 5, count_include_pad=False)[:, 0]
        slopes = delta.diff(dim=1).clamp(-.65/255, 1.25/255)
        lut = F.pad(slopes.cumsum(1), (1, 0))
        pos = y.flatten(1)*255
        j = pos.long().clamp(0, 254)
        change = torch.lerp(lut.gather(1, j), lut.gather(1, j+1), pos-j)
        return center(change.view_as(y))

    def components(self, x):
        base = TrajectoryPatch.forward(self, x).clamp(0, 1)
        return base, self.radiance(x, base)

    def radiance(self, x, base):
        score = self.level(self.features(tiles(x))).flatten()
        lo, hi = self.interval.unbind()
        u = ((score-lo)/(hi-lo).clamp_min(.01)).clamp(0, 1)
        amount = (.025+.975*u.square()*(3-2*u))[:, None, None, None]
        anchor = self.adjusted(x, base)-base
        y = gray(base)
        light = gray(anchor)
        low = smooth(light, 11)
        transport = self.light_edit(y)
        tone = center(1.10*low+.28*transport+.038*center(y))
        detail = center(1.35*(light-low))
        colour = center(1.20*(anchor-light)+.068*center(base-y))
        scale = amount*((9./255)/rms(tone+detail+colour)).clamp_max(1)
        return scale*tone, scale*detail, scale*colour
