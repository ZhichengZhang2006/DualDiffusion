"""Estimate how diffusion predictions move when a scene is viewed through more water."""
import torch
from torch.nn import functional as F

from anchors import smooth
from edge_budget import center, gray
from flow_prior import FlowPrior
from palette import describe
from response_path import ResponsePath
from scene_clip import regions


def immerse(raw, ref):
    # Repeat the attenuating part of each observed channel transformation.
    # Only the training split needs both images.
    x, y = center(ref), center(raw)
    gain = ((x*y).mean((2, 3), keepdim=True)+.001)/(x.square().mean((2, 3), keepdim=True)+.001)
    gain = gain.clamp(.45, .97)
    drift = (raw-ref).mean((2, 3), keepdim=True).clamp(-.15, .15)
    return (raw+.8*(gain*drift+(gain-1)*y)).clamp(0, 1)


class VeilPath(FlowPrior):
    def __init__(self):
        super().__init__()
        self.register_buffer('water_axis', torch.zeros(94))
        self.register_buffer('water_bounds', torch.zeros(2))
        self.register_buffer('water_cut', torch.zeros(1))

    def projection(self, vectors):
        return ((vectors-self.path_center)/self.path_scale) @ self.water_axis

    def severity(self, desc, patches):
        f = self.summary(desc, patches)
        lo, hi = self.water_bounds.unbind()
        depth = ((self.projection(f)-lo)/(hi-lo).clamp_min(.001)).clamp(-2, 3)
        low, high = self.path_range.unbind()
        dist = ((self.distances(desc, f)-low)/(high-low).clamp_min(.001)).clamp(-1, 3)
        level = self.level(self.features(patches[..., :3]/3+.45)).flatten()
        ranked = ((level-self.knots[0, 0])/(self.knots[1, 0]-self.knots[0, 0]).clamp_min(.001))
        return .4*depth+.25*ranked.clamp(-1, 3)+.2*dist[:, 0]+.15*dist[:, 1]

    @torch.no_grad()
    def learn_axis(self, root):
        from fit import load
        data = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        sim = data['clip'].float() @ data['text'].float().T
        margin = sim[:, :, 0]-sim[:, :, 1:].amax(-1)
        improvement = margin[:, 1]-margin[:, 0]
        weight = .3+.7*torch.sigmoid(improvement/improvement.std().clamp_min(.0001))
        changes = []
        for batch in data['images'].split(8):
            raw, ref = batch.float().div_(255).unbind(1)
            stack = torch.cat([ref, raw, immerse(raw, ref)])
            a, b, c = self.summary(describe(stack), regions(stack)).chunk(3)
            changes.append(torch.stack([b-a, c-b], 1)/self.path_scale)
        diff = torch.cat(changes).double()
        # Account for attenuation of the second displacement. The covariance
        # term discourages directions that already vary across scene content.
        z = diff.flatten(0, 1)
        w = weight.double().repeat_interleave(2)
        goal = z.new_tensor([1., .6]).repeat(len(weight))
        gram = z.T @ (z*w[:, None])
        inv = torch.linalg.inv(self.path_white.double())
        gram += .12*w.sum()*(inv.T @ inv)
        self.water_axis.copy_(torch.linalg.solve(gram, z.T @ (w*goal)))
        val = load(root/'scene_fit/val.pt')
        parts = list(zip(val['desc'].split(64), val['patches'].split(64)))
        scores = torch.cat([self.projection(self.summary(d, p)) for d, p in parts])
        self.water_bounds.copy_(scores.quantile(torch.tensor([.5, .95])))
        values = torch.cat([self.severity(d, p) for d, p in parts])
        return values, dict(n_train=len(weight), bounds=self.water_bounds.tolist(),
                            response=(diff @ self.water_axis.double()).mean(0).tolist())

    def fields(self, x):
        base = ResponsePath.forward(self, x).clamp(0, 1)
        mid, fine, colour = self.integrated_gradients(x, base)
        # Spatially varying inverse transmission. Avoid amplifying flat
        # backgrounds, near-white regions and incoherent texture.
        y = gray(base)
        local = smooth(y, 9)
        var = (smooth(y*y, 9)-local.square()).clamp_min(0)
        mean = F.adaptive_avg_pool2d(y, (8, 8))
        ambient = F.interpolate(mean, size=y.shape[2:], mode='bilinear', align_corners=False)
        support = (var/(var+.0003))*(1-y.square())
        contrast = center(support*(.24*(y-ambient)+.12*(y-local))).clamp(-.06, .06)
        return base, (mid+.13*fine, colour, contrast)

    def directions_gradient(self, x):
        base, edits = self.fields(x)
        gain = self.gate(self.severity(describe(x), regions(x)))[:, None, None, None]
        return base, tuple(gain*v for v in edits)

    def gate(self, score):
        return .01+.99*torch.sigmoid(8*(score-self.water_cut))
