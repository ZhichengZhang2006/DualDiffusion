"""Learn local recovery of input-aligned texture from paired training images."""
import torch
from torch import nn
from torch.nn import functional as F

from anchors import smooth
from edge_budget import center, gray, rms
from flow_prior import FlowPrior
from palette import describe
from response_path import ResponsePath
from scene_clip import regions, tiles
from trajectory_patch import trajectory


def align(raw, other):
    pair = torch.cat([gray(raw), gray(other)], 1)
    a, b = (pair-smooth(pair, 5)).chunk(2, 1)
    products = torch.cat([a*a, a*b, b*b], 1)
    aa, ab, bb = tiles(products).unbind(2)
    # Regularize ill-conditioned cells towards no change.
    gain = ((ab+.00006)/(aa+.00006)).clamp(.45, 3.5)
    support = (ab/((aa+.000025)*(bb+.000025)).sqrt()).clamp(0., 1.)
    return aa, gain.log(), support, products, b


class ReliefPath(FlowPrior):
    def __init__(self):
        super().__init__()
        self.detail_gain = nn.Linear(9, 1)
        self.register_buffer('detail_mean', torch.zeros(9))
        self.register_buffer('detail_std', torch.ones(9))

    def descriptors(self, desc, cells, energy):
        path = trajectory(self.scene_head, desc, cells)
        rgb = cells[..., :3]
        spread = cells[..., 3:6].mean(2)
        mid, last, change = path[..., -9:].chunk(3, 2)
        features = torch.stack([rgb.mean(2), rgb.std(2, unbiased=False),
                                rgb[..., 0]-rgb[..., 1], spread,
                                (energy+.00003).log(), mid.mean(2), last.mean(2),
                                last.std(2, unbiased=False), change.norm(dim=2)], 2)
        return features, path

    @torch.no_grad()
    def learn_detail(self, root):
        from fit import load
        data = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)
        scenes = load(root/'scene_fit/train.pt')
        scores = scenes['clip'] @ data['text'].float().T
        margins = scores[:, :, 0]-scores[:, :, 1:].amax(-1)
        improvement = margins[:, 1]-margins[:, 0]
        quality = .3+.7*torch.sigmoid(improvement/improvement.std().clamp_min(.0001))
        rows = []
        for i, block in enumerate(data['images'].split(12)):
            raw, ref = block.float().div_(255).unbind(1)
            ix = slice(i*12, i*12+len(raw))
            energy, target, support, _, _ = align(raw, ref)
            x, _ = self.descriptors(scenes['desc'][ix], scenes['patches'][ix], energy)
            weight = quality[ix, None]*support.square()
            rows.append((x, target, weight))
        x, y, w = (torch.cat(part).flatten(0, 1) for part in zip(*rows))
        self.detail_mean.copy_(x.mean(0))
        self.detail_std.copy_(x.std(0).clamp_min(.001))
        x = F.pad(self.normalize_detail(x), (0, 1), value=1.).double()
        w, y = w.double(), y.double()
        gram = x.T @ (w[:, None]*x)
        gram.diagonal()[:-1].add_(.025*w.sum())
        theta = torch.linalg.solve(gram, x.T @ (w*y))
        self.detail_gain.weight.copy_(theta[None, :-1])
        self.detail_gain.bias.copy_(theta[-1:])
        return dict(images=len(quality), regions=len(y),
                    fitted_log_gain_rmse=float((((x @ theta-y).square()*w).sum()/w.sum()).sqrt()))

    def normalize_detail(self, features):
        return ((features-self.detail_mean)/self.detail_std).clamp(-4, 4)

    def directions_gradient(self, x):
        base = ResponsePath.forward(self, x).clamp(0, 1)
        energy, actual, support, products, band = align(x, base)
        desc, cells = describe(x), regions(x)
        features, path = self.descriptors(desc, cells, energy)
        target = self.detail_gain(self.normalize_detail(features)).squeeze(-1)
        deficit = (target-actual).clamp(-.32, .52)
        def expand(field):
            return F.interpolate(field.reshape(-1, 1, 8, 8), size=x.shape[-2:],
                                 mode='bilinear', align_corners=False)
        # Separate local deficits from image-wide evidence of water degradation.
        a, cross, b = smooth(products, 5).chunk(3, 1)
        trust = (cross/((a+.000025)*(b+.00005)).sqrt()).clamp(0, 1)
        restore = expand(deficit.expm1()*support)*trust*band
        level = self.level(self.features(cells[..., :3]/3+.45)).flatten()
        change = path[..., -3:].square().mean((1, 2)).sqrt()
        z = self.normalized(torch.stack([level, self.distance(desc), change], 1))
        risk = torch.sigmoid(4*(.4*z[:, 0]+.35*z[:, 1]+.25*z[:, 2]-.38))
        need = expand(torch.sigmoid(5*deficit)*support.sqrt())
        gain = risk[:, None, None, None]*(.2+1.6*need)
        mid, fine, colour = self.integrated_gradients(x, base)
        # The signed field can soften detail already stronger than the target.
        # Two perceptual fields focus on aligned structure, each with its own
        # image-wide RMS bound, in units of 8-bit intensity.
        edge = gain*(mid+.12*fine+.14*trust*band/(1+b/.005))
        wide = gain*trust*(gray(base)-smooth(gray(base), 9))
        chroma = gain*colour+.17*wide
        def limit(edit, bound):
            edit = center(edit)
            return edit*((bound/255)/rms(edit)).clamp_max(1.)
        return base, (limit(restore, 1.6), limit(edge, 2.4), limit(chroma, 2.2))
