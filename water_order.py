"""Rank the relative water degradation of a scene to control contrast restoration."""
import torch
from torch import nn

from clip_preference import describe_tiles
from edge_budget import gray, center, rms
from paired_refine import PairedRefine
from scene_clip import tiles


def extend_water(raw, ref):
    # Estimate a diagonal affine map on paired cells. Repeat the attenuating
    # component while preserving the observed global direction of colour drift.
    a, b = (v.mean(1, keepdim=True) for v in (ref, raw))
    x, y = ref-a, raw-b
    attenuation = ((x*y).mean(1, keepdim=True)+.001)/(x.square().mean(1, keepdim=True)+.001)
    attenuation = attenuation.clamp(.42, .96)
    drift = (b-a).clamp(-.16, .16)
    deeper = b+attenuation*drift+attenuation*y
    return torch.lerp(raw, deeper, .8).clamp(0, 1)


class WaterOrder(PairedRefine):
    def __init__(self):
        super().__init__()
        self.register_buffer('level_mean', torch.zeros(36))
        self.register_buffer('level_std', torch.ones(36))
        self.register_buffer('interval', torch.zeros(2))
        self.level = nn.Linear(72, 1, bias=False)

    def features(self, rgb):
        z = ((describe_tiles(rgb)-self.level_mean)/self.level_std).clamp(-4, 4)
        return torch.cat([z, .35*z.square()], 1)

    @torch.no_grad()
    def learn(self, root):
        from fit import load
        data = load(root/'scene_fit/train.pt')
        raw = data['patches'][:, :, :3]/3+.45
        ref = data['target']
        deeper = extend_water(raw, ref)
        features = describe_tiles(torch.cat([ref, raw, deeper]))
        self.level_mean.copy_(features.mean(0))
        self.level_std.copy_(features.std(0).clamp_min(.015))
        clean, observed, heavy = (self.features(v) for v in (ref, raw, deeper))
        # Emphasize pairs whose restoration increases the clear-water CLIP margin.
        text = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)['text'].float()
        sim = data['clip'] @ text.T
        margin = sim[:, :, 0]-sim[:, :, 1:].amax(-1)
        delta = margin[:, 1]-margin[:, 0]
        confidence = .35+.65*torch.sigmoid(delta/delta.std().clamp_min(.0001))
        # Contrast pairs of the same scene, so the absolute scene score cancels.
        diff = torch.cat([observed-clean, heavy-observed]).double()
        weight = torch.cat([confidence, .6*confidence]).double()
        target = torch.cat([torch.ones_like(delta), torch.full_like(delta, .65)]).double()
        gram = diff.T @ (diff*weight[:, None])
        gram.diagonal().add_(.08*weight.sum())
        self.level.weight.copy_(torch.linalg.solve(gram, diff.T @ (target*weight))[None])
        val = load(root/'scene_fit/val.pt')['patches'][:, :, :3]/3+.45
        scores = self.level(self.features(val)).flatten()
        self.interval.copy_(torch.quantile(scores, torch.tensor([.72, .96])))
        return dict(n=len(raw), interval=self.interval.tolist(),
                    training_order_fraction=float((self.level(observed)>self.level(clean)).float().mean()),
                    validation_inputs=len(val))

    def forward(self, x):
        base = super().forward(x).clamp(0, 1)
        score = self.level(self.features(tiles(x))).flatten()
        lo, hi = self.interval.unbind()
        t = ((score-lo)/(hi-lo).clamp_min(.01)).clamp(0, 1)
        amount = (.04+.96*t.square()*(3-2*t))[:, None, None, None]
        anchored = self.adjusted(x, base)-base
        lum = gray(base)
        u = center(lum)
        z = u/rms(u).clamp_min(.09)
        shoulder = .036*z.tanh()*torch.sigmoid(5*(z.abs()-1.72))
        colour = center(base-lum)
        change = center(1.25*anchored+shoulder+.045*colour+.025*u)
        return base+amount*change*((8./255)/rms(change)).clamp_max(1)
