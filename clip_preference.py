"""Predict paired changes in CLIP quality margins to control profile transfer."""
import torch
from torch import nn

from contrast_profile import ContrastProfile
from edge_budget import gray, center, rms
from palette import describe
from scene_clip import tiles


def describe_tiles(x):
    sd, mu = torch.std_mean(x, dim=1, unbiased=False)
    z = x-mu[:, None]
    rgb = z/(sd[:, None]+.025)
    corr = (rgb*rgb.roll(1, 2)).mean(1)
    colour = z-z.mean(2, keepdim=True)
    saturation = colour.abs().mean(1)
    # Use tensor views to keep fixed rank selection device-local in CUDA graphs.
    ordered = x.sort(1).values
    tails = torch.cat([ordered[:, k] for k in (1, 6, 16, 31, 47, 57, 62)], 1)
    shape = rgb.pow(3).mean(1)
    return torch.cat([mu, sd, corr, saturation, tails, shape], 1)


class Preference(ContrastProfile):
    def __init__(self):
        super().__init__()
        self.register_buffer('loc', torch.zeros(36))
        self.register_buffer('spread', torch.ones(36))
        self.register_buffer('margin_scale', torch.ones(3))
        self.score = nn.Linear(72, 3, bias=False)

    def features(self, tile):
        f = ((describe_tiles(tile)-self.loc)/self.spread).clamp(-4, 4)
        return torch.cat([f, f.square()*.5], dim=1)

    @torch.no_grad()
    def fit_preference(self, root):
        from fit import load
        train = load(root/'scene_fit/train.pt')
        raw = train['patches'][:, :, :3]/3+.45
        ref = train['target']
        text = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)['text'].float()
        prompts = text[:1]-text[1:]
        a, b = train['clip'].unbind(1)
        change = (b-a) @ prompts.T
        self.margin_scale.copy_(change.std(0).clamp_min(.0001))
        y = change/self.margin_scale
        v = describe_tiles(torch.cat([raw, ref]))
        self.loc.copy_(v.mean(0))
        self.spread.copy_(v.std(0).clamp_min(.015))
        # A difference-only regression is invariant to scene-specific offsets.
        x = (self.features(ref)-self.features(raw)).double()
        ridge = .12*len(x)*torch.eye(x.size(1), dtype=torch.double)
        coef = torch.linalg.solve(x.T @ x+ridge, x.T @ y.double())
        self.score.weight.copy_(coef.T)
        error = ((x @ coef-y)**2).mean(0)
        return dict(n=len(x), normalized_training_mse=error.tolist(),
                    scale=self.margin_scale.tolist())

    def adjust(self, x, base, proposal):
        # Include a strong but bounded tone candidate. Neither image labels
        # nor external encoders enter inference.
        y = gray(base)
        dev = center(y)
        z = dev/rms(dev).clamp_min(.10)
        pigment = center(base-y)
        shoulders = .037*z.tanh()*torch.sigmoid(4*(z.abs()-1.60))
        correction = 1.5*proposal+center(shoulders+.075*pigment+.04*dev)
        correction = correction*((7./255)/rms(correction)).clamp_max(1)
        start, end = tiles(base), tiles((base+correction).clamp(0, 1))
        predicted = self.score(self.features(end)-self.features(start))
        haze, saturation, blur = predicted.unbind(1)
        advantage = .5*haze+.25*blur+.25*saturation+.3*saturation.clamp_max(0)
        positive = torch.sigmoid((advantage-.08)/.05)
        distance = self.distance(describe(x))
        novelty = ((distance-self.bounds[0])/(self.bounds[1]-self.bounds[0]).clamp_min(.01)).clamp(0, 1)
        # A larger prior for atypical conditions, gated by estimated benefit.
        strength = (.05+.95*novelty.square())*(.22+.78*positive)
        return base+strength[:, None, None, None]*correction
