"""Denoise spatial colour and contrast corrections with predicted CLIP margins."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from tone_joint import ToneJoint, coordinates


def reduce8(x):
    return F.avg_pool2d(x, 8, ceil_mode=True)


def statistics(x):
    mu = reduce8(x)
    std = ((reduce8(x.square())-mu.square()).clamp_min(0)+.0004).sqrt()
    return mu, std


def margins(pair, text):
    # Three differences in clear-vs-negative margins, on training pairs only.
    changes = (pair[:, 1]-pair[:, 0]) @ (text[:1]-text[1:]).T
    return (changes/.03).clamp(-4, 4)


class FieldBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(4, 32), nn.Conv2d(32, 64, 1), nn.SiLU(),
            nn.Conv2d(64, 64, 3, dilation=dilation, padding=dilation, groups=64),
            nn.SiLU(), nn.Conv2d(64, 32, 1))

    def forward(self, x):
        return x+.3*self.layers(x)


class FieldClip(ToneJoint):
    def __init__(self):
        super().__init__()
        self.field = nn.Sequential(nn.Conv2d(18, 32, 3, padding=1),
                                   FieldBlock(1), FieldBlock(2), FieldBlock(4))
        self.margin = nn.Sequential(nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 3))
        self.modulate = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 64))
        self.inject = nn.Conv2d(6, 32, 3, padding=1)
        self.velocity = nn.Sequential(FieldBlock(1), FieldBlock(2), FieldBlock(1),
                                      nn.Conv2d(32, 6, 1))
        nn.init.normal_(self.velocity[-1].weight, std=.002)
        nn.init.zeros_(self.velocity[-1].bias)

    def predict(self, h, condition, state, a, b):
        code = torch.cat([condition, a.flatten(1), b.flatten(1)], 1)
        scale, bias = self.modulate(code).chunk(2, 1)
        z = h+self.inject(state)
        return self.velocity(z*(1+scale.tanh()[:, :, None, None])+bias[:, :, None, None])

    def refine_field(self, image, rank, features, field, condition):
        return image

    def solve_field(self, h, condition, source, mean):
        # Two deterministic DDIM rotations, from the noise mean at t=1.
        zeros = source.new_zeros(len(h), 1, 1, 1)
        ones = torch.ones_like(zeros)
        mid = ones*math.sqrt(.5)
        state = torch.zeros_like(h[:, :6])
        half = -mid*self.predict(h, condition, state, zeros, ones)
        return mid*(half-self.predict(h, condition, half, mid, mid))

    def forward(self, x, descriptor=None, target=None, clip_change=None):
        s = super().forward(x, descriptor).clamp(0, 1)
        xm, xs = statistics(x)
        sm, ss = statistics(s)
        cross = (reduce8(x*s)-xm*sm)/(xs*ss)
        rank = coordinates(x)
        h = self.field(torch.cat([xm-.5, sm-.5, xs*5, ss*5, cross, reduce8(rank)-.5], 1))
        sd, avg = torch.std_mean(h, dim=(2, 3), unbiased=False)
        condition = self.margin(torch.cat([avg, sd], 1))
        clean = self.solve_field(h, condition, s, sm)
        shift, log_gain = clean.chunk(2, 1)
        def full(v):
            return F.interpolate(v, size=s.shape[-2:], mode='bilinear', align_corners=False)
        output = s+full(.05*shift.clamp(-3, 3))+(s-full(sm))*full(
            (.25*log_gain.clamp(-2, 2)).expm1())
        output = self.refine_field(output, rank, h, clean, condition)
        if target is None:
            return output

        with torch.no_grad():
            ym, ys = statistics(target)
            field = torch.cat([((ym-sm)/.05).clamp(-3, 3),
                               ((ys/ss).log()/.25).clamp(-2, 2)], 1)
            angle = torch.rand(len(x), 1, 1, 1, device=x.device, dtype=x.dtype)*(math.pi/2)
            a, b = angle.cos(), angle.sin()
            noise = torch.randn_like(field)
        velocity = self.predict(h, condition, a*field+b*noise, a, b)
        return (output, F.mse_loss(velocity, a*noise-b*field),
                F.smooth_l1_loss(condition, clip_change))


def build(root):
    from fit import load
    model = FieldClip()
    parent = load(root/'tone_joint/best.pt')
    # Only the new field and conditioning layers keep their initialization.
    state = model.state_dict()
    state.update(parent['net'])
    model.load_state_dict(state)
    return model, parent['step']
