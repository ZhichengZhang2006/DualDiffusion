"""RGB deployment network and a separate CLIP-conditioned diffusion teacher."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = nn.Sequential(nn.GroupNorm(4, c), nn.Conv2d(c, c*2, 1),
                                    nn.SiLU(), nn.Conv2d(c*2, c*2, 5, padding=2, groups=c*2),
                                    nn.SiLU(), nn.Conv2d(c*2, c, 1))
        self.scale = nn.Parameter(torch.full((1, c, 1, 1), .2))

    def forward(self, x):
        return x + self.scale * self.layers(x)


def blocks(c, n):
    return nn.Sequential(*(Block(c) for _ in range(n)))


class Student(nn.Module):
    """Learn full RGB residuals from a packed image and global RGB statistics."""
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(12, 32, 3, padding=1), blocks(32, 2))
        self.second = nn.Sequential(nn.Conv2d(32, 48, 2, 2), blocks(48, 2))
        self.bottom = nn.Sequential(nn.Conv2d(48, 80, 2, 2), blocks(80, 4))
        self.context = nn.Sequential(nn.Linear(86, 96), nn.SiLU(), nn.Linear(96, 172))
        self.up = nn.Sequential(nn.Conv2d(80, 192, 1), nn.PixelShuffle(2), blocks(48, 2),
                                nn.Conv2d(48, 128, 1), nn.PixelShuffle(2))
        self.head = nn.Sequential(blocks(32, 2), nn.Conv2d(32, 12, 3, padding=1), nn.PixelShuffle(2))
        for layer in (self.head[-2], self.context[-1]):
            nn.init.normal_(layer.weight, std=.002)
            nn.init.zeros_(layer.bias)

    def forward(self, image, return_decoder=False):
        h, w = image.shape[-2:]
        x = F.pad(image, (0, -w % 8, 0, -h % 8), mode='replicate')
        mean = x.mean((2, 3), keepdim=True)
        std = (x.var((2, 3), unbiased=False, keepdim=True) + .0025).sqrt()
        z = (x-mean)/std
        a = self.first(x-.5)
        b = self.second(a)
        c = self.bottom(b)
        summary = torch.cat([c.mean((2, 3)), mean.flatten(1), std.flatten(1)], 1)
        gain, bias, color = self.context(summary).float().split([80, 80, 12], 1)
        c = c * (1 + gain.tanh()[:, :, None, None]) + bias[:, :, None, None]
        u = self.up[1](self.up[0](c)) + b
        for i in (2, 3, 4):
            u = self.up[i](u)
        decoded = self.head[0](u+a)
        detail = self.head[2](self.head[1](decoded)).float()
        matrix = color.reshape(-1, 3, 4)
        tone = (matrix[:, :, :3] @ z.flatten(2) + matrix[:, :, 3:]).view_as(z)
        out = (x + .1*tone.float() + .2*detail)[..., :h, :w]
        if return_decoder:
            return out, decoded[..., :(h+1)//2, :(w+1)//2]
        return out


class Teacher(nn.Module):
    """Conditional DDIM on a standardized residual, retaining all 4x4 phases."""
    def __init__(self):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(512, 192), nn.SiLU(), nn.Linear(192, 192))
        self.stem = nn.Sequential(nn.PixelUnshuffle(4), nn.Conv2d(48, 96, 3, padding=1), blocks(96, 3))
        self.base = nn.Sequential(blocks(96, 4), nn.Conv2d(96, 48, 3, padding=1), nn.PixelShuffle(4))
        self.noisy = nn.Conv2d(48, 96, 3, padding=1)
        self.time = nn.Sequential(nn.Linear(32, 192), nn.SiLU(), nn.Linear(192, 192))
        self.enc = blocks(96, 3)
        self.mid = nn.Sequential(nn.Conv2d(96, 144, 2, 2), blocks(144, 4),
                                 nn.Conv2d(144, 384, 1), nn.PixelShuffle(2))
        self.out = nn.Sequential(blocks(96, 3), nn.Conv2d(96, 48, 3, padding=1), nn.PixelShuffle(4))
        self.register_buffer('freq', torch.logspace(0, 2, 16))
        self.unit = .10

    def prior(self, x, cond):
        gain, bias = self.scene(cond*12).chunk(2, 1)
        h = self.stem(x-.5)
        h = h*(1 + gain[:, :, None, None].tanh()) + bias[:, :, None, None]
        return (x + .2*self.base(h).float()).clamp(0, 1), h

    def denoise(self, noisy, t, h):
        phase = t.flatten(1) * self.freq
        gain, bias = self.time(torch.cat([phase.sin(), phase.cos()], 1)).chunk(2, 1)
        f = self.noisy(F.pixel_unshuffle(noisy, 4)) + h
        f = self.enc(f*(1 + gain[:, :, None, None]) + bias[:, :, None, None])
        return self.out(f+self.mid(f)).float()

    @staticmethod
    def schedule(t):
        return (t*math.pi/2).cos(), (t*math.pi/2).sin()

    def forward(self, x, y, cond):
        base, h = self.prior(x, cond)
        r = (y-base.detach())/self.unit
        t = torch.rand(len(x), 1, 1, 1, device=x.device)*.998+.001
        a, b = self.schedule(t)
        noise = torch.randn_like(r)
        v = self.denoise(a*r+b*noise, t, h)
        return base, F.mse_loss(v, a*noise-b*r)

    @torch.no_grad()
    def sample(self, x, cond, noise, steps=6):
        base, h = self.prior(x, cond)
        z = noise
        for i in range(steps, 0, -1):
            t = z.new_full((len(x), 1, 1, 1), i/steps)
            a, b = self.schedule(t)
            v = self.denoise(z, t, h)
            r, eps = a*z-b*v, b*z+a*v
            an, bn = self.schedule(t-1/steps)
            z = an*r + bn*eps
        return base, (base+self.unit*z).clamp(0, 1)
