"""Estimate local colour and contrast from the response of a frozen joint model."""
import argparse
import fcntl
import torch
from torch import nn
from torch.nn import functional as F
from fit import SEED, setup, load
from pairs import ROOT, save
from bands import BandStudent, expand


def avg(x):
    return F.avg_pool2d(x, 16, 16, ceil_mode=True)


def statistics(x, s):
    a, b = avg(x), avg(s)
    vx = (avg(x*x)-a*a).clamp_min(0)
    vs = (avg(s*s)-b*b).clamp_min(0)
    cov = avg(x*s)-a*b
    sx, ss = (vx+.0001).sqrt(), (vs+.0001).sqrt()
    f = torch.cat([(a-.5)*3, (b-.5)*3, (b-a)*4, sx*8, ss*8,
                   (ss/sx).log(), cov/(sx*ss)], 1)
    return f, b, vs


class Correction(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(21, 32, 1), nn.SiLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.SiLU())
        self.global_path = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 24))
        self.readout = nn.Sequential(nn.Conv2d(56, 48, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(48, 6, 1))
        nn.init.zeros_(self.readout[-1].bias)
        nn.init.normal_(self.readout[-1].weight, std=.002)

    def forward(self, f):
        h = self.local(f)
        scene = self.global_path(torch.cat([h.mean((2, 3)), h.std((2, 3), unbiased=False)], 1))
        code = scene[:, :, None, None].expand(-1, -1, *h.shape[-2:])
        offset, gain = self.readout(torch.cat([h, code], 1)).tanh().chunk(2, 1)
        return .14*offset, 1+.55*gain


class WaterStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint = BandStudent()
        self.adjust = Correction()

    def forward(self, x):
        s = self.joint(x).clamp(0, 1)
        f, b, _ = statistics(x, s)
        offset, gain = self.adjust(f)
        size = x.shape[-2:]
        return s + expand(offset, size) + (expand(gain, size)-1)*(s-expand(b, size))


def additional_path(x, generator):
    # A spatially varying attenuation field and an additive ambient veil.
    def sample(n):
        return torch.rand(len(x), n, 1, 1, generator=generator)
    blue = sample(1)
    ambient = torch.cat([.06+.31*sample(1), .33+.45*sample(1),
                         .2+.35*blue+.21*sample(1)], 1)
    rate = torch.cat([1.1+.8*sample(1), .5+.37*blue, 1.1-.7*blue], 1)
    uneven = torch.rand(len(x), 1, 3, 3, generator=generator)
    distance = (.08+.50*sample(1))*(.65+.7*expand(uneven, x.shape[-2:]))
    t = (-distance*rate).exp()
    return x*t+ambient*(1-t)


@torch.no_grad()
def encode(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    model = BandStudent().eval().to(memory_format=torch.channels_last)
    parent = load(root/'joint/best.pt')
    model.load_state_dict(parent['net'])
    for split in ('train', 'val'):
        path = root/(split+'_water.pt')
        if path.exists():
            continue
        photos = load(root/(split+'.pt'))['images']
        rng = torch.Generator().manual_seed(SEED)
        rows = []
        for i, batch in enumerate(photos.split(2)):
            x, y = batch.float().div_(255).unbind(1)
            if split == 'train':
                x = torch.stack([x, additional_path(x, rng)], 1).flatten(0, 1)
                y = y.repeat_interleave(2, 0)
            s = model(x.contiguous(memory_format=torch.channels_last)).clamp(0, 1)
            f, b, vs = statistics(x, s)
            ref = avg(y)
            vy = (avg(y*y)-ref.square()).clamp_min(0)
            cy = avg(y*s)-ref*b
            rows.append((f, b, vs, ref, vy, cy))
            if i % 50 == 0:
                print(split, i*2+len(batch), len(photos), flush=True)
        data = [torch.cat(column) for column in zip(*rows)]
        save(dict(step=parent['step'], data=data), path)
        print('saved', path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    domain = parser.parse_args().domain
    with open(ROOT/domain/'water_cache.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode(domain)
