"""Learn spatial gains for detail present in the student and the original RGB."""
import argparse
import fcntl

import torch
from torch import nn
from torch.nn import functional as F
from colour import ColourStudent, features
from fit import load, setup
from net import Student
from pairs import ROOT, save


def mean(z, k):
    return F.avg_pool2d(z, k, k, ceil_mode=True)


def expand(z, size):
    return F.interpolate(z, size=size, mode='bilinear', align_corners=False)


def moments(x, s, y):
    # Block averages give orthogonal detail and mid-frequency subspaces.
    z = torch.cat([s, x, y], dim=1)
    m = mean(z, 4)
    bands = [(z-m.repeat_interleave(4, 2).repeat_interleave(4, 3), 16),
             (m-mean(m, 4).repeat_interleave(4, 2).repeat_interleave(4, 3), 4)]
    rows = []
    for band, k in bands:
        a, b, t = band.chunk(3, 1)
        rows.append(torch.stack([mean(v, k) for v in (a*a, b*b, a*b, a*t, b*t, t*t)], 1))
    return torch.stack(rows, 1)


def descriptors(stats):
    # No reference terms enter the network.
    return ((stats[:, :, :2].clamp_min(0)+1.e-6).sqrt()*10).flatten(1, 3)


class BandStudent(ColourStudent):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(nn.Conv2d(27, 40, 1), nn.SiLU(),
                                    nn.Conv2d(40, 40, 3, padding=1), nn.SiLU(),
                                    nn.Conv2d(40, 12, 1))
        nn.init.zeros_(self.detail[-1].bias)
        nn.init.normal_(self.detail[-1].weight, std=.002)

    def coefficients(self, f, desc):
        v = self.detail(torch.cat([f, desc], 1))
        return .8*v.tanh().unflatten(1, (2, 2, 3))

    def forward(self, x, return_decoder=False):
        raw, decoded = self.rgb(x, return_decoder=True)
        s = raw.clamp(0, 1)
        f = features(x, s)
        delta = self.colour(f)[0]
        size = s.shape[-2:]
        full = torch.cat([s, x], 1)
        h, w = size
        z = F.pad(full, (0, -w % 16, 0, -h % 16), mode='replicate')
        m = mean(z, 4)
        low = mean(m, 4)
        energy = torch.stack([(mean(z.square(), 16)-mean(m.square(), 4)),
                              (mean(m.square(), 4)-low.square())], 1)
        desc = ((energy.clamp_min(0)+1.e-6).sqrt()*10).flatten(1, 2)
        coeff = self.coefficients(f, desc)
        # Interpolate the band boundaries and gains to avoid hard seams.
        middle = expand(m, z.shape[-2:])[..., :h, :w]
        smooth = expand(low, z.shape[-2:])[..., :h, :w]
        corrected = s+expand(delta, size)
        for i, band in enumerate((full-middle, middle-smooth)):
            gain = expand(coeff[:, i].flatten(1, 2), size)
            corrected = corrected + sum((gain*band).chunk(2, 1))
        return (corrected, decoded) if return_decoder else corrected


@torch.no_grad()
def cache(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    model = Student().eval().to(memory_format=torch.channels_last)
    state = load(root/'student/best.pt')
    model.load_state_dict(state['net'])
    for split in ('train', 'val'):
        path = root/(split+'_bands.pt')
        if path.exists():
            continue
        images = load(root/(split+'.pt'))['images']
        rows = []
        for i, batch in enumerate(images.split(2)):
            x, y = batch.float().div_(255).unbind(1)
            s = model(x).clamp(0, 1)
            rows.append(moments(x, s, y))
            if i % 96 == 0:
                print(domain, split, 2*i+len(batch), len(images), flush=True)
        save(dict(stats=torch.cat(rows), step=state['step']), path)
        print('saved', path, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    domain = parser.parse_args().domain
    with open(ROOT/domain/'bands_cache.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache(domain)
