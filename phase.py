"""Distil alignment differences into a one-pass subpixel correction filter."""
import argparse
import fcntl
import subprocess
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

from fit import SEED, load, write, measure, setup
from pairs import ROOT, save
from bands import BandStudent


class PhaseStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.joint = BandStudent()
        self.filter = nn.Conv2d(24, 12, 3, padding=1, padding_mode='replicate')

    def forward(self, x):
        h, w = x.shape[-2:]
        z = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
        s = self.joint(z)
        packed = F.pixel_unshuffle(torch.cat([z, s], dim=1), 2)
        return (s+F.pixel_shuffle(self.filter(packed), 2))[..., :h, :w]


def sample(x, s, y, gen):
    packed = F.pixel_unshuffle(torch.cat([x, s], dim=1), 2)
    target = F.pixel_unshuffle(y-s, 2)
    # Sample spatial locations uniformly, retaining all four phases together.
    v = F.pad(packed, (1, 1, 1, 1), mode='replicate').unfold(2, 3, 1).unfold(3, 3, 1)
    b, _, h, w = target.shape
    pos = torch.randint(h*w, (b, 1024), generator=gen)
    ix = torch.arange(b)[:, None], pos//w, pos%w
    mat = v.permute(0, 2, 3, 1, 4, 5)[ix].reshape(-1, 216)
    rhs = target.permute(0, 2, 3, 1)[ix].reshape(-1, 12)
    return torch.cat([mat, torch.ones_like(mat[:, :1]), rhs], 1)


@torch.no_grad()
def fit(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    out = root/'phase'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = PhaseStudent().eval().to(memory_format=torch.channels_last)
    parent = load(root/'joint/best.pt')
    net.joint.load_state_dict(parent['net'])
    rng = torch.Generator().manual_seed(SEED)
    images = load(root/'train.pt')['images'][:, 0].contiguous()
    n = len(images)
    gram = torch.zeros(229, 229, dtype=torch.float64)
    first = 0
    if (out/'moments.pt').exists():
        stats = load(out/'moments.pt')
        assert stats['parent'] == parent['step']
        first, gram = stats['count'], stats['gram']
        rng.set_state(stats['rng'])
    start = time.time()
    print(domain, 'samples', n, 'resume', first, flush=True)
    for i in range(first, n, 2):
        x = images[i:i+2].float().div_(255)
        batch = torch.cat((x, x.flip(-1), x.flip(-2), x.flip((-1, -2))))
        a, b, c, d = net.joint(batch.contiguous(memory_format=torch.channels_last)).chunk(4)
        aligned = .25*(a+b.flip(-1)+c.flip(-2)+d.flip((-1, -2)))
        obs = sample(x, a, aligned, rng)
        gram += (obs.T @ obs).double()
        count = i+len(x)
        if count % 50 == 0 or count == n:
            row = dict(step=count, steps=n, device='cpu', seconds=time.time()-start,
                       parent=parent['step'], unit='images')
            print(row, flush=True)
            write(row, out/'progress.json')
            save(dict(count=count, parent=parent['step'], gram=gram,
                      rng=rng.get_state()), out/'moments.pt')
    cov = gram/(n*1024)
    ridge = torch.eye(217, dtype=torch.float64)*.00001
    ridge[-1, -1] = 0
    weights = torch.linalg.solve(cov[:217, :217]+ridge, cov[:217, 217:])
    net.filter.weight.copy_(weights[:-1].T.reshape(12, 24, 3, 3))
    net.filter.bias.copy_(weights[-1])
    save(dict(net=net.state_dict(), step=n, parent=parent['step']), out/'best.pt')
    write(dict(photos=n, samples_per_photo=1024, seed=SEED, ridge=.00001,
               parent=parent['step'], params=sum(p.numel() for p in net.parameters())), out/'config.json')
    test = dict(step=n, **measure(net, load(root/'test.pt')['images']))
    write(test, out/'test.json')
    print('test', test, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    with open(ROOT/args.domain/'phase.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args.domain)
        if args.score:
            if args.domain == 'UIEB':
                subprocess.run([sys.executable, '-u', 'efficiency.py', 'phase'], check=True)
            subprocess.run([sys.executable, '-u', 'quality.py', 'phase'], check=True)
