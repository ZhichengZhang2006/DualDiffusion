"""Bounded contrast recovery from reliable training references and view agreement."""
import argparse
import fcntl
import subprocess
import sys

import torch
import torch.nn.functional as F
from bands import BandStudent
from fit import load, measure, setup, write
from pairs import ROOT, save


def smooth(x, k):
    return F.avg_pool2d(x, k, 1, k//2, count_include_pad=False)


def decompose(rgb):
    gray = .299*rgb[:, :1]+.587*rgb[:, 1:2]+.114*rgb[:, 2:]
    center = gray.mean((2, 3), keepdim=True)
    coarse = smooth(gray, 11)
    fine = smooth(gray, 3)
    return coarse-center, fine-coarse, gray-fine, rgb-gray


def scales(parts):
    def rms(x):
        return (x.square().mean((1, 2, 3), keepdim=True)+1.e-6).sqrt()
    return torch.cat([rms(p) for p in parts], 1)


class AnchorStudent(BandStudent):
    single = False

    def __init__(self):
        super().__init__()
        self.register_buffer('anchor', torch.ones(1, 4, 1, 1))
        self.register_buffer('limits', torch.tensor([.12, .22, .18, .13]).view(1, 4, 1, 1))

    def forward(self, x):
        if self.single:
            s = super().forward(x).clamp(0, 1)
            noise = 0.
        else:
            u = torch.cat([x, x.flip(-1), x.flip(-2), x.flip((-1, -2))])
            a, b, c, d = super().forward(u).chunk(4)
            views = torch.stack([a, b.flip(-1), c.flip(-2), d.flip((-1, -2))])
            s = views.mean(0).clamp(0, 1)
            noise = smooth((views-s.unsqueeze(0)).square().mean((0, 2)).unsqueeze(1), 5)
        parts = decompose(s)
        contrast = scales(parts)
        # Correct only weak bands. Limit each band separately to avoid large changes.
        ratio = ((self.anchor/contrast-1)*.5).clamp_min(0)
        g0, g1, g2, gc = torch.minimum(self.limits, ratio).chunk(4, 1)
        energy = smooth((parts[1]+parts[2]).square(), 5)
        trust = energy/(energy+noise+.00015)
        return s + g0*parts[0]+trust*(g1*parts[1]+g2*parts[2])+gc*parts[3]


class SingleAnchor(AnchorStudent):
    single = True


@torch.no_grad()
def fit(domain, modes):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    data = load(root/'train.pt')
    scores = data['clip'][:, 1].float() @ data['text'].float().T
    margin = scores[:, 0]-scores[:, 1:].amax(1)
    n = len(margin)
    selected = margin.topk(n//3).indices
    refs = data['images'][:, 1]
    stats = torch.cat([scales(decompose(images.float()/255)) for images in refs.split(8)])
    # Equal influence for relative CLIP clarity and the average rank of the four bands.
    ranks = stats.flatten(1).argsort(0).argsort(0).float()
    rank_score = ranks.mean(1)+margin.argsort().argsort().float()
    balanced = rank_score.topk(n//3).indices
    del data, refs
    state = load(root/'joint/best.pt')
    for mode in modes:
        out = root/mode
        out.mkdir(exist_ok=True)
        if (out/'test.json').exists():
            continue
        cls = SingleAnchor if mode in ('anchor_single', 'anchor_rank') else AnchorStudent
        net = cls().eval().to(memory_format=torch.channels_last)
        net.load_state_dict(dict(state['net'], anchor=net.anchor, limits=net.limits))
        group = stats if mode == 'anchor_all' else stats[selected]
        if mode == 'anchor_rank':
            group = stats[balanced]
        net.anchor.copy_(group.median(0, keepdim=True).values)
        cfg = dict(domain=domain, mode=mode, parent=state['step'], n=len(group),
                   total=n, anchor=net.anchor.flatten().tolist(), limits=net.limits.flatten().tolist())
        print(cfg, flush=True)
        write(cfg, out/'config.json')
        save(dict(net=net.state_dict(), step=state['step']), out/'best.pt')
        write(dict(step=len(group), steps=len(group), device='cpu'), out/'progress.json')
        result = dict(step=state['step'], **measure(net, load(root/'test.pt')['images']))
        write(result, out/'test.json')
        print(mode, 'test', result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domain')
    p.add_argument('--mode', choices=['anchor_clip', 'anchor_all', 'anchor_single', 'anchor_rank'])
    p.add_argument('--include-single', action='store_true')
    p.add_argument('--score', action='store_true')
    args = p.parse_args()
    modes = [args.mode] if args.mode else ['anchor_clip', 'anchor_all']
    if args.include_single and 'anchor_single' not in modes:
        modes.append('anchor_single')
    with open(ROOT/args.domain/'anchors.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args.domain, modes)
        if args.score:
            if args.domain == 'UIEB':
                for mode in modes:
                    subprocess.run([sys.executable, '-u', 'efficiency.py', mode], check=True)
            subprocess.run([sys.executable, '-u', 'quality.py', *modes], check=True)
