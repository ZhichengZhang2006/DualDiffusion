"""Train matched heads with and without high-frequency view alignment."""
import argparse
import fcntl
import math
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from equivariant import AlignedStudent, cache
from fit import SEED, load, loss_pair, measure, setup, write
from pairs import ROOT, save


def read_split(root, split, step):
    photos = load(root/(split+'.pt'))['images']
    chunks = []
    for start in range(0, len(photos), 32):
        part = load(root/'decoder'/f'{split}_{start:05d}.pt')
        if part['parent'] != step:
            raise ValueError('The joint checkpoint changed')
        chunks.append(part['data'])
    return (photos, *(torch.cat(v) for v in zip(*chunks)))


def structure(z, y):
    a, b, aa, bb, ab = F.avg_pool2d(torch.cat([z, y, z*z, y*y, z*y], 1), 5, 2).chunk(5, 1)
    var = (aa+bb-a*a-b*b).clamp_min(0)
    sim = (2*a*b+.0001)/(a*a+b*b+.0001)
    return 1-(sim*(2*(ab-a*b)+.000864)/(var+.000864)).mean()


def crop(data, index):
    photos, base, hidden, target = data
    cut = lambda z, k: torch.stack([z[i, ..., k*r:k*(r+28), k*c:k*(c+28)]
                                     for i, r, c in index]).float()
    x, y = cut(photos, 2).div_(255).unbind(1)
    return x, y, cut(base, 2), cut(hidden, 1), cut(target, 2)


@torch.no_grad()
def evaluate(head, data):
    images, base, hidden = data
    scores = []
    for i in range(0, len(images), 4):
        sl = slice(i, i+4)
        x, y = images[sl].float().div_(255).unbind(1)
        z = head(hidden[sl].float(), x, base[sl].float()).clamp(0, 1)
        mse = (z-y).square().mean((1, 2, 3))
        score = -10*mse.clamp_min(1.e-10).log10()-.004*65025*mse-60*structure(z, y)
        scores.append(score)
    return float(torch.cat(scores).mean())


def train(root, mode, data, val, parent):
    setup()
    torch.set_num_threads(2)
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = AlignedStudent().eval().to(memory_format=torch.channels_last)
    net.joint.load_state_dict(parent['net'])
    net.joint.requires_grad_(False)
    head = net.refine.train()
    opt = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.0005)
    steps = 2400
    rng = torch.Generator().manual_seed(SEED)
    draws = torch.stack([torch.randint(k, (steps, 8), generator=rng)
                         for k in (len(data[0]), 101, 101)], -1).tolist()
    cfg = dict(seed=SEED, mode=mode, parent=parent['step'], steps=steps, crop=56,
               batch=8, parameters=sum(p.numel() for p in net.parameters()))
    write(cfg, out/'config.json')
    first, best = 0, -math.inf
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        head.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
        first, best = state['step'], state['best']
    start = time.time()
    print(cfg, 'resume', first, flush=True)
    for i in range(first+1, steps+1):
        x, y, s, h, t = crop(data, draws[i-1])
        opt.param_groups[0]['lr'] = .0015*(.55+.45*math.cos(math.pi*i/steps))
        opt.zero_grad(set_to_none=True)
        z = head(h, x, s)
        inside = lambda v: v[..., 6:-6, 6:-6]
        result, ref = inside(z), inside(y)
        loss = loss_pair(result, ref)+.32*structure(result, ref)
        if mode == 'aligned':
            # Use the ensemble to suppress directional detail disagreement.
            # Do not force its low-frequency colour on the refined student.
            diff = z-t
            detail = diff-F.avg_pool2d(diff, 5, 1, 2)
            loss = loss+.65*inside(detail).abs().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), .5, error_if_nonfinite=True)
        opt.step()
        if i == first+1 or i % 200 == 0:
            row = dict(step=i, steps=steps, loss=float(loss), seconds=time.time()-start, device='cpu')
            if i % 400 == 0:
                score = evaluate(head, val)
                row['val_score'] = score
                if score > best:
                    best = score
                    save(dict(step=i, net=net.state_dict()), out/'best.pt')
                    write(dict(step=i, score=score), out/'validation.json')
                save(dict(head=head.state_dict(), opt=opt.state_dict(), step=i, best=best), out/'last.pt')
            print(mode, row, flush=True)
            write(row, out/'progress.json')
    final = load(out/'best.pt')
    net.load_state_dict(final['net'])
    row = dict(step=final['step'], **measure(net.eval(), load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(mode, 'test', row, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('domain')
    p.add_argument('--score', action='store_true')
    args = p.parse_args()
    root = ROOT/args.domain
    with open(root/'decoder.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        cache(args.domain)
    with open(root/'aligned.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        parent = load(root/'joint/best.pt')
        train_data, val_data = [read_split(root, split, parent['step']) for split in ('train', 'val')]
        for mode in ('aligned', 'aligned_pair'):
            train(root, mode, train_data, val_data, parent)
            if args.score and args.domain == 'UIEB':
                subprocess.run([sys.executable, '-u', 'efficiency.py', mode], check=True)
        if args.score:
            subprocess.run([sys.executable, '-u', 'quality.py', 'aligned', 'aligned_pair'], check=True)
