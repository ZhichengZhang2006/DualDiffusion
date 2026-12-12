"""Train a mean-preserving spatial palette on paired training images only."""
import argparse
import fcntl
import math
import subprocess
import sys
import time

import torch
from fit import SEED, load, measure, setup, write
from pairs import ROOT, save
from spatial_palette import SPATIAL, SOURCES, prepare


def objective(head, batch):
    f, s, y, stats = batch
    shift, coeff = head(f.contiguous(memory_format=torch.channels_last))
    a, b = coeff.unbind(2)
    a = 1+a
    ss, xx, sx, sy, xy, yy = stats.unbind(2)
    var = (a.square()*ss+b.square()*xx+2*a*b*sx).clamp_min(0)
    err = (var+yy-2*(a*sy+b*xy)).clamp_min(0)
    structure = (err/(var+yy+.0009)).mean()
    contrast = ((var+.0004).log()-(yy+.0004).log()).abs().mean()
    coarse = s+shift-y
    # The palette has already fixed the mean. Train on the recoverable remainder.
    coarse = coarse-coarse.mean((2, 3), keepdim=True)
    mse = (coarse.square()+err.sum(1)).mean((1, 2, 3))
    loss = (mse/.003+.65*(mse/.003+.03).log()).mean()
    loss = loss+2*structure+.22*contrast+.025*coeff.square().mean()
    return loss, mse.mean()


@torch.no_grad()
def evaluate(head, data):
    head.eval()
    rows = []
    for group in zip(*(v.split(32) for v in data)):
        loss, mse = objective(head, group)
        rows.append((len(group[0]), float(loss), float(mse)))
    return [sum(row[0]*row[i] for row in rows)/len(data[0]) for i in [1, 2]]


def train(root, mode):
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    prepare(root, mode)
    setup()
    torch.set_num_threads(2)
    model = SPATIAL[mode]().eval().to(memory_format=torch.channels_last)
    source = SOURCES[mode]
    parent = load(root/source/'best.pt')
    model.load_state_dict(parent['net'], strict=False)
    model.requires_grad_(False)
    head = model.spatial.requires_grad_(True)
    trainset, val = [load(root/(split+'_'+mode+'.pt')) for split in ('train', 'val')]
    if any(r['parent'] != parent['step'] for r in [trainset, val]):
        raise ValueError('Cached features are from another checkpoint')
    trainset, val = trainset['data'], val['data']
    steps, batch, rate = 2600, 16, .0015
    cfg = dict(mode=mode, domain=root.name, seed=SEED, parent=source, steps=steps,
               parent_step=parent['step'], batch=batch, lr=rate, n=len(trainset[0]))
    write(cfg, out/'config.json')
    print(cfg, flush=True)
    opt = torch.optim.AdamW(head.parameters(), lr=rate, weight_decay=.002)
    draws = torch.randint(len(trainset[0]), (steps, batch), generator=torch.Generator().manual_seed(SEED))
    first, best, start = 0, math.inf, time.time()
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        first, best = state['step'], state['best']
        head.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
    for i in range(first+1, steps+1):
        idx = draws[i-1]
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = rate*(.55+.45*math.cos(math.pi*i/steps))
        loss, _ = objective(head.train(), [v[idx] for v in trainset])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i == 1 or i % 100 == 0:
            score, mse = evaluate(head, val)
            row = dict(step=i, steps=steps, seconds=time.time()-start, device='cpu',
                       loss=float(loss), val_loss=score, centered_proxy_mse=mse*65025)
            if score < best:
                best = score
                save(dict(step=i, net=model.state_dict()), out/'best.pt')
                write(row, out/'validation.json')
            save(dict(step=i, best=best, head=head.state_dict(), opt=opt.state_dict()), out/'last.pt')
            print(mode, row, flush=True)
            write(row, out/'progress.json')
    state = load(out/'best.pt')
    model.load_state_dict(state['net'])
    result = dict(step=state['step'], **measure(model.eval(), load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(mode, 'test', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('mode', choices=list(SPATIAL))
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    root = ROOT/args.domain
    setup()
    torch.set_num_threads(2)
    with open(root/(args.mode+'.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(root, args.mode)
    if args.score:
        if args.domain == 'UIEB':
            subprocess.run([sys.executable, '-u', 'efficiency.py', args.mode], check=True)
        subprocess.run([sys.executable, '-u', 'quality.py', args.mode], check=True)
