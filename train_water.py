"""Compare aligned water-path augmentation with equal-budget unmodified pairs."""
import argparse
import fcntl
import math
import subprocess
import sys
import time
import torch
from torch.nn import functional as F

from fit import SEED, setup, load, write, measure
from pairs import ROOT, save
from water import WaterStudent, encode


def objective(head, data, paired=False):
    f, base, variance, ref, target_var, cross = data
    offset, gain = head(f)
    mu = base+offset
    var = gain.square()*variance
    detail = (var+target_var-2*gain*cross).clamp_min(0)
    # Exact block moments for constant coefficients before interpolation/clipping.
    mse = ((mu-ref).square()+detail).mean((1, 2, 3)).clamp_min(1.e-7)
    structure = detail/(var+target_var+.0009)
    exposure = (mu-ref).square()/(mu.square()+ref.square()+.002)
    contrast = ((var+.0004).log()-(target_var+.0004).log()).abs()
    loss = (mse/.006+.65*(mse/.006).log()).mean()
    loss = loss + 1.7*(structure+exposure).mean() + .22*contrast.mean()
    loss = loss + .025*(gain-1).square().mean()
    if paired:
        loss = loss + 1.5*F.l1_loss(mu[1::2], mu[::2].detach())
        loss = loss + F.l1_loss((var[1::2]+.0001).sqrt(), (var[::2].detach()+.0001).sqrt())
    return loss, mse


def train(domain, mode):
    root = ROOT/domain
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    setup()
    torch.set_num_threads(2)
    model = WaterStudent().eval().to(memory_format=torch.channels_last)
    parent = load(root/'joint/best.pt')
    model.joint.load_state_dict(parent['net'])
    model.joint.requires_grad_(False)
    cache = [load(root/(split+'_water.pt')) for split in ('train', 'val')]
    if any(row['step'] != parent['step'] for row in cache):
        raise ValueError('Stale joint cache')
    trainset, val = [row['data'] for row in cache]
    n = len(trainset[0])//2
    paired = mode == 'water'
    steps, lr = 1800, .0015
    cfg = dict(mode=mode, domain=domain, seed=SEED, steps=steps, batch=16,
               parent_step=parent['step'], augmented=paired, lr=lr)
    print(cfg, flush=True)
    write(cfg, out/'config.json')
    head = model.adjust.train()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.002)
    draws = torch.randint(n, (steps, 16), generator=torch.Generator().manual_seed(SEED))
    start, best = time.time(), math.inf
    for i in range(1, steps+1):
        idx = 2*draws[i-1]
        if paired:
            idx = torch.stack([idx[:8], idx[:8]+1], 1).flatten()
        opt.zero_grad(set_to_none=True)
        loss, _ = objective(head, [z[idx] for z in trainset], paired)
        opt.param_groups[0]['lr'] = lr*(.55+.45*math.cos(math.pi*i/steps))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i == 1 or i % 100 == 0:
            with torch.no_grad():
                score, mse = objective(head, val)
                row = dict(step=i, steps=steps, device='cpu', seconds=time.time()-start,
                           loss=float(loss), val_loss=float(score), proxy_mse=float(mse.mean()*65025))
                if float(score) < best:
                    best = float(score)
                    save(dict(net=model.state_dict(), step=i), out/'best.pt')
                    write(row, out/'validation.json')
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
    parser.add_argument('--mode', choices=['water', 'water_pair'])
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    root = ROOT/args.domain
    with open(root/'water_cache.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode(args.domain)
    modes = [args.mode] if args.mode else ['water', 'water_pair']
    for mode in modes:
        with open(root/(mode+'.lock'), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            train(args.domain, mode)
    if args.score:
        if args.domain == 'UIEB':
            for mode in modes:
                subprocess.run([sys.executable, '-u', 'efficiency.py', mode], check=True)
        subprocess.run([sys.executable, '-u', 'quality.py', *modes], check=True)
