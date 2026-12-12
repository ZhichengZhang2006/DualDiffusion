"""Fit a two-band detail predictor on top of the frozen CLIP colour student."""
import argparse
import fcntl
import math
import subprocess
import sys
import time

import torch

from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from bands import BandStudent, descriptors, cache


def objective(model, f, stats):
    coeff = model.coefficients(f, descriptors(stats))
    a, b = coeff.unbind(2)
    a = 1+a
    ss, xx, sx, sy, xy, yy = stats.unbind(2)
    var = (a*a*ss+b*b*xx+2*a*b*sx).clamp_min(0)
    cross = a*sy+b*xy
    err = (var+yy-2*cross).clamp_min(0)
    structure = err/(var+yy+.0009)
    contrast = ((var+.0004).log()-(yy+.0004).log()).abs()
    return err.mean()/.002 + 2*structure.mean() + .35*contrast.mean() + .02*coeff.square().mean()


def train(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    out = root/'bands'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = BandStudent().eval().to(memory_format=torch.channels_last)
    parent = load(root/'colour/best.pt')
    missing, extra = model.load_state_dict(parent['net'], strict=False)
    if extra or any(not key.startswith('detail.') for key in missing):
        raise ValueError('Incompatible colour weights')
    model.rgb.requires_grad_(False)
    model.colour.requires_grad_(False)
    model.detail.train()
    def data(split):
        enc = load(root/(split+'_colour.pt'))
        moments = load(root/(split+'_bands.pt'))
        assert enc['step'] == moments['step']
        return enc['features'], moments['stats']
    f, stats = data('train')
    val = data('val')
    steps, lr = 1800, .002
    cfg = dict(seed=SEED, frozen_colour_step=parent['step'], steps=steps, lr=lr, batch=16,
               trained=sum(p.numel() for p in model.detail.parameters()))
    write(cfg, out/'config.json')
    print(cfg, flush=True)
    opt = torch.optim.AdamW(model.detail.parameters(), lr=lr, weight_decay=.001)
    start, best = time.time(), math.inf
    for i in range(1, steps+1):
        idx = torch.randint(len(f), (16,))
        loss = objective(model, f[idx], stats[idx])
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = lr*(.55+.45*math.cos(math.pi*i/steps))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.detail.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i == 1 or i % 100 == 0:
            with torch.no_grad():
                score = float(objective(model, *val))
                if score < best:
                    best = score
                    save(dict(net=model.state_dict(), step=i), out/'best.pt')
                    write(dict(step=i, band_loss=score), out/'validation.json')
            row = dict(device='cpu', step=i, steps=steps, loss=float(loss),
                       val_band_loss=score, seconds=time.time()-start)
            write(row, out/'progress.json')
            print(row, flush=True)
    state = load(out/'best.pt')
    model.load_state_dict(state['net'])
    result = dict(step=state['step'], **measure(model.eval(), load(root/'test.pt')['images']))
    print('bands test', result, flush=True)
    write(result, out/'test.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    root = ROOT/args.domain
    with open(root/'bands_cache.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache(args.domain)
    with open(root/'bands.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train(args.domain)
    if args.score:
        if args.domain == 'UIEB':
            subprocess.run([sys.executable, '-u', 'efficiency.py', 'bands'], check=True)
        subprocess.run([sys.executable, '-u', 'quality.py', 'bands'], check=True)
