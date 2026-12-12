"""Residual diffusion for the six reference colour moments, conditioned on estimated CLIP change."""
import argparse
import fcntl
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from fit import SEED, load, setup, write
from pairs import ROOT, save
from palette import Palette, PaletteStudent
from train_palette import cache, error


class MomentHead(Palette):
    def __init__(self):
        super().__init__()
        self.code = nn.Linear(96, 16)
        self.velocity = nn.Sequential(nn.Linear(96+16+6+2, 96), nn.SiLU(),
                                      nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 6))
        self.register_buffer('offset', torch.tensor([.43]*3+[.19]*3))
        self.register_buffer('units', torch.tensor([.1]*3+[.06]*3))

    def condition(self, f):
        h = ((f-self.center)/self.scale).clamp(-4, 4)
        for layer in self.layers[:-1]:
            h = layer(h)
        direct = self.layers[-1](h)
        code = self.code(h)
        return direct, torch.cat([h, code], 1), code

    def denoise(self, condition, z, a, b):
        return self.velocity(torch.cat([condition, z, a, b], 1))

    def forward(self, f):
        direct, condition, _ = self.condition(f)
        # Deterministic DDIM from the noise prior's mean. Predict in normalized units.
        z = torch.zeros_like(direct)
        for i in range(4, 0, -1):
            t = torch.full_like(z[:, :1], i*math.pi/8)
            a, b = t.cos(), t.sin()
            v = self.denoise(condition, z, a, b)
            residual, noise = a*z-b*v, b*z+a*v
            z = (t-math.pi/8).cos()*residual+(t-math.pi/8).sin()*noise
        return (self.offset+self.units*(direct+z)).chunk(2, 1)


class MomentStudent(PaletteStudent):
    def __init__(self):
        super().__init__()
        self.palette = MomentHead()


MODES = ('moment_clip', 'moment_plain')


def train(root, mode):
    out = root/(mode+'_fit')
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        return
    setup()
    torch.set_num_threads(2)
    f, mu, std = cache(root, 'train')
    val = cache(root, 'val')
    semantic = load(root/'train_colour.pt')['semantic']
    net = MomentHead()
    net.center.copy_(f.mean(0))
    net.scale.copy_(f.std(0).clamp_min(.005))
    ref = torch.cat([mu, std], 1)
    norm = (ref-net.offset)/net.units
    steps, batch = 4200, 64
    generator = torch.Generator().manual_seed(SEED)
    draws = torch.randint(len(f), (steps, batch), generator=generator)
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.015)
    start, best, first = time.time(), math.inf, 0
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        net.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['rng'])
        generator.set_state(state['draw'])
        best, first = state['best'], state['step']
    for i in range(first+1, steps+1):
        idx = draws[i-1]
        net.train()
        opt.zero_grad(set_to_none=True)
        direct, condition, code = net.condition(f[idx])
        residual = norm[idx]-direct.detach()
        phase = torch.rand(batch, 1, generator=generator)*math.pi/2
        a, b = phase.cos(), phase.sin()
        noise = torch.randn(batch, 6, generator=generator)
        v = net.denoise(condition, a*residual+b*noise, a, b)
        diffusion = F.mse_loss(v, a*noise-b*residual)
        diff = (norm[idx]-direct)*net.units
        d = diff.square().sum(1)/.012
        loss = (d+.8*(d+.05).log()).mean()+.6*diffusion
        if mode == 'moment_clip':
            loss = loss+.12*F.mse_loss(code, semantic[idx])
        opt.param_groups[0]['lr'] = .002*(.52+.48*math.cos(math.pi*i/steps))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i % 100 == 0 or i == 1:
            with torch.no_grad():
                score = float(error(net.eval(), val))
                if score < best:
                    best = score
                    save(dict(net=net.state_dict(), step=i, score=score), out/'best.pt')
                row = dict(step=i, steps=steps, device='cpu', val_loss=score,
                           loss=float(loss), seconds=time.time()-start)
                write(row, out/'progress.json')
                if i % 500 == 0 or i == steps:
                    print(root.name, mode, row, flush=True)
                    save(dict(net=net.state_dict(), opt=opt.state_dict(), step=i, best=best,
                              rng=torch.get_rng_state(), draw=generator.get_state()), out/'last.pt')
    state = load(out/'best.pt')
    baseline = load(root/'palette_fit/best.pt')
    result = dict(mode=mode, domain=root.name, seed=SEED, steps=steps, batch=batch,
                  selected=state['step'], val_loss=best, regression_val_loss=baseline['score'])
    print('selected', result, flush=True)
    write(result, out/'complete.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domains', nargs='+')
    args = parser.parse_args()
    for domain in args.domains:
        folder = ROOT/domain
        with open(folder/'moment_fit.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for mode in MODES:
                if (ROOT/'STOP').exists():
                    raise SystemExit
                train(folder, mode)
