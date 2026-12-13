"""Learn gradient statistics and estimate full-resolution distortion per domain."""
import fcntl
import sys

import torch
from torch.nn import functional as F
from anchors import smooth
from bounded_path import gram
from fit import SEED, setup, load, write, measure
from gradient_path import GradientPath
from pairs import ROOT, save


@torch.no_grad()
def moments(root, directions, out, device='cpu'):
    data = torch.load(str(root/'val.pt'), map_location='cpu', mmap=True)['images']
    stats = []
    for k in range(0, len(data), 48):
        if (ROOT/'STOP').exists():
            return
        path = out/f'val_{k:06}.pt'
        if not path.exists():
            rows = []
            for batch in data[k:k+48].split(4):
                x, ref = batch.to(device).float().div_(255).unbind(1)
                base, edits = directions(x)
                v = torch.stack([base-ref]+[p.expand_as(base) for p in edits], 1)
                local = v-smooth(v.flatten(0, 1), 5).reshape_as(v)
                var = (smooth(ref.square(), 5)-smooth(ref, 5).square()).clamp_min(0)
                rows.append(torch.stack([gram(v), gram(local/(2*var[:, None]+.0009).sqrt())], 1))
            save(torch.cat(rows).cpu(), path)
        block = load(path)
        stats.append(block)
        write(dict(step=k+len(block), steps=len(data), device='cpu'), out/'progress.json')
        print(root.name, 'validation', k+len(block), 'of', len(data), flush=True)
    return torch.cat(stats).double()


@torch.no_grad()
def fit(root, net, out, joint=False):
    stats = moments(root, net.directions_gradient, out, next(net.parameters()).device)
    if stats is None:
        return
    error, texture = stats.unbind(1)
    levels = torch.linspace(0, 1.5, 13, dtype=torch.double)
    weights = torch.cartesian_prod(levels, levels, levels)
    w = F.pad(weights, (1, 0), value=1.)
    def form(mat):
        return torch.einsum('ki,nij,kj->kn', w, mat, w)
    new = form(error).clamp_min(1.e-10)
    original = error[:, 0, 0].clamp_min(1.e-10)
    dp = -10*(new/original).log10().mean(1)
    dm = 65025*(new-original).mean(1)
    ds = (form(texture)-texture[:, 0, 0]).mean(1)
    if joint:
        eligible = (dp >= -.025) & (dm <= 1.15) & (ds <= .0004)
    else:
        eligible = (dp >= -.035) & (dm <= 1.25) & (ds <= .00055)
    size = error.diagonal(dim1=1, dim2=2)[:, 1:].sqrt().mean(0)*255
    priorities = [.44,.36,.20] if joint else [.24,.46,.30]
    utility = (torch.log1p(size*weights)*w.new_tensor(priorities)).sum(1)
    choice = int(utility.masked_fill(~eligible, -torch.inf).argmax())
    net.gradient_mix.copy_(weights[choice])
    return dict(n=len(stats), before_clipping=True, weights=net.gradient_mix.tolist(),
                eligible=int(eligible.sum()), delta_psnr=float(dp[choice]),
                delta_mse=float(dm[choice]), structure_cost=float(ds[choice]))


def run(root, joint=False):
    setup()
    torch.set_num_threads(2)
    out = root/('balance_path' if joint else 'gradient_path')
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    from balance_path import BalancePath
    model = (BalancePath() if joint else GradientPath()).eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        origin = 'gradient_path' if joint else 'response_path'
        parent = load(root/origin/'best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        info = dict(reuse_reference=True) if joint else model.learn_gradients(root)
        write(dict(seed=SEED, parent=origin, parent_step=parent['step'],
                   domain=root.name, **info), out/'config.json')
        print(root.name, 'gradient reference', info, flush=True)
        stats = fit(root, model, out, joint)
        if stats is None:
            return
        write(stats, out/'validation.json')
        save(dict(net=model.state_dict(), step=stats['n']), out/'best.pt')
        print(root.name, 'selected', stats, flush=True)
    chosen = load(out/'best.pt')
    model.load_state_dict(chosen['net'])
    row = dict(step=chosen['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    joint = '--balance' in sys.argv
    with open(ROOT/('train_balance.lock' if joint else 'train_gradient.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for domain in (d for d in sys.argv[1:] if d != '--balance'):
            if (ROOT/'STOP').exists():
                break
            run(ROOT/domain, joint)
