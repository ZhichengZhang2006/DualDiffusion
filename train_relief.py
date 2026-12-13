"""Fit and evaluate diffusion-conditioned spatial detail recovery."""
import fcntl
import sys
import time

import torch
from torch.nn import functional as F

from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from relief_path import ReliefPath
from train_gradient import moments


@torch.no_grad()
def choose(net, stats):
    error, local = stats.unbind(1)
    levels = torch.linspace(0, 1, 11, dtype=torch.double)
    weights = torch.cartesian_prod(levels, levels*1.5, levels*1.5)
    v = F.pad(weights, (1, 0), value=1.)
    def change(m):
        return torch.einsum('ki,nij,kj->kn', v, m, v)-m[:, 0, 0]
    diff = change(error)
    structure = change(local)
    dp = -10*(1+diff/error[:, 0, 0].clamp_min(1.e-10)).clamp_min(1.e-9).log10()
    dm, ds = diff.mean(1)*65025, structure.mean(1)
    # Choose the signed correction for accuracy first. Only allow a small
    # additional distortion when recovering perceptually important detail.
    score = dp.mean(1)-.005*dm-56*ds
    ref = int(score.masked_fill(weights[:, 1:].sum(1)>0, -torch.inf).argmax())
    ok = ((dp.mean(1) >= dp[ref].mean()-.016) & (dm <= dm[ref]+.9)
          & (ds <= ds[ref]+.00035) & (weights[:, 0] == weights[ref, 0]))
    energy = error.diagonal(dim1=1, dim2=2)[:, 2:].clamp_min(0).sqrt().mean(0)*255
    utility = torch.log1p(energy*weights[:, 1:]) @ v.new_tensor([.65,.35])
    i = int((utility+2*score).masked_fill(~ok, -torch.inf).argmax())
    net.gradient_mix.copy_(weights[i])
    return dict(n=len(stats), before_clipping=True, weights=weights[i].tolist(),
                signed_delta_psnr=float(dp[ref].mean()), signed_structure=float(ds[ref]),
                delta_psnr=float(dp[i].mean()), delta_mse=float(dm[i]), structure_cost=float(ds[i]))


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'relief_path'
    out.mkdir(exist_ok=True)
    model = ReliefPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        if not (out/'detail.pt').exists():
            parent = load(root/'flow_prior/best.pt')
            model.load_state_dict(dict(model.state_dict(), **parent['net']))
            info = model.learn_detail(root)
            write(dict(seed=SEED, parent='flow_prior', domain=root.name, **info), out/'config.json')
            print(root.name, 'detail fit', info, flush=True)
            save(model.state_dict(), out/'detail.pt')
        else:
            model.load_state_dict(load(out/'detail.pt'))
        stats = moments(root, model.directions_gradient, out)
        if stats is None:
            return
        row = choose(model, stats)
        print(root.name, 'selected', row, flush=True)
        write(row, out/'validation.json')
        save(dict(net=model.state_dict(), step=row['n']), out/'best.pt')
    state = load(out/'best.pt')
    model.load_state_dict(state['net'])
    result = dict(step=state['step'], **measure(model, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_relief.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [ROOT/d for d in sys.argv[1:] if not (ROOT/d/'relief_path/test.json').exists()]
        while pending and not (ROOT/'STOP').exists():
            for root in pending.copy():
                if (ROOT/'STOP').exists():
                    break
                if (root/'flow_prior/test.json').exists():
                    run(root)
                    pending.remove(root)
            if pending:
                time.sleep(30)
