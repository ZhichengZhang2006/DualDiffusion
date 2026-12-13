"""Select restoration under a held-out error budget for counterfactual water paths."""
import fcntl
import sys
import time

import torch

from fit import SEED, load, measure, setup, write
from pairs import ROOT, save
from train_gradient import moments
from veil_path import VeilPath


@torch.no_grad()
def select(model, stats, scores):
    error, texture = stats.unbind(1)
    original = error[:, 0, 0].clamp_min(1.e-10)
    size = error.diagonal(dim1=1, dim2=2)[:, 1:].clamp_min(0).sqrt()*255
    levels = torch.linspace(0, 2., 13, dtype=error.dtype)
    weights = torch.cartesian_prod(levels, .75*levels, levels)
    best = -1.
    for cut in [.45, .65, .85, 1.05, 1.25, 1.45]:
        model.water_cut.fill_(cut)
        g = model.gate(scores).double()
        def delta(m):
            a = 2*g[:, None]*m[:, 0, 1:]
            b = g[:, None, None].square()*m[:, 1:, 1:]
            return a @ weights.T+torch.einsum('ki,nij,kj->nk', weights, b, weights)
        diff = delta(error)
        dp = -10*(1+diff/original[:, None]).clamp_min(1.e-9).log10().mean(0)
        dm = 65025*diff.mean(0)
        ds = delta(texture).mean(0)
        ok = (dp >= -.018) & (dm <= .85) & (ds <= .00031)
        # Reward visible recovery at higher estimated depths while limiting
        # its cost across the whole validation set.
        importance = (.12+.88*torch.sigmoid(5*(scores-.55))).double()
        utility = torch.log1p(weights*((importance*g)[:, None]*size).mean(0))
        utility = utility @ error.new_tensor([.42,.18,.40])
        i = int(utility.masked_fill(~ok, -torch.inf).argmax())
        if utility[i] > best:
            best = float(utility[i])
            model.gradient_mix.copy_(weights[i])
            row = dict(n=len(scores), cut=cut, weights=weights[i].tolist(), mean_gate=float(g.mean()),
                       before_clipping=True, delta_psnr=float(dp[i]), delta_mse=float(dm[i]),
                       structure_cost=float(ds[i]))
    model.water_cut.fill_(row['cut'])
    return row


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'veil_path'
    out.mkdir(exist_ok=True)
    net = VeilPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'flow_prior/best.pt')
        net.load_state_dict(dict(net.state_dict(), **parent['net']))
        scores, info = net.learn_axis(root)
        print(root.name, 'axis', info, flush=True)
        write(dict(domain=root.name, seed=SEED, parent='flow_prior', **info), out/'config.json')
        stats = moments(root, net.fields, out)
        if stats is None:
            return
        row = select(net, stats, scores)
        print(root.name, 'selected', row, flush=True)
        write(row, out/'validation.json')
        save(dict(net=net.state_dict(), step=row['n']), out/'best.pt')
    state = load(out/'best.pt')
    net.load_state_dict(state['net'])
    test = dict(step=state['step'], **measure(net, load(root/'test.pt')['images']))
    print(root.name, 'test', test, flush=True)
    write(test, out/'test.json')


if __name__ == '__main__':
    with open(ROOT/'train_veil.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [ROOT/d for d in sys.argv[1:] if not (ROOT/d/'veil_path/test.json').exists()]
        while pending and not (ROOT/'STOP').exists():
            for root in pending.copy():
                if (ROOT/'STOP').exists():
                    break
                if (root/'flow_prior/test.json').exists():
                    run(root)
                    pending.remove(root)
            if pending:
                time.sleep(30)
