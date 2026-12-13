"""Fit the worst-decile risk from the ungated validation fields of VeilPath."""
import fcntl
import math
import sys
import time

import torch
from fit import SEED, load, measure, setup, write
from pairs import ROOT, save
from tail_path import TailPath


@torch.no_grad()
def fit(net, root):
    val = load(root/'scene_fit/val.pt')
    scores = torch.cat([net.severity(d, p) for d, p in
                        zip(val['desc'].split(64), val['patches'].split(64))])
    folder = root/'veil_path'
    stats = torch.cat([load(folder/f'val_{i:06}.pt') for i in range(0, len(scores), 48)])
    err, local = stats.double().unbind(1)
    size = err.diagonal(dim1=1, dim2=2)[:, 1:].clamp_min(0).sqrt()*255
    base = err[:, 0, 0].clamp_min(1.e-10)
    levels = torch.linspace(0, 1, 9, dtype=err.dtype)
    weights = torch.cartesian_prod(2.5*levels, 1.5*levels, 2.*levels)
    # Precompute the costs of the three fields before applying a scalar gate.
    def terms(m):
        return 2*m[:, 0, 1:] @ weights.T, torch.einsum('ki,nij,kj->nk', weights, m[:, 1:, 1:], weights)
    l1, q1 = terms(err)
    l2, q2 = terms(local)
    count = math.ceil(.1*len(scores))
    best = -1.
    for slope in [8., 14., 22.]:
        for cut in [.5, .65, .8, .95, 1.10, 1.25, 1.40]:
            g = torch.sigmoid(slope*(scores-cut)).double()[:, None]
            diff = g*(l1+g*q1)
            dp = -10*(1+diff/base[:, None]).clamp_min(1.e-9).log10()
            downside = (-dp).clamp_min(0)
            tail = downside.topk(count, dim=0).values.mean(0)
            dm = 65025*diff.mean(0)
            penalty = (g*(l2+g*q2)).clamp_min(0).mean(0)
            ok = (tail <= .145) & (downside.mean(0) <= .016) & (dm <= .85) & (penalty <= .00026)
            # Include recovery on more degraded paths, beyond the calibration
            # set, so the gate is not optimized solely for common scenes.
            deep = torch.sigmoid(slope*(scores+1.-cut)).double()[:, None]
            strength = (size*(.75*g+.25*deep)).mean(0)
            utility = torch.log1p(strength*weights) @ err.new_tensor([.47,.18,.35])
            i = int(utility.masked_fill(~ok, -torch.inf).argmax())
            if utility[i] > best:
                best = float(utility[i])
                net.sharpness.fill_(slope)
                net.water_cut.fill_(cut)
                net.gradient_mix.copy_(weights[i])
                result = dict(n=len(scores), before_clipping=True, cut=cut, slope=slope,
                              weights=weights[i].tolist(), mean_gate=float(g.mean()),
                              delta_psnr=float(dp[:, i].mean()), delta_mse=float(dm[i]),
                              mean_loss=float(downside[:, i].mean()), tail_loss=float(tail[i]),
                              structure_cost=float(penalty[i]))
    return result


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'tail_path'
    out.mkdir(exist_ok=True)
    net = TailPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'veil_path/best.pt')
        net.load_state_dict(dict(net.state_dict(), **parent['net']))
        write(dict(seed=SEED, domain=root.name, parent='veil_path'), out/'config.json')
        row = fit(net, root)
        print(root.name, 'selected', row, flush=True)
        write(row, out/'validation.json')
        write(dict(device='cpu', step=row['n'], steps=row['n']), out/'progress.json')
        save(dict(net=net.state_dict(), step=row['n']), out/'best.pt')
    state = load(out/'best.pt')
    net.load_state_dict(state['net'])
    test = dict(step=state['step'], **measure(net, load(root/'test.pt')['images']))
    print(root.name, 'test', test, flush=True)
    write(test, out/'test.json')


if __name__ == '__main__':
    with open(ROOT/'train_tail.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [ROOT/d for d in sys.argv[1:] if not (ROOT/d/'tail_path/test.json').exists()]
        while pending and not (ROOT/'STOP').exists():
            for root in pending.copy():
                if (ROOT/'STOP').exists():
                    break
                if (root/'veil_path/test.json').exists():
                    run(root)
                    pending.remove(root)
            if pending:
                time.sleep(30)
