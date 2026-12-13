"""Fit the gated multiscale correction to each completed tide checkpoint."""
import fcntl
import sys
import time

import torch
from current_path import CurrentPath
from fit import SEED, load, measure_final, setup, write
from image_features import shared_features
from pairs import ROOT, save
from train_gradient import moments


@torch.no_grad()
def select(net, stats, level):
    # Reuse each image's four-by-four Gram matrices across all gate locations.
    error, texture = stats.unbind(1)
    original = error[:, 0, 0].clamp_min(1.e-10)
    size = error.diagonal(dim1=1, dim2=2)[:, 1:].clamp_min(0).sqrt()*255
    v = torch.linspace(0., 1.5, 11, dtype=torch.double)
    weights = torch.cartesian_prod(v, v, v)
    best = -1.
    for cut in (.8, 1., 1.2, 1.4, 1.6, 1.8):
        net.transition.fill_(cut)
        gate = net.activation(level).double()
        def delta(m):
            a = 2*gate[:, None]*m[:, 0, 1:]
            b = gate[:, None, None].square()*m[:, 1:, 1:]
            return a @ weights.T+torch.einsum('ki,nij,kj->nk', weights, b, weights)
        diff = delta(error)
        dp = -10*(1+diff/original[:, None]).clamp_min(1.e-9).log10().mean(0)
        dm = 65025*diff.mean(0)
        ds = delta(texture).mean(0)
        ok = (dp >= -.012) & (dm <= .65) & (ds <= .00019)
        # Value corrections in atypical water without rewarding a gate that
        # has saturated for nearly every training-domain input.
        cost = (.08+.92*torch.sigmoid(6*(level-.95))).double()
        effect = (size*(cost*gate)[:, None]).mean(0)
        utility = torch.log1p(weights*effect) @ weights.new_tensor([.32,.46,.22])
        choice = int(utility.masked_fill(~ok, -torch.inf).argmax())
        if utility[choice] > best:
            best = float(utility[choice])
            net.gradient_mix.copy_(weights[choice])
            row = dict(n=len(level), cut=cut, mean_gate=float(gate.mean()),
                       weights=weights[choice].tolist(), before_clipping=True,
                       delta_psnr=float(dp[choice]), delta_mse=float(dm[choice]),
                       structure_cost=float(ds[choice]))
    net.transition.fill_(row['cut'])
    return row


@torch.no_grad()
def train(root):
    setup()
    torch.set_num_threads(2)
    out = root/'current_path'
    out.mkdir(exist_ok=True)
    net = CurrentPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'tide_path/best.pt')
        net.load_state_dict(dict(net.state_dict(), **parent['net']))
        cfg = dict(seed=SEED, domain=root.name, parent='tide_path', parent_step=parent['step'],
                   **net.learn_prior(root), **net.learn_clarity(root))
        write(cfg, out/'config.json')
        print(root.name, 'fit', cfg, flush=True)
        def directions(x):
            with shared_features():
                return net.fields(x)
        stats = moments(root, directions, out)
        if stats is None:
            return
        val = load(root/'scene_fit/val.pt')
        level = torch.cat([net.severity(a, b) for a, b in
                           zip(val['desc'].split(64), val['patches'].split(64))])
        row = select(net, stats, level)
        write(row, out/'validation.json')
        save(dict(net=net.state_dict(), step=row['n']), out/'best.pt')
        print(root.name, 'selected', row, flush=True)
    state = load(out/'best.pt')
    net.load_state_dict(state['net'])
    result = measure_final(net, load(root/'test.pt')['images'], out, state['step'])
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_current.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [ROOT/d for d in sys.argv[1:] if not (ROOT/d/'current_path/test.json').exists()]
        while pending and not (ROOT/'STOP').exists():
            for root in pending.copy():
                if (ROOT/'STOP').exists():
                    break
                if (root/'tide_path/test.json').exists():
                    train(root)
                    pending.remove(root)
            if pending:
                time.sleep(30)
