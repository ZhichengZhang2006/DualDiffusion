"""Calibrate severity-dependent integration using the existing validation moments."""
import fcntl
import sys
import time

import torch
from fit import SEED, setup, load, write, measure
from pairs import ROOT, save
from selective_path import SelectivePath


@torch.no_grad()
def calibrate(net, root):
    source = load(root/'scene_fit/val.pt')
    groups = zip(source['desc'].split(64), source['patches'].split(64))
    evidence = torch.cat([net.evidence(d, p) for d, p in groups])
    folder = root/'gradient_path'
    grams = torch.cat([load(folder/f'val_{k:06}.pt') for k in range(0, len(evidence), 48)])
    err, local = grams.double().unbind(1)
    size = err.diagonal(dim1=1, dim2=2)[:, 1:].clamp_min(0).sqrt()*255
    net.gap_levels.copy_(torch.quantile(size.float(), torch.tensor([.45,.9]), dim=0))
    need = net.need(evidence, size.float()).double()
    levels = torch.linspace(0, 1.5, 13, dtype=err.dtype)
    axis = torch.cartesian_prod(levels, levels, levels)
    # Emphasize recall of supported gradients where degradation is pronounced.
    value = size*(.15+.85*torch.sigmoid(4*(need-.45)))
    base = err[:, 0, 0].clamp_min(1.e-10)
    best = -1.
    for cut in [.1, .3, .5, .7, .9, 1.1, 1.3]:
        gate = .08+.92*torch.sigmoid(5*(need-cut))
        def cost(m):
            a = 2*m[:, 0, 1:]*gate
            b = m[:, 1:, 1:]*gate[:, :, None]*gate[:, None, :]
            return a @ axis.T+torch.einsum('ni,kij,nj->kn', axis, b, axis)
        delta = cost(err)
        dp = -10*(1+delta/base[:, None]).clamp_min(1.e-9).log10().mean(0)
        dm = 65025*delta.mean(0)
        ds = cost(local).mean(0)
        ok = (dp >= -.03) & (dm <= 1.1) & (ds <= .0005)
        utility = torch.log1p((value*gate).mean(0)*axis) @ err.new_tensor([.38,.34,.28])
        i = int(utility.masked_fill(~ok, -torch.inf).argmax())
        if utility[i] > best:
            best = float(utility[i])
            net.cut.fill_(cut)
            net.gradient_mix.copy_(axis[i])
            selected = dict(cut=cut, peaks=axis[i].tolist(), average=(gate*axis[i]).mean(0).tolist(),
                            delta_psnr=float(dp[i]), delta_mse=float(dm[i]), structure_cost=float(ds[i]))
    return dict(n=len(evidence), before_clipping=True, **selected)


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'selective_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = SelectivePath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'gradient_path/best.pt')
        net.load_state_dict(dict(net.state_dict(), **parent['net']))
        write(dict(seed=SEED, parent='gradient_path', parent_step=parent['step'],
                   domain=root.name), out/'config.json')
        stats = calibrate(net, root)
        print(root.name, 'validation', stats, flush=True)
        write(stats, out/'validation.json')
        write(dict(device='cpu', step=stats['n'], steps=stats['n']), out/'progress.json')
        save(dict(net=net.state_dict(), step=stats['n']), out/'best.pt')
    state = load(out/'best.pt')
    net.load_state_dict(state['net'])
    row = dict(step=state['step'], **measure(net, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_selective.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'gradient_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
