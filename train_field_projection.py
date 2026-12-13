"""Fit per-channel shift and contrast jointly from paired residual statistics."""
import fcntl
import sys

import torch

from fit import SEED, setup, load, write, measure
from pairs import ROOT, save
from project_field import FieldProjection
from train_bridge import average_shift
from train_gradient import fit


def blocks(root, split, net):
    for path in sorted((root/'bridge_fit').glob(split+'_*.pt')):
        h, clean, _, stats, mse = load(path)
        sd, avg = torch.std_mean(h.float(), dim=(2, 3), unbiased=False)
        cond = net.margin(torch.cat([avg, sd], 1))
        yield clean.float(), cond, stats, mse


@torch.no_grad()
def project(root, net):
    # Work in blocks to keep five-domain fitting independent of available RAM.
    total = torch.zeros(9, dtype=torch.double)
    second = torch.zeros_like(total)
    count = 0
    for clean, cond, _, _ in blocks(root, 'train', net):
        f = net.features_field(clean, cond)
        total += f.sum((0, 2, 3), dtype=torch.double)
        second += f.square().sum((0, 2, 3), dtype=torch.double)
        count += f.numel()//9
    mean = total/count
    net.feature_mean.copy_(mean.view(1, 9, 1, 1))
    net.feature_std.copy_((second/count-mean.square()).clamp_min(.0001).sqrt().view(1, 9, 1, 1))
    lhs = torch.zeros(3, 20, 20, dtype=torch.double)
    rhs = torch.zeros(3, 20, dtype=torch.double)
    # The four cached moments are mean(error), mean(error*detail),
    # mean(detail) and mean(detail^2). Include the shift/gain cross term.
    for clean, cond, stats, mse in blocks(root, 'train', net):
        x = average_shift(net.design(clean, cond))
        x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
        w = (120+1/(mse+.00035))[:, None, None]
        x = x.movedim(1, -1).reshape(-1, 10)
        def row(v):
            return v.reshape(-1, 1)
        unit = row(w.expand(-1, *clean.shape[2:]))
        for c in range(3):
            err, cross, detail, energy = (row(v[:, c]) for v in stats.chunk(4, 1))
            # Solve in normalized units, ds=.05*a and dg=.20*b.
            u = unit*x
            lhs[c, :10, :10] += .0025*(x.T @ u)
            off = .01*(x.T @ (u*detail))
            lhs[c, :10, 10:] += off
            lhs[c, 10:, :10] += off.T
            lhs[c, 10:, 10:] += .04*(x.T @ (u*energy))
            rhs[c, :10] -= .05*(err.T @ u).flatten()
            rhs[c, 10:] -= .20*(cross.T @ u).flatten()
    ridge = lhs.diagonal(dim1=1, dim2=2).mean(1)*.035
    coef = torch.linalg.solve(lhs+ridge[:, None, None]*torch.eye(20), rhs.unsqueeze(-1)).squeeze(-1)
    theta = torch.cat([coef[:, :10], .2*coef[:, 10:]], 0)
    net.bridge.weight.copy_(theta[:, :9, None, None])
    net.bridge.bias.copy_(theta[:, 9])
    # Choose the whole-field shrinkage on holdout pairs. Test images
    # are not used in any of the three estimation stages.
    levels = torch.linspace(0., 1., 11)
    values = []
    for clean, cond, stats, mse in blocks(root, 'val', net):
        ds, dg = net.bridge(net.design(clean, cond)).chunk(2, 1)
        ds = average_shift(.05*ds.clamp(-.5, .5))
        dg = average_shift(dg.clamp(-.18, .18))
        err, cross, detail, energy = stats.chunk(4, 1)
        linear = 2*(err*ds+cross*dg).mean((1, 2, 3))
        quad = (ds.square()+2*ds*dg*detail+dg.square()*energy).mean((1, 2, 3))
        change = linear[:, None]*levels+quad[:, None]*levels.square()
        dp = -10*(1+change/mse[:, None].clamp_min(1.e-8)).clamp_min(.001).log10()
        values.append(torch.stack([dp, change*65025], 2))
    dp, dm = torch.cat(values).double().mean(0).unbind(1)
    idx = int((dp-.005*dm).argmax())
    net.amount.copy_(levels[idx])
    return dict(cells=count, scale=float(net.amount), proxy_delta_psnr=float(dp[idx]),
                proxy_delta_mse=float(dm[idx]))


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'field_projection'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = FieldProjection().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        if not (out/'field.pt').exists():
            # The cached moments refer to response_path, so retain its exact
            # solver and recompute statistics from the same training split.
            parent = load(root/'response_path/best.pt')
            net.load_state_dict(dict(net.state_dict(), **parent['net']))
            details = project(root, net)
            print(root.name, 'projection', details, flush=True)
            net.reference.copy_(load(root/'gradient_path/best.pt')['net']['reference'])
            info = net.learn_prior(root)
            write(dict(seed=SEED, domain=root.name, parent='response_path',
                       references='gradient_path', **details, **info), out/'config.json')
            save(net.state_dict(), out/'field.pt')
        else:
            net.load_state_dict(load(out/'field.pt'))
        row = fit(root, net, out, joint=True)
        if row is None:
            return
        print(root.name, 'selected', row, flush=True)
        write(row, out/'validation.json')
        save(dict(net=net.state_dict(), step=row['n']), out/'best.pt')
    chosen = load(out/'best.pt')
    net.load_state_dict(chosen['net'])
    result = dict(step=chosen['step'], **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_field_projection.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for domain in sys.argv[1:]:
            if (ROOT/'STOP').exists():
                break
            run(ROOT/domain)
