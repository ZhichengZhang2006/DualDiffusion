"""Learn the response to degradation on paired validation images."""
import fcntl
import sys
import time

import torch

from fit import SEED, load, measure, setup, write
from pairs import ROOT, save
from response_path import ResponsePath


@torch.no_grad()
def calibrate(model, root):
    folder = root/'consensus_path'
    val = load(root/'scene_fit/val.pt')
    evidence = torch.cat([model.evidence(d, c)
                          for d, c in zip(val['desc'].split(64), val['patches'].split(64))])
    matrices = torch.cat([load(folder/f'val_{s:06}.pt') for s in range(0, len(evidence), 48)])
    err, shape = matrices.double().unbind(1)
    model.knots.copy_(torch.quantile(evidence, torch.tensor([.7, .95]), dim=0))
    z = model.normalized(evidence).double()
    n = len(z)
    base = torch.cat([torch.ones(1), model.trust]).double()
    def project(m):
        return (torch.einsum('i,nij,j->n', base, m[:, :3, :3], base),
                2*(base @ m[:, :3, 3:]), m[:, 3:, 3:])
    # The contrast response is a scalar per image. Precompute all
    # cross terms so no additional inference passes are needed.
    levels = torch.linspace(0, 2., 9, dtype=torch.double)
    weights = torch.cartesian_prod(levels, levels, levels)
    def costs(m):
        start, linear, quad = project(m)
        return start, linear @ weights.T, torch.einsum('ki,nij,kj->nk', weights, quad, weights)
    e, a, b = costs(err)
    _, c, d = costs(shape)
    e = e.clamp_min(1.e-10)
    # Give priority to low visibility and unusual scenes. Ensure that the
    # broad population still contributes to the objective.
    importance = .3+.7*torch.sigmoid(3*(z[:, 0]+z[:, 1]*.5-.7))
    energy = err.diagonal(dim1=1, dim2=2)[:, 3:].sqrt()*255
    benefit = torch.log1p(energy[:, None, :]*weights) @ e.new_tensor([.46, .32, .22])
    best = -1.
    for slope in [[.5,.3,.2], [.35,.55,.1], [.35,.15,.5], [.7,.15,.15], [.2,.65,.15]]:
        score = z @ e.new_tensor(slope)
        for t in [.15, .4, .65, .9, 1.15, 1.4]:
            g = torch.sigmoid(5*(score-t))[:, None]
            delta = g*(a+g*b)
            dp = -10*(1+delta/e[:, None]).clamp_min(1.e-9).log10().mean(0)
            dm = 65025*delta.mean(0)
            ds = (g*(c+g*d)).mean(0)
            ok = (dp >= -.036) & (dm <= 2.) & (ds <= .0005)
            value = (importance[:, None]*g*benefit).mean(0)
            k = int(value.masked_fill(~ok, -torch.inf).argmax())
            if value[k] > best:
                best = float(value[k])
                model.slope.copy_(e.new_tensor(slope))
                model.threshold.fill_(t)
                model.strengths.copy_(weights[k])
                result = dict(slope=slope, threshold=t, weights=weights[k].tolist(),
                              delta_psnr=float(dp[k]), delta_mse=float(dm[k]),
                              structure_cost=float(ds[k]), mean_response=float(g.mean()))
    return dict(n=n, candidates=len(weights)*30, before_clipping=True, **result)


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'response_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = ResponsePath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'consensus_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        write(dict(seed=SEED, domain=root.name, parent='consensus_path',
                   parent_step=parent['step']), out/'config.json')
        stats = calibrate(model, root)
        write(stats, out/'validation.json')
        print(root.name, stats, flush=True)
        n = stats['n']
        write(dict(step=n, steps=n, device='cpu'), out/'progress.json')
        save(dict(net=model.state_dict(), step=n), out/'best.pt')
    chosen = load(out/'best.pt')
    model.load_state_dict(chosen['net'])
    row = dict(step=chosen['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_response.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'consensus_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
