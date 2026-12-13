"""Calibrate cross-channel diffusion votes against full validation images."""
import fcntl
import sys
import time

import torch
from torch.nn import functional as F

from anchors import smooth
from bounded_path import gram
from consensus_path import ConsensusPath
from fit import SEED, load, setup, write, measure
from pairs import ROOT, save


@torch.no_grad()
def collect(root, net, out):
    images = torch.load(str(root/'val.pt'), map_location='cpu', mmap=True)['images']
    blocks = []
    for start in range(0, len(images), 48):
        if (ROOT/'STOP').exists():
            return
        cache = out/f'val_{start:06}.pt'
        if not cache.exists():
            rows = []
            for batch in images[start:start+48].split(4):
                x, ref = batch.float().div_(255).unbind(1)
                base, parts = net.directions(x)
                fields = torch.stack([base-ref]+[v.expand_as(base) for v in parts], 1)
                local = fields-smooth(fields.flatten(0, 1), 5).reshape_as(fields)
                var = (smooth(ref.square(), 5)-smooth(ref, 5).square()).clamp_min(0)
                rows.append(torch.stack([gram(fields), gram(local/(2*var[:, None]+.0009).sqrt())], 1))
            save(torch.cat(rows), cache)
        block = load(cache)
        blocks.append(block)
        print(root.name, 'validation', start+len(block), 'of', len(images), flush=True)
        write(dict(device='cpu', step=start+len(block), steps=len(images)), out/'progress.json')
    return torch.cat(blocks).double().unbind(1)


def calibrate(net, error, structure):
    initial = error[:, 0, 0].clamp_min(1.e-10)

    def evaluate(candidates):
        w = F.pad(candidates, (1, 0), value=1.)
        def form(m):
            return torch.einsum('ki,nij,kj->kn', w, m, w)
        mse = form(error).clamp_min(1.e-10)
        dp = -10*(mse/initial).log10().mean(1)
        dm = (mse-initial).mean(1)*65025
        ds = (form(structure)-structure[:, 0, 0]).mean(1)
        return dp, dm, ds

    def row(w):
        p, m, s = evaluate(w[None])
        return dict(weights=w.tolist(), delta_psnr=float(p[0]), delta_mse=float(m[0]),
                    structure_cost=float(s[0]))

    # Stage one: select DC and local trust on actual decoded validation images.
    axis = torch.linspace(0, 1.25, 11, dtype=error.dtype)
    votes = torch.cartesian_prod(axis, axis)
    bare = F.pad(votes, (0, 3))
    dp, dm, ds = evaluate(bare)
    best = int((dp-.005*dm-20*ds-.003*votes.square().sum(1)).argmax())
    # Stage two: retain a smaller contrast budget relative to that solution.
    # The cross terms include interactions with both learned corrections.
    levels = torch.linspace(0, 1.5, 13, dtype=error.dtype)
    bands = torch.cartesian_prod(levels, levels, levels)
    choices = torch.cat([votes[best].expand(len(bands), -1), bands], 1)
    p, m, s = evaluate(choices)
    ok = (p >= dp[best]-.022) & (m <= dm[best]+1.5) & (s <= ds[best]+.00036)
    energy = error.diagonal(dim1=1, dim2=2)[:, 3:].sqrt().mean(0)*255
    utility = (torch.log1p(bands*energy)*error.new_tensor([.45, .32, .23])).sum(1)
    chosen = int(utility.masked_fill(~ok, -torch.inf).argmax())
    parent = torch.cat([net.trust, net.strengths]).double()
    net.trust.copy_(votes[best])
    net.strengths.copy_(bands[chosen])
    return dict(n=len(error), before_clipping=True, parent=row(parent), votes=row(bare[best]),
                selected=row(choices[chosen]), feasible=int(ok.sum()))


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'consensus_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = ConsensusPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'graph_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        train = model.fit_votes(root)
        config = dict(seed=SEED, domain=root.name, parent='graph_path',
                      parent_step=parent['step'], parameters=sum(p.numel() for p in model.parameters()),
                      **train)
        write(config, out/'config.json')
        print(root.name, config, flush=True)
        stats = collect(root, model, out)
        if stats is None:
            return
        result = calibrate(model, *stats)
        write(result, out/'validation.json')
        save(dict(net=model.state_dict(), step=len(stats[0])), out/'best.pt')
        print(root.name, 'selection', result, flush=True)
    ck = load(out/'best.pt')
    model.load_state_dict(ck['net'])
    row = dict(step=ck['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_consensus.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'graph_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
