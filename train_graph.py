"""Adapt the diffusion velocity to both paired supervision and residual error."""
import fcntl
import math
import sys
import time

import torch
from torch.nn import functional as F

from fit import SEED, load, setup, write, measure
from graph_path import GraphPath
from pairs import ROOT, save
from train_scene import objective

STEPS = 4800


@torch.no_grad()
def prepare(root, split, head):
    data = load(root/'scene_fit'/(split+'.pt'))
    # The same-domain mid-scale model rendered the paired splits only.
    # Reuse its reference-minus-output residual as a proxy for the portion
    # still missing after the initial diffusion correction.
    remaining = load(root/'error_diffusion'/(split+'.pt'))[2]
    desc, cells = data['desc'], data['patches']
    before = []
    for d, c in zip(desc.split(64), cells.split(64)):
        dc, spatial, _ = head(d, c)
        before.append(dc+spatial)
    return desc, cells, data['target'], torch.cat(before), remaining


def proxy(pred, before, remaining, mix):
    delta = pred-before
    dc = delta.mean(1, keepdim=True)
    shift = mix[0]*dc+mix[1]*(delta-dc)
    residual = remaining-shift
    error = residual.square().mean((1, 2))
    relative = (error+.00045).log()
    return error, relative


@torch.no_grad()
def evaluate(head, val, mix):
    rows = []
    for d, x, y, old, rem in zip(*(v.split(64) for v in val)):
        mu, spatial, _ = head(d, x)
        mse, logerr = proxy(mu+spatial, old, rem, mix)
        rows.append(torch.stack([mse.mean(), logerr.mean(), objective(mu, spatial, y)])*len(y))
    mse, logerr, paired = (sum(rows)/len(val[0])).tolist()
    return dict(score=180*mse+logerr+.12*paired, cell_mse=65025*mse, paired_loss=paired)


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'graph_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = GraphPath().eval()
    parent = load(root/'radiance_path/best.pt')
    net.load_state_dict(dict(net.state_dict(), **parent['net']))
    head = net.scene_head
    net.requires_grad_(False)
    fresh = list(head.embedding.parameters())+list(head.message.parameters())
    for p in fresh+list(head.velocity.parameters()):
        p.requires_grad_(True)
    config = dict(seed=SEED, domain=root.name, steps=STEPS, parent='radiance_path',
                  parent_step=parent['step'], mix=net.mix.tolist(),
                  parameters=sum(p.numel() for p in net.parameters()))
    write(config, out/'config.json')
    opt = torch.optim.AdamW([dict(params=fresh), dict(params=head.velocity.parameters())],
                            weight_decay=.001)
    first = 0
    # Always collect the original trajectory before loading a resume state.
    val = prepare(root, 'val', head)
    train = prepare(root, 'train', head)
    baseline = evaluate(head, val, net.mix)
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        head.load_state_dict(ck['head'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'])
        first, best = ck['step'], ck['best']
    else:
        best = baseline['score']
        save(dict(net=net.state_dict(), step=0), out/'best.pt')
        write(dict(step=0, parent=baseline, selected=baseline), out/'validation.json')
    print(root.name, 'start', first, config, baseline, flush=True)
    for i in range(first+1, STEPS+1):
        idx = torch.randint(len(train[0]), (32,))
        d, x, y, old, rem = (v[idx] for v in train)
        mu, spatial, _, velocity = head.train()(d, x, y)
        pred = mu+spatial
        mse, logerr = proxy(pred, old, rem, net.mix)
        fit = objective(mu, spatial, y)
        # Protect the pre-existing regional conditioning used by the patch decoder.
        drift = F.smooth_l1_loss((pred-old)/.04, torch.zeros_like(old))
        loss = (180*mse+logerr).mean()+.12*fit+.10*velocity+.04*drift
        ratio = .54+.46*math.cos(math.pi*i/STEPS)
        opt.param_groups[0]['lr'] = .0015*ratio
        opt.param_groups[1]['lr'] = .00025*ratio
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i % 200 == 0:
            result = evaluate(head.eval(), val, net.mix)
            if result['score'] < best:
                best = result['score']
                save(dict(net=net.state_dict(), step=i), out/'best.pt')
                write(dict(step=i, parent=baseline, selected=result), out/'validation.json')
            save(dict(head=head.state_dict(), step=i, opt=opt.state_dict(), best=best,
                      rng=torch.get_rng_state()), out/'last.pt')
            progress = dict(device='cpu', step=i, steps=STEPS, best=best, **result)
            write(progress, out/'progress.json')
            if i % 800 == 0:
                print(root.name, progress, flush=True)
            if (ROOT/'STOP').exists():
                return
    ck = load(out/'best.pt')
    net.load_state_dict(ck['net'])
    net.eval().to(memory_format=torch.channels_last)
    result = dict(step=ck['step'], **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_graph.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for d in pending.copy():
                root = ROOT/d
                if (root/'radiance_path/test.json').exists() and (root/'error_diffusion/val.pt').exists():
                    run(root)
                    pending.remove(d)
                    break
            else:
                time.sleep(30)
