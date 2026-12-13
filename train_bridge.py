"""Adapt the native diffusion field using output errors, paired targets and CLIP."""
import fcntl
import math
import sys
import time
import torch
from torch import nn
from torch.nn import functional as F

from bridge_path import BridgePath
from fit import SEED, load, setup, write, measure
from pairs import ROOT, save

STEPS = 2400


def data(root, split):
    folder = root/'bridge_fit'
    parts = [load(p) for p in sorted(folder.glob(split+'_*.pt'))]
    h, old, target, moments, mse = (torch.cat(x) for x in zip(*parts))
    return h.contiguous(memory_format=torch.channels_last), old, target, moments, mse


def average_shift(x):
    # The cell average of bilinear upsampling by eight uses separable
    # coefficients [1/8, 3/4, 1/8], with the same edge replication.
    x = F.pad(x, (1, 1, 0, 0), mode='replicate')
    h = .125*(x[..., 2:]+x[..., :-2])+.75*x[..., 1:-1]
    h = F.pad(h, (0, 0, 1, 1), mode='replicate')
    return .125*(h[:, :, 2:]+h[:, :, :-2])+.75*h[:, :, 1:-1]


def loss_terms(model, batch, semantic=None):
    h, old, target, stats, mse = batch
    h = h.float().contiguous(memory_format=torch.channels_last)
    sd, avg = torch.std_mean(h, dim=(2, 3), unbiased=False)
    code = model.margin(torch.cat([avg, sd], 1))
    clean = model.rollout(h, code)
    shift, log_gain = clean.chunk(2, 1)
    prior, prior_gain = old.float().chunk(2, 1)
    ds = average_shift(.05*(shift.clamp(-3, 3)-prior.clamp(-3, 3)))
    dg = average_shift((.25*log_gain.clamp(-2, 2)).exp()-(.25*prior_gain.clamp(-2, 2)).exp())
    error, cross, detail, energy = stats.chunk(4, 1)
    # Quadratic error for a shift + gain change on each cell. This ignores
    # downstream nonlinear effects, which are restored during full inference.
    cost = ds.square()+2*ds*dg*detail+dg.square()*energy
    change = (cost+2*(error*ds+cross*dg)).mean((1, 2, 3))
    relative = ((mse+change).clamp_min(0)+.00035)/(mse+.00035)
    drift = cost.mean((1, 2, 3))
    proxy = (120*change+relative.log()+45*drift).mean()
    if semantic is None:
        return torch.stack([change, -10*relative.log10(), drift], 1)
    # Pair the deterministic inference trajectory with random-time v training.
    theta = torch.rand(len(h), 1, 1, 1)*math.pi/2
    a, b = theta.cos(), theta.sin()
    target = target.float()
    noise = torch.randn_like(target)
    v = model.predict(h, code, a*target+b*noise, a, b)
    velocity = F.smooth_l1_loss(v, a*noise-b*target)
    clip = F.smooth_l1_loss(code, semantic)
    return proxy+.04*velocity+.035*clip, velocity, clip


@torch.no_grad()
def evaluate(model, val):
    rows = [loss_terms(model.eval(), batch) for batch in zip(*(v.split(12) for v in val))]
    change, benefit, drift = torch.cat(rows).double().mean(0).tolist()
    return dict(score=benefit-.005*change*65025-.001*drift*65025,
                proxy_delta_psnr=benefit, proxy_delta_mse=change*65025, drift=drift*65025)


def train(root, out, model):
    trainset = data(root, 'train')
    val = data(root, 'val')
    labels = load(root/'bridge_fit/margins.pt')
    model.requires_grad_(False)
    # Keep the large RGB network and the first field features fixed. Update
    # both velocity calls through the same shared last block and output layer.
    parts = nn.ModuleList([model.bridge, model.margin, model.modulate,
                           model.velocity[-2], model.velocity[-1]])
    parts.requires_grad_(True)
    rates = [.002, .00015, .00015, .000045, .00012]
    opt = torch.optim.AdamW([dict(params=p.parameters(), lr=r)
                             for p, r in zip(parts, rates)], weight_decay=.003)
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        parts.load_state_dict(ck['parts'])
        opt.load_state_dict(ck['opt'])
        first, best = ck['step'], ck['best']
        torch.set_rng_state(ck['rng'])
    else:
        row = evaluate(model, val)
        first, best = 0, row['score']
        save(dict(net=model.state_dict(), step=0), out/'best.pt')
        write(dict(step=0, **row), out/'validation.json')
        print(root.name, 'initial', row, flush=True)
    print(root.name, 'start', first, 'trainable', sum(p.numel() for p in parts.parameters()), flush=True)
    for i in range(first+1, STEPS+1):
        idx = torch.randint(len(labels), (8,))
        batch = [v[idx] for v in trainset]
        parts.train()
        opt.zero_grad(set_to_none=True)
        loss, velocity, clip = loss_terms(model, batch, labels[idx])
        for group, peak in zip(opt.param_groups, rates):
            group['lr'] = peak*(.54+.46*math.cos(math.pi*i/STEPS))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parts.parameters(), .8, error_if_nonfinite=True)
        opt.step()
        if i % 200 == 0:
            row = evaluate(model, val)
            if row['score'] > best:
                best = row['score']
                save(dict(net=model.state_dict(), step=i), out/'best.pt')
                write(dict(step=i, **row), out/'validation.json')
            save(dict(parts=parts.state_dict(), step=i, best=best, opt=opt.state_dict(),
                      rng=torch.get_rng_state()), out/'last.pt')
            progress = dict(step=i, steps=STEPS, device='cpu', best=best,
                            velocity=float(velocity.detach()), clip=float(clip.detach()), **row)
            write(progress, out/'progress.json')
            print(root.name, progress, flush=True)
            if (ROOT/'STOP').exists():
                return
    return True


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'bridge_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    parent = load(root/'response_path/best.pt')
    model = BridgePath().eval().to(memory_format=torch.channels_last)
    model.load_state_dict(dict(model.state_dict(), **parent['net']))
    write(dict(parent='response_path', parent_step=parent['step'], source='bridge_fit',
               domain=root.name, steps=STEPS, seed=SEED), out/'config.json')
    if not train(root, out, model):
        return
    selected = load(out/'best.pt')
    model.load_state_dict(selected['net'])
    row = dict(step=selected['step'], **measure(model.eval(), load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_bridge.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'bridge_fit/complete.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(25)
