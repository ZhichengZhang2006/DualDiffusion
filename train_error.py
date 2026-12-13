"""Learn a second conditional diffusion in the measured residual space."""
import fcntl
import math
import sys
import time

import torch
from torch.nn import functional as F

from error_diffusion import ErrorDiffusion, signals
from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from render_pairs import CHUNK
from scene_clip import regions
from spectral_detail import context

STEPS = 3600


@torch.no_grad()
def data(root, split, net):
    path = root/'error_diffusion'/(split+'.pt')
    if path.exists():
        return load(path)
    src = load(root/'scene_fit'/(split+'.pt'))
    raw = src['patches']
    scene = context(net, src['desc'], raw)
    results = []
    for start in range(0, len(raw), CHUNK):
        values = load(root/'pyramid_pairs'/split/f'{start:06}.pt')
        results.extend(regions(batch.float()) for batch in values.split(8))
    enhanced = torch.cat(results)
    target = src['target']-(enhanced[:, :, :3]/3+.45)
    items = signals(raw, enhanced), scene, target
    save(items, path)
    return items


def error(t, shift, spatial):
    dc = t.mean(1, keepdim=True)
    bias = (shift-dc).square().mean((1, 2))
    local = (spatial-t+dc).square().mean((1, 2))
    return (bias+local)/.0016


@torch.no_grad()
def select(root, net, val):
    # Compute the exact held-out inner products before final clipping.
    mu, local = net.error(val[0], val[1])
    pairs = load(root/'val.pt')['images']
    pieces = []
    for start in range(0, len(pairs), CHUNK):
        restored = load(root/'pyramid_pairs/val'/f'{start:06}.pt')
        for k in range(0, len(restored), 6):
            base = restored[k:k+6].float()
            idx = slice(start+k, start+k+len(base))
            diff = base-pairs[idx, 1].float()/255
            bias = mu[idx].transpose(1, 2).unsqueeze(-1).expand_as(diff)
            field = F.interpolate(local[idx].transpose(1, 2).reshape(-1, 3, 8, 8),
                                  size=diff.shape[-2:], mode='bilinear', align_corners=False)
            z = torch.stack([diff, bias, field], 1).flatten(2)
            pieces.append((z @ z.transpose(1, 2))/z.size(2))
    gram = torch.cat(pieces).double()
    grid = torch.tensor([0., .10, .25, .40, .6, .8, 1.], dtype=torch.double)
    scales = torch.cartesian_prod(grid, grid)
    w = F.pad(scales, (1, 0), value=1.)
    energy = torch.einsum('ki,nij,kj->kn', w, gram, w).clamp_min(1.e-12)
    psnr = -10*energy.log10().mean(1)
    mse = 65025*energy.mean(1)
    utility = psnr-.006*mse
    chosen = int(utility.argmax())
    net.correction.copy_(scales[chosen])
    def item(i):
        return dict(weight=scales[i].tolist(), psnr=float(psnr[i]), mse=float(mse[i]))
    return dict(parent=item(0), selected_before_clip=item(chosen))


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'error_diffusion'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = ErrorDiffusion().eval()
    source = load(root/'pyramid_detail/best.pt')
    net.load_state_dict(dict(net.state_dict(), **source['net']))
    head = net.error
    write(dict(parent='pyramid_detail', parent_step=source['step'], domain=root.name,
               seed=SEED, steps=STEPS), out/'config.json')
    train, val = (data(root, split, net) for split in ('train', 'val'))
    opt = torch.optim.AdamW(head.parameters(), lr=.0015, weight_decay=.02)
    first, best = 0, math.inf
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        opt.load_state_dict(state['opt'])
        head.load_state_dict(state['head'])
        first, best = state['step'], state['best']
        torch.set_rng_state(state['rng'])
    print(root.name, 'training from', first, flush=True)
    for i in range(first+1, STEPS+1):
        batch = torch.randint(len(train[0]), (24,))
        a, b, t = (v[batch] for v in train)
        shift, spatial, velocity = head.train()(a, b, t)
        e = error(t, shift, spatial)
        loss = (.65*e+(e+.08).log()).mean()+.35*velocity
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = .0015*(.56+.44*math.cos(math.pi*i/STEPS))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i % 300 == 0:
            with torch.no_grad():
                err = error(val[2], *head.eval()(*val[:2]))
                value = float((.65*err+(err+.08).log()).mean())
            if value < best:
                best = value
                save(dict(head=head.state_dict(), step=i), out/'selected.pt')
            save(dict(head=head.state_dict(), opt=opt.state_dict(), step=i, best=best,
                      rng=torch.get_rng_state()), out/'last.pt')
            row = dict(device='cpu', step=i, steps=STEPS, score=value, best=best)
            write(row, out/'progress.json')
            print(root.name, row, flush=True)
            if (ROOT/'STOP').exists():
                return
    ck = load(out/'selected.pt')
    head.load_state_dict(ck['head'])
    head.eval()
    summary = select(root, net, val)
    print(root.name, 'validation', summary, flush=True)
    write(summary, out/'validation.json')
    save(dict(step=ck['step'], net=net.state_dict()), out/'best.pt')
    net.eval().to(memory_format=torch.channels_last)
    test = dict(step=ck['step'], **measure(net, load(root/'test.pt')['images']))
    write(test, out/'test.json')
    print(root.name, 'test', test, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_error.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'pyramid_pairs/val/complete.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(20)
