"""Fit residual windows using only training pairs of the current pyramid model."""
import fcntl
import math
import sys
import time

import torch
from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from paired_refine import PairedRefine, errors
from render_pairs import CHUNK
from spectral_detail import context

STEPS = 3200
WEIGHTS = (0., .15, .35, .55, .75, 1., 1.2)


@torch.no_grad()
def windows(root, split, net):
    folder = root/'pyramid_pairs'/split
    cache = root/'paired_refine'/(split+'_windows.pt')
    if cache.exists():
        return load(cache)
    n = 96 if split == 'train' else 48
    scene = load(root/'scene_fit'/(split+'.pt'))
    codes = context(net, scene['desc'], scene['patches'])
    images = load(root/(split+'.pt'))['images']
    rng = torch.Generator().manual_seed(SEED)
    pairs, goals = [], []
    for start in range(0, len(images), CHUNK):
        rendered = load(folder/f'{start:06}.pt')
        batch = images[start:start+len(rendered)]
        row = torch.arange(len(batch))[:, None]
        i, j = torch.randint(242, (2, len(batch), n), generator=rng)
        def take(x):
            return x.unfold(2, 15, 1).unfold(3, 15, 1)[row, :, i, j].flatten(0, 1)
        base = take(rendered)
        raw = take(batch[:, 0]).float().div_(255).half()
        goals.append(take(batch[:, 1])[:, :, 5:10, 5:10].contiguous())
        pairs.append(torch.cat([raw, base], 1))
    result = torch.cat(pairs), torch.cat(goals), codes.repeat_interleave(n, dim=0)
    save(result, cache)
    return result


@torch.no_grad()
def score(head, data):
    totals = torch.zeros(len(WEIGHTS), 2, dtype=torch.double)
    for a, y, scene in zip(*(v.split(256) for v in data)):
        a = a.float().contiguous(memory_format=torch.channels_last)
        delta = head(a, scene)
        base, ref = a[:, 3:, 5:10, 5:10], y.float()/255
        for j, w in enumerate(WEIGHTS):
            e, s = errors((base+w*delta).clamp(0, 1), ref)
            totals[j] += torch.stack([e.double().sum(), s.double().sum()])
    mse, ssim = (totals/len(data[0])).T
    utility = ssim-2*mse
    k = int(utility.argmax())
    def summary(i):
        return dict(weight=WEIGHTS[i], window_mse=float(mse[i]*65025),
                    window_ssim=float(ssim[i]), utility=float(utility[i]))
    return dict(parent=summary(0), selected=summary(k))


def train(root):
    out = root/'paired_refine'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    setup()
    torch.set_num_threads(2)
    net = PairedRefine().eval()
    parent = load(root/'pyramid_detail/best.pt')
    net.load_state_dict(dict(net.state_dict(), **parent['net']))
    head = net.patch.to(memory_format=torch.channels_last)
    write(dict(seed=SEED, parent='pyramid_detail', parent_step=parent['step'],
               steps=STEPS, domain=root.name), out/'config.json')
    train_data, val = (windows(root, s, net) for s in ('train', 'val'))
    opt = torch.optim.AdamW(head.parameters(), lr=.001)
    first, best = 0, -math.inf
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        opt.load_state_dict(ck['opt'])
        head.load_state_dict(ck['head'])
        first, best = ck['step'], ck['best']
        torch.set_rng_state(ck['rng'])
    print(root.name, 'training windows', len(train_data[0]), 'from', first, flush=True)
    for i in range(first+1, STEPS+1):
        idx = torch.randint(len(train_data[0]), (96,))
        a, y, scene = (v[idx] for v in train_data)
        pair = a.float().contiguous(memory_format=torch.channels_last)
        ref = y.float()/255
        base = pair[:, 3:, 5:10, 5:10]
        delta = head.train()(pair, scene)
        z = base+delta
        mse, ssim = errors(z, ref)
        loss = (.23*(z-ref).abs().mean()+3*mse.mean()+.24*(1-ssim.mean())
                +.04*delta.abs().mean())
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = .001*(.55+.45*math.cos(math.pi*i/STEPS))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i % 400 == 0:
            summary = score(head.eval(), val)
            result = summary['selected']
            if result['utility'] > best:
                best = result['utility']
                net.amount.fill_(result['weight'])
                save(dict(net=net.state_dict(), step=i), out/'best.pt')
                write(dict(step=i, **summary), out/'validation.json')
            save(dict(head=head.state_dict(), opt=opt.state_dict(), step=i, best=best,
                      rng=torch.get_rng_state()), out/'last.pt')
            progress = dict(step=i, steps=STEPS, device='cpu', best=best, **result)
            write(progress, out/'progress.json')
            print(root.name, progress, flush=True)
            if (ROOT/'STOP').exists():
                return
    del train_data, val
    chosen = load(out/'best.pt')
    net.load_state_dict(chosen['net'])
    net.eval().to(memory_format=torch.channels_last)
    test = dict(step=chosen['step'], **measure(net, load(root/'test.pt')['images']))
    write(test, out/'test.json')
    print(root.name, 'test', test, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_refine.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'pyramid_pairs/val/complete.json').exists():
                    train(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(20)
