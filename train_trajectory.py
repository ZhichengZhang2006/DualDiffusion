"""Train a position-dependent correction on existing domain-specific paired windows."""
import fcntl
import math
import sys
import time

import torch
from fit import SEED, setup, write, measure, load
from paired_refine import errors
from pairs import ROOT, save
from render_pairs import CHUNK
from trajectory_patch import TrajectoryPatch, trajectory

STEPS = 3200


@torch.no_grad()
def dataset(root, split, net):
    windows = load(root/'paired_refine'/(split+'_windows.pt'))
    data = load(root/'scene_fit'/(split+'.pt'))
    n = 96 if split == 'train' else 48
    count = len(data['desc'])
    if len(windows[0]) != n*count:
        raise ValueError('Window layout differs from train_refine')
    path = trajectory(net.scene_head, data['desc'], data['patches'])
    # Replay train_refine.windows in the original chunk order. Each crop
    # starts at (i,j); the valid stem responses are centred at offsets 3..11.
    rng = torch.Generator().manual_seed(SEED)
    starts = []
    for k in range(0, count, CHUNK):
        i, j = torch.randint(242, (2, min(CHUNK, count-k), n), generator=rng)
        starts.append(torch.stack([j, i], -1).reshape(-1, 2))
    return windows, path, torch.cat(starts), n


def predict(head, data, idx):
    windows, path, starts, n = data
    a, y, scene = (v[idx] for v in windows)
    a = a.float().contiguous(memory_format=torch.channels_last)
    offsets = torch.arange(3, 12, dtype=a.dtype)+.5
    v, u = torch.meshgrid(offsets, offsets, indexing='ij')
    coords = (starts[idx, None, None]+torch.stack([u, v], -1))/128.-1
    edit = head(a, scene, path[idx//n], coords)
    return a[:, 3:, 5:10, 5:10], y.float()/255, edit


@torch.no_grad()
def select(head, data, amounts):
    mse, ssim = [], []
    for group in torch.arange(len(data[2])).split(128):
        base, ref, edit = predict(head, data, group)
        samples = [errors((base+a*edit).clamp(0, 1), ref) for a in amounts]
        m, s = zip(*samples)
        mse.append(torch.stack(m))
        ssim.append(torch.stack(s))
    ms = torch.cat(mse, 1).double().reshape(len(amounts), -1, data[3]).mean(2)
    scores = torch.cat(ssim, 1).double().mean(1)
    psnr = -10*ms.clamp_min(1.e-9).log10().mean(1)
    utility = scores-2*ms.mean(1)+.012*psnr
    k = int(utility.argmax())
    return dict(weight=amounts[k], utility=float(utility[k]), window_ssim=float(scores[k]),
                window_mse=float(ms[k].mean()*65025), grouped_psnr=float(psnr[k]))


def train(root):
    setup()
    torch.set_num_threads(2)
    out = root/'trajectory_patch'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = TrajectoryPatch().eval()
    parent = load(root/'paired_refine/best.pt')
    model.load_state_dict(dict(model.state_dict(), **parent['net']))
    head = model.patch.to(memory_format=torch.channels_last)
    write(dict(seed=SEED, parent='paired_refine', parent_step=parent['step'],
               domain=root.name, steps=STEPS), out/'config.json')
    opt = torch.optim.AdamW([{'params': head.region.parameters()},
                             {'params': [p for k,p in head.named_parameters()
                                         if not k.startswith('region.')]}], weight_decay=.005)
    first = 0
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        head.load_state_dict(ck['head'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'])
        first, best = ck['step'], ck['best']
    if first < STEPS:
        trainset, val = (dataset(root, s, model) for s in ('train', 'val'))
        if not first:
            initial = select(head.eval(), val, [float(model.amount.item())])
            best = initial['utility']
            save(dict(net=model.state_dict(), step=0), out/'best.pt')
            write(dict(step=0, **initial), out/'validation.json')
            print(root.name, 'parent', initial, flush=True)
        for step in range(first+1, STEPS+1):
            # Eight windows per image approximate the image-level log error.
            idx = torch.randint(len(trainset[1]), (12, 1))*96+torch.randint(96, (12, 8))
            base, ref, edit = predict(head.train(), trainset, idx.flatten())
            z = base+edit
            mse, ssim = errors(z, ref)
            photo = mse.reshape(12, 8).mean(1)
            loss = (.20*(z-ref).abs().mean()+2.5*photo.mean()+.28*(1-ssim.mean())
                    +.004*(photo+.00035).log().mean()+.03*edit.abs().mean())
            factor = .55+.45*math.cos(math.pi*step/STEPS)
            opt.param_groups[0]['lr'] = .0015*factor
            opt.param_groups[1]['lr'] = .00035*factor
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step % 400 == 0:
                row = select(head.eval(), val, [.35, .55, .75, .90, 1., 1.15])
                if row['utility'] > best:
                    best = row['utility']
                    model.amount.fill_(row['weight'])
                    save(dict(net=model.state_dict(), step=step), out/'best.pt')
                    write(dict(step=step, **row), out/'validation.json')
                save(dict(head=head.state_dict(), opt=opt.state_dict(), step=step,
                          best=best, rng=torch.get_rng_state()), out/'last.pt')
                progress = dict(step=step, steps=STEPS, device='cpu', best=best, **row)
                write(progress, out/'progress.json')
                print(root.name, progress, flush=True)
                if (ROOT/'STOP').exists():
                    return
        del trainset, val
    chosen = load(out/'best.pt')
    model.load_state_dict(chosen['net'])
    model.eval().to(memory_format=torch.channels_last)
    row = dict(step=chosen['step'], **measure(model, load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_trajectory.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'paired_refine/test.json').exists():
                    train(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
