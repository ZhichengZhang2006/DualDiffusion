"""Single-seed fitting, held-out selection, and full paired evaluation."""
import argparse
import copy
import json
import math
import time
import random

import numpy as np
import torch
from torch.nn import functional as F
from skimage.metrics import structural_similarity

from pairs import ROOT, save
from net import Student, Teacher

SEED = 42
STEPS = {'UIEB': 6500, 'LSUI': 14000, 'UFO': 8500, 'EUVP-d': 14000, 'EUVP-s': 9500}


def write(obj, path):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def setup():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.set_num_threads(3)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True


def load(path):
    return torch.load(path, map_location='cpu')


def loss_pair(z, y):
    e = z-y
    dx = e[:, :, :, 1:]-e[:, :, :, :-1]
    dy = e[:, :, 1:]-e[:, :, :-1]
    return (e.square()+1.e-6).sqrt().mean() + .1*(dx.abs().mean()+dy.abs().mean())


@torch.no_grad()
def measure(net, ds):
    rows = []
    for batch in ds.split(8):
        x, y = batch.cuda().float().div_(255).unbind(1)
        z = net(x).clamp(0, 1)
        mse = (z-y).square().mean((1, 2, 3))
        for err, ref, pred in zip(mse.tolist(), y.movedim(1, -1).cpu().numpy(),
                                  z.movedim(1, -1).cpu().numpy()):
            rows.append([-10*math.log10(max(err, 1.e-12)),
                         structural_similarity(ref, pred, channel_axis=2, data_range=1, win_size=5),
                         err*65025])
    p, s, m = np.mean(rows, axis=0)
    return dict(n=len(rows), hw=[256, 256], psnr=p, ssim=s, mse=m)


def fit(domain, mode):
    setup()
    base = ROOT/domain
    out = base/mode
    out.mkdir(parents=True, exist_ok=True)
    teacher = mode == 'teacher'
    start_stage = mode in ['teacher', 'student']
    marker = out/('complete.json' if teacher else 'test.json')
    if marker.exists():
        return
    steps = STEPS[domain] if start_stage else STEPS[domain]//3
    lr = .0002 if start_stage else .00005
    net = Teacher() if teacher else Student()
    if not start_stage:
        net.load_state_dict(load(base/'student/best.pt')['net'])
    net = net.cuda().train()
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.0001)
    data = load(base/'train.pt')
    images = data['images'].cuda()
    feats = data['clip'][:, 0].cuda()
    n = len(images)
    # Reserve an independent auxiliary subset before training the initial student.
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))
    aux, main = perm[:n//5].cuda(), perm[n//5:].cuda()
    if not teacher:
        val = load(base/'val.pt')['images']
    distill = not start_stage and mode != 'paired'
    if distill:
        cache = load(base/'targets.pt')
        if not torch.equal(cache['index'], aux.cpu()):
            raise ValueError('Auxiliary order changed')
        kd, weight = cache[mode]
        kd, weight = kd.cuda().float(), weight.cuda()
    log = dict(domain=domain, mode=mode, seed=SEED, steps=steps, batch=8, lr=lr,
               params=sum(p.numel() for p in net.parameters()), primary=len(main), auxiliary=len(aux))
    print(log, flush=True)
    write(log, out/'config.json')
    first, best = 0, -float('inf')
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        net.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        optim.load_state_dict(state['opt'])
        first, best = state['step'], state['best']
        torch.cuda.set_rng_state(state['rng'])
        torch.set_rng_state(state['cpu_rng'])
    begin = time.time()
    for i in range(first+1, steps+1):
        if start_stage:
            idx = main[torch.randint(len(main), (8,), device='cuda')]
        else:
            j = torch.randint(len(aux), (4,), device='cuda')
            idx = torch.cat([main[torch.randint(len(main), (4,), device='cuda')], aux[j]])
        batch = images[idx].float()/255.
        if distill:
            target = kd[j]
        aug = int(torch.randint(8, ()).item())
        def transform(v):
            if aug & 1:
                v = v.flip(-1)
            if aug & 2:
                v = v.flip(-2)
            if aug & 4:
                v = v.transpose(-1, -2)
            return v.contiguous()
        x, y = transform(batch).unbind(1)
        optim.param_groups[0]['lr'] = lr*(.55+.45*math.cos(math.pi*i/steps))
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if teacher:
                z, diffusion = net(x, y, feats[idx])
                loss = loss_pair(z, y) + .08*diffusion
            else:
                z = net(x)
                loss = loss_pair(z, y)
                if distill:
                    delta = (z[4:]-transform(target)).abs().mean((1, 2, 3))
                    loss = loss + .25*(delta*weight[j]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .02)
        if i == 1 or i % 100 == 0 or i == steps:
            row = dict(step=i, steps=steps, loss=float(loss), seconds=time.time()-begin)
            if teacher:
                row['diffusion'] = float(diffusion)
            print(row, flush=True)
            write(row, out/'progress.json')
        if i % 500 == 0 or i == steps:
            if not teacher:
                values = measure(ema, val)
                score = values['psnr'] + 60*values['ssim'] - .004*values['mse']
                print('validation', i, values, flush=True)
                if score > best:
                    best = score
                    save(dict(net=ema.state_dict(), step=i), out/'best.pt')
                    write(dict(step=i, **values), out/'validation.json')
            save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=optim.state_dict(),
                      step=i, best=best, rng=torch.cuda.get_rng_state(),
                      cpu_rng=torch.get_rng_state()), out/'last.pt')
    if teacher:
        save(dict(net=ema.state_dict(), step=steps), out/'final.pt')
        write(dict(step=steps, selection='final EMA'), marker)
    else:
        state = load(out/'best.pt')
        ema.load_state_dict(state['net'])
        result = dict(step=state['step'], **measure(ema, load(base/'test.pt')['images']))
        print('test', result, flush=True)
        write(result, marker)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain', choices=list(STEPS))
    parser.add_argument('mode')
    args = parser.parse_args()
    fit(args.domain, args.mode)
