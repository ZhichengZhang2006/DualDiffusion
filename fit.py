"""Single-seed fitting, held-out selection, and full paired evaluation."""
import argparse
import copy
import json
import math
import time
import random
import fcntl
import tempfile
from pathlib import Path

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
def measure(net, ds, predictions=None):
    rows = []
    device = next(net.parameters()).device
    for batch in ds.split(8):
        x, y = batch.to(device).float().div_(255).unbind(1)
        z = net(x).clamp(0, 1)
        mse = (z-y).square().mean((1, 2, 3))
        rgb = z.movedim(1, -1).cpu().numpy()
        if predictions is not None:
            np.ascontiguousarray(rgb, dtype=np.float32).tofile(predictions)
        for err, ref, pred in zip(mse.tolist(), y.movedim(1, -1).cpu().numpy(), rgb):
            rows.append([-10*math.log10(max(err, 1.e-12)),
                         structural_similarity(ref, pred, channel_axis=2, data_range=1, win_size=5),
                         err*65025])
    p, s, m = np.mean(rows, axis=0)
    return dict(n=len(rows), hw=[256, 256], psnr=p, ssim=s, mse=m)


def measure_final(net, ds, folder, step):
    """Hand the very same EUVP predictions to the CPU quality worker."""
    if folder.parent.name not in ('EUVP-d', 'EUVP-s'):
        return dict(step=step, **measure(net, ds))
    # A unique file is published only through the final atomic test.json.
    # No validation, training, or other candidate consumes these predictions.
    with tempfile.NamedTemporaryFile(dir=folder, prefix='quality_', suffix='.f32',
                                     delete=False) as stream:
        scores = measure(net, ds, predictions=stream)
        name = Path(stream.name).name
    return dict(step=step, quality_cache=name, prediction_device=next(net.parameters()).device.type,
                **scores)


def fit(domain, mode, device='cuda'):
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
    gpu = device == 'cuda'
    if not gpu and teacher:
        raise ValueError('Initial diffusion teacher training requires CUDA')
    net = net.to(device).train()
    if not gpu:
        net.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optim = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.0001)
    data = load(base/'train.pt')
    images = data['images'].to(device)
    feats = data['clip'][:, 0].to(device)
    n = len(images)
    # Reserve an independent auxiliary subset before training the initial student.
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))
    aux, main = perm[:n//5].to(device), perm[n//5:].to(device)
    # Continuation arms use the same device-independent draws across restarts.
    if not start_stage:
        draws = torch.Generator().manual_seed(SEED)
        main_ids = torch.randint(len(main), (steps, 4), generator=draws).to(device)
        aux_ids = torch.randint(len(aux), (steps, 4), generator=draws).to(device)
        transforms = torch.randint(8, (steps,), generator=draws)
    if not teacher:
        val = load(base/'val.pt')['images']
    distill = not start_stage and mode != 'paired'
    local = mode in ('local', 'local_clip', 'feather')
    if distill:
        record = 'feather.pt' if mode == 'feather' else ('local.pt' if local else 'targets.pt')
        cache = load(base/record)
        if not torch.equal(cache['index'], aux.cpu()):
            raise ValueError('Auxiliary order changed')
        if local:
            kd = cache['target'].to(device).float()
            mask = cache['mask'].to(device).float()
            weight = cache['confidence'].to(device)
            if mode == 'local':
                weight = torch.full_like(weight, weight[mask.flatten(1).any(1)].mean().item())
        else:
            kd, weight = cache[mode]
            kd, weight = kd.to(device).float(), weight.to(device)
        del cache
    log = dict(domain=domain, mode=mode, seed=SEED, steps=steps, batch=8, lr=lr,
               params=sum(p.numel() for p in net.parameters()), primary=len(main), auxiliary=len(aux))
    print(log, flush=True)
    write(log, out/'config.json')
    first, best = 0, -float('inf')
    draw_cpu = not gpu and start_stage
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        net.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        optim.load_state_dict(state['opt'])
        first, best = state['step'], state['best']
        draw_cpu = state.get('draw_cpu', False)
        if start_stage and not gpu and not draw_cpu:
            raise ValueError('Resume CUDA-initialized runs on CUDA to preserve their random stream')
        if gpu and state['rng'] is not None:
            torch.cuda.set_rng_state(state['rng'])
        torch.set_rng_state(state['cpu_rng'])
    print('resume', first, device, flush=True)
    with open(out/'devices.jsonl', 'a') as fp:
        fp.write(json.dumps(dict(start=first, device=device, time=time.time()))+'\n')
    begin = time.time()
    for i in range(first+1, steps+1):
        if start_stage:
            draw = torch.randint(len(main), (8,), device='cpu' if draw_cpu else 'cuda')
            idx = main[draw.to(device)]
        else:
            j = aux_ids[i-1]
            idx = torch.cat([main[main_ids[i-1]], aux[j]])
        batch = images[idx].float()/255.
        if distill:
            target = kd[j]
        aug = int(torch.randint(8, ()).item()) if start_stage else int(transforms[i-1])
        def transform(v):
            if aug & 1:
                v = v.flip(-1)
            if aug & 2:
                v = v.flip(-2)
            if aug & 4:
                v = v.transpose(-1, -2)
            return v.contiguous()
        x, y = transform(batch).unbind(1)
        if not gpu:
            x = x.contiguous(memory_format=torch.channels_last)
            y = y.contiguous(memory_format=torch.channels_last)
        optim.param_groups[0]['lr'] = lr*(.55+.45*math.cos(math.pi*i/steps))
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=gpu):
            if teacher:
                z, diffusion = net(x, y, feats[idx])
                loss = loss_pair(z, y) + .08*diffusion
            else:
                z = net(x)
                loss = loss_pair(z, y)
                if distill:
                    distance = (z[4:]-transform(target)).abs()
                    if local:
                        cells = F.avg_pool2d(distance.mean(1, keepdim=True), 16, 16)
                        support = transform(mask[j])
                        # Normalize over accepted cells only. Images without
                        # evidence receive exactly zero distillation gradient.
                        delta = (cells*support).sum((1, 2, 3))/support.sum((1, 2, 3)).clamp_min(1)
                    else:
                        delta = distance.mean((1, 2, 3))
                    loss = loss + .25*(delta*weight[j]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .02)
        if i == first+1 or i % (100 if gpu else 25) == 0 or i == steps:
            row = dict(step=i, steps=steps, device=device, loss=float(loss), seconds=time.time()-begin)
            if teacher:
                row['diffusion'] = float(diffusion)
            print(row, flush=True)
            write(row, out/'progress.json')
        handoff = not gpu and (out/'gpu.request').exists() and i < steps
        if i % 500 == 0 or i == steps or handoff or (not gpu and i % 100 == 0):
            if not teacher and (i % 500 == 0 or i == steps):
                values = measure(ema, val)
                score = values['psnr'] + 60*values['ssim'] - .004*values['mse']
                print('validation', i, values, flush=True)
                if score > best:
                    best = score
                    save(dict(net=ema.state_dict(), step=i), out/'best.pt')
                    write(dict(step=i, **values), out/'validation.json')
            save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=optim.state_dict(),
                      step=i, best=best, rng=torch.cuda.get_rng_state() if gpu else None,
                      cpu_rng=torch.get_rng_state(), draw_cpu=draw_cpu), out/'last.pt')
            if handoff:
                print('handing off to GPU', i, flush=True)
                return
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
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    if args.cpu:
        base = ROOT/args.domain
        with open(base/(args.mode+'.lock'), 'a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            folder = base/args.mode
            folder.mkdir(exist_ok=True)
            active = folder/'cpu.active'
            active.touch()
            try:
                fit(args.domain, args.mode, 'cpu')
            finally:
                active.unlink(missing_ok=True)
    else:
        fit(args.domain, args.mode)
