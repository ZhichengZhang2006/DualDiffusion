"""Domain-wise feature distillation followed by full-image budget calibration."""
import fcntl
import math
import sys
import time

import torch
from torch import nn

from bounded_path import BoundedPath, calibrate
from fit import SEED, setup, load, write, measure
from lean_path import LeanPath, summary
from pairs import ROOT, save


STEPS = 3600
CHUNK = 160


def inputs(root, split, teacher):
    desc = load(root/(split+'_palette.pt'))[0]
    palette = teacher.palette
    desc = ((desc-palette.center)/palette.scale).clamp(-4, 4)
    data = torch.load(str(root/(split+'.pt')), map_location='cpu', mmap=True)
    rgb = data['images'][:, 0]
    parts = []
    for k in range(0, len(rgb), CHUNK):
        if (ROOT/'STOP').exists():
            return
        cache = root/'lean_path'/f'{split}_{k:06}.pt'
        if not cache.exists():
            batch = rgb[k:k+CHUNK]
            row = torch.cat([summary(teacher.base.rgb, (v.float()/255).contiguous(
                memory_format=torch.channels_last)) for v in batch.split(8)])
            save(row, cache)
            print(root.name, split, k+len(row), 'of', len(rgb), flush=True)
        parts.append(load(cache))
    return torch.cat(parts), desc


def distill(root, out, net, teacher):
    train = inputs(root, 'train', teacher)
    if train is None:
        return
    val = inputs(root, 'val', teacher)
    if val is None:
        return
    heads = nn.ModuleList([net.base.rgb.context, net.shared])
    rgb, shared = heads

    @torch.no_grad()
    def target(x, d):
        return torch.cat([teacher.base.rgb.context(x), teacher.palette.layers(d), teacher.scene(d)], 1)

    scale = target(*train).std(0).clamp_min(.02)
    val_y = target(*val)

    def loss(x, d, y):
        error = ((torch.cat([rgb(x), shared(d)], 1)-y)/scale).square()
        gain, bias, colour, palette, scene = error.split([80, 80, 12, 6, 96], 1)
        return (.10*gain.mean()+.10*bias.mean()+.25*colour.mean()
                +.35*palette.mean()+.20*scene.mean())

    opt = torch.optim.AdamW(heads.parameters(), lr=.0003, weight_decay=.0005)
    first = 0
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        heads.load_state_dict(ck['heads'])
        opt.load_state_dict(ck['opt'])
        torch.set_rng_state(ck['rng'])
        first, best = ck['step'], ck['best']
    else:
        rgb.initialize(teacher.base.rgb.context, train[0])
        shared.initialize(teacher, train[1])
        with torch.no_grad():
            best = float(loss(*val, val_y))
        save(dict(heads=heads.state_dict(), step=0, error=best), out/'chosen.pt')
        print(root.name, 'initial', best, flush=True)
    for step in range(first+1, STEPS+1):
        idx = torch.randint(len(train[0]), (2, 128))
        mix = (torch.rand(128, 1)-.45).clamp_min(0)
        x, d = (torch.lerp(v[idx[0]], v[idx[1]], mix) for v in train)
        opt.param_groups[0]['lr'] = .0003*(.52+.48*math.cos(math.pi*step/STEPS))
        opt.zero_grad(set_to_none=True)
        objective = loss(x, d, target(x, d))
        objective.backward()
        torch.nn.utils.clip_grad_norm_(heads.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 200 == 0:
            with torch.no_grad():
                error = float(loss(*val, val_y))
            if error < best:
                best = error
                save(dict(heads=heads.state_dict(), step=step, error=best), out/'chosen.pt')
            save(dict(heads=heads.state_dict(), opt=opt.state_dict(), step=step,
                      best=best, rng=torch.get_rng_state()), out/'last.pt')
            row = dict(step=step, steps=STEPS, device='cpu', error=error, best=best)
            write(row, out/'progress.json')
            if step % 1200 == 0:
                print(root.name, row, flush=True)
            if (ROOT/'STOP').exists():
                return
    selected = load(out/'chosen.pt')
    heads.load_state_dict(selected['heads'])
    return selected


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'lean_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = LeanPath().eval().to(memory_format=torch.channels_last)
    if not (out/'best.pt').exists():
        parent = load(root/'bounded_path/best.pt')
        teacher = BoundedPath().eval().requires_grad_(False).to(memory_format=torch.channels_last)
        teacher.load_state_dict(parent['net'])
        keep = {k:v for k,v in parent['net'].items()
                if not k.startswith(('base.rgb.context.', 'palette.layers.', 'scene.'))}
        model.load_state_dict(dict(model.state_dict(), **keep))
        write(dict(domain=root.name, seed=SEED, steps=STEPS, parent='bounded_path',
                   parent_step=parent['step'], parameters=sum(p.numel() for p in model.parameters())),
              out/'config.json')
        selected = distill(root, out, model, teacher)
        if selected is None:
            return
        stats = calibrate(model, load(root/'val.pt')['images'])
        write(dict(step=selected['step'], feature_loss=selected['error'], **stats), out/'validation.json')
        save(dict(net=model.state_dict(), step=selected['step']), out/'best.pt')
        print(root.name, 'validation', stats, flush=True)
    best = load(out/'best.pt')
    model.load_state_dict(best['net'])
    scores = dict(step=best['step'], **measure(model, load(root/'test.pt')['images']))
    write(scores, out/'test.json')
    print(root.name, 'test', scores, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_lean.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'bounded_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
