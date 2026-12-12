"""Train raw-image palette regression and select a global interpolation on validation."""
import argparse
import fcntl
import math
import subprocess
import sys
import time
import torch
from fit import SEED, load, setup, write, measure
from palette import PALETTES, Palette, describe
from pairs import ROOT, save


@torch.no_grad()
def cache(root, split):
    path = root/(split+'_palette.pt')
    if not path.exists():
        rows = []
        for batch in load(root/(split+'.pt'))['images'].split(16):
            x, y = batch.float().div_(255).unbind(1)
            spread, mu = torch.std_mean(y, dim=(2, 3), unbiased=False)
            rows.append((describe(x), mu, spread))
        save(tuple(torch.cat(col) for col in zip(*rows)), path)
    return load(path)


def error(net, data):
    f, mu, std = data
    a, b = net(f)
    d = ((a-mu).square()+(b-std).square()).mean(1)
    return (d/.004+.8*(d/.004+.05).log()).mean()


def train(root):
    out = root/'palette_fit'
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        return load(out/'best.pt')
    data, val = [cache(root, s) for s in ('train', 'val')]
    net = Palette()
    net.center.copy_(data[0].mean(0))
    net.scale.copy_(data[0].std(0).clamp_min(.005))
    opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.015)
    steps, best, start = 4200, math.inf, time.time()
    for i in range(1, steps+1):
        idx = torch.randint(len(data[0]), (64,))
        opt.zero_grad(set_to_none=True)
        loss = error(net.train(), [v[idx] for v in data])
        opt.param_groups[0]['lr'] = .002*(.52+.48*math.cos(math.pi*i/steps))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if i % 100 == 0 or i == 1:
            with torch.no_grad():
                score = float(error(net.eval(), val))
                row = dict(step=i, steps=steps, device='cpu', seconds=time.time()-start,
                           loss=float(loss), val_loss=score)
                if score < best:
                    best = score
                    save(dict(net=net.state_dict(), step=i, score=best), out/'best.pt')
                print('palette', row, flush=True)
                write(row, out/'progress.json')
    write(dict(seed=SEED, best=best, steps=steps), out/'complete.json')
    return load(out/'best.pt')


@torch.no_grad()
def select(model, root, shared=None):
    # Exact pre-clipping error from centered cross moments for each global blend.
    f, my, sy = cache(root, 'val')
    p = model.palette
    estimate = p(f)
    rows = [] if shared is None else shared
    if not rows:
        for batch in load(root/'val.pt')['images'].split(4):
            x, y = batch.float().div_(255).unbind(1)
            s = model.base(x).clamp(0, 1)
            std, mu = torch.std_mean(s, dim=(2, 3), unbiased=False)
            cross = ((s-mu[:, :, None, None])*y).mean((2, 3))
            rows.append((mu, std, cross))
    mu, std, cross = [torch.cat(col) for col in zip(*rows)]
    scores = []
    for u in (0., .15, .3, .45, .6, .8, 1.):
        for v in (0., .15, .3, .45, .6, .8, 1.):
            p.blend.copy_(torch.tensor([u, v]))
            shift, gain = p.correction(estimate, mu, std)
            dc = (mu+shift-my).square()
            mse = (dc+(gain*std).square()+sy.square()-2*gain*cross).mean(1).clamp_min(1.e-9)
            score = -10*mse.log10().mean()-.004*65025*mse.mean()
            scores.append(dict(score=float(score), mean_mix=u, std_mix=v,
                               mse=float(65025*mse.mean()), offset_mse=float(65025*dc.mean())))
    best = max(scores, key=lambda r: r['score'])
    p.blend.copy_(torch.tensor([best['mean_mix'], best['std_mix']]))
    return dict(original=scores[0], selected=best)


def apply(root, mode, state):
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    source = {'palette': 'joint', 'palette_rgb': 'student', 'palette_rank': 'anchor_rank'}[mode]
    model = PALETTES[mode]().eval().to(memory_format=torch.channels_last)
    parent = load(root/source/'best.pt')
    model.base.load_state_dict(parent['net'])
    model.palette.load_state_dict(state['net'])
    validation = select(model, root)
    print(mode, 'validation', validation, flush=True)
    write(validation, out/'validation.json')
    write(dict(seed=SEED, domain=root.name, mode=mode, parent=source, parent_step=parent['step'],
               selected_step=state['step'], val_loss=state['score']), out/'config.json')
    if validation['selected'] == validation['original']:
        print(mode, 'no gain on validation, do not duplicate parent test', flush=True)
        write(validation, out/'inactive.json')
        return
    save(dict(net=model.state_dict(), step=state['step']), out/'best.pt')
    write(load_progress(root), out/'progress.json')
    result = dict(step=state['step'], **measure(model, load(root/'test.pt')['images']))
    print(mode, 'test', result, flush=True)
    write(result, out/'test.json')


def load_progress(root):
    import json
    return json.loads((root/'palette_fit/progress.json').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('modes', nargs='+', choices=list(PALETTES))
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    setup()
    torch.set_num_threads(2)
    root = ROOT/args.domain
    with open(root/'palette.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = train(root)
        for mode in args.modes:
            if (root/mode/'inactive.json').exists():
                continue
            apply(root, mode, state)
            if args.score and (root/mode/'test.json').exists():
                if args.domain == 'UIEB':
                    subprocess.run([sys.executable, '-u', 'efficiency.py', mode], check=True)
                subprocess.run([sys.executable, '-u', 'quality.py', mode], check=True)
