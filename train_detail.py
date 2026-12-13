"""Learn high-frequency RGB mixing from paired training data on CPU."""
import fcntl
import math
import sys

import torch
from torch.nn import functional as F

from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from spectral_detail import OffsetDetail, SpectralDetail, context, inputs, moments, objective, split

STEPS = 4200


@torch.no_grad()
def cache(root, name, net):
    file = root/'detail_fit'/(name+'.pt')
    if file.exists():
        return load(file)
    data = load(root/(name+'.pt'))['images']
    scene = load(root/'scene_fit'/(name+'.pt'))
    codes = context(net, scene['desc'], scene['patches'])
    rng = torch.Generator().manual_seed(SEED)
    features, stats = [], []
    for block in data.split(8):
        x, y = block.float().div_(255).unbind(1)
        cov = moments(split(torch.cat([x, y], 1)))
        tokens = inputs(x, cov[..., :3, :3])
        # Retain one eighth of a training image's 1024 cells, sampled without replacement.
        n = 128 if name == 'train' else 1024
        index = torch.rand(len(x), tokens.size(1), generator=rng).argsort(1)[:, :n]
        rows = torch.arange(len(x))[:, None]
        features.append(tokens[rows, index])
        stats.append(cov[rows, index])
    result = torch.cat(features), codes, torch.cat(stats)
    save(result, file)
    return result


@torch.no_grad()
def validation(model, data):
    score = 0.
    for a, b, c in zip(*(v.split(8) for v in data)):
        score += len(a)*float(objective(model, a, b, c))
    return score/len(data[0])


def train(root, net, *, name='detail_fit', prepare=cache, head='texture'):
    out = root/name
    out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():
        return
    print(root.name, 'preparing textures', flush=True)
    data, val = (prepare(root, split_name, net) for split_name in ('train', 'val'))
    model = getattr(net, head)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
    first, best = 0, math.inf
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        model.load_state_dict(state['net'])
        opt.load_state_dict(state['opt'])
        torch.set_rng_state(state['rng'])
        first, best = state['step'], state['score']
    print(root.name, 'training', first, flush=True)
    for i in range(first+1, STEPS+1):
        idx = torch.randint(len(data[0]), (16,))
        opt.param_groups[0]['lr'] = .0015*(.55+.45*math.cos(math.pi*i/STEPS))
        opt.zero_grad(set_to_none=True)
        loss = objective(model.train(), *(v[idx] for v in data))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i % 300 == 0:
            score = validation(model.eval(), val)
            if score < best:
                best = score
                save(dict(step=i, score=best, net=model.state_dict()), out/'best.pt')
            save(dict(step=i, score=best, net=model.state_dict(), opt=opt.state_dict(),
                      rng=torch.get_rng_state()), out/'last.pt')
            record = dict(step=i, steps=STEPS, device='cpu', best=best, score=score)
            write(record, out/'progress.json')
            print(root.name, record, flush=True)
            if (ROOT/'STOP').exists():
                return
    write(dict(steps=STEPS, step=load(out/'best.pt')['step'], score=best, seed=SEED),
          out/'complete.json')


@torch.inference_mode()
def select(net, images, original=None, *, buffer='strength'):
    totals = []
    for batch in images.split(4):
        x, y = batch.float().div_(255).unbind(1)
        base, changes = net.bands(x)
        stack = torch.stack([base-y, *changes], 1)
        smooth = F.avg_pool2d(stack.flatten(0, 1), 5, 1, 2, count_include_pad=False)
        def inner(v):
            z = v.flatten(2)
            return (z @ z.transpose(1, 2))/z.size(-1)
        totals.append(torch.stack([inner(stack), inner(stack-smooth.reshape_as(stack))], 1))
    levels = torch.tensor([0., .05, .1, .2, .35, .5, .7, 1.])
    choices = torch.cartesian_prod(levels, levels, levels)
    w = F.pad(choices, (1, 0), value=1.)
    errors = torch.einsum('ki,ncij,kj->knc', w, torch.cat(totals), w).clamp_min(1.e-12)
    mse, detail = errors.unbind(2)
    psnr = -10*mse.log10().mean(1)
    gain = 10*(detail[0]/detail).log10().mean(1)
    score = psnr-.004*65025*mse.mean(1)+.35*gain
    idx = int(score.argmax())
    getattr(net, buffer).copy_(choices[idx])
    def row(j):
        return dict(strength=choices[j].tolist(), psnr=float(psnr[j]), mse=float(mse[j].mean()*65025),
                    detail_gain_db=float(gain[j]), score=float(score[j]))
    summary = dict(parent=row(0), selected_before_clip=row(idx))
    if original is not None:
        prior = int((choices-original).square().sum(1).argmin())
        summary['fixed_before_clip'] = row(prior)
    return summary


def tune_offsets(root):
    setup()
    torch.set_num_threads(2)
    out = root/'offset_fit'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    parent = load(root/'spectral_detail/best.pt')
    net = OffsetDetail().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(parent['net'])
    step = parent['step']
    write(dict(seed=SEED, mode=out.name, domain=root.name, parent='spectral_detail',
               parent_step=step), out/'config.json')
    write(dict(step=step, steps=step, device='cpu', source='spectral_detail'), out/'progress.json')
    if (out/'best.pt').exists() and (out/'validation.json').exists():
        net.load_state_dict(load(out/'best.pt')['net'])
    else:
        summary = select(net, load(root/'val.pt')['images'], net.strength.clone())
        print(root.name, 'offset validation', summary, flush=True)
        write(summary, out/'validation.json')
        save(dict(net=net.state_dict(), step=step), out/'best.pt')
    result = dict(step=step, **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'offset test', result, flush=True)


def main(root):
    setup()
    torch.set_num_threads(2)
    out = root/'spectral_detail'
    if (out/'test.json').exists():
        return
    parent = load(root/'region_diff/best.pt')
    net = SpectralDetail().eval()
    state = net.state_dict()
    state.update(parent['net'])
    net.load_state_dict(state)
    train(root, net)
    if (ROOT/'STOP').exists():
        return
    out.mkdir(exist_ok=True)
    head = load(root/'detail_fit/best.pt')
    net.texture.load_state_dict(head['net'])
    net.eval().to(memory_format=torch.channels_last)
    write(dict(seed=SEED, mode=out.name, domain=root.name, parent='region_diff',
               parent_step=parent['step'], steps=STEPS), out/'config.json')
    write(dict(step=STEPS, steps=STEPS, device='cpu'), out/'progress.json')
    summary = select(net, load(root/'val.pt')['images'])
    print(root.name, 'validation', summary, flush=True)
    write(summary, out/'validation.json')
    save(dict(net=net.state_dict(), step=head['step']), out/'best.pt')
    result = dict(step=head['step'], **measure(net, load(root/'test.pt')['images']))
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    tune = '--offset' in sys.argv
    for name in (s for s in sys.argv[1:] if s != '--offset'):
        if (ROOT/'STOP').exists():
            break
        with open(ROOT/name/('offset_fit.lock' if tune else 'detail_fit.lock'), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            (tune_offsets if tune else main)(ROOT/name)
