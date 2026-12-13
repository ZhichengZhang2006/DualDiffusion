"""Validation blend from sufficient statistics, then independent RGB testing."""
import sys
import torch
from torch.nn import functional as F

from fit import load, measure, setup, write, SEED
from pairs import ROOT, save
from transport_clip import TransportClip


@torch.inference_mode()
def select(net, dataset):
    rows = []
    def power(v):
        return v.mean((1, 2, 3))
    for batch in dataset.split(4):
        x, y = batch.float().div_(255).unbind(1)
        base, dc, shape = net.parts(x)
        err = base-y
        # DC, coarse spatial and within-cell energies form an exact partition.
        total = power(err.square())
        bias = power(err.mean((2, 3), keepdim=True).square())
        low = power(F.avg_pool2d(err, 16).square())
        rows.append(torch.stack([total, bias, low-bias, total-low, power(dc.square()),
                                 power(err*dc), power(shape.square()), power(err*shape)], 1))
    total, bias, coarse, detail, aa, ab, cc, cd = torch.cat(rows).unbind(1)
    def metrics(e):
        psnr = float(-10*e.clamp_min(1.e-12).log10().mean())
        mse = float(65025*e.mean())
        return dict(psnr=psnr, mse=mse, score=psnr-.004*mse)
    # The two edits are orthogonal per image before clipping.
    options = (.05, .10, .20, .35, .50, .70)
    trials = [dict(shift=u, curve=v, **metrics(total+u*u*aa+2*u*ab+v*v*cc+2*v*cd))
              for u in options for v in options]
    best = max(trials, key=lambda value: value['score'])
    net.mix.copy_(torch.tensor([best['shift'], best['curve']]))
    energies = [float(v.mean()*65025) for v in (bias, coarse, detail)]
    return dict(parent=metrics(total), selected_before_clip=best,
                parent_mse_components=dict(channel_mean=energies[0], spatial=energies[1],
                                           detail=energies[2]))


def main(domain):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    out = root/'transport_clip'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    net = TransportClip().eval()
    parent = load(root/'scale_adapt/best.pt')
    ckpt = load(root/'transport_fit/best.pt')
    state = dict(parent['net'], mix=net.mix)
    state.update({'curve.'+key: value for key, value in ckpt['net'].items()})
    net.load_state_dict(state)
    net.to(memory_format=torch.channels_last)
    write(dict(seed=SEED, parent='scale_adapt', parent_step=parent['step'],
               domain=domain, mode='transport_clip'), out/'config.json')
    write(dict(step=4800, steps=4800, device='cpu'), out/'progress.json')
    val = select(net, load(root/'val.pt')['images'])
    print(domain, 'validation', val, flush=True)
    write(val, out/'validation.json')
    save(dict(step=ckpt['step'], net=net.state_dict()), out/'best.pt')
    result = dict(step=ckpt['step'], **measure(net, load(root/'test.pt')['images']))
    print(domain, 'test', result, flush=True)
    write(result, out/'test.json')


if __name__ == '__main__':
    main(sys.argv[1])
