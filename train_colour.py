"""Train matched colour heads without repeated full-resolution RGB inference."""
import argparse
import fcntl
import math
import subprocess
import sys
import time

import torch
from torch.nn import functional as F

from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from colour import ColourStudent, encode


def proxy(data, idx, edit):
    # Exact for an unclipped block-constant edit. Inference uses bilinear blending.
    err = data['residual'][idx]
    gain = (edit*(2*err-edit)).mean((1, 2, 3))
    return (data['mse'][idx]-gain).clamp_min(1.e-8)


def train(domain, mode):
    setup()
    torch.set_num_threads(2)
    root = ROOT/domain
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = ColourStudent().eval().to(memory_format=torch.channels_last)
    original = load(root/'student/best.pt')
    model.rgb.load_state_dict(original['net'])
    model.rgb.requires_grad_(False)
    head = model.colour.train()
    trainset, val = [load(root/(split+'_colour.pt')) for split in ('train', 'val')]
    assert trainset['step'] == val['step'] == original['step']
    n = len(trainset['features'])
    draws = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n, generator=draws)
    aux, main = perm[:n//5], perm[n//5:]
    transfer = mode == 'colour'
    if transfer:
        local = load(root/'local.pt')
        assert torch.equal(aux, local['index'])
        kd = F.avg_pool2d(local['target'].float(), 16) - trainset['base'][aux]
        mask = local['mask'].float()
        conf = local['confidence'].view(-1, 1, 1, 1)
        del local
    steps, half, lr = 1500, 8, .002
    cfg = dict(mode=mode, domain=domain, steps=steps, batch=2*half, seed=SEED, lr=lr,
               frozen_step=original['step'], trained=sum(p.numel() for p in head.parameters()))
    print(cfg, flush=True)
    write(cfg, out/'config.json')
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=.001)
    best = -math.inf
    start = time.time()
    for i in range(1, steps+1):
        j = torch.randint(len(aux), (half,), generator=draws)
        idx = torch.cat([main[torch.randint(len(main), (half,), generator=draws)], aux[j]])
        x = trainset['features'][idx].contiguous(memory_format=torch.channels_last)
        edit, prob, code = head(x)
        mse = proxy(trainset, idx, edit)
        loss = (mse/.006+.55*torch.log(mse/.006)).mean()
        loss = loss + 2*F.l1_loss(edit, trainset['residual'][idx])
        if transfer:
            support = mask[j]
            weight = support*conf[j]
            dist = (edit[half:]-kd[j]).abs().mean(1, keepdim=True)
            loss = loss + 5*(dist*weight).sum()/support.sum().clamp_min(1)
            loss = loss + .025*F.binary_cross_entropy(prob[half:], support, weight=1+4*support)
            loss = loss + .02*F.mse_loss(code, trainset['semantic'][idx])
        opt.param_groups[0]['lr'] = lr*(.55+.45*math.cos(math.pi*i/steps))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if i == 1 or i % 100 == 0:
            with torch.no_grad():
                delta = head(val['features'])[0]
                err = proxy(val, slice(None), delta)
                psnr = float(-10*err.log10().mean())
                m = float(err.mean()*65025)
                score = psnr-.004*m
                if score > best:
                    best = score
                    save(dict(net=model.state_dict(), step=i), out/'best.pt')
                    write(dict(step=i, proxy_psnr=psnr, proxy_mse=m), out/'validation.json')
                row = dict(step=i, steps=steps, seconds=time.time()-start, device='cpu',
                           loss=float(loss), proxy_psnr=psnr, proxy_mse=m)
                print(mode, row, flush=True)
                write(row, out/'progress.json')
    chosen = load(out/'best.pt')
    model.load_state_dict(chosen['net'])
    result = dict(step=chosen['step'], **measure(model.eval(), load(root/'test.pt')['images']))
    print(mode, 'test', result, flush=True)
    write(result, out/'test.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('--mode', choices=['colour', 'colour_pair'])
    parser.add_argument('--score', action='store_true')
    args = parser.parse_args()
    root = ROOT/args.domain
    with open(root/'encode.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        encode(args.domain)
    for mode in ([args.mode] if args.mode else ['colour', 'colour_pair']):
        with open(root/(mode+'.lock'), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            train(args.domain, mode)
        if args.score:
            if args.domain == 'UIEB':
                subprocess.run([sys.executable, '-u', 'efficiency.py', mode], check=True)
            subprocess.run([sys.executable, '-u', 'quality.py', mode], check=True)
