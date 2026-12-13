"""Fit the trajectory-conditioned decoder against errors left by the full model."""
import fcntl
import math
import sys
import time

import torch
from fit import SEED, load, setup, write, measure
from pairs import ROOT, save
from paired_refine import errors
from response_path import ResponsePath

STEPS = 4000
WINDOWS = 64


@torch.no_grad()
def sample(model, images, start):
    x, y = images.float().div_(255).unbind(1)
    captured = []
    handle = model.patch.register_forward_hook(
        lambda module, args, out: captured.append((*args, out)))
    try:
        prediction = model(x)
    finally:
        handle.remove()
    (pair, scene, path, edit), = captured
    # Top left of the 5x5 output. The patch input has five reflected pixels
    # on each side. Avoid the two replicated boundary positions of the FiLM map.
    rng = torch.Generator().manual_seed(SEED+start)
    i, j = torch.randint(2, 250, (2, len(x), WINDOWS), generator=rng)
    batch = torch.arange(len(x))[:, None]
    def crop(v, size):
        return v.unfold(2, size, 1).unfold(3, size, 1)[batch, :, i, j].contiguous()
    # Hold subsequent colour and contrast corrections fixed during fitting.
    # They are recomputed on the new decoder output in the final evaluation.
    offset = prediction-model.amount*edit
    loss = (prediction.clamp(0, 1)-y).square().mean((1, 2, 3))
    return (crop(pair, 15).half(), crop(offset, 5), crop(y, 5), crop(prediction, 5),
            torch.stack([j, i], -1), scene.clone(), path.clone(), loss)


def collect(root, split, model, out):
    source = torch.load(str(root/(split+'.pt')), map_location='cpu', mmap=True)
    images = source['images']
    blocks = []
    for k in range(0, len(images), 48):
        if (ROOT/'STOP').exists():
            return
        cache = out/f'{split}_{k:06}.pt'
        if not cache.exists():
            rows = [sample(model, v, k+4*h) for h, v in enumerate(images[k:k+48].split(4))]
            save(tuple(torch.cat(v) for v in zip(*rows)), cache)
            print(root.name, split, k+sum(len(v[0]) for v in rows), 'of', len(images), flush=True)
        blocks.append(load(cache))
    return tuple(torch.cat(v) for v in zip(*blocks))


def predict(model, data, ids, positions):
    frames = ids[:, None].expand_as(positions).flatten()
    sites = positions.flatten()
    pair, offset, ref, old, starts = (v[frames, sites] for v in data[:5])
    axis = torch.arange(-2, 7, dtype=torch.float32)+.5
    v, u = torch.meshgrid(axis, axis, indexing='ij')
    coords = (starts[:, None, None]+torch.stack([u, v], -1))/128.-1
    residual = model.patch(pair.float().contiguous(memory_format=torch.channels_last),
                           data[5][frames], data[6][frames], coords)
    out = offset+model.amount*residual
    mse, sim = errors(out.clamp(0, 1), ref)
    previous = (old.clamp(0, 1)-ref).square().mean((1, 2, 3))
    delta = (mse-previous).reshape_as(positions).mean(1)
    return out, old, ref, delta, sim


@torch.no_grad()
def evaluate(model, data):
    rows = []
    for ids in torch.arange(len(data[-1])).split(3):
        loc = torch.arange(WINDOWS).expand(len(ids), -1)
        _, _, _, delta, sim = predict(model, data, ids, loc)
        rows.append(torch.stack([delta, sim.reshape_as(loc).mean(1)], 1))
    change, ssim = torch.cat(rows).double().unbind(1)
    base = data[-1].double()
    # Estimate a first-order PSNR change with the actual per-image MSE.
    dp = -4.343*(change/(base+.0001)).mean()
    dm = change.mean()*65025
    merit = dp-.004*dm+35*ssim.mean()
    return dict(score=float(merit), estimated_delta_psnr=float(dp),
                estimated_delta_mse=float(dm), window_ssim=float(ssim.mean()))


def train(model, root, out):
    trainset = collect(root, 'train', model, out)
    if trainset is None:
        return
    val = collect(root, 'val', model, out)
    if val is None:
        return
    model.requires_grad_(False)
    head = model.patch.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=.0002, weight_decay=.002)
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        head.load_state_dict(state['head'])
        opt.load_state_dict(state['opt'])
        first, best = state['step'], state['best']
        torch.set_rng_state(state['rng'])
    else:
        initial = evaluate(model, val)
        first, best = 0, initial['score']
        save(dict(net=model.state_dict(), step=0), out/'best.pt')
        write(dict(step=0, **initial), out/'validation.json')
        print(root.name, 'parent', initial, flush=True)
    for step in range(first+1, STEPS+1):
        ids = torch.randint(len(trainset[-1]), (12,))
        locations = torch.randint(WINDOWS, (12, 8))
        head.train()
        result, old, ref, delta, sim = predict(model, trainset, ids, locations)
        # Weight the local MSE gradient by the error of the whole decoded
        # frame. Keep a linear term so difficult images still receive updates.
        weight = 2.5+.005/(trainset[-1][ids]+.00025)
        loss = ((delta*weight).mean()+.18*(result-ref).abs().mean()+.34*(1-sim.mean())
                +.025*(result-old).abs().mean())
        opt.param_groups[0]['lr'] = .0002*(.55+.45*math.cos(math.pi*step/STEPS))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 400 == 0:
            row = evaluate(model.eval(), val)
            if row['score'] > best:
                best = row['score']
                save(dict(net=model.state_dict(), step=step), out/'best.pt')
                write(dict(step=step, **row), out/'validation.json')
            save(dict(head=head.state_dict(), step=step, best=best,
                      opt=opt.state_dict(), rng=torch.get_rng_state()), out/'last.pt')
            progress = dict(device='cpu', step=step, steps=STEPS, best=best, **row)
            write(progress, out/'progress.json')
            print(root.name, progress, flush=True)
            if (ROOT/'STOP').exists():
                return
    return True


def run(root):
    setup()
    torch.set_num_threads(2)
    out = root/'decoded_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = ResponsePath().eval().to(memory_format=torch.channels_last)
    parent = load(root/'response_path/best.pt')
    model.load_state_dict(parent['net'])
    write(dict(seed=SEED, steps=STEPS, domain=root.name, parent='response_path',
               windows=WINDOWS, amount=float(model.amount.item())), out/'config.json')
    if not train(model, root, out):
        return
    ck = load(out/'best.pt')
    model.load_state_dict(ck['net'])
    row = dict(step=ck['step'], **measure(model.eval(), load(root/'test.pt')['images']))
    write(row, out/'test.json')
    print(root.name, 'test', row, flush=True)


if __name__ == '__main__':
    with open(ROOT/'train_decoded.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = list(sys.argv[1:])
        while pending and not (ROOT/'STOP').exists():
            for domain in pending.copy():
                if (ROOT/domain/'response_path/test.json').exists():
                    run(ROOT/domain)
                    pending.remove(domain)
                    break
            else:
                time.sleep(30)
