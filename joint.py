"""Full-image optimization with live correction acceptance and CLIP direction loss."""
import argparse
import copy
import math
import time

import clip
import torch
from torch.nn import functional as F

from bands import BandStudent
from fit import SEED, load, setup, write, measure, loss_pair
from pairs import CLIP, ROOT, clip_input, save


def structure_loss(z, y):
    stack = torch.cat([z, y, z*z, y*y, z*y], dim=1)
    a, b, aa, bb, ab = F.avg_pool2d(stack, 5, stride=2).chunk(5, 1)
    variance = (aa+bb-a*a-b*b).clamp_min(0)*(25/24)
    luminance = (2*a*b+.0001)/(a*a+b*b+.0001)
    correlation = (2*(ab-a*b)*(25/24)+.0009)/(variance+.0009)
    return 1-(luminance*correlation).mean()


def semantic_loss(encoder, z, pair):
    # Pass gradients only to the output image, never to CLIP.
    f = F.normalize(encoder.encode_image(clip_input(z)).float(), dim=1)
    x, y = pair.unbind(1)
    direction = F.normalize(y-x, dim=1, eps=.02)
    diff = f-y
    along = (diff*direction).sum(1, keepdim=True)
    orthogonal = diff-along*direction
    return (along.square()+.5*orthogonal.square().sum(1, keepdim=True)).mean()


def live_transfer(z, y, delta, support, confidence):
    # A correction can become stale. Compare on the current result, then
    # supervise only the portion of the residual aligned with that correction.
    def pool(v):
        return F.avg_pool2d(v.mean(1, keepdim=True), 16)
    with torch.no_grad():
        before = z.detach().clamp(0, 1)
        power = pool(delta.square())
        ratio = (pool((y-before)*delta)/(power+1.e-6)).clamp(0, 1)
        target = (before+F.interpolate(ratio, scale_factor=16)*delta).clamp(0, 1)
        gain = pool((before-y).abs()-(target-y).abs())
        weight = support*confidence*(gain/.002).clamp(0, 1)
    dist = pool((z-target).abs())
    return (dist*weight).sum() / support.sum().clamp_min(1), weight.mean()


def train(domain, steps, tone=False, field=False, grid=False, multiscale=False, edge=False):
    setup()
    root = ROOT/domain
    multiscale = multiscale or edge
    grid = grid or multiscale
    field = field or grid
    tone = tone or field
    mode = 'field_clip' if field else ('tone_joint' if tone else 'joint')
    if grid:
        mode = 'scale_clip' if multiscale else 'grid_clip'
    if edge:
        mode = 'edge_clip'
    out = root/mode
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    if tone:
        from tone_joint import build, frequency_loss
        if field:
            from field_clip import build, margins
        if grid:
            from grid_clip import build, contrast_loss, shift_main
        if multiscale:
            from scale_clip import build, cross_scale
        if edge:
            from edge_clip import build, edge_loss
        model, parent_step = build(root)
        descriptor = load(root/'train_palette.pt')[0].cuda()
    else:
        model = BandStudent()
        parent = load(root/'bands/best.pt')
        model.load_state_dict(parent['net'])
        parent_step = parent['step']
    model.cuda().train()
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    encoder, _ = clip.load(CLIP, device='cuda', jit=False)
    encoder.eval().requires_grad_(False)
    # Float32 on the frozen image path avoids half-precision gradient underflow.
    encoder.float()
    trainset = load(root/'train.pt')
    images = trainset['images'].cuda()
    pairs = trainset['clip'].float().cuda()
    if field:
        changes = margins(pairs, trainset['text'].float().cuda())
    del trainset
    val = load(root/'val.pt')['images']
    local = load(root/'local.pt')
    aux = local['index'].cuda()
    keep = torch.ones(len(images), dtype=torch.bool, device='cuda')
    keep[aux] = False
    main = keep.nonzero().flatten()
    support = local['mask'].float().cuda()
    confidence = local['confidence'].cuda().view(-1, 1, 1, 1)
    base = model.base if tone else model
    frozen = copy.deepcopy(base.rgb).requires_grad_(False).eval()
    frozen.load_state_dict(load(root/'student/best.pt')['net'])
    with torch.no_grad():
        delta = local['target'].cuda().float()
        for start in range(0, len(aux), 8):
            idx = aux[start:start+8]
            delta[start:start+8] -= frozen(images[idx, 0].float()/255).clamp(0, 1)
    del local, frozen
    groups = [dict(params=base.rgb.parameters()), dict(params=base.colour.parameters()),
              dict(params=base.detail.parameters())]
    rates = [.000045, .00015, .00015]
    if tone:
        inherited = ('scene.', 'fuse.', 'context.', 'decode.', 'refine.')
        groups.append(dict(params=[v for name, v in model.named_parameters()
                                   if v.requires_grad and name.startswith(inherited)]))
        rates = [.000025, .00006, .00006, .0007]
        if field:
            groups.append(dict(params=[v for name, v in model.named_parameters()
                                       if v.requires_grad and not name.startswith(('base.', 'grid.', *inherited))]))
            rates = [.000016, .00004, .00004, .00010, .0006]
            if grid:
                groups.append(dict(params=model.grid.parameters()))
                rates = [.000018, .00004, .00004, .00009, .00014, .0008]
                if multiscale:
                    rates = [.000024, .00005, .00005, .00010, .00016, .00022]
                if edge:
                    # Separate the new gate and the pretrained region head.
                    groups[4]['params'] = [p for name, p in model.named_parameters()
                                           if p.requires_grad and not name.startswith(
                                               ('base.', 'grid.', 'gate.', 'scene_head.', *inherited))]
                    groups.extend([dict(params=model.scene_head.parameters()),
                                   dict(params=model.gate.parameters())])
                    rates = [.000018, .00004, .00004, .000075, .00011, .00016, .00006, .0015]
    opt = torch.optim.AdamW(groups, weight_decay=.0001)
    cfg = dict(domain=domain, mode=mode, steps=steps, seed=SEED, batch=8,
               rates=rates, parent_step=parent_step, clip_every=4)
    write(cfg, out/'config.json')
    print(cfg, flush=True)
    first, best = 0, -math.inf
    if (out/'last.pt').exists():
        state = load(out/'last.pt')
        model.load_state_dict(state['net'])
        ema.load_state_dict(state['ema'])
        opt.load_state_dict(state['opt'])
        first, best = state['step'], state['best']
        torch.cuda.set_rng_state(state['rng'])
        torch.set_rng_state(state['cpu_rng'])
    print('resume', first, flush=True)
    start = time.time()
    last_scale = {}
    for i in range(first+1, steps+1):
        j = torch.randint(len(aux), (2,), device='cuda')
        ids = torch.cat([main[torch.randint(len(main), (6,), device='cuda')], aux[j]])
        semantic = i % 4 == 0
        aug = 0 if semantic else int(torch.randint(8, ()))
        def transform(v):
            if aug & 1:
                v = v.flip(-1)
            if aug & 2:
                v = v.flip(-2)
            return v.transpose(-1, -2).contiguous() if aug & 4 else v.contiguous()
        x, y = transform(images[ids]).float().div_(255).unbind(1)
        scale = (.55+.45*math.cos(math.pi*i/steps))*min(1., i/100)
        for group, lr in zip(opt.param_groups, rates):
            group['lr'] = lr*scale
        opt.zero_grad(set_to_none=True)
        if field:
            features = descriptor[ids]
            if grid and not semantic:
                x, y, features = shift_main(x, y, features)
            z, diffusion, margin = model(x, features, y, changes[ids])
        else:
            z = model(x, descriptor[ids]) if tone else model(x)
        mse = (z-y).square().mean((1, 2, 3))
        rec = loss_pair(z, y) + 1.5*mse.mean() + .013*(mse+.0001).log().mean()
        structure = structure_loss(z, y)
        kd, active = live_transfer(z[-2:], y[-2:], transform(delta[j]),
                                   transform(support[j]), confidence[j])
        loss = rec+.26*structure+.25*kd
        if tone:
            loss = loss+.12*structure+frequency_loss(z, y)
        if field:
            loss = loss+.025*diffusion+.01*margin+.15*structure
        if grid:
            loss = loss+.025*contrast_loss(z, y)+2*mse.mean()
        if edge:
            directional = edge_loss(z, y)
            loss = loss+.12*directional+.16*structure
        if multiscale and i % 2:
            paired, agreement, useful = cross_scale(model, x, y, z, changes[ids], structure_loss)
            loss = loss+.55*paired+.45*agreement
            last_scale = dict(alternate=paired.detach(), consistency=agreement.detach(), benefit=useful)
        if semantic:
            alignment = semantic_loss(encoder, z.clamp(0, 1), pairs[ids])
            loss = loss+.08*alignment
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .75, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .015)
        if i == first+1 or i % 100 == 0 or i == steps:
            row = dict(step=i, steps=steps, device='cuda', seconds=time.time()-start,
                       loss=float(loss), structure=float(structure), transfer=float(kd),
                       active=float(active))
            if field:
                row.update(velocity=float(diffusion), margin=float(margin))
            if edge:
                row.update(directional=float(directional.detach()))
            if multiscale:
                row.update({k: float(v) for k, v in last_scale.items()})
            if semantic:
                row['clip'] = float(alignment)
            write(row, out/'progress.json')
            print(row, flush=True)
        if i % 400 == 0 or i == steps:
            values = measure(ema, val)
            print('validation', i, values, flush=True)
            score = values['psnr']+60*values['ssim']-.004*values['mse']
            if score > best:
                best = score
                save(dict(net=ema.state_dict(), step=i), out/'best.pt')
                write(dict(step=i, **values), out/'validation.json')
            save(dict(net=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                      step=i, best=best, rng=torch.cuda.get_rng_state(),
                      cpu_rng=torch.get_rng_state()), out/'last.pt')
    selected = load(out/'best.pt')
    ema.load_state_dict(selected['net'])
    result = dict(step=selected['step'], **measure(ema, load(root/'test.pt')['images']))
    print('test', result, flush=True)
    write(result, out/'test.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    parser.add_argument('--steps', type=int, default=3200)
    parser.add_argument('--tone', action='store_true')
    parser.add_argument('--field', action='store_true')
    parser.add_argument('--grid', action='store_true')
    parser.add_argument('--scale', action='store_true')
    parser.add_argument('--edge', action='store_true')
    args = parser.parse_args()
    train(args.domain, args.steps, args.tone, args.field, args.grid, args.scale, args.edge)
