"""End-to-end adaptation of diffusion to residuals at both ends of the decoder."""
import copy
import fcntl
import math
import sys
import time

import clip
import torch
from torch.nn import functional as F

from bridge_path import BridgePath
from field_clip import margins, statistics
from fit import SEED, load, loss_pair, measure_final, setup, write
from grid_clip import contrast_loss
from joint import live_transfer, semantic_loss, structure_loss
from net import Student
from pairs import CLIP, ROOT, save


class TrainingModel(BridgePath):
    def solve_field(self, h, condition, source, mean):
        clean = self.rollout(h, condition)
        self.saved = h, condition, source, clean
        return clean

    def diffusion_losses(self, out, ref, text_change, paired=False):
        h, cond, source, clean = self.saved
        self.saved = None
        with torch.no_grad():
            def residual(x):
                xm, xs = statistics(x)
                return torch.cat([(ym-xm)/.05, (ys/xs).log()/.25], 1)
            ym, ys = statistics(ref)
            direct = residual(source)
            pending = residual(out.clamp(0, 1))
            # A single decoder may already have compensated a large part of
            # the difference between input and target. In that case pull the
            # field target towards the current trajectory instead.
            left = direct-clean
            agreement = (left*pending).sum(1, keepdim=True)
            scale = (agreement/(left.square().sum(1, keepdim=True)+.01)).clamp(0., 1.)
            goal = clean+.3*left+.7*scale*left
            shift, gain = goal.chunk(2, 1)
            goal = torch.cat([shift.clamp(-3, 3), gain.clamp(-2, 2)], 1)
            angle = torch.rand(len(h), 1, 1, 1, device=h.device)*math.pi/2
            a, b = angle.cos(), angle.sin()
            noise = torch.randn_like(goal)
        velocity = self.predict(h, cond, a*goal+b*noise, a, b)
        if paired:
            # Non-semantic steps have no fresh CLIP targets for synthetic views.
            cond = torch.cat([cond[:4], cond[-2:]])
            text_change = torch.cat([text_change[:4], text_change[-2:]])
        return F.mse_loss(velocity, a*noise-b*goal), F.smooth_l1_loss(cond, text_change)


@torch.no_grad()
def validate(model, images):
    values = []
    for block in images.split(8):
        x, y = block.float().div_(255).unbind(1)
        z = model(x).clamp(0, 1)
        mse = (z-y).square().mean((1, 2, 3))
        u, v, uu, vv, uv = F.avg_pool2d(torch.cat([z, y, z*z, y*y, z*y], 1), 5, 1).chunk(5, 1)
        light = (2*u*v+.0001)/(u*u+v*v+.0001)
        corr = (2*(uv-u*v)*25/24+.0009)/((uu+vv-u*u-v*v)*25/24+.0009)
        values.append(torch.stack([-10*mse.log10(), (light*corr).mean((1, 2, 3)), 65025*mse], 1))
    p, s, m = torch.cat(values).double().mean(0).tolist()
    return dict(psnr=p, ssim=s, mse=m, score=p+52*s-.005*m)


def prepare(root):
    data = load(root/'train.pt')
    x = data['images'].cuda()
    pairs = data['clip'].float().cuda()
    label = margins(pairs, data['text'].float().cuda())
    local = load(root/'local.pt')
    aux = local['index'].cuda()
    mask = torch.ones(len(x), dtype=torch.bool, device='cuda')
    mask[aux] = False
    main = mask.nonzero().flatten()
    confidence = local['confidence'].cuda().view(-1, 1, 1, 1)
    frozen = Student().eval().requires_grad_(False).cuda()
    frozen.load_state_dict(load(root/'student/best.pt')['net'])
    delta = local['target'].cuda().float()
    for i in range(0, len(aux), 8):
        delta[i:i+8] -= frozen(x[aux[i:i+8], 0].float()/255).clamp(0, 1)
    return x, pairs, label, main, aux, confidence, delta, local['mask'].float().cuda()


def train(root, tide=False, tangent=False):
    setup()
    out = root/('tangent_path' if tangent else 'tide_path' if tide else 'reflow_path')
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    steps = {'UIEB':1600, 'UFO':2000, 'LSUI':3600, 'EUVP-d':3200, 'EUVP-s':2400}[root.name]
    source_mode = 'reflow_path' if tide else 'bridge_path'
    if tangent:
        from tangent import project_guidance
        source_mode = 'tide_path'
        steps = {'UIEB':1000, 'UFO':1200, 'LSUI':2400, 'EUVP-d':1600, 'EUVP-s':1400}[root.name]
    parent = load(root/source_mode/'best.pt')
    model = TrainingModel().cuda()
    model.load_state_dict(parent['net'])
    model.train()
    ema = BridgePath().cuda().eval().requires_grad_(False)
    ema.load_state_dict(parent['net'])
    encoder, _ = clip.load(CLIP, device='cuda', jit=False)
    encoder.float().eval().requires_grad_(False)
    images, pairs, label, main, aux, confidence, delta, mask = prepare(root)
    if tide:
        from tide import paired_views, consistency
        text = torch.load(str(root/'train.pt'), map_location='cpu', mmap=True)['text'].float().cuda()
    val = load(root/'val.pt')['images'].cuda()
    rates = [3.e-6, 1.e-5, 3.e-5] if tide else [8.e-6, 2.5e-5, 5.e-5]
    if tangent:
        rates = [2.e-6, 8.e-6, 2.e-5]
    groups = [[], [], []]
    for name, p in model.named_parameters():
        if name.startswith('level.'):
            p.requires_grad_(False)
        if not p.requires_grad:
            continue
        group = 0 if name.startswith('base.rgb.') else 2 if name.startswith(
            ('field.', 'margin.', 'modulate.', 'velocity.', 'bridge.', 'inject.', 'patch.', 'grid.')) else 1
        groups[group].append(p)
    opt = torch.optim.AdamW([dict(params=g, lr=r) for g, r in zip(groups, rates)], weight_decay=.0002)
    cfg = dict(seed=SEED, domain=root.name, steps=steps, parent=source_mode,
               parent_step=parent['step'], rates=rates, batch=8, clip_every=4)
    write(cfg, out/'config.json')
    print('training', cfg, flush=True)
    first = 0
    if (out/'last.pt').exists():
        ck = load(out/'last.pt')
        model.load_state_dict(ck['net'])
        ema.load_state_dict(ck['ema'])
        opt.load_state_dict(ck['opt'])
        first, best = ck['step'], ck['best']
        torch.cuda.set_rng_state(ck['gpu'])
        torch.set_rng_state(ck['cpu'])
    else:
        row = validate(ema, val)
        best = row['score']
        write(dict(step=0, **row), out/'validation.json')
        save(dict(net=ema.state_dict(), step=0), out/'best.pt')
        print('parent', row, flush=True)
    start = time.time()
    for i in range(first+1, steps+1):
        j = torch.randint(len(aux), (2,), device='cuda')
        selected = main[torch.randint(len(main), (4 if tide else 6,), device='cuda')]
        if tide:
            selected = torch.cat([selected, selected[:2]])
        ids = torch.cat([selected, aux[j]])
        semantic = i%4 == 0
        aug = 0 if semantic else int(torch.randint(8, ()))
        def view(v):
            if aug & 1:
                v = v.flip(-1)
            if aug & 2:
                v = v.flip(-2)
            return v.transpose(-1, -2).contiguous() if aug & 4 else v.contiguous()
        x, y = view(images[ids]).float().div_(255).unbind(1)
        # Vary sampling phase only for main pairs. Teacher corrections stay aligned.
        if not semantic:
            a, b = torch.randint(9, (2,)).tolist()
            xy = F.pad(torch.cat([x[:6], y[:6]], 1), (4, 4, 4, 4), mode='reflect')
            xx, yy = xy[:, :, a:a+256, b:b+256].chunk(2, 1)
            x, y = torch.cat([xx, x[-2:]]), torch.cat([yy, y[-2:]])
        target = label[ids]
        if tide:
            prompts = pairs[ids]
            x = paired_views(x, y, prompts, target, encoder, text, semantic)
        for group, lr in zip(opt.param_groups, rates):
            group['lr'] = lr*min(i/80, 1.)*(.54+.46*math.cos(math.pi*i/steps))
        opt.zero_grad(set_to_none=True)
        z = model(x)
        if tide:
            agreement = consistency(z, y, model.saved[3], model.saved[2])
        velocity, margin = model.diffusion_losses(z, y, target, tide and not semantic)
        mse = (z-y).square().mean((1, 2, 3))
        structure = structure_loss(z, y)
        kd, _ = live_transfer(z[-2:], y[-2:], view(delta[j]), view(mask[j]), confidence[j])
        paired = (loss_pair(z, y)+3.5*mse.mean()+.017*(mse+.0002).log().mean()
                  +.63*structure+.022*contrast_loss(z, y))
        if semantic:
            alignment = semantic_loss(encoder, z.clamp(0, 1), prompts if tide else pairs[ids])
        if tangent:
            guide, diagnostics = project_guidance(z, paired, .18*kd, .075*alignment if semantic else None)
        else:
            guide = .18*kd
        loss = paired+guide+.02*velocity+.012*margin
        if tide:
            loss = loss+.32*agreement+.22*structure
        if semantic and not tangent:
            loss = loss+.075*alignment
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), .65, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), .012)
        if i == first+1 or i%100 == 0:
            row = dict(step=i, steps=steps, device='cuda', seconds=time.time()-start,
                       loss=float(loss.detach()), ssim_loss=float(structure.detach()),
                       velocity=float(velocity.detach()), margin=float(margin.detach()))
            if semantic:
                row['clip'] = float(alignment.detach())
            if tide:
                row['agreement'] = float(agreement.detach())
            if tangent:
                row.update({k: float(v) for k, v in diagnostics.items()})
            write(row, out/'progress.json')
            print(root.name, row, flush=True)
        if i%200 == 0 or i == steps or (ROOT/'STOP').exists():
            row = validate(ema, val)
            if row['score'] > best:
                best = row['score']
                save(dict(net=ema.state_dict(), step=i), out/'best.pt')
                write(dict(step=i, **row), out/'validation.json')
            print(root.name, 'validation', i, row, flush=True)
            save(dict(net=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(),
                      step=i, best=best, cpu=torch.get_rng_state(), gpu=torch.cuda.get_rng_state()),
                 out/'last.pt')
            if (ROOT/'STOP').exists():
                return
    ck = load(out/'best.pt')
    ema.load_state_dict(ck['net'])
    result = measure_final(ema, load(root/'test.pt')['images'], out, ck['step'])
    write(result, out/'test.json')
    print(root.name, 'test', result, flush=True)


if __name__ == '__main__':
    tide = '--tide' in sys.argv
    tangent = '--tangent' in sys.argv
    if tangent and tide:
        raise SystemExit('Choose one training mode')
    mode = 'tangent' if tangent else 'tide' if tide else 'reflow'
    with open(ROOT/('train_'+mode+'.lock'), 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for domain in (d for d in sys.argv[1:] if d not in ('--tide', '--tangent')):
            if (ROOT/'STOP').exists():
                break
            train(ROOT/domain, tide, tangent)
