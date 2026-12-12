"""Query a CLIP-conditioned diffusion teacher around both restoration trajectories."""
import argparse
import fcntl
import torch
from torch.nn import functional as F
from fit import SEED, setup, load, write
from local_transfer import local_edit, pool
from net import Teacher, Student
from pairs import ROOT, save


def direction(teacher, h, residual, noise):
    # Identical noise and its negative for the two bases. v-prediction gives
    # a clean estimate a*z-b*v with no need to complete a DDIM trajectory.
    t = residual.new_full((len(residual), 1, 1, 1), .65)
    a, b = teacher.schedule(t)
    diff = 0.
    for sign in (-1., 1.):
        z = a*residual+sign*b*noise
        diff = diff + .5*(a*z-b*teacher.denoise(z, t, h)-residual)
    return teacher.unit*diff


def common_delta(teacher, h, t, s, noise):
    dt = direction(teacher, h, torch.zeros_like(t), noise)
    ds = direction(teacher, h, (s-t)/teacher.unit, noise)
    # Symmetric compromise only on regions with a common direction.
    similarity = pool(dt*ds)/(pool(dt.square())*pool(ds.square())+1.e-12).sqrt()
    concordance = F.interpolate(similarity.clamp(0, 1), size=s.shape[-2:],
                                mode='bilinear', align_corners=False)
    return .5*(dt+ds)*concordance


@torch.no_grad()
def build(root):
    if (root/'field.pt').exists():
        return
    setup()
    torch.set_num_threads(2)
    data = load(root/'train.pt')
    original = load(root/'local.pt')
    ids = original['index']
    teacher = Teacher().eval().to(memory_format=torch.channels_last)
    teacher.load_state_dict(load(root/'teacher/final.pt')['net'])
    student = Student().eval().to(memory_format=torch.channels_last)
    student.load_state_dict(load(root/'student/best.pt')['net'])
    rng = torch.Generator().manual_seed(SEED)
    records = []
    for i, idx in enumerate(ids.split(2)):
        x, y = data['images'][idx].float().div_(255).unbind(1)
        x = x.contiguous(memory_format=torch.channels_last)
        s = student(x).clamp(0, 1)
        t, h = teacher.prior(x, data['clip'][idx, 0].float())
        noise = torch.randn(x.shape, generator=rng)
        delta = common_delta(teacher, h, t, s, noise)
        edit, mask, a, b, band = local_edit(t, s, y, delta)
        records.append((F.avg_pool2d((s+edit).clamp(0, 1), 16), mask, a, b, band))
        if i % 10 == 0:
            print('field', root.name, i*2+len(idx), len(ids), flush=True)
    target, mask, a, b, band = [torch.cat(col) for col in zip(*records)]
    def summary(m, ga, gb):
        return dict(images=int(m.flatten(1).any(1).sum()), cells=int(m.sum()),
                    teacher_sum=float(ga[m].sum()), student_sum=float(gb[m].sum()))
    row = dict(n=len(ids), cells=mask.numel(), t=.65, seed=SEED,
               original=summary(original['mask'], original['teacher_gain'], original['student_gain']),
               field=summary(mask, a, b), per_band=torch.bincount(band[mask], minlength=5).tolist(),
               shared=int((mask & original['mask']).sum()))
    write(row, root/'field.json')
    print(row, flush=True)
    save(dict(index=ids, target=target, mask=mask, teacher_gain=a, student_gain=b), root/'field.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain')
    root = ROOT/parser.parse_args().domain
    with open(root/'field.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        build(root)
