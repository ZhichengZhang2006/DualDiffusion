"""Constrain image gradients of teacher and CLIP guidance during training."""
import torch
from torch.nn import functional as F


def project_guidance(z, paired, transfer, semantic=None, tile=16, limit=.4):
    # Stop both reverse passes at the predicted image. Only the final
    # backward traverses the trainable enhancer and its diffusion trajectory.
    a = torch.autograd.grad(paired, z, retain_graph=True)[0].detach().float()
    kd = torch.autograd.grad(transfer, z)[0].detach().float()

    def dot(x, y):
        return F.avg_pool2d((x*y).sum(1, keepdim=True), tile)

    def expand(x):
        return F.interpolate(x, scale_factor=tile, mode='nearest')

    aa = dot(a, a)

    def project(b):
        ab = dot(a, b)
        active = dot(b, b) > 0
        conflict = (ab < 0).sum()/active.sum().clamp_min(1)
        return b-expand(ab.clamp_max(0)/aa.clamp_min(1.e-24))*a, conflict

    safe, kd_conflict = project(kd)
    metrics = dict(kd_conflict=kd_conflict)
    raw, value = kd, transfer.detach()
    if semantic is not None:
        clip = torch.autograd.grad(semantic, z)[0].detach().float()
        adjusted, metrics['clip_conflict'] = project(clip)
        safe = safe+adjusted
        raw, value = raw+clip, value+semantic.detach()
    scale = (limit*torch.sqrt(aa/dot(safe, safe).clamp_min(1.e-24))).clamp_max(1)
    safe = safe*expand(scale)
    metrics['guide_norm_ratio'] = torch.sqrt(safe.square().sum()/raw.square().sum().clamp_min(1.e-24))
    # Report the unmodified loss value but inject the constrained gradient.
    return value+((z-z.detach())*safe).sum(), metrics
