"""Matched views with a spatially varying water column for diffusion training."""
import torch
from torch.nn import functional as F

from field_clip import margins
from pairs import clip_input


@torch.no_grad()
def vary_water(x, y):
    # Estimate attenuation from aligned, band-limited colour rather than
    # transferring reference texture into the synthetic view.
    low = F.avg_pool2d(torch.cat([x, y], 1), 8)
    raw, ref = low.chunk(2, 1)
    a, b = (v.mean((2, 3), keepdim=True) for v in (raw, ref))
    p, q = raw-a, ref-b
    trans = ((p*q).mean((2, 3), keepdim=True)+.001)/(q.square().mean((2, 3), keepdim=True)+.001)
    trans = trans.clamp(.52, .99)
    drift = (a-b).clamp(-.14, .14)
    # Longer and shorter columns share the same reference. Bound the
    # inverse so the model cannot rely on a few clipped extremes.
    shape = (len(x), 1)
    depth = torch.rand(*shape, 1, 1, device=x.device)-.45
    ripple = torch.rand(*shape, 3, 3, device=x.device)-.5
    depth = depth+.55*F.interpolate(ripple, size=x.shape[2:], mode='bicubic', align_corners=False)
    gain = (depth*trans.log()).exp().clamp(.68, 1.28)
    return (a+depth*drift+gain*(x-a)).clamp(0., 1.)


@torch.no_grad()
def paired_views(x, y, pairs, targets, encoder, text, semantic):
    # Four main images, two matched views, two teacher-supervised images.
    second = vary_water(x[:2], y[:2])
    x = torch.cat([x[:4], second, x[-2:]])
    if semantic:
        f = F.normalize(encoder.encode_image(clip_input(second)).float(), dim=1)
        pairs[4:6, 0] = f
        targets[4:6] = margins(pairs[4:6], text)
    return x


def consistency(z, y, clean, source):
    # Supervise differences in the colour correction rather than asking the
    # velocity network for identical paths from different starting points.
    delta = F.adaptive_avg_pool2d(source[:2]-source[4:6], clean.shape[-2:])
    move = .05*(clean[4:6, :3]-clean[:2, :3])
    shift = F.smooth_l1_loss(move, delta.detach(), beta=.03)
    # Let the locally more accurate view supervise the other, with a
    # detached target. Do not propagate a larger error to its better peer.
    first, second = z[:2], z[4:6]
    def error(v):
        return F.avg_pool2d((v-y[:2]).square().mean(1, keepdim=True), 16)
    a, b = error(first.detach()), error(second.detach())
    strength = F.interpolate((a-b).abs()/(a+b+.0002), size=z.shape[2:])
    better = F.interpolate((a<b).float(), size=z.shape[2:]).bool()
    target = torch.where(better, first, second).detach()
    student = torch.where(better, second, first)
    return (strength*(student-target).abs()).mean()+.25*shift
