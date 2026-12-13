"""Independent single-image resource measurements on the actual student."""
import argparse
import fcntl
import statistics
import time
from pathlib import Path
import torch
from fit import load, write
from pairs import ROOT
from net import Student
from colour import ColourStudent
from bands import BandStudent
from water import WaterStudent
from views import Views
from phase import PhaseStudent
from equivariant import AlignedStudent
from anchors import AnchorStudent, SingleAnchor
from palette import PALETTES
from spatial_palette import SPATIAL, PRESERVE
from moment_diffusion import MODES as MOMENTS, MomentStudent
from tone_joint import ToneJoint
from field_clip import FieldClip
from grid_clip import MODES as GRIDS
from scale_clip import MODES as SCALES
from transport_clip import TransportClip
from scene_clip import SceneClip, SceneViews


@torch.no_grad()
def measure(mode, device):
    folder = ROOT/'UIEB'/mode
    ckpt = load(folder/'best.pt')
    cls = ColourStudent if mode in ('colour', 'colour_pair') else Student
    if mode in ('bands', 'joint'):
        cls = BandStudent
    if mode in ('water', 'water_pair'):
        cls = WaterStudent
    if mode == 'views':
        cls = Views
    if mode == 'phase':
        cls = PhaseStudent
    if mode in ('aligned', 'aligned_pair'):
        cls = AlignedStudent
    if mode in ('anchor_clip', 'anchor_all'):
        cls = AnchorStudent
    if mode in ('anchor_single', 'anchor_rank'):
        cls = SingleAnchor
    cls = PALETTES.get(mode, cls)
    cls = SPATIAL.get(mode, cls)
    cls = PRESERVE.get(mode, cls)
    if mode in MOMENTS:
        cls = MomentStudent
    if mode == 'tone_joint':
        cls = ToneJoint
    if mode == 'field_clip':
        cls = FieldClip
    cls = SCALES.get(mode, GRIDS.get(mode, cls))
    if mode == 'transport_clip':
        cls = TransportClip
    if mode == 'scene_clip':
        cls = SceneClip
    if mode == 'scene_views':
        cls = SceneViews
    if mode == 'region_diff':
        from region_diffusion import RegionDiffusion
        cls = RegionDiffusion
    if mode == 'region_guard':
        from region_diffusion import RegionGuard
        cls = RegionGuard
    if mode == 'edge_clip':
        from edge_clip import EdgeClip
        cls = EdgeClip
    if mode == 'luma_diff':
        from luma_diffusion import LumaDiffusion
        cls = LumaDiffusion
    if mode == 'edge_budget':
        from edge_budget import EdgeBudget
        cls = EdgeBudget
    if mode == 'coupled_diff':
        from coupled_diffusion import CoupledDiffusion
        cls = CoupledDiffusion
    if mode == 'spectral_detail':
        from spectral_detail import SpectralDetail
        cls = SpectralDetail
    if mode in ('offset_detail', 'offset_fit'):
        from spectral_detail import OffsetDetail
        cls = OffsetDetail
    if mode == 'pyramid_detail':
        from pyramid_detail import PyramidDetail
        cls = PyramidDetail
    if mode == 'adaptive_range':
        from adaptive_range import AdaptiveRange
        cls = AdaptiveRange
    if mode == 'risk_detail':
        from risk_detail import RiskDetail
        cls = RiskDetail
    if mode == 'compact_detail':
        from compact_detail import CompactDetail
        cls = CompactDetail
    if mode == 'factor_detail':
        from factor_detail import FactorDetail
        cls = FactorDetail
    from extensions import resolve
    cls = resolve(mode, cls)
    net = cls().eval().to(device)
    net.load_state_dict(ckpt['net'])
    images = load(ROOT/'UIEB/test.pt')['images'][:41, 0].contiguous().to(device).float()/255
    row = dict(mode=mode, step=ckpt['step'], hw=[256, 256], batch=1, torch=str(torch.__version__))
    if device == 'cpu':
        from thop import profile
        macs, counted = profile(net, inputs=(images[:1],), verbose=False)
        row.update(params=sum(p.numel() for p in net.parameters()), flops=int(macs),
                   thop_params=int(counted), units='THOP MAC count as workbook FLOPs')
        output = folder/'resources.json'
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        if mode in ('current_path', 'slope_path', 'choice_path', 'band_path'):
            try:
                net = net.deploy(images[1:2])
                row['runtime'] = 'torchscript_fixed_shape'
            except (RuntimeError, ValueError, TypeError) as exc:
                print('Fixed-shape export unavailable', exc, flush=True)
                row['runtime'] = 'eager'
        for image in images[1:11].split(1):
            net(image)
        samples = []
        for image in images[11:41].split(1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            net(image)
            torch.cuda.synchronize()
            samples.append(time.perf_counter()-start)
        row.update(running_time=statistics.median(samples), samples=samples, warmup=10,
                   precision='FP32', gpu=torch.cuda.get_device_name(0))
        if hasattr(net, '_replay'):
            row['cuda_graph'] = net._replay is not None
        output = folder/'latency.json'
    write(row, output)
    print(output, row, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    root = ROOT/'UIEB'/args.mode
    result = 'resources.json' if args.device == 'cpu' else 'latency.json'
    with open(root/'efficiency.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if (root/'test.json').exists() and not (root/result).exists():
            measure(args.mode, args.device)
