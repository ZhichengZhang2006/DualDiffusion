"""Score completed students with the external MambaCue evaluation routines."""
import argparse
import fcntl
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from fit import load, write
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
from pairs import DATA, ROOT
from queue_jobs import DOMAINS

BASE = ROOT.resolve()
IMAGES = DATA.resolve()
METRICS = Path(os.environ.get('MAMBACUE_DIR', '/home/user/MambaCue')).resolve()
MODES = ['student', 'paired', 'local_clip', 'guided', 'local', 'feather', 'colour', 'colour_pair', 'bands', 'joint', 'water', 'water_pair']


def samples(group):
    folder = IMAGES / group / 'test'
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in {'.jpg', '.png', '.jpeg'}:
            continue
        with Image.open(path) as im:
            a = np.array(im.convert('RGB').resize((256, 256), Image.BILINEAR))
        yield torch.from_numpy(a).permute(2, 0, 1)[None].float()/255


def ranker():
    from utils.uranker.uranker_utils import build_model, get_option
    options = get_option('utils/uranker/URanker.yaml')['model']
    options.update(cuda=False, resume_ckpt_path=None)
    net = build_model(options)
    net.load_state_dict(load('utils/uranker/URanker_ckpt.pth')['net'])
    return net.cpu().eval()


def cached_extra(folder, path, getUIQM, getUCIQE):
    import json
    record = json.loads((folder/'test.json').read_text())
    name = record.get('quality_cache')
    if (not name or Path(name).name != name or not name.startswith('quality_')
            or not name.endswith('.f32') or record['hw'] != [256, 256]):
        return False
    cache = folder/name
    shape = (record['n'], 256, 256, 3)
    if not cache.is_file() or cache.stat().st_size != 4*np.prod(shape):
        return False
    rgb = np.memmap(cache, dtype=np.float32, mode='c', shape=shape)
    values = []
    for i in range(len(rgb)):
        sample = rgb[i:i+1]
        values.append([getUIQM(sample), getUCIQE(sample)])
    del sample, rgb
    q, c = np.mean(values, axis=0)
    row = dict(hw=record['hw'], domain=folder.parent.name, mode=folder.name,
               step=record['step'], n=record['n'], uiqm=float(q), uciqe=float(c),
               source='paired_forward', device=record['prediction_device'])
    write(row, path)
    print('extra', row, flush=True)
    cache.unlink(missing_ok=True)
    return True


@torch.inference_mode()
def evaluate(folder, group, path):
    from utils.metrics import Evaluator, getUIQM, getUCIQE
    if group == 'extra' and cached_extra(folder, path, getUIQM, getUCIQE):
        return
    cls = ColourStudent if folder.name in ('colour', 'colour_pair') else Student
    if folder.name in ('bands', 'joint'):
        cls = BandStudent
    if folder.name in ('water', 'water_pair'):
        cls = WaterStudent
    if folder.name == 'views':
        cls = Views
    if folder.name == 'phase':
        cls = PhaseStudent
    if folder.name in ('aligned', 'aligned_pair'):
        cls = AlignedStudent
    if folder.name in ('anchor_clip', 'anchor_all'):
        cls = AnchorStudent
    if folder.name in ('anchor_single', 'anchor_rank'):
        cls = SingleAnchor
    cls = PALETTES.get(folder.name, cls)
    cls = SPATIAL.get(folder.name, cls)
    cls = PRESERVE.get(folder.name, cls)
    if folder.name in MOMENTS:
        cls = MomentStudent
    if folder.name == 'tone_joint':
        cls = ToneJoint
    if folder.name == 'field_clip':
        cls = FieldClip
    cls = SCALES.get(folder.name, GRIDS.get(folder.name, cls))
    if folder.name == 'transport_clip':
        cls = TransportClip
    if folder.name == 'scene_clip':
        cls = SceneClip
    if folder.name == 'scene_views':
        cls = SceneViews
    if folder.name == 'region_diff':
        from region_diffusion import RegionDiffusion
        cls = RegionDiffusion
    if folder.name == 'region_guard':
        from region_diffusion import RegionGuard
        cls = RegionGuard
    if folder.name == 'edge_clip':
        from edge_clip import EdgeClip
        cls = EdgeClip
    if folder.name == 'luma_diff':
        from luma_diffusion import LumaDiffusion
        cls = LumaDiffusion
    if folder.name == 'edge_budget':
        from edge_budget import EdgeBudget
        cls = EdgeBudget
    if folder.name == 'coupled_diff':
        from coupled_diffusion import CoupledDiffusion
        cls = CoupledDiffusion
    if folder.name == 'spectral_detail':
        from spectral_detail import SpectralDetail
        cls = SpectralDetail
    if folder.name in ('offset_detail', 'offset_fit'):
        from spectral_detail import OffsetDetail
        cls = OffsetDetail
    if folder.name == 'pyramid_detail':
        from pyramid_detail import PyramidDetail
        cls = PyramidDetail
    if folder.name == 'adaptive_range':
        from adaptive_range import AdaptiveRange
        cls = AdaptiveRange
    if folder.name == 'risk_detail':
        from risk_detail import RiskDetail
        cls = RiskDetail
    if folder.name == 'compact_detail':
        from compact_detail import CompactDetail
        cls = CompactDetail
    if folder.name == 'factor_detail':
        from factor_detail import FactorDetail
        cls = FactorDetail
    from extensions import resolve
    cls = resolve(folder.name, cls)
    model = cls().eval().to(memory_format=torch.channels_last)
    ckpt = load(folder/'best.pt')
    model.load_state_dict(ckpt['net'])

    def predict(x):
        return model(x).clamp(0, 1).movedim(1, -1).numpy()

    row = dict(hw=[256, 256], domain=folder.parent.name, mode=folder.name, step=ckpt['step'])
    if group in ('CH60', 'U45'):
        evaluator = Evaluator(no_ref=True, uranker_model=ranker())
        for x in samples(group):
            evaluator.evaluation(predict(x), None)
        row.update(n=evaluator.count, **evaluator.get_results())
    elif group == 'sift':
        sift = cv2.SIFT_create()
        counts = []
        for x in samples('CH60'):
            rgb = (predict(x)[0]*255).round().astype('uint8')
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            counts.append(len(sift.detect(gray, None)))
        row.update(n=len(counts), keypoints=float(np.mean(counts)))
    else:
        values = []
        for pair in load(folder.parent/'test.pt')['images']:
            z = predict(pair[:1].float()/255)
            values.append([getUIQM(z), getUCIQE(z)])
        q, c = np.mean(values, axis=0)
        row.update(n=len(values), uiqm=float(q), uciqe=float(c))
    print(group, row, flush=True)
    write(row, path)


def once(modes):
    for mode in modes:
        for d, group in [('UIEB', 'CH60'), ('UIEB', 'U45'), ('LSUI', 'sift'),
                         ('EUVP-d', 'extra'), ('EUVP-s', 'extra')]:
            folder = BASE/d/mode
            dest = folder/(group+'.json')
            if not (folder/'test.json').exists() or dest.exists():
                continue
            with open(folder/(group+'.lock'), 'a') as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if not dest.exists():
                    evaluate(folder, group, dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('modes', nargs='*')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(METRICS))
    os.chdir(METRICS)
    while not (BASE/'STOP').exists():
        once(args.modes or MODES)
        if not args.watch:
            break
        if all((BASE/d/'local_clip/test.json').exists() or
               (BASE/d/'local_clip.skipped').exists() for d in DOMAINS):
            break
        time.sleep(60)
