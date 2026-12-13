"""Prepare DUO labels and square images. The original test split remains intact."""
import argparse
import fcntl
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from extensions import MODELS
import random

DATA = Path(os.getenv('UIE_DATA', '/home/user/UnderWaterDataset'))/'DUO'
ROOT = Path('runs/DUO')
SIZE = 640


def records():
    for name in ('train', 'test'):
        coco = json.loads((DATA/'annotations'/('instances_'+name+'.json')).read_text())
        classes = sorted(coco['categories'], key=lambda item: item['id'])
        labels = {c['id']: i for i, c in enumerate(classes)}
        boxes = defaultdict(list)
        for box in coco['annotations']:
            if not box.get('ignore') and not box.get('iscrowd'):
                boxes[box['image_id']].append(box)
        images = sorted(coco['images'], key=lambda item: item['id'])
        heldout = set()
        if name == 'train':
            heldout = set(random.Random(0).sample(range(len(images)), round(.05*len(images))))
        for i, item in enumerate(images):
            w, h = item['width'], item['height']
            rows = []
            for obj in boxes[item['id']]:
                x, y, bw, bh = obj['bbox']
                x1, y1 = max(0, x)/w, max(0, y)/h
                x2, y2 = min(w, x+bw)/w, min(h, y+bh)/h
                if x2 <= x1 or y2 <= y1:
                    continue
                cls = labels[obj['category_id']]
                fields = ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)
                rows.append(str(cls)+' '+' '.join(f'{v:.8f}' for v in fields))
            split = 'val' if i in heldout else name
            yield split, DATA/'images'/name/item['file_name'], str(item['id']), rows, [c['name'] for c in classes]


def prepare():
    sizes = defaultdict(int)
    counts = defaultdict(int)
    jobs = []
    for split, path, key, rows, names in records():
        dest = ROOT/'labels'/split/(key+'.txt')
        sizes[split] += 1
        counts[split] += len(rows)
        jobs.append((path, dest, rows))
    for split in sizes:
        (ROOT/'labels'/split).mkdir(parents=True, exist_ok=True)
    def write(item):
        path, dest, rows = item
        if not path.is_file():
            raise FileNotFoundError(path)
        dest.write_text(''.join(line+'\n' for line in rows))
    with ThreadPoolExecutor(6) as pool:
        for _ in pool.map(write, jobs):
            pass
    info = dict(images=sizes, boxes=counts, names=names, hw=[SIZE, SIZE], seed=0)
    (ROOT/'splits.json').write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def export(mode, domain, device):
    import cv2
    import torch
    import numpy as np
    from bands import BandStudent
    from views import Views
    from anchors import AnchorStudent, SingleAnchor
    from palette import PALETTES
    from spatial_palette import PRESERVE
    from tone_joint import ToneJoint
    from field_clip import FieldClip
    from grid_clip import MODES as GRIDS
    from scale_clip import MODES as SCALES
    from transport_clip import TransportClip
    from scene_clip import SceneClip, SceneViews
    from fit import load, write
    from queue_jobs import idle
    if device == 'cuda' and not idle():
        raise RuntimeError('GPU busy. Defer export until the GPU is idle.')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    out = ROOT/mode
    out.mkdir(exist_ok=True)
    ckpt = load(Path('runs')/domain/mode/'best.pt')
    cls = {'views': Views, 'anchor_clip': AnchorStudent, 'anchor_all': AnchorStudent,
           'anchor_single': SingleAnchor, 'anchor_rank': SingleAnchor}.get(mode, BandStudent)
    cls = ToneJoint if mode == 'tone_joint' else PRESERVE.get(mode, PALETTES.get(mode, cls))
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
    model = cls().eval().to(device)
    if device == 'cpu':
        model.to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt['net'])
    info = json.loads((ROOT/'splits.json').read_text())
    ident = dict(mode=mode, domain=domain, step=ckpt['step'], hw=info['hw'])
    meta = out/'source.json'
    if meta.exists() and json.loads(meta.read_text()) != ident:
        raise ValueError('This export belongs to a different enhancement checkpoint')
    write(ident, meta)
    for split in info['images']:
        (out/'images'/split).mkdir(parents=True, exist_ok=True)
    if not (out/'labels').exists():
        (out/'labels').symlink_to((ROOT/'labels').resolve(), target_is_directory=True)
    samples = [(path, out/'images'/split/(key+'.png')) for split, path, key, _, _ in records()]
    pending = [(path, dest) for path, dest in samples if not dest.exists()]
    def decode(path):
        a = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if a is None:
            raise OSError(path)
        return cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    batch = 4 if device == 'cuda' and mode in ('joint', 'bands', 'anchor_single', 'anchor_rank') else 1
    with ThreadPoolExecutor(4) as pool, torch.inference_mode():
        for i in range(0, len(pending), batch):
            photos, targets = zip(*pending[i:i+batch])
            x = torch.from_numpy(np.stack(list(pool.map(decode, photos))))
            x = x.to(device).permute(0, 3, 1, 2).float()/255.
            rgb = (model(x).clamp(0, 1)*255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            for dest, y in zip(targets, rgb):
                tmp = dest.with_suffix('.tmp.png')
                if not cv2.imwrite(str(tmp), y[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(tmp)
                tmp.replace(dest)
            if i % 200 == 0:
                print(i+len(targets), len(pending), flush=True)
    item = dict(path=str(out.resolve()), names=info['names'], train='images/train',
                val='images/val', test='images/test')
    # JSON is a subset of YAML.
    (out/'duo.yaml').write_text(json.dumps(item, indent=2))
    write(dict(**ident, images=len(samples)), out/'export.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['joint', 'bands', 'views', 'anchor_clip', 'anchor_all',
                                      'anchor_single', 'anchor_rank', 'palette', 'palette_rank', 'texture_rank',
                                      'tone_joint', 'field_clip', 'grid_clip', 'grid_anchor',
                                      'scale_clip', 'scale_adapt', 'transport_clip', 'scene_clip', 'scene_views',
                                      'region_diff', 'region_guard', 'edge_clip', 'luma_diff', 'edge_budget',
                                      'coupled_diff', 'spectral_detail', 'offset_detail', 'offset_fit',
                                      'pyramid_detail', 'adaptive_range', 'risk_detail', 'compact_detail', 'factor_detail',
                                      *MODELS])
    p.add_argument('--domain', default='UIEB')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = p.parse_args()
    if args.mode:
        with open(ROOT/(args.mode+'_export.lock'), 'a') as guard:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            export(args.mode, args.domain, args.device)
    else:
        prepare()
