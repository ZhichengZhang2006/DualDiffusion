"""A single fixed-budget detector trained and tested on one exported DUO variant."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from extensions import MODELS
import sys

from queue_jobs import idle

BASE = Path.cwd()
STORE = BASE/'assets/detection'
sys.path.insert(0, str(STORE))
for key, directory in [('YOLO_CONFIG_DIR', 'settings'), ('TORCH_HOME', 'torch'),
                       ('XDG_CACHE_HOME', 'cache'), ('MPLCONFIGDIR', 'mpl'), ('TMPDIR', 'temp')]:
    path = STORE/directory
    path.mkdir(exist_ok=True, parents=True)
    os.environ[key] = str(path)
os.environ.update(YOLO_AUTOINSTALL='false', YOLO_OFFLINE='true', WANDB_DISABLED='true',
                  COMET_MODE='DISABLED', CLEARML_OFFLINE_MODE='1', YOLO_VERBOSE='true')


def epochs(folder):
    file = folder/'results.csv'
    if not file.is_file():
        return 0
    with file.open(newline='') as stream:
        rows = list(csv.reader(stream))
    return int(rows[-1][0].strip()) if len(rows) > 1 else 0


def run(mode):
    base = BASE/'runs/DUO'/mode
    result = base/'metrics.json'
    if result.exists():
        return
    export = json.loads((base/'export.json').read_text())
    sizes = json.loads((base.parent/'splits.json').read_text())['images']
    if export['mode'] != mode or export['images'] != sum(sizes.values()) or export['hw'] != [640, 640]:
        raise ValueError('Incomplete DUO export')
    if not idle():
        raise RuntimeError('GPU busy. Keep the detector queued.')
    from ultralytics import YOLO, settings
    settings.update({'sync': False, 'datasets_dir': str(base), 'weights_dir': str(STORE/'weights'),
                     'runs_dir': str(base)})
    data = str(base/'duo.yaml')
    train = base/'detector'
    last = train/'weights/last.pt'
    opts = dict(data=data, imgsz=640, batch=16, workers=4, device=0, project=str(base),
                exist_ok=True, plots=False)
    if epochs(train) < 300:
        if last.is_file():
            YOLO(str(last)).train(resume=True, device=0)
        elif epochs(train):
            raise RuntimeError('Missing detector checkpoint for existing training history')
        else:
            YOLO('yolov8n.yaml').train(**opts, name='detector', pretrained=False, epochs=300,
                                       patience=0, seed=0, deterministic=True, amp=False,
                                       multi_scale=False, val=True)
    completed = epochs(train)
    if completed != 300 or not last.is_file():
        raise RuntimeError('Detector is not finished')
    metrics = YOLO(str(last)).val(**opts, name='test', split='test', rect=False,
                                  augment=False, half=False)
    box = metrics.box
    row = dict(mode=mode, source=export, epoch=completed, split='test', n=sizes['test'],
               hw=[640, 640], seed=0, detector='yolov8n.yaml', weights='last.pt',
               precision=float(box.mp), recall=float(box.mr), map50=float(box.map50))
    row['map50:95'] = float(box.map)
    tmp = result.with_suffix('.tmp')
    tmp.write_text(json.dumps(row, indent=2, allow_nan=False))
    tmp.replace(result)
    print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['joint', 'bands', 'views', 'anchor_clip', 'anchor_all',
                                         'anchor_single', 'anchor_rank', 'palette', 'palette_rank', 'texture_rank',
                                         'tone_joint', 'field_clip', 'grid_clip', 'grid_anchor',
                                         'scale_clip', 'scale_adapt', 'transport_clip', 'scene_clip', 'scene_views',
                                         'region_diff', 'region_guard', 'edge_clip', 'luma_diff', 'edge_budget',
                                         'coupled_diff', 'spectral_detail', 'offset_detail', 'offset_fit',
                                         'pyramid_detail', 'adaptive_range', 'risk_detail', 'compact_detail', 'factor_detail',
                                         *MODELS])
    args = parser.parse_args()
    with open('runs/DUO/detection.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.mode)
