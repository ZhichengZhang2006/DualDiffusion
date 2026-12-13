"""Finish the scene-aware model on shared storage without duplicating training."""
import fcntl
import sys
import time

from finish import finish, run
from queue_jobs import ROOT, DOMAINS, marker

VIEWS = '--views' in sys.argv
REGION = '--region' in sys.argv
if VIEWS and REGION:
    raise SystemExit('Choose one variant per queue')
MODE = 'scene_views' if VIEWS else 'scene_clip'
PREFIX = 'scene_views' if VIEWS else 'scene'
PARENTS = ('scale_clip', 'scale_adapt', 'transport_clip')
if VIEWS:
    PARENTS += ('scene_clip',)
if REGION:
    MODE, PREFIX = 'region_diff', 'region'
    PARENTS += ('scene_clip', 'scene_views')
TAGS = (('UIEB', 'CH60'), ('UIEB', 'U45'), ('LSUI', 'sift'),
        ('EUVP-s', 'extra'), ('EUVP-d', 'extra'))


def evaluate_views(domain):
    import torch
    from fit import setup, load, write, measure
    from pairs import save
    from scene_clip import SceneViews
    setup()
    torch.set_num_threads(2)
    folder = ROOT/domain/MODE
    folder.mkdir(exist_ok=True)
    parent = load(ROOT/domain/'scene_clip/best.pt')
    net = SceneViews().eval().to(memory_format=torch.channels_last)
    net.load_state_dict(parent['net'])
    save(parent, folder/'best.pt')
    write(dict(step=parent['step'], steps=parent['step'], device='cpu', source='scene_clip'),
          folder/'progress.json')
    result = dict(step=parent['step'], **measure(net, load(ROOT/domain/'test.pt')['images']))
    write(result, folder/'test.json')
    print(domain, MODE, result, flush=True)


def cpu():
    while not (ROOT/'STOP').exists():
        for d in DOMAINS:
            if VIEWS:
                if marker(d, 'scene_clip').exists() and not marker(d, MODE).exists():
                    evaluate_views(d)
                continue
            if marker(d, MODE).exists() or not marker(d, 'scale_adapt').exists():
                continue
            if not (ROOT/d/(PREFIX+'_fit')/'complete.json').exists():
                continue
            args = ['train_scene.py', d]
            if REGION:
                args.append('--region')
            run(args, d+'/'+MODE+'.log')
        if marker('UIEB', MODE).exists() and not (ROOT/'UIEB'/MODE/'resources.json').exists():
            run(['efficiency.py', MODE], PREFIX+'_quality.log')
        if any(marker(d, MODE).exists() and not (ROOT/d/MODE/(tag+'.json')).exists()
               for d, tag in TAGS):
            run(['quality.py', MODE], PREFIX+'_quality.log')
        if all(marker(d, MODE).exists() for d in DOMAINS) and all(
                (ROOT/d/MODE/(tag+'.json')).exists() for d, tag in TAGS):
            return
        time.sleep(30)


def gpu():
    while not (ROOT/'STOP').exists():
        if all((ROOT/'UIEB'/m/'latency.json').exists() for m in PARENTS):
            finish(MODE, PARENTS)
            return
        time.sleep(45)


if __name__ == '__main__':
    is_cpu = '--cpu' in sys.argv
    with open(ROOT/(PREFIX+('_cpu.lock' if is_cpu else '_gpu.lock')), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (cpu if is_cpu else gpu)()
