"""Finish the scene-aware model on shared storage without duplicating training."""
import fcntl
import sys
import time

from finish import finish, run
from queue_jobs import ROOT, DOMAINS, marker

MODE = 'scene_clip'
PARENTS = ('scale_clip', 'scale_adapt', 'transport_clip')
TAGS = (('UIEB', 'CH60'), ('UIEB', 'U45'), ('LSUI', 'sift'),
        ('EUVP-s', 'extra'), ('EUVP-d', 'extra'))


def cpu():
    while not (ROOT/'STOP').exists():
        for d in DOMAINS:
            if marker(d, MODE).exists() or not marker(d, 'scale_adapt').exists():
                continue
            if not (ROOT/d/'scene_fit/complete.json').exists():
                continue
            # train_scene owns the per-domain lock until the test marker exists.
            run(['train_scene.py', d], d+'/scene_clip.log')
        if marker('UIEB', MODE).exists() and not (ROOT/'UIEB'/MODE/'resources.json').exists():
            run(['efficiency.py', MODE], 'scene_quality.log')
        if any(marker(d, MODE).exists() and not (ROOT/d/MODE/(tag+'.json')).exists()
               for d, tag in TAGS):
            run(['quality.py', MODE], 'scene_quality.log')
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
    with open(ROOT/('scene_cpu.lock' if is_cpu else 'scene_gpu.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (cpu if is_cpu else gpu)()
