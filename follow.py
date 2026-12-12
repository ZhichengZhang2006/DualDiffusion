"""Consume completed domain artifacts on CPU alongside the main GPU queue."""
import fcntl
import os
import subprocess
import sys
import time

from queue_jobs import DOMAINS, ROOT

MODES = ('student', 'paired', 'local', 'local_clip', 'guided', 'colour', 'colour_pair', 'bands')


def run(*args):
    print(time.ctime(), args, flush=True)
    subprocess.run([sys.executable, '-u', *args], check=True)


def advance():
    pending = False
    for mode in MODES:
        folder = ROOT/'UIEB'/mode
        if (folder/'test.json').exists() and not (folder/'resources.json').exists():
            run('efficiency.py', mode)
        if not (folder/'test.json').exists() and not (ROOT/'UIEB'/(mode+'.skipped')).exists():
            pending = True
    for domain in DOMAINS:
        folder = ROOT/domain
        if not (folder/'student/test.json').exists():
            pending = True
            continue
        # Precompute training and validation moments while the teacher is training.
        for suffix, script in [('colour', 'colour.py'), ('bands', 'bands.py')]:
            if not (folder/('val_'+suffix+'.pt')).exists():
                run(script, domain)
        if not (folder/'local.pt').exists():
            pending = True
            continue
        if not (folder/'colour/test.json').exists():
            run('train_colour.py', domain, '--mode', 'colour')
        if not (folder/'bands/test.json').exists():
            run('train_bands.py', domain)
        if not (folder/'colour_pair/test.json').exists():
            run('train_colour.py', domain, '--mode', 'colour_pair')
    if '--joint' in sys.argv:
        if not (ROOT/'UIEB/joint/resources.json').exists() and (ROOT/'UIEB/joint/test.json').exists():
            run('efficiency.py', 'joint')
        if any(not (ROOT/d/'joint/test.json').exists() for d in DOMAINS):
            pending = True
    for mode in ('colour', 'colour_pair', 'bands', 'joint'):
        tasks = [('UIEB', 'CH60'), ('UIEB', 'U45'), ('LSUI', 'sift'),
                 ('EUVP-d', 'extra'), ('EUVP-s', 'extra')]
        if any((ROOT/d/mode/'test.json').exists() and not (ROOT/d/mode/(group+'.json')).exists()
               for d, group in tasks):
            run('quality.py', mode)
    return pending


if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    with open(ROOT/'follow.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (ROOT/'STOP').exists() and advance():
            time.sleep(90)
        print(time.ctime(), 'stopped', flush=True)
