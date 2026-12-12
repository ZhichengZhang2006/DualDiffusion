"""Cooperative scheduling for one or two single-GPU workers on shared storage."""
import fcntl
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import json

ROOT = Path('runs')
DOMAINS = ['UIEB', 'LSUI', 'EUVP-d', 'UFO', 'EUVP-s']
CONTROLS = ['dual', 'projected', 'teacher_only', 'student_only', 'all_delta',
            'teacher_image', 'random', 'coarse']


def marker(d, mode):
    if mode == 'targets':
        return ROOT/d/'targets.pt'
    return ROOT/d/mode/('complete.json' if mode == 'teacher' else 'test.json')


def jobs():
    for d in DOMAINS:
        yield d, 'student', []
        yield d, 'teacher', []
        yield d, 'paired', ['student']
        yield d, 'targets', ['student', 'teacher']
        yield d, 'guided', ['targets']
        if d == 'UIEB':
            for mode in CONTROLS:
                yield d, mode, ['targets']


def idle():
    gpu = int(os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0])
    line = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
                                    '--query-gpu=memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True).strip()
    used, util = map(int, line.split(','))
    return used < 400 and util <= 40


def main():
    ROOT.mkdir(exist_ok=True)
    node = socket.gethostname()
    local = open(ROOT/(node+'.lock'), 'a')
    fcntl.flock(local, fcntl.LOCK_EX | fcntl.LOCK_NB)
    while not (ROOT/'STOP').exists():
        if not idle():
            time.sleep(15)
            continue
        pending = False
        for d, mode, dependencies in jobs():
            done = marker(d, mode)
            skipped = ROOT/d/(mode+'.skipped')
            if done.exists() or skipped.exists():
                continue
            pending = True
            if not (ROOT/d/'test.pt').exists() or not all(marker(d, v).exists() for v in dependencies):
                continue
            with open(ROOT/d/(mode+'.lock'), 'a') as guard:
                try:
                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                if done.exists() or skipped.exists():
                    continue
                if mode in CONTROLS + ['guided']:
                    counts = json.loads((ROOT/d/'selection.json').read_text())['accepted']
                    if counts[mode] == 0:
                        skipped.write_text('No accepted correction. See paired control.')
                        continue
                args = ['transfer.py', d] if mode == 'targets' else ['fit.py', d, mode]
                print(time.ctime(), node, 'starting', args, flush=True)
                with open(ROOT/d/(mode+'.log'), 'a') as log:
                    subprocess.run([sys.executable, '-u']+args, stdout=log,
                                   stderr=subprocess.STDOUT, check=True, pass_fds=(guard.fileno(),))
                if not done.is_file():
                    raise RuntimeError(str(done))
                print(time.ctime(), 'finished', args, flush=True)
                break
        else:
            if not pending:
                print('complete', flush=True)
                return
            time.sleep(20)


if __name__ == '__main__':
    main()
