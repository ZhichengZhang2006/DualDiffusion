"""Complete the joint candidate's quality, latency and detection measurements."""
import fcntl
import os
import socket
import subprocess
import sys
import time

from queue_jobs import ROOT, DOMAINS, jobs, marker, idle
from standings import score, read


def run(args, log, gpu=False, lock=None):
    env = dict(os.environ)
    if not gpu:
        env['CUDA_VISIBLE_DEVICES'] = ''
    print(time.ctime(), args, flush=True)
    with open(ROOT/log, 'a') as output:
        subprocess.run([sys.executable, '-u', *args], env=env, stdout=output,
                       stderr=subprocess.STDOUT, check=True,
                       pass_fds=() if lock is None else (lock.fileno(),))


def gpu_slot(args, log):
    if not idle():
        return False
    with open(ROOT/(socket.gethostname()+'.lock'), 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        if not idle() or (ROOT/'STOP').exists():
            return False
        run(args, log, True, lock)
    return True


def finish():
    targets = read(ROOT/'thresholds.json')
    if not targets:
        raise RuntimeError('Supply local ranking thresholds before starting the final queue')
    print(time.ctime(), 'Waiting for joint results across', DOMAINS, flush=True)
    while not (ROOT/'STOP').exists():
        if not all(marker(d, 'joint').exists() for d in DOMAINS):
            time.sleep(60)
            continue
        missing = [(d, tag) for d, tag in [('UIEB', 'CH60'), ('UIEB', 'U45'),
                                           ('EUVP-s', 'extra'), ('EUVP-d', 'extra'), ('LSUI', 'sift')]
                   if not (ROOT/d/'joint'/(tag+'.json')).exists()]
        if missing:
            run(['quality.py', 'joint'], 'quality_final.log')
        if not (ROOT/'UIEB/joint/resources.json').exists():
            run(['efficiency.py', 'joint'], 'quality_final.log')
        if any(not marker(d, m).exists() and not (ROOT/d/(m+'.skipped')).exists()
               for d, m, _ in jobs(joint=True)):
            time.sleep(60)
            continue
        if not (ROOT/'UIEB/joint/latency.json').exists():
            if not gpu_slot(['efficiency.py', 'joint', '--device', 'cuda'], 'latency.log'):
                time.sleep(30)
                continue
        rows = score(ROOT, 'joint', targets)
        known = [r for r in rows if r[0]['group'] != 'DUO']
        if len(known) != 33:
            print('Waiting for all non-DUO measurements', len(known), flush=True)
            time.sleep(60)
            continue
        if len(rows) == 37:
            print(time.ctime(), 'All joint results recorded', flush=True)
            return
        first, top3 = [sum(r[2] <= k for r in known) for k in (1, 3)]
        if first+4 < 15 or top3+4 < 30:
            print('Prioritize the next enhancement candidate. Even four DUO wins would give',
                  first+4, 'first and', top3+4, 'top three.', flush=True)
            return
        if not (ROOT/'DUO/joint/export.json').exists():
            time.sleep(60)
            continue
        if not gpu_slot(['duo_train.py', 'joint'], 'DUO/joint_train.log'):
            time.sleep(30)


if __name__ == '__main__':
    with open(ROOT/'finish.lock', 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finish()
