"""Sequential GPU training and independent evaluation for the rank-aware backbone."""
import fcntl
import subprocess
import time

from finish import finish, gpu_slot, run
from queue_jobs import DOMAINS, ROOT, marker


def main(mode):
    flag, steps = ('--field', '8000') if mode == 'field_clip' else ('--tone', '6400')
    order = ['LSUI', 'UIEB', 'UFO', 'EUVP-d', 'EUVP-s']
    assert set(order) == set(DOMAINS)
    for d in order:
        path = ROOT/d/(mode+'.log')
        while not (ROOT/'STOP').exists() and not marker(d, mode).exists():
            offset = path.stat().st_size if path.exists() else 0
            try:
                if gpu_slot(['joint.py', d, flag, '--steps', steps], str(path.relative_to(ROOT))):
                    if not marker(d, mode).exists():
                        raise RuntimeError('Training ended without an independent test')
                    print(time.ctime(), d, 'finished', flush=True)
                    break
            except subprocess.CalledProcessError:
                with open(path, 'rb') as log:
                    log.seek(offset)
                    msg = log.read()
                if b'bind: Address already in use' not in msg or b'cudaGetDeviceCount' not in msg:
                    raise
                print('Driver address busy, waiting', flush=True)
            time.sleep(30)
        if (ROOT/'STOP').exists():
            return
    # Earlier candidates are independently scored. The detector is only
    # launched when the remaining four results can still meet the goal.
    earlier = ('joint', 'palette_rank', 'texture_rank')
    finish(mode, earlier+('tone_joint',) if mode == 'field_clip' else earlier)


def quality(mode):
    log = 'field_quality.log' if mode == 'field_clip' else 'tone_quality.log'
    while not (ROOT/'STOP').exists():
        if marker('UIEB', mode).exists() and not (ROOT/'UIEB'/mode/'resources.json').exists():
            run(['efficiency.py', mode], log)
        pending = any(marker(d, mode).exists() and not (ROOT/d/mode/(tag+'.json')).exists()
                      for d, tag in [('UIEB', 'CH60'), ('UIEB', 'U45'), ('LSUI', 'sift'),
                                     ('EUVP-d', 'extra'), ('EUVP-s', 'extra')])
        if pending:
            run(['quality.py', mode], log)
        elif all(marker(d, mode).exists() for d in DOMAINS):
            return
        time.sleep(45)


if __name__ == '__main__':
    import sys
    cpu = '--quality' in sys.argv
    field = '--field' in sys.argv
    name = ('field' if field else 'tone')+('_quality.lock' if cpu else '_queue.lock')
    with open(ROOT/name, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (quality if cpu else main)('field_clip' if field else 'tone_joint')
