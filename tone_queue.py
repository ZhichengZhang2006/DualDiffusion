"""Sequential GPU training and independent evaluation for the rank-aware backbone."""
import fcntl
import subprocess
import time

from finish import finish, gpu_slot, run
from queue_jobs import DOMAINS, ROOT, marker


def main(mode):
    flag, steps = ('--field', '8000') if mode == 'field_clip' else ('--tone', '6400')
    order = ['LSUI', 'UIEB', 'UFO', 'EUVP-d', 'EUVP-s']
    if mode == 'edge_clip':
        order = ['UIEB', 'LSUI', 'UFO', 'EUVP-d', 'EUVP-s']
    assert set(order) == set(DOMAINS)
    for d in order:
        if mode == 'grid_clip':
            flag = '--grid'
            steps = {'LSUI': '12800', 'UIEB': '4000', 'EUVP-d': '4800'}.get(d, '8000')
        if mode == 'scale_clip':
            flag = '--scale'
            steps = {'LSUI': '19200', 'UIEB': '4000'}.get(d, '8000')
        if mode == 'edge_clip':
            flag = '--edge'
            steps = {'LSUI': '16000', 'UIEB': '4000'}.get(d, '8000')
        path = ROOT/d/(mode+'.log')
        while not (ROOT/'STOP').exists() and not marker(d, mode).exists():
            if mode == 'edge_clip' and not marker(d, 'region_diff').exists():
                time.sleep(30)
                continue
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
    if mode == 'edge_clip':
        finish(mode, earlier+('tone_joint', 'field_clip', 'grid_clip', 'grid_anchor',
                              'scale_clip', 'scale_adapt', 'transport_clip', 'scene_clip',
                              'scene_views', 'region_diff', 'region_guard'))
    elif mode == 'scale_clip':
        earlier += ('tone_joint', 'field_clip', 'grid_clip', 'grid_anchor')
        finish(mode, earlier)
        finish('scale_adapt', earlier+(mode,))
    elif mode == 'grid_clip':
        earlier += ('tone_joint', 'field_clip')
        finish(mode, earlier)
        finish('grid_anchor', earlier+(mode,))
    else:
        finish(mode, earlier+('tone_joint',) if mode == 'field_clip' else earlier)


def quality(mode):
    if mode in ('grid_clip', 'scale_clip'):
        variant_name = 'grid_anchor' if mode == 'grid_clip' else 'scale_adapt'
        log = mode.split('_')[0]+'_quality.log'
        while not (ROOT/'STOP').exists():
            for d in DOMAINS:
                if marker(d, mode).exists() and not marker(d, variant_name).exists():
                    run([mode+'.py', d], d+'/'+variant_name+'.log')
                    for variant in (mode, variant_name):
                        if d == 'UIEB':
                            run(['efficiency.py', variant], log)
                        run(['quality.py', variant], log)
            if all(marker(d, variant_name).exists() for d in DOMAINS):
                return
            time.sleep(30)
        return
    log = 'field_quality.log' if mode == 'field_clip' else 'tone_quality.log'
    if mode == 'edge_clip':
        log = 'edge_quality.log'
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
    key = 'grid' if '--grid' in sys.argv else ('field' if field else 'tone')
    if '--scale' in sys.argv:
        key = 'scale'
    if '--edge' in sys.argv:
        key = 'edge'
    name = key+('_quality.lock' if cpu else '_queue.lock')
    with open(ROOT/name, 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (quality if cpu else main)({'edge': 'edge_clip', 'scale': 'scale_clip', 'grid': 'grid_clip', 'field': 'field_clip',
                                    'tone': 'tone_joint'}[key])
