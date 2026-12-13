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
        path = ROOT/log
        offset = path.stat().st_size if path.exists() else 0
        try:
            run(args, log, True, lock)
        except subprocess.CalledProcessError:
            # On shared virtual GPUs an external job can acquire the driver
            # address after idle() and before CUDA initialization. Only defer
            # this specific failure of a latency measurement.
            if args[0] != 'efficiency.py':
                raise
            with open(path, 'rb') as stream:
                stream.seek(offset)
                failure = stream.read()
            if b'bind: Address already in use' not in failure or b'cudaGetDeviceCount' not in failure:
                raise
            print(time.ctime(), args[1], 'driver busy during timing, waiting for GPU', flush=True)
            return False
    return True


def eligible(rows):
    first, top3 = [sum(r[2] <= k for r in rows) for k in (1, 3)]
    remaining = 37-len(rows)
    return first+remaining >= 15 and top3+remaining >= 30


def finish(mode, earlier=()):
    targets = read(ROOT/'thresholds.json')
    if not targets:
        raise RuntimeError('Supply local ranking thresholds before starting the final queue')
    print(time.ctime(), 'Waiting for', mode, 'results across', DOMAINS, flush=True)
    while not (ROOT/'STOP').exists():
        if mode == 'views':
            for domain in DOMAINS:
                if marker(domain, 'joint').exists() and not marker(domain, mode).exists():
                    run(['views.py', domain], domain+'/views.log')
        if mode == 'anchor_rank':
            for domain in DOMAINS:
                if marker(domain, 'joint').exists() and not marker(domain, mode).exists():
                    run(['anchors.py', domain, '--mode', mode, '--score'], domain+'/anchor_rank.log')
        if not all(marker(d, mode).exists() for d in DOMAINS):
            time.sleep(60)
            continue
        missing = [(d, tag) for d, tag in [('UIEB', 'CH60'), ('UIEB', 'U45'),
                                           ('EUVP-s', 'extra'), ('EUVP-d', 'extra'), ('LSUI', 'sift')]
                   if not (ROOT/d/mode/(tag+'.json')).exists()]
        if missing:
            run(['quality.py', mode], 'quality_final.log')
        if not (ROOT/'UIEB'/mode/'resources.json').exists():
            run(['efficiency.py', mode], 'quality_final.log')
        if any(not marker(d, m).exists() and not (ROOT/d/(m+'.skipped')).exists()
               for d, m, _ in jobs(joint=True)):
            time.sleep(60)
            continue
        if not (ROOT/'UIEB'/mode/'latency.json').exists():
            if not gpu_slot(['efficiency.py', mode, '--device', 'cuda'], 'latency.log'):
                time.sleep(30)
                continue
        rows = score(ROOT, mode, targets)
        known = [r for r in rows if r[0]['group'] != 'DUO']
        if len(known) != 33:
            print('Waiting for all non-DUO measurements', len(known), flush=True)
            time.sleep(60)
            continue
        if len(rows) == 37:
            print(time.ctime(), 'All', mode, 'results recorded', flush=True)
            return
        first, top3 = [sum(r[2] <= k for r in known) for k in (1, 3)]
        if first+4 < 15 or top3+4 < 30:
            print('Prioritize the next enhancement candidate. Even four DUO wins would give',
                  first+4, 'first and', top3+4, 'top three.', flush=True)
            return
        if earlier:
            feasible = [score(ROOT, prev, targets) for prev in earlier]
            if any(eligible(previous) for previous in feasible):
                if any(len(previous) == 37 and eligible(previous) for previous in feasible):
                    print('A preceding method already attained the ranking target.', flush=True)
                    return
                time.sleep(60)
                continue
            if not (ROOT/'DUO'/mode/'export.json').exists():
                if not gpu_slot(['duo_data.py', '--mode', mode, '--device', 'cuda'],
                                'DUO/'+mode+'_export.log'):
                    time.sleep(30)
                continue
        if not (ROOT/'DUO'/mode/'export.json').exists():
            time.sleep(60)
            continue
        if not gpu_slot(['duo_train.py', mode], 'DUO/'+mode+'_train.log'):
            time.sleep(30)


def texture_domains(evaluate):
    mode = 'texture_rank'
    print(time.ctime(), 'Waiting for palette_rank and spatial corrections', flush=True)
    while not (ROOT/'STOP').exists():
        if any((ROOT/d/'palette_rank/inactive.json').exists() for d in DOMAINS):
            print('No complete palette_rank candidate, stopping dependent run.', flush=True)
            return
        if not evaluate:
            for d in DOMAINS:
                if marker(d, mode).exists() or not marker(d, 'palette_rank').exists():
                    continue
                if not marker(d, 'spatial_rank').exists():
                    run(['train_spatial.py', d, 'spatial_rank'], d+'/spatial_rank.log')
                if not (ROOT/'STOP').exists():
                    run(['preserve.py', d, mode], d+'/texture_rank.log')
        if all(marker(d, mode).exists() for d in DOMAINS):
            break
        time.sleep(60)
    if evaluate and not (ROOT/'STOP').exists():
        earlier = ('joint', 'views', 'anchor_single', 'anchor_clip', 'anchor_all',
                   'anchor_rank', 'palette_rank', 'palette')
        finish(mode, tuple(m for m in earlier if not any(
            (ROOT/d/m/'inactive.json').exists() for d in DOMAINS)))


def compare_palettes():
    modes = ('palette_rank', 'palette')
    sources = {'palette_rank': 'anchor_rank', 'palette': 'joint'}
    print(time.ctime(), 'Waiting for each domain to fit palette models', flush=True)
    while not (ROOT/'STOP').exists():
        for domain in DOMAINS:
            pending = [m for m in modes if marker(domain, sources[m]).exists()
                       and not marker(domain, m).exists()
                       and not (ROOT/domain/m/'inactive.json').exists()]
            if pending:
                run(['train_palette.py', domain, *pending, '--score'], domain+'/palette_fit.log')
        if all(marker(d, m).exists() or (ROOT/d/m/'inactive.json').exists()
               for d in DOMAINS for m in modes):
            break
        time.sleep(60)
    earlier = ('joint', 'views', 'anchor_single', 'anchor_clip', 'anchor_all', 'anchor_rank')
    for mode in modes:
        if not all(marker(d, mode).exists() for d in DOMAINS):
            print('Skipping incomplete candidate with inactive calibration', mode, flush=True)
            continue
        finish(mode, earlier)
        earlier += (mode,)


def compare_anchors():
    modes = ('anchor_single', 'anchor_clip', 'anchor_all')
    print(time.ctime(), 'Waiting for joint weights for reference calibration', flush=True)
    while not (ROOT/'STOP').exists():
        for domain in DOMAINS:
            if marker(domain, 'joint').exists() and not all(marker(domain, m).exists() for m in modes):
                run(['anchors.py', domain, '--include-single', '--score'], domain+'/anchors.log')
        if all(marker(d, m).exists() for d in DOMAINS for m in modes):
            break
        time.sleep(60)
    for i, mode in enumerate(modes):
        finish(mode, ('joint', 'views')+modes[:i])


if __name__ == '__main__':
    variant = 'anchors' if '--anchors' in sys.argv else ('views' if '--views' in sys.argv else 'joint')
    if '--rank' in sys.argv:
        variant = 'anchor_rank'
    if '--palettes' in sys.argv:
        variant = 'palettes'
    if '--texture-cpu' in sys.argv or '--texture' in sys.argv:
        variant = 'texture_cpu' if '--texture-cpu' in sys.argv else 'texture'
    name = 'finish.lock' if variant == 'joint' else 'finish_'+variant+'.lock'
    with open(ROOT/name, 'a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if variant in ('texture_cpu', 'texture'):
            texture_domains(evaluate=variant == 'texture')
        elif variant == 'palettes':
            compare_palettes()
        elif variant == 'anchors':
            compare_anchors()
        elif variant == 'anchor_rank':
            finish(variant, ('joint', 'views', 'anchor_single', 'anchor_clip', 'anchor_all'))
        else:
            finish(variant, ('joint',) if variant == 'views' else ())
