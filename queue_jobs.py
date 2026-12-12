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
    if mode == 'local_targets':
        return ROOT/d/'local.pt'
    if mode == 'targets':
        return ROOT/d/'targets.pt'
    return ROOT/d/mode/('complete.json' if mode == 'teacher' else 'test.json')


def jobs(joint=False):
    for d in DOMAINS:
        yield d, 'student', []
        yield d, 'teacher', []
        yield d, 'paired', ['student']
        yield d, 'targets', ['student', 'teacher']
        yield d, 'local_targets', ['targets']
        yield d, 'local_clip', ['local_targets']
        if joint:
            yield d, 'joint', ['bands', 'local_targets']
        if d == 'UIEB':
            yield d, 'local', ['local_targets']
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


def release_cpu_workers():
    # On virtual GPUs even a CPU-only PyTorch fit may own the driver's
    # address. Ask live, lock-holding fits to save at the next step.
    for d, mode, _ in jobs(joint=True):
        folder = ROOT/d/mode
        if not (folder/'cpu.active').exists() or marker(d, mode).exists():
            continue
        with open(ROOT/d/(mode+'.lock'), 'a') as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if (folder/'cpu.active').exists():
                    (folder/'gpu.request').touch()
                    print(time.ctime(), 'checkpoint CPU fit for GPU handoff', d, mode, flush=True)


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
        for d, mode, dependencies in jobs(joint='--joint' in sys.argv):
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
                    folder = ROOT/d/mode
                    if (folder/'cpu.active').exists() and not (folder/'gpu.request').exists():
                        try:
                            (folder/'gpu.request').touch(exist_ok=False)
                        except FileExistsError:
                            continue
                        print('requesting handoff', d, mode, flush=True)
                        fcntl.flock(guard, fcntl.LOCK_EX)
                    else:
                        continue
                if mode not in ['local_targets', 'targets']:
                    (ROOT/d/mode/'gpu.request').unlink(missing_ok=True)
                    (ROOT/d/mode/'cpu.active').unlink(missing_ok=True)
                if done.exists() or skipped.exists():
                    continue
                if mode in CONTROLS + ['guided']:
                    counts = json.loads((ROOT/d/'selection.json').read_text())['accepted']
                    if counts[mode] == 0:
                        skipped.write_text('No accepted correction. See paired control.')
                        continue
                if mode in ('local', 'local_clip'):
                    if json.loads((ROOT/d/'local.json').read_text())['accepted'] == 0:
                        skipped.write_text('No cells accepted')
                        continue
                if mode == 'joint':
                    args = ['joint.py', d]
                elif mode == 'local_targets':
                    args = ['local_transfer.py', d, '--device', 'cuda', '--scheduled']
                else:
                    args = ['transfer.py', d] if mode == 'targets' else ['fit.py', d, mode]
                print(time.ctime(), node, 'starting', args, flush=True)
                with open(ROOT/d/(mode+'.log'), 'a+b') as log:
                    start = log.tell()
                    result = subprocess.run([sys.executable, '-u']+args, stdout=log,
                                            stderr=subprocess.STDOUT, pass_fds=(guard.fileno(),))
                    if result.returncode:
                        # A competing process may have acquired the virtual GPU
                        # after the idle check. Only handle this specific failure.
                        log.seek(max(start, log.tell()-16384))
                        tail = log.read()
                        if (b'bind: Address already in use' in tail and
                                b'cudaGetDeviceCount' in tail and b'driver shutting down' in tail):
                            print(time.ctime(), 'GPU initialization conflict, requeue', args, flush=True)
                            if idle():
                                release_cpu_workers()
                            time.sleep(45)
                            break
                        result.check_returncode()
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
