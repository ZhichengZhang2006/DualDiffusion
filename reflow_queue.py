"""Resume the five-domain full-frame optimization on an available GPU."""
import fcntl
import sys
import time
from extensions import MODELS
from finish import eligible, finish, gpu_slot
from queue_jobs import DOMAINS, ROOT, idle, marker
from standings import read, score


def after_release():
    # Utilization readings can lag a completed process. Only wait for a
    # short interval after our own job. The slot still rechecks the GPU.
    for _ in range(5):
        time.sleep(2)
        if (ROOT/'STOP').exists():
            return False
        if idle():
            return True
    return False


def ready_pass():
    """Use gaps between training domains for completed CPU candidates."""
    targets = read(ROOT/'thresholds.json')
    if not targets:
        return True
    modes = tuple(MODELS)
    start = modes.index('flow_prior')
    for i in range(start, len(modes)):
        mode = modes[i]
        if not all(marker(d, mode).exists() for d in DOMAINS):
            continue
        rows = score(ROOT, mode, targets)
        if len(rows) == 37 and eligible(rows):
            return False
        if len(rows) == 32 and not (ROOT/'UIEB'/mode/'latency.json').exists():
            if (ROOT/'STOP').exists() or not idle():
                return False
            if not gpu_slot(['efficiency.py', mode, '--device', 'cuda'], 'latency.log'):
                return False
            if not after_release():
                return False
            rows = score(ROOT, mode, targets)
        if len(rows) != 33 or not eligible(rows):
            continue
        # The existing detection queue gives priority to previous candidates.
        # Never wait here for a CPU-only worker while GPU training is ready.
        if any(eligible(score(ROOT, earlier, targets)) for earlier in modes[:i]):
            continue
        finish(mode, modes[:i])
        if eligible(score(ROOT, mode, targets)):
            return False
    return True


def main(stage):
    mode = stage+'_path'
    parent = {'tide': 'reflow_path', 'tangent': 'tide_path'}.get(stage)
    args = ['train_reflow.py']
    if parent:
        args.append('--'+stage)
    for domain in ['UIEB', 'EUVP-d', 'LSUI', 'UFO', 'EUVP-s']:
        if marker(domain, mode).exists():
            continue
        if parent and not marker(domain, parent).exists():
            return
        if (ROOT/'STOP').exists() or not idle():
            return
        if parent and not ready_pass():
            return
        print(time.ctime(), domain, 'full training', flush=True)
        if not gpu_slot(args+[domain], domain+'/'+mode+'.log'):
            return
        if not marker(domain, mode).exists():
            return
        if not after_release():
            return
    if parent and not ready_pass():
        return
    prior = tuple(MODELS)[:list(MODELS).index(mode)]
    if all((ROOT/'UIEB'/m/'latency.json').exists() for m in prior):
        finish(mode, prior)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--tide', action='store_true')
    stages.add_argument('--tangent', action='store_true')
    parser.add_argument('--after-tide', action='store_true')
    flags = parser.parse_args()
    stage = 'tangent' if flags.tangent else 'tide' if flags.tide else 'reflow'
    if flags.after_tide and not flags.tangent:
        parser.error('--after-tide requires --tangent')
    with open(ROOT/(stage+'_queue.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if flags.after_tide:
            print(time.ctime(), 'Waiting for tide queue release', flush=True)
            with open(ROOT/'tide_queue.lock', 'a') as previous:
                fcntl.flock(previous, fcntl.LOCK_SH)
                if not all(marker(d, 'tide_path').exists() for d in DOMAINS):
                    raise SystemExit('Tide incomplete, resume it first')
                if not after_release():
                    raise SystemExit('GPU busy or stopped')
        main(stage)
