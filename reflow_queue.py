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


def main(tide=False):
    mode = 'tide_path' if tide else 'reflow_path'
    args = ['train_reflow.py', '--tide'] if tide else ['train_reflow.py']
    for domain in ['UIEB', 'EUVP-d', 'LSUI', 'UFO', 'EUVP-s']:
        if marker(domain, mode).exists():
            continue
        if tide and not marker(domain, 'reflow_path').exists():
            return
        if (ROOT/'STOP').exists() or not idle():
            return
        if tide and not ready_pass():
            return
        print(time.ctime(), domain, 'full training', flush=True)
        if not gpu_slot(args+[domain], domain+'/'+mode+'.log'):
            return
        if not marker(domain, mode).exists():
            return
        if not after_release():
            return
    if tide and not ready_pass():
        return
    prior = tuple(MODELS)[:list(MODELS).index(mode)]
    if all((ROOT/'UIEB'/m/'latency.json').exists() for m in prior):
        finish(mode, prior)


if __name__ == '__main__':
    tide = '--tide' in sys.argv
    with open(ROOT/('tide_queue.lock' if tide else 'reflow_queue.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(tide)
