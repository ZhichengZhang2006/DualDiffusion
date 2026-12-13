"""Resume the five-domain full-frame optimization on an available GPU."""
import fcntl
import time
from extensions import MODELS
from finish import finish, gpu_slot
from queue_jobs import ROOT, idle, marker


def main():
    mode = 'reflow_path'
    for domain in ['UIEB', 'EUVP-d', 'LSUI', 'UFO', 'EUVP-s']:
        if marker(domain, mode).exists():
            continue
        if (ROOT/'STOP').exists() or not idle():
            return
        print(time.ctime(), domain, 'full training', flush=True)
        if not gpu_slot(['train_reflow.py', domain], domain+'/'+mode+'.log'):
            return
        if not marker(domain, mode).exists():
            return
    prior = tuple(MODELS)[:list(MODELS).index(mode)]
    if all((ROOT/'UIEB'/m/'latency.json').exists() for m in prior):
        finish(mode, prior)


if __name__ == '__main__':
    with open(ROOT/'reflow_queue.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
