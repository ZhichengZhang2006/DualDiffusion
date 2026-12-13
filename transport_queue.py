"""CPU curve fitting and scoring, with separate GPU timing after the main queue."""
import fcntl
import sys
import time

from finish import finish, run
from queue_jobs import ROOT, DOMAINS, marker

MODE = 'transport_clip'


def cpu():
    from transport_clip import fit_curve
    for domain in DOMAINS:
        if (ROOT/'STOP').exists():
            return
        fit_curve(ROOT/domain)
    while not (ROOT/'STOP').exists():
        for d in DOMAINS:
            if not marker(d, 'scale_adapt').exists() or marker(d, MODE).exists():
                continue
            run(['train_transport.py', d], d+'/transport_clip.log')
            if d == 'UIEB':
                run(['efficiency.py', MODE], 'transport_quality.log')
            run(['quality.py', MODE], 'transport_quality.log')
        if all(marker(d, MODE).exists() for d in DOMAINS):
            return
        time.sleep(30)


def gpu():
    while not (ROOT/'STOP').exists():
        if all((ROOT/'UIEB'/m/'latency.json').exists() for m in ('scale_clip', 'scale_adapt')):
            finish(MODE, ('scale_clip', 'scale_adapt'))
            return
        time.sleep(45)


if __name__ == '__main__':
    fit = '--cpu' in sys.argv or '--fit-only' in sys.argv
    with open(ROOT/('transport_cpu.lock' if fit else 'transport_gpu.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if '--fit-only' in sys.argv:
            from transport_clip import fit_curve
            for domain in DOMAINS:
                if (ROOT/'STOP').exists():
                    break
                fit_curve(ROOT/domain)
        else:
            (cpu if fit else gpu)()
