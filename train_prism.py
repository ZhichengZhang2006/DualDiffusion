"""Estimate the RGB transfer operators and run full paired evaluation."""
import fcntl
import sys
import time

from finish import gpu_slot
from queue_jobs import DOMAINS, ROOT, idle, marker
from reflow_queue import after_release, ready_pass


def train(domain):
    import torch
    from fit import SEED, setup, load, write, measure_final
    from pairs import save
    from prism_path import PrismPath
    from train_gradient import fit
    setup()
    root = ROOT/domain
    out = root/'prism_path'
    out.mkdir(exist_ok=True)
    if (out/'test.json').exists():
        return
    model = PrismPath().eval()
    if not (out/'best.pt').exists():
        parent = load(root/'tangent_path/best.pt')
        model.load_state_dict(dict(model.state_dict(), **parent['net']))
        # The training-only quantile curves do not depend on the enhancer.
        model.reference.copy_(load(root/'gradient_path/best.pt')['net']['reference'])
        prior = model.learn_prior(root)
        model.cuda()
        with torch.no_grad():
            info = model.learn_transfer(root)
        cfg = dict(seed=SEED, domain=domain, parent='tangent_path', parent_step=parent['step'],
                   reference='gradient_path', **prior, **info)
        write(cfg, out/'config.json')
        print(domain, 'transfer', cfg, flush=True)
        stats = fit(root, model, out, joint=True)
        if stats is None:
            return
        write(stats, out/'validation.json')
        save(dict(net=model.state_dict(), step=stats['n']), out/'best.pt')
        print(domain, 'selected', stats, flush=True)
    state = load(out/'best.pt')
    model.load_state_dict(state['net'])
    result = measure_final(model.cuda(), load(root/'test.pt')['images'], out, state['step'])
    write(result, out/'test.json')
    print(domain, 'test', result, flush=True)


def queue(stage='prism', predecessor='tangent'):
    print(time.ctime(), 'Waiting for', predecessor, 'queue release', flush=True)
    with open(ROOT/(predecessor+'_queue.lock'), 'a') as previous:
        fcntl.flock(previous, fcntl.LOCK_SH)
        if not all(marker(d, predecessor+'_path').exists() for d in DOMAINS):
            raise SystemExit(predecessor+' incomplete, resume it first')
    if not after_release():
        return
    for domain in ['UIEB', 'EUVP-d', 'LSUI', 'UFO', 'EUVP-s']:
        if marker(domain, stage+'_path').exists():
            continue
        if (ROOT/'STOP').exists() or not idle() or not ready_pass():
            return
        if not gpu_slot(['train_'+stage+'.py', domain], domain+'/'+stage+'_path.log'):
            return
        if not marker(domain, stage+'_path').exists() or not after_release():
            return
    ready_pass()


if __name__ == '__main__':
    if len(sys.argv) == 1:
        with open(ROOT/'prism_queue.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            queue()
    elif len(sys.argv) == 2 and sys.argv[1] in DOMAINS:
        train(sys.argv[1])
    else:
        raise SystemExit('Use train_prism.py to queue all domains or supply one domain')
