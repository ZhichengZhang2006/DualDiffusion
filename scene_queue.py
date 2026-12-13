"""Finish the scene-aware model on shared storage without duplicating training."""
import fcntl
import sys
import time

from finish import finish, run
from extensions import MODELS
from queue_jobs import ROOT, DOMAINS, marker

VIEWS = '--views' in sys.argv
REGION = '--region' in sys.argv
GUARD = '--guard' in sys.argv
LUMA = '--luma' in sys.argv
BUDGET = '--budget' in sys.argv
COUPLED = '--coupled' in sys.argv
DETAIL = '--detail' in sys.argv
OFFSET = '--offset' in sys.argv
REFIT = '--refit' in sys.argv
PYRAMID = '--pyramid' in sys.argv
ADAPTIVE = '--range' in sys.argv
RISK = '--risk' in sys.argv
requested = [name for name, (flag, _, _) in MODELS.items() if '--'+flag in sys.argv]
if len(requested) > 1 or (requested and '--factor' in sys.argv):
    raise SystemExit('Choose one variant per queue')
FACTOR = '--factor' in sys.argv or bool(requested)
if FACTOR and '--compact' in sys.argv:
    raise SystemExit('Choose one variant per queue')
COMPACT = '--compact' in sys.argv or FACTOR
if sum((VIEWS, REGION, GUARD, LUMA, BUDGET, COUPLED, DETAIL, OFFSET, REFIT, PYRAMID, ADAPTIVE, RISK, COMPACT)) > 1:
    raise SystemExit('Choose one variant per queue')
MODE = 'scene_views' if VIEWS else 'scene_clip'
PREFIX = 'scene_views' if VIEWS else 'scene'
PARENTS = ('scale_clip', 'scale_adapt', 'transport_clip')
if VIEWS:
    PARENTS += ('scene_clip',)
if REGION or GUARD:
    MODE, PREFIX = 'region_diff', 'region'
    PARENTS += ('scene_clip', 'scene_views')
if GUARD:
    MODE = PREFIX = 'region_guard'
    PARENTS += ('region_diff',)
if LUMA:
    MODE, PREFIX = 'luma_diff', 'luma'
    PARENTS += ('scene_clip', 'scene_views', 'region_diff', 'region_guard')
if COUPLED:
    MODE, PREFIX = 'coupled_diff', 'coupled'
    PARENTS += ('scene_clip', 'scene_views', 'region_diff', 'region_guard', 'luma_diff')
if DETAIL or OFFSET or REFIT or PYRAMID or ADAPTIVE or RISK or COMPACT:
    MODE, PREFIX = 'spectral_detail', 'detail'
    PARENTS += ('scene_clip', 'scene_views', 'region_diff', 'region_guard', 'luma_diff', 'coupled_diff')
if OFFSET or REFIT or PYRAMID or ADAPTIVE or RISK or COMPACT:
    MODE, PREFIX = 'offset_detail', 'offset'
    PARENTS += ('spectral_detail',)
if REFIT or PYRAMID or ADAPTIVE or RISK or COMPACT:
    MODE, PREFIX = 'offset_fit', 'refit'
    PARENTS += ('offset_detail',)
if PYRAMID or ADAPTIVE or RISK or COMPACT:
    MODE, PREFIX = 'pyramid_detail', 'pyramid'
    PARENTS += ('offset_fit',)
if ADAPTIVE or RISK or COMPACT:
    MODE = PREFIX = 'adaptive_range'
    PARENTS += ('pyramid_detail',)
if RISK or COMPACT:
    MODE = PREFIX = 'risk_detail'
    PARENTS += ('adaptive_range',)
if COMPACT:
    MODE, PREFIX = 'compact_detail', 'compact'
    PARENTS += ('risk_detail',)
if FACTOR:
    MODE, PREFIX = 'factor_detail', 'factor'
    PARENTS += ('compact_detail',)
if requested:
    MODE = requested[0]
    PREFIX = MODELS[MODE][0]
    PARENTS += ('factor_detail',)+tuple(MODELS)[:list(MODELS).index(MODE)]
if BUDGET:
    MODE = PREFIX = 'edge_budget'
    PARENTS += ('scene_clip', 'scene_views', 'region_diff', 'region_guard', 'luma_diff', 'edge_clip')
TAGS = (('UIEB', 'CH60'), ('UIEB', 'U45'), ('LSUI', 'sift'),
        ('EUVP-s', 'extra'), ('EUVP-d', 'extra'))


def evaluate_variant(domain, source):
    import torch
    from fit import setup, load, write, measure
    from pairs import save
    from scene_clip import SceneViews
    from region_diffusion import RegionGuard
    from edge_budget import EdgeBudget, compare
    from spectral_detail import OffsetDetail
    from adaptive_range import AdaptiveRange
    from risk_detail import RiskDetail, fit_risk
    setup()
    torch.set_num_threads(2)
    folder = ROOT/domain/MODE
    folder.mkdir(exist_ok=True)
    parent = load(ROOT/domain/source/'best.pt')
    cls = {'region_guard': RegionGuard, 'scene_views': SceneViews,
           'edge_budget': EdgeBudget, 'offset_detail': OffsetDetail,
           'adaptive_range': AdaptiveRange, 'risk_detail': RiskDetail}[MODE]
    net = cls().eval().to(memory_format=torch.channels_last)
    if RISK:
        net.load_state_dict(dict(net.state_dict(), **parent['net']))
        summary = fit_risk(net, ROOT/domain)
        write(summary, folder/'validation.json')
        parent = dict(net=net.state_dict(), step=parent['step'])
        print(domain, MODE, summary, flush=True)
    else:
        net.load_state_dict(parent['net'])
    save(parent, folder/'best.pt')
    write(dict(step=parent['step'], steps=parent['step'], device='cpu', source=source),
          folder/'progress.json')
    images = load(ROOT/domain/'test.pt')['images']
    if BUDGET or ADAPTIVE:
        if ADAPTIVE:
            from adaptive_range import compare
        scores, changes = compare(net, images)
        write(dict(source=source, step=parent['step'], **changes), folder/'changes.json')
        print(domain, MODE, changes, flush=True)
    else:
        scores = measure(net, images)
    result = dict(step=parent['step'], **scores)
    write(result, folder/'test.json')
    print(domain, MODE, result, flush=True)


def cpu():
    while not (ROOT/'STOP').exists():
        for d in DOMAINS:
            if COMPACT:
                continue
            if PYRAMID:
                if (marker(d, 'offset_fit').exists() and not marker(d, MODE).exists()
                        and (ROOT/d/'pyramid_fit/complete.json').exists()):
                    run(['train_pyramid.py', d], d+'/'+MODE+'.log')
                continue
            if REFIT:
                if marker(d, 'spectral_detail').exists() and not marker(d, MODE).exists():
                    run(['train_detail.py', '--offset', d], d+'/'+MODE+'.log')
                continue
            if DETAIL:
                if (ROOT/d/'detail_fit/complete.json').exists() and not marker(d, MODE).exists():
                    run(['train_detail.py', d], d+'/'+MODE+'.log')
                continue
            if VIEWS or GUARD or BUDGET or OFFSET or ADAPTIVE or RISK:
                source = {'scene_views': 'scene_clip', 'region_guard': 'region_diff',
                          'adaptive_range': 'pyramid_detail', 'risk_detail': 'pyramid_detail',
                          'edge_budget': 'edge_clip', 'offset_detail': 'spectral_detail'}[MODE]
                if marker(d, source).exists() and not marker(d, MODE).exists():
                    evaluate_variant(d, source)
                continue
            if marker(d, MODE).exists() or not marker(d, 'scale_adapt').exists():
                continue
            if not (ROOT/d/(PREFIX+'_fit')/'complete.json').exists():
                continue
            args = ['train_scene.py', d]
            if REGION or LUMA or COUPLED:
                args.append('--'+PREFIX)
            run(args, d+'/'+MODE+'.log')
        if marker('UIEB', MODE).exists() and not (ROOT/'UIEB'/MODE/'resources.json').exists():
            run(['efficiency.py', MODE], PREFIX+'_quality.log')
        if any(marker(d, MODE).exists() and not (ROOT/d/MODE/(tag+'.json')).exists()
               for d, tag in TAGS):
            run(['quality.py', MODE], PREFIX+'_quality.log')
        if all(marker(d, MODE).exists() for d in DOMAINS) and all(
                (ROOT/d/MODE/(tag+'.json')).exists() for d, tag in TAGS):
            return
        time.sleep(30)


def gpu():
    while not (ROOT/'STOP').exists():
        if all((ROOT/'UIEB'/m/'latency.json').exists() for m in PARENTS):
            finish(MODE, PARENTS)
            return
        time.sleep(45)


if __name__ == '__main__':
    is_cpu = '--cpu' in sys.argv
    with open(ROOT/(PREFIX+('_cpu.lock' if is_cpu else '_gpu.lock')), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (cpu if is_cpu else gpu)()
