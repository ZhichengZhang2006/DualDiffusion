"""Extract numeric cutoffs locally and rank independently trained methods."""
import argparse
import json
import math
from string import ascii_uppercase
import zipfile,xml.etree.ElementTree as ET,re
from pathlib import Path
from extensions import MODELS
def readbook(path):
    with zipfile.ZipFile(path) as f:
        def parse(name):
            return ET.fromstring(f.read(name))
        strings=[''.join(t.text or '' for t in si.findall('.//{*}t')) for si in parse('xl/sharedStrings.xml')] if 'xl/sharedStrings.xml' in f.namelist() else []
        def unpack(c):
            value=c.findtext('{*}v')
            t=c.get('t')
            if t=='s': return strings[int(value)]
            if t=='inlineStr': return ''.join(n.text or '' for n in c.findall('.//{*}t'))
            if value is None or t in ['e','str']: return value
            return float(value)
        for index,sh in enumerate(parse('xl/workbook.xml').find('{*}sheets'),1):
            root=parse('xl/worksheets/sheet%d.xml'%index)
            rows={}
            for row in root.find('{*}sheetData'):
                r={re.sub('[0-9]','',c.get('r')):unpack(c) for c in row.findall('{*}c')}
                rows[int(row.get('r'))]={k:v for k,v in r.items() if v is not None}
            yield index,sh.get('name'),rows


def extract(path):
    result = []
    for sheet, name, rows in readbook(path):
        if sheet not in (1, 2, 4, 5, 6):
            continue
        hdr = 2 if sheet in (1, 2) else 1
        methods = [rows[i] for i in range(hdr+1, hdr+11)]
        baseline, = [r for r in methods if str(r['A']).lower().startswith('mambacue')]
        last = {1:20, 2:11, 4:4, 5:5, 6:2}[sheet]
        group = {4:'Efficiency', 5:'DUO', 6:'SIFT'}.get(sheet)
        for col in ascii_uppercase[1:last]:
            if hdr == 2 and col in rows[1]:
                group = rows[1][col].replace(' ', '')
            key = re.sub('[^a-z0-9_:]', '', rows[hdr][col].strip().lower())
            values = [r[col] for r in methods if isinstance(r.get(col), (float, int))]
            low = key in ('mse', 'niqe', 'params', 'running_time', 'flops')
            result.append(dict(group=group, key=key, low=low, sheet=sheet, col=col,
                               values=sorted(values, reverse=not low), mamba=baseline[col]))
    if len(result) != 37:
        raise ValueError('Expected the 37-metric workbook layout')
    return result


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def metric(root, mode, entry):
    group, key = entry['group'], entry['key']
    if group == 'DUO':
        row = read(root/'DUO'/mode/'metrics.json')
        src = row.get('source', {})
        checkpoint = read(root/'UIEB'/mode/'test.json')
        if (row.get('hw') == [640, 640] and row.get('epoch') == 300 and row.get('split') == 'test'
                and row.get('seed') == 0 and row.get('n') == 1111 and row.get('mode') == mode
                and src.get('domain') == 'UIEB' and src.get('mode') == mode
                and checkpoint and src.get('step') == checkpoint.get('step')):
            return row.get(key)
        return None
    domain = {'C60':'UIEB', 'U45':'UIEB', 'Efficiency':'UIEB', 'UFO-120':'UFO',
              'SIFT':'LSUI'}.get(group, group)
    folder = root/domain/mode
    tested = read(folder/'test.json')
    if tested.get('hw') != [256, 256]:
        return None
    if group in ('C60', 'U45'):
        stem = 'CH60' if group == 'C60' else 'U45'
    elif group == 'Efficiency':
        stem = 'latency' if key == 'running_time' else 'resources'
    elif group == 'SIFT':
        stem = 'sift'
    elif key in ('uiqm', 'uciqe'):
        stem = 'extra'
    else:
        return tested.get(key)
    record = read(folder/(stem+'.json'))
    expected = {'CH60':60, 'U45':45, 'sift':60, 'extra':tested.get('n')}.get(stem)
    if expected and record.get('n') != expected:
        return None
    if (record.get('hw') == [256, 256] and record.get('step') == tested.get('step')
            and record.get('mode') == mode and record.get('domain', domain) == domain):
        return record.get(key)
    return None


def score(root, mode, targets):
    rows = []
    for t in targets:
        v = metric(root, mode, t)
        if v is None or not math.isfinite(v):
            continue
        rank = 1 + sum((other <= v if t['low'] else other >= v) for other in t['values'])
        beats = v < t['mamba'] if t['low'] else v > t['mamba']
        rows.append((t, v, rank, beats))
    return rows


def report(root):
    targets = read(root/'thresholds.json')
    if not targets:
        return []
    modes = ['student', 'paired', 'all_delta', 'local_clip', 'guided', 'local', 'feather', 'colour',
             'colour_pair', 'bands', 'joint', 'water', 'water_pair', 'views', 'phase', 'aligned', 'aligned_pair',
             'anchor_clip', 'anchor_all', 'anchor_single', 'anchor_rank',
             'palette', 'palette_rgb', 'palette_rank', 'spatial_rank', 'spatial_rgb',
             'preserve_rank', 'preserve_rgb', 'texture_rank', 'texture_rgb', 'texture_views',
             'moment_clip', 'moment_plain', 'tone_joint', 'field_clip', 'grid_clip', 'grid_anchor',
             'scale_clip', 'scale_adapt', 'transport_clip', 'scene_clip', 'scene_views',
             'region_diff', 'region_guard', 'edge_clip', 'luma_diff', 'edge_budget', 'coupled_diff',
             'spectral_detail', 'offset_detail', 'offset_fit', 'pyramid_detail', 'adaptive_range', 'risk_detail',
             'compact_detail', 'factor_detail', *MODELS]
    lines = ['## UIE-data 排名', '',
             '单个方案独立插入工作簿主表。重复的效率列统一按 Sheet4 计算。排除消融表和原始图行，'
             '同分排在已有值之后，缺测项不计胜。DUO 使用 640×640，其余测试使用 256×256。'
             '原表可能包含不同测试尺寸和量纲，保留其原始数值。', '',
             '| 方案 | 已测 | 第一 | 前三 | 超过原表 MambaCue |',
             '|---|---:|---:|---:|---:|']
    details = []
    for mode in modes:
        rows = score(root, mode, targets)
        if not rows:
            continue
        counts = [sum(r[2] <= k for r in rows) for k in [1, 3]] + [sum(r[3] for r in rows)]
        lines.append(f'| {mode} | {len(rows)}/37 | {counts[0]} | {counts[1]} | {counts[2]} |')
        details += ['', '### '+mode, '',
                    '| 任务 | 指标 | 实测 | 排名 | MambaCue | 第一门槛 | 前三门槛 |',
                    '|---|---|---:|---:|---:|---:|---:|']
        for t, v, rank, _ in rows:
            label = t['key'] + (' ↓' if t['low'] else ' ↑')
            details.append('| '+ ' | '.join([t['group'], label, f'{v:.7g}', str(rank),
                           f"{t['mamba']:.7g}", f"{t['values'][0]:.7g}", f"{t['values'][2]:.7g}"])+' |')
    return lines + details + ['']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('xlsx')
    parser.add_argument('output')
    args = parser.parse_args()
    Path(args.output).write_text(json.dumps(extract(args.xlsx), indent=2), encoding='utf-8')
