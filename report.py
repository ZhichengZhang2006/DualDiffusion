"""Summarize the current experiment without reading image data or weights."""
import json
from pathlib import Path
from extensions import MODELS

from queue_jobs import DOMAINS, ROOT, jobs, marker
from standings import report


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def render():
    lines = ['# DualDiffusion 实验记录', '',
             '增强使用单一随机种子 42。表中分数来自各库独立测试集，图像整图缩放至 256×256。'
             '初始学生只用主训练集，paired 与 guided 继续训练时同时使用辅助图像。'
             '选择计数只来自辅助训练集。', '',
             '| 训练域 | 组别 | 训练步数 | 选中步数 | 测试图 | PSNR ↑ | SSIM ↑ | MSE ↓ |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    variants = ('feather', 'colour', 'colour_pair', 'bands', 'joint', 'water', 'water_pair',
                'views', 'phase', 'aligned', 'aligned_pair', 'anchor_clip', 'anchor_all', 'anchor_single', 'anchor_rank',
                'palette', 'palette_rgb', 'palette_rank', 'spatial_rank', 'spatial_rgb',
                'preserve_rank', 'preserve_rgb', 'texture_rank', 'texture_rgb', 'texture_views',
                'moment_clip', 'moment_plain', 'tone_joint', 'field_clip', 'grid_clip', 'grid_anchor',
                'scale_clip', 'scale_adapt', 'transport_clip', 'scene_clip', 'scene_views',
                'region_diff', 'region_guard', 'edge_clip', 'luma_diff', 'edge_budget', 'coupled_diff',
                'spectral_detail', 'offset_detail', 'offset_fit', 'pyramid_detail', 'adaptive_range', 'risk_detail',
                'compact_detail', 'factor_detail', *MODELS)
    extra = [(d, m, []) for d in DOMAINS for m in variants]
    for d, m, _ in list(jobs()) + extra:
        if m in ('targets', 'local_targets'):
            continue
        root = ROOT/d/m
        v = read(root/'test.json')
        p = read(root/'progress.json')
        if m == 'spectral_detail' and not p:
            p = read(ROOT/d/'detail_fit/progress.json')
        if m == 'pyramid_detail' and not p:
            p = read(ROOT/d/'pyramid_fit/progress.json')
        if m in ('region_diff', 'luma_diff', 'coupled_diff') and not p:
            p = read(ROOT/d/(m.split('_')[0]+'_fit')/'progress.json')
        if not p:
            continue
        if v and v['hw'] == [256, 256]:
            values = [v['step'], v['n'], f"{v['psnr']:.4f}", f"{v['ssim']:.6f}", f"{v['mse']:.3f}"]
        else:
            values = ['—']*5
        backend = p.get('device', 'cuda')
        steps = '沿用 joint' if m == 'views' else f"{p['step']}/{p['steps']}"
        if m.startswith(('preserve_', 'texture_')) or m in (
                'grid_anchor', 'scale_adapt', 'scene_views', 'region_guard', 'edge_budget',
                'offset_detail', 'offset_fit', 'adaptive_range', 'orbit_refine'):
            steps = '沿用 '+p['source']
        if m.startswith('anchor_') or m == 'contrast_profile':
            steps = f"{p['steps']} 张参考图"
        if m == 'risk_detail':
            steps = '岭回归'
        if m == 'profile_gate':
            steps = f"{p['steps']} 张验证输入"
        if m in ('bounded_path', 'radiance_path'):
            steps = f"{p['steps']} 对验证图"
        if m in ('clip_preference', 'scene_policy', 'water_order', 'cast_path'):
            steps = f"{p['steps']} 对训练图"
        if m == 'phase':
            steps += ' 张'
            if v:
                values[0] = '闭式求解'
        lines.append('| ' + ' | '.join(map(str, [d, m+' ('+backend+')', steps, *values])) + ' |')
    lines += ['', '## 扩散修正的迁移情况', '',
              '三个计数按低频、高频、完整修正排列。反转指教师 MAE 降低超过 0.002，'
              '而学生 MAE 增加超过 0.002。guided 使用独立的投影和语义筛选规则。', '']
    for d in DOMAINS:
        s = read(ROOT/d/'selection.json')
        if not s:
            continue
        lines.append(f"- {d} 共 {s['n']} 张辅助图。教师正收益 {s['teacher_positive']}，"
                     f"收益反转 {s['harmful_for_student']}，双侧正收益 {s['positive_for_both']}。"
                     f"guided 接受 {s['accepted']['guided']} 张。")
    lines += ['', '## 局部修正', '',
              '在 16×16 区域内对两侧都要求 MAE 降低超过 0.002。频带依次为低频、纯高频、'
              '全频、平滑色彩、低频与平滑色彩之差。CLIP 在保留区域合成的整图上计算，'
              '只调节样本权重。这里的计数不能代表测试表现。', '']
    for d in DOMAINS:
        r = read(ROOT/d/'local.json')
        if r:
            lines.append(f"- {d} 有 {r['images']}/{r['n']} 张图存在可用区域，共 "
                         f"{r['accepted']}/{r['cells']} 个区域（{100*r['accepted']/r['cells']:.2f}%）。"
                         f"各频带计数 {r['per_band']}，双侧 CLIP 变化非负的有 {r['clip_nonnegative']} 张。")
        soft = read(ROOT/d/'feather.json')
        if soft:
            lines.append(f"- {d} 渐变边界保留 {soft['cells']} 个区域。对同样的 {soft['images']} 张图，"
                         f"双侧语义评分非负的数量由 {soft['old_nonnegative_on_common']} "
                         f"变为 {soft['nonnegative']}，其中 {soft['improved']} 张评分提高。"
                         f"学生端可用区域的 MAE 改善量之和由 {soft['previous_total_student_gain']:.3f} "
                         f"变为 {soft['total_student_gain']:.3f}。")
    skipped = [f'{d}/{m}' for d, m, _ in jobs() if (ROOT/d/(m+'.skipped')).exists()]
    if skipped:
        lines += ['', '以下组无可用修正，未训练，也未填入其他组分数。', '', ', '.join(skipped)]
    lines += ['', '## 等预算对照', '']
    for d in DOMAINS:
        for ref, arm in [('paired', 'guided'), ('paired', 'all_delta'), ('all_delta', 'local_clip'),
                         ('paired', 'local_clip'), ('local', 'local_clip'),
                         ('local_clip', 'feather'), ('colour_pair', 'colour'), ('water_pair', 'water'),
                         ('aligned_pair', 'aligned')]:
            base, guided = [read(marker(d, k)) for k in [ref, arm]]
            if not base or not guided or not (base['hw'] == guided['hw'] == [256, 256]):
                continue
            diff = [guided[k]-base[k] for k in ['psnr', 'ssim', 'mse']]
            lines.append(f'- {d} 的 {arm} 相对 {ref} 变化为 PSNR {diff[0]:+.4f} dB，'
                         f'SSIM {diff[1]:+.6f}，MSE {diff[2]:+.3f}。')
    lines += ['', '未列出的对照尚无成绩。', '']
    curves = []
    for d, mode in ((d, m) for d in DOMAINS for m in (
            'transport_clip', 'scene_clip', 'region_diff', 'luma_diff')):
        folder = ROOT/d/mode
        val = read(folder/'validation.json')
        if not val:
            continue
        parts = val['parent_mse_components']
        blend = val['selected_before_clip']
        parent = read(marker(d, 'scale_adapt'))
        test = read(marker(d, mode))
        cfg = read(folder/'config.json')
        delta = ['—']*3
        if (test and parent and cfg.get('parent_step') == parent['step']
                and test['hw'] == parent['hw'] == [256, 256] and test['n'] == parent['n']):
            delta = [f"{test[k]-parent[k]:+.6f}" for k in ('psnr', 'ssim', 'mse')]
        values = [f"{parts[k]:.3f}" for k in ('channel_mean', 'spatial', 'detail')]
        strength = blend['curve' if 'curve' in blend else 'spatial']
        curves.append('| ' + ' | '.join([d, mode, *values, f"{blend['shift']:.2f}",
                                          f"{strength:.2f}", *delta])+' |')
    if curves:
        lines += ['## 整图颜色与区域修正的误差分析', '',
                  '前三项是校正前 scale_adapt 在验证集上的 MSE 分量。两个强度由验证集选择。'
                  '第二个强度对应 transport_clip、luma_diff 的曲线或 scene_clip、region_diff 的空间修正。'
                  '后三项是各自相对 scale_adapt 的独立测试差值，MSE 降低表示改善。', '',
                  '| 训练域 | 方案 | 通道均值 | 区域 | 块内细节 | 偏移强度 | 曲线或空间强度 | ΔPSNR | ΔSSIM | ΔMSE |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|', *curves, '']
    coupled = []
    for d in DOMAINS:
        chosen = read(ROOT/d/'coupled_diff/validation.json').get('selected_before_clip')
        if not chosen:
            continue
        current = read(marker(d, 'coupled_diff'))
        prior = read(marker(d, 'scale_adapt'))
        cfg = read(ROOT/d/'coupled_diff/config.json')
        changes = ['—']*3
        if (current and prior and cfg.get('parent_step') == prior['step']
                and current['hw'] == prior['hw'] == [256, 256] and current['n'] == prior['n']):
            changes = [f"{current[k]-prior[k]:+.6f}" for k in ('psnr', 'ssim', 'mse')]
        weights = [f"{chosen[k]:.2f}" for k in ('shift', 'spatial', 'curve')]
        coupled.append('| '+' | '.join([d, *weights, *changes])+' |')
    if coupled:
        lines += ['## 共享扩散的颜色修正', '', '前三列为验证集选定的权重，后三列为相对同域 scale_adapt 的独立测试变化。', '',
                  '| 训练域 | 整图 | 空间 | 亮度 | ΔPSNR | ΔSSIM | ΔMSE |',
                  '|---|---:|---:|---:|---:|---:|---:|', *coupled, '']
    details = []
    for d in DOMAINS:
        chosen = read(ROOT/d/'spectral_detail/validation.json').get('selected_before_clip')
        if not chosen:
            continue
        test = read(marker(d, 'spectral_detail'))
        source = read(marker(d, 'region_diff'))
        cfg = read(ROOT/d/'spectral_detail/config.json')
        delta = ['—']*3
        if (test and source and cfg.get('parent_step') == source['step']
                and test['hw'] == source['hw'] == [256, 256] and test['n'] == source['n']):
            delta = [f"{test[k]-source[k]:+.6f}" for k in ('psnr', 'ssim', 'mse')]
        weights = [f"{v:.2f}" for v in chosen['strength']]
        details.append('| '+' | '.join([d, *weights, *delta])+' |')
    if details:
        lines += ['## 分尺度跨通道细节预测', '', '前三列为验证集选择的混合系数。后三列为相对 region_diff 的独立配对测试变化。', '',
                  '| 训练域 | 2 像素 | 4 像素 | 8 像素 | ΔPSNR | ΔSSIM | ΔMSE |',
                  '|---|---:|---:|---:|---:|---:|---:|', *details, '']
    comparisons = []
    for d in DOMAINS:
        row = read(ROOT/d/'edge_budget/changes.json')
        base = read(marker(d, 'edge_clip'))
        test = read(marker(d, 'edge_budget'))
        if not (row and base and test and row['step'] == base['step'] == test['step']
                and row['n'] == base['n'] == test['n'] and base['hw'] == test['hw'] == [256, 256]):
            continue
        comparisons.append(f"| {d} | {row['improved']}/{row['n']} | {row['mean_rms']:.3f} | "
                           f"{row['max_rms']:.3f} | {row['psnr_delta']:+.5f} | "
                           f"{test['ssim']-base['ssim']:+.6f} | {row['mse_delta']:+.3f} |")
    if comparisons:
        lines += ['## 限制对比度修正幅度后的配对变化', '',
                  'edge_budget 相对同权重 edge_clip，改动 RMS 使用 0–255 的 RGB 单位。'
                  'PSNR 和 MSE 的差值在同一次 CPU 推理中逐图计算。SSIM 为两次独立测试的均值之差。', '',
                  '| 域 | MSE 降低的图 | 平均改动 RMS | 最大改动 RMS | ΔPSNR | ΔSSIM | ΔMSE |',
                  '|---|---:|---:|---:|---:|---:|---:|', *comparisons, '']
    duo = read(ROOT/'DUO/splits.json')
    if duo:
        counts = duo['images']
        lines += ['## DUO 检测', '',
                  f"640×640，训练 {counts['train']} 张，验证 {counts['val']} 张，测试 {counts['test']} 张。"
                  "采用独立选择的 YOLOv8n，检测结果以第 300 轮权重为准。", '']
        for source in sorted((ROOT/'DUO').glob('*/source.json')):
            spec = read(source)
            folder = source.parent
            export = read(folder/'export.json')
            metrics = read(folder/'metrics.json')
            if metrics:
                msg = f"测试完成，mAP50 为 {metrics['map50']:.5f}，mAP50:95 为 {metrics['map50:95']:.5f}"
            elif export:
                msg = f"已导出 {export['images']} 张增强图，尚无检测测试结果"
            else:
                msg = "已开始导出增强图，尚无检测测试结果"
            lines.append(f"- {spec['domain']} 的 {spec['mode']}，增强权重第 {spec['step']} 步。{msg}。")
        lines.append('')
    lines += report(ROOT)
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    print(render(), end='')
