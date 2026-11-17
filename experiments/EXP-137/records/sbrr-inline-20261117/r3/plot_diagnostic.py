"""Plot matched actual TRTRT stages with a shared scale across the two versions."""
import argparse
import csv
import json
import math
import os
import statistics
import zipfile
from pathlib import Path

ARMS = [('native', 'EXP137 原版'), ('inline', 'SBRR 强制内联')]
COLORS = {'transpose': '#177f9e', 'sbrr': '#d2693f'}


def counts(native, inline):
    original = native['rtc_isa']
    forced = inline['rtc_isa']
    outline_removed = bool(original['r_device']) and not forced['r_device']
    return dict(private_before=native['private_bytes'], private_after=inline['private_bytes'],
                call_before=sum(bool(c['r_device_target']) for c in original['kernel']['s_swappc_sites']),
                call_after=sum(bool(c['r_device_target']) for c in forced['kernel']['s_swappc_sites']),
                private_removed=(native['private_bytes'] > 0 and inline['private_bytes'] == 0),
                private_reduced=(native['private_bytes'] > inline['private_bytes']),
                outlined_before=bool(original['r_device']),
                outline_removed=outline_removed)


def consolidate(payload):
    rows = []
    for case in payload['cases']:
        if case['state'] != 'paired':
            continue
        objects = [counts(x['before'], x['after']) for x in case['objects']]
        row = dict(N=case['N'], first_sbrr=case['actual_lengths'][0],
                   second_sbrr=case['actual_lengths'][1],
                   targets_with_outlined_scratch=sum(x['outlined_before'] and x['private_before'] > 0
                                                      for x in objects),
                   targets_private_removed=sum(x['private_removed'] for x in objects),
                   targets_outline_and_private_reduced=sum(x['outline_removed'] and x['private_reduced']
                                                           and x['call_after'] < x['call_before'] for x in objects),
                   native_max_private=max(x['private_before'] for x in objects),
                   inline_max_private=max(x['private_after'] for x in objects))
        for arm, _ in ARMS:
            traces = case['traces'][arm]
            assert len(traces) == 2 and all(len(t['stage_samples_us']) == 30 for t in traces)
            windows = [w for t in traces for w in t['stage_samples_us']]
            transpose = [sum(w[::2]) for w in windows]
            sbrr = [sum(w[1::2]) for w in windows]
            total = [x + y for x, y in zip(transpose, sbrr)]
            row.update({f'{arm}_transpose_ms': statistics.median(transpose) / 1000,
                        f'{arm}_sbrr_ms': statistics.median(sbrr) / 1000,
                        f'{arm}_total_kernel_ms': statistics.median(total) / 1000,
                        f'{arm}_sbrr_share_percent': statistics.median(
                            100 * y / t for y, t in zip(sbrr, total))})
        row['SBRR_speedup'] = row['native_sbrr_ms'] / row['inline_sbrr_ms']
        row['kernel_sum_speedup'] = row['native_total_kernel_ms'] / row['inline_total_kernel_ms']
        rows.append(row)
    assert rows and len(rows) == len({r['N'] for r in rows})
    return sorted(rows, key=lambda row: row['N'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'out', 'font'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.input.read_bytes())
    assert payload['complete'] and len(payload['cases']) == payload['planned']
    rows = consolidate(payload)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(out / '.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    font_manager.fontManager.addfont(str(args.font))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(args.font)).get_name(),
                         'font.size': 11, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
                         'svg.fonttype': 'path', 'pdf.fonttype': 42, 'text.color': '#213349',
                         'axes.labelcolor': '#213349', 'axes.edgecolor': '#c8cfd8'})
    xs = [r['N'] for r in rows]
    x_max = math.ceil(max(xs) * 1.06 / 10**6) * 10**6
    y_max = max(r[f'{arm}_{kind}_ms'] for r in rows for arm, _ in ARMS for kind in COLORS) * 1.13
    titles = {'stage-duration': 'z2z 未融合、非递归 TRTRT 内核耗时',
              'sbrr-share': '两段 SBRR 占五段 GPU 内核耗时的比例'}
    outputs = []
    for name, title in titles.items():
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)
        fig.subplots_adjust(left=.079, right=.972, bottom=.14, top=.80, wspace=.13)
        fig.suptitle(title, fontsize=18, fontweight='semibold', y=.95)
        for ax, (arm, label) in zip(axes, ARMS):
            ax.set_title(label, fontsize=13, pad=10)
            ax.set_xlim(-.10e6, x_max)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value / 10**6:g}M'))
            ax.set_xlabel('父 FFT 长度 N')
            ax.grid(color='#e8edf2', linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            if name == 'stage-duration':
                ax.set_ylim(-.01 * y_max, y_max)
                for kind, caption in [('transpose', '三段转置合计'), ('sbrr', '两段 SBRR 合计')]:
                    ax.scatter(xs, [r[f'{arm}_{kind}_ms'] for r in rows], s=27, alpha=.86,
                               linewidths=.35, edgecolors='white', color=COLORS[kind],
                               label=f'{caption}（{len(rows)} 点）')
            else:
                ax.set_ylim(0, 100)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}%'))
                ax.axhspan(40, 60, color='#afbecd', alpha=.28, label='40%–60%')
                ax.scatter(xs, [r[f'{arm}_sbrr_share_percent'] for r in rows],
                           s=27, alpha=.88, linewidths=.35, edgecolors='white',
                           color=COLORS['sbrr'], label=f'SBRR 占比（{len(rows)} 点）')
            ax.legend(loc='upper left' if name == 'stage-duration' else 'lower right',
                      facecolor='white', edgecolor='#d8dfe8', framealpha=.95)
        axes[0].set_ylabel('耗时（ms）' if name == 'stage-duration' else 'SBRR 耗时占比')
        assert all(ax.get_xlim() == axes[0].get_xlim() for ax in axes)
        assert all(ax.get_ylim() == axes[0].get_ylim() for ax in axes)
        for extension in ['png', 'svg', 'pdf']:
            path = out / f'{name}.{extension}'
            fig.savefig(path, dpi=220)
            outputs.append(path)
        plt.close(fig)
    table = out / 'paired-cases.csv'
    with table.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    receipt = dict(job_id=payload['job_id'], planned=payload['planned'], paired=len(rows),
                   source_commit=payload['library']['source_commit'], gpu_arch=payload['gpu']['arch'],
                   excluded=[r for r in payload['cases'] if r['state'] != 'paired'],
                   with_original_outline_and_scratch=sum(r['targets_with_outlined_scratch'] > 0 for r in rows),
                   with_outline_and_scratch_reduced=sum(r['targets_outline_and_private_reduced'] > 0
                                                      for r in rows),
                   with_scratch_removed=sum(r['targets_private_removed'] > 0 for r in rows),
                   SBRR_median_speedup=statistics.median(r['SBRR_speedup'] for r in rows),
                   kernel_sum_median_speedup=statistics.median(r['kernel_sum_speedup'] for r in rows),
                   in_40_60={arm: sum(40 <= r[f'{arm}_sbrr_share_percent'] <= 60 for r in rows)
                             for arm, _ in ARMS},
                   above_60={arm: sum(r[f'{arm}_sbrr_share_percent'] > 60 for r in rows)
                             for arm, _ in ARMS},
                   maximum_SBRR_ms={arm: max(r[f'{arm}_sbrr_ms'] for r in rows) for arm, _ in ARMS},
                   largest_native=sorted(rows, key=lambda x: -x['native_sbrr_ms'])[:5],
                   highest_native_share=sorted(rows, key=lambda x: -x['native_sbrr_share_percent'])[:6])
    affected = [r for r in rows if r['targets_outline_and_private_reduced']]
    control = [r for r in rows if not r['targets_outline_and_private_reduced']]
    receipt['groups'] = {
        name: dict(count=len(group), SBRR_speedup_median=statistics.median(r['SBRR_speedup'] for r in group),
                   kernel_sum_speedup_median=statistics.median(r['kernel_sum_speedup'] for r in group),
                   transpose_speedup_median=statistics.median(
                       r['native_transpose_ms'] / r['inline_transpose_ms'] for r in group),
                   SBRR_share_median={arm: statistics.median(r[f'{arm}_sbrr_share_percent'] for r in group)
                                      for arm, _ in ARMS})
        for name, group in [('with_outlined_private', affected), ('other_sizes', control)] if group}
    summary = out / 'summary.json'
    summary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                       encoding='utf-8')
    readme = out / 'README.md'
    readme.write_text(
        f'# EXP137 SBRR 内联对照\n\n诊断任务 {payload["job_id"]}，同一 EXP137 库、同一 gfx936。'
        f'保留 {len(rows)} 个默认计划为三段转置和两段独立 SBRR 的双精度 z2z 尺寸，批量 1，非原位。'
        '内联版本仅修改实际派发的正向 SBRR 中接收 R 数组的辅助函数声明。两个版本的计划、'
        '布局、radix、启动网格及转置内核均相同。\n\n'
        '每版两次采样，按原版、内联、内联、原版执行。每次 10 次预热、30 次正式采样。'
        '每次采样先把同一 trace 内相应的三段转置或两段 SBRR 求和，再对 60 次样本取中位数。'
        'SBRR 占比按每次采样的两段 SBRR 合计除以五段内核合计，再取中位数。'
        '图中显示全部通过实际路径和数值检查的尺寸与耗时。\n\n'
        'results.json 保存每次采样的五段内核耗时、原始事件时间、派发名、实际加载的 RTC ELF 符号和指令检查结果。'
        '散点图使用 hipprof 采样的 GPU 内核时间。\n', encoding='utf-8')
    with zipfile.ZipFile(out / 'sbrr-inline-diagnostic.zip', 'w', zipfile.ZIP_DEFLATED) as package:
        for p in [*outputs, table, summary, readme]:
            package.write(p, p.name)
        package.write(args.input, 'results.json')
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
