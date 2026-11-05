"""Plot every audited EXP133 TRTRT sample using the established CC style."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    exp = root / 'experiments/EXP-133'
    source = exp / 'records/results-125-20261104/审计与分析.json'
    report = json.loads(source.read_text())
    assert report['complete'] and report['processes'] == 500 and report['formal_samples'] == 15000
    assert report['actual_fused_combinations'] == len(report['rows']) == 250
    assert report['native_fft_geometry_and_tuning_equal'] and report['all_raw_hashes_verified']
    sizes = sorted({r['N'] for r in report['rows']})
    assert len(sizes) == 125
    out = source.parent / 'scatter'
    out.mkdir(parents=True, exist_ok=True)
    offsets = {}
    for i, n in enumerate(sizes):
        before = math.log(n / sizes[i - 1]) if i else math.inf
        after = math.log(sizes[i + 1] / n) if i + 1 < len(sizes) else math.inf
        offsets[n] = min(.005, min(before, after) * .16)
    raw, medians = [], []
    for row in sorted(report['rows'], key=lambda r: (r['direction'], r['N'])):
        n = row['N']
        ref = row['previous']['median_ms']
        assert row['speedup'] == ref / row['candidate']['median_ms']
        for arm, sign in [('previous', -1), ('candidate', 1)]:
            d = row[arm]
            assert len(d['samples_ms']) == 30 and statistics.median(d['samples_ms']) == d['median_ms']
            medians.append(dict(N=n, direction=row['direction'], arm=arm,
                elapsed_median_us=d['median_ms'] * 1000, reference_median_us=ref * 1000,
                display_N=n * math.exp(sign * offsets[n]), speedup=ref / d['median_ms'],
                iqr_low=ref / d['p75_ms'], iqr_high=ref / d['p25_ms'],
                unclear=row['status'] == '差异不明确', status=row['status'], structure=row['class_label']))
            for index, t in enumerate(d['samples_ms'], 1):
                jitter = (((index + (n % 997) / 997) * .618033988749895) % 1 - .5) * 2 * offsets[n] * .55
                raw.append(dict(N=n, direction=row['direction'], arm=arm, sample_index=index,
                    elapsed_us=t * 1000, reference_median_us=ref * 1000, speedup=ref / t,
                    display_N=n * math.exp(sign * offsets[n] + jitter), visible=ref / t >= .5))
    assert len(raw) == 15000 and len(medians) == 500
    write_csv(out / 'raw-samples.csv', raw)
    write_csv(out / 'medians.csv', medians)
    visible = [r for r in raw if r['visible']]
    ymax = max(1.4, math.ceil(max(r['speedup'] for r in visible) * 1.03 * 10) / 10)
    os.environ['MPLCONFIGDIR'] = str(out / '.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, MaxNLocator
    font = root / 'experiments/EXP-131/records/official-full-20261101/fonts/SimHei.ttf'
    font_manager.fontManager.addfont(str(font))
    family = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.family': family, 'font.size': 11, 'svg.fonttype': 'path',
        'pdf.fonttype': 42, 'figure.facecolor': 'white', 'savefig.facecolor': 'white',
        'text.color': '#203247', 'axes.edgecolor': '#c8cfd8', 'axes.labelcolor': '#26384b',
        'xtick.color': '#56677b', 'ytick.color': '#56677b'})
    colors = {'previous': '#f49a52', 'candidate': '#509df0'}
    dark = {'previous': '#be651e', 'candidate': '#1669bd'}
    labels = {'previous': '未优化', 'candidate': '优化后'}
    legend = [Line2D([0], [0], marker='o', linestyle='none', color=colors[a],
        markersize=8, label=labels[a]) for a in ['previous', 'candidate']]
    outputs = []
    svg_ns = 'http://www.w3.org/2000/svg'
    ET.register_namespace('', svg_ns)
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    for direction in ['z2d', 'd2z']:
        points = [r for r in visible if r['direction'] == direction]
        centers = [r for r in medians if r['direction'] == direction]
        assert len(centers) == 250
        plt.rcParams['svg.hashsalt'] = 'EXP133-125-trtrt-' + direction
        fig, ax = plt.subplots(figsize=(13.2, 6.2))
        fig.subplots_adjust(left=.09, right=.985, top=.86, bottom=.14)
        title = 'TRTRT前后处理融合' + direction
        ax.set_title(title, fontsize=20, fontweight='semibold', pad=18)
        ax.legend(handles=legend, loc='upper right', ncol=2, fontsize=13, frameon=True,
            facecolor='white', edgecolor='#d8dfe8', framealpha=.95)
        ax.set_xscale('log', base=2)
        ax.set_xlim(sizes[0] * .98, max(sizes) * 1.04)
        ax.set_ylim(.5, ymax)
        ax.xaxis.set_major_locator(FixedLocator([2**k for k in range(16, 25)]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x):,}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=9))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f'{y:.2f}×'))
        ax.grid(axis='y', color='#e5ebf2', lw=.8)
        ax.grid(axis='x', which='major', color='#edf1f5', lw=.65)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.axhline(1, color='#6b7b8e', linestyle=(0, (5, 4)), lw=1.05, zorder=1)
        ax.set_xlabel('FFT点数 N', fontsize=14, labelpad=12)
        ax.set_ylabel('加速比', fontsize=14, labelpad=12)
        ax.tick_params(axis='x', labelsize=9)
        for arm in ['previous', 'candidate']:
            pts = [r for r in points if r['arm'] == arm]
            mids = [r for r in centers if r['arm'] == arm]
            ax.scatter([r['display_N'] for r in pts], [r['speedup'] for r in pts], s=8,
                c=colors[arm], alpha=.45, linewidths=0, zorder=2, gid='raw_' + arm)
            ax.vlines([r['display_N'] for r in mids], [r['iqr_low'] for r in mids],
                [r['iqr_high'] for r in mids], colors=dark[arm], lw=.85, alpha=.62, zorder=3)
            for r in mids:
                ax.scatter(r['display_N'], r['speedup'], s=29, marker='D',
                    facecolors='white' if r['unclear'] else dark[arm],
                    edgecolors=dark[arm], linewidths=1.15, zorder=5,
                    gid=f'median_{arm}_{r["N"]}')
        name = 'EXP133-TRTRT-125-fusion-' + direction
        for ext in ['.png', '.svg', '.pdf']:
            fig.savefig(out / (name + ext), dpi=200)
        plt.close(fig)
        tree = ET.parse(out / (name + '.svg'))
        ids = {e.get('id'): e for e in tree.getroot().iter() if e.get('id')}
        for arm in ['previous', 'candidate']:
            pts = [r for r in points if r['arm'] == arm]
            uses = list(ids['raw_' + arm].iter('{' + svg_ns + '}use'))
            assert len(uses) == len(pts)
            for use, r in zip(uses, pts):
                ET.SubElement(use, '{' + svg_ns + '}title').text = (
                    f'N={r["N"]:,}；{labels[arm]}；第{r["sample_index"]}/30次；'
                    f'耗时={r["elapsed_us"]:.6f}微秒；加速比={r["speedup"]:.6f}×')
        for r in centers:
            ET.SubElement(ids[f'median_{r["arm"]}_{r["N"]}'], '{' + svg_ns + '}title').text = (
                f'N={r["N"]:,}；{labels[r["arm"]]}；加速比={r["speedup"]:.6f}×；{r["status"]}')
        tree.write(out / (name + '.svg'), encoding='utf-8', xml_declaration=True)
        outputs.append(dict(direction=direction, sizes=125, source_samples=7500,
            shown=len(points), hidden_below_0p5=7500-len(points), median_points=250,
            files=[name + ext for ext in ['.png', '.svg', '.pdf']]))
    readme = f'''# EXP133：125尺寸TRTRT前后处理融合

原25尺寸加100个新尺寸，全部125个重新计时。每方向125个尺寸、每版30正式样本，共15000点。对照EXP132，候选EXP133；性能任务{report['job_id']}。原始记录已审计，双向250个实际融合组合的复数分解和调优一致。

横轴按log2(N)绘制，刻度显示原始N；两版只做微小横向错位和抖动。橙色未优化，蓝色优化后，图例仅两项，无底部小字。

每个原始点=EXP132的30次耗时中位数/该次耗时。菱形=EXP132耗时中位数/本版耗时中位数；竖线=[对照中位数/P75,对照中位数/P25]。中位数不连线。

两版耗时IQR重叠或任一版后十次/前十次中位数变化绝对值达到5%，菱形为空心，表示差异不明确。其余实心。沿用原EXP133描述规则。

纵轴显示0.5×至{ymax:.2f}×。低于0.5×的点仅隐藏；全部15000点保存在raw-samples.csv，所有统计保留全部样本。原始慢点没有从统计剔除。

本矩阵按五类结构各25个分层选取，用于覆盖不同结构；各类数量不代表完整候选池占比。选择在本轮性能测量前完成。PNG用于查看，PDF/SVG可缩放；SVG各点附悬停值。
'''
    (out / 'README.md').write_text(readme, encoding='utf-8')
    (out / 'plot_trtrt_expanded.py').write_bytes(Path(__file__).read_bytes())
    files = [name for item in outputs for name in item['files']]
    files += ['raw-samples.csv', 'medians.csv', 'README.md', 'plot_trtrt_expanded.py']
    dump(out / 'rendering-manifest.json', dict(complete=True, measurement_job=report['job_id'],
        source_report=str(source), source_report_sha256=sha(source), source_points=15000,
        shown=sum(o['shown'] for o in outputs), statistically_removed_samples=0,
        x_scale='log2 N, original integer labels', y_range=[.5, ymax], outputs=outputs,
        files={n: dict(bytes=(out / n).stat().st_size, sha256=sha(out / n)) for n in files}))
    with zipfile.ZipFile(out / 'EXP133-TRTRT-125-scatter.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in files + ['rendering-manifest.json']:
            archive.write(out / name, arcname=name)
        for name in ['审计与分析.json', '全部尺寸中位数.csv', '证据索引.json', '结果分析.md']:
            archive.write(source.parent / name, arcname='audit/' + name)
        for name in ['selection.json', 'selected-geometries.csv', 'performance-scope.json', 'submission.json']:
            archive.write(exp / 'records/expanded-125-20261104' / name, arcname='scope/' + name)
    print(json.dumps(dict(complete=True, outputs=outputs, archive=str(out / 'EXP133-TRTRT-125-scatter.zip')), ensure_ascii=False))


if __name__ == '__main__':
    main()
