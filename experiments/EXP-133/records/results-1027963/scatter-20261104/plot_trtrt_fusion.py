"""Render EXP133 TRTRT fusion samples in the earlier CC scatter style."""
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


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    index = int(position)
    return ordered[index] + (ordered[min(index + 1, len(ordered) - 1)] - ordered[index]) * (position - index)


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
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--font', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    exp = root / 'experiments/EXP-133'
    report_path = exp / 'records/results-1027963/审计与分析.json'
    evidence_path = report_path.with_name('证据索引.json')
    report = json.loads(report_path.read_text())
    evidence = json.loads(evidence_path.read_text())
    run = Path(evidence['run'])
    assert run.resolve().is_relative_to(exp.resolve())
    assert report['complete'] and report['job_id'] == '1027963'
    assert report['formal_samples'] == 3000 and report['processes'] == 100
    assert report['actual_fused_combinations'] == len(report['rows']) == 50
    assert report['native_fft_geometry_and_tuning_equal']
    assert report['previous_library_sha256'] == '74f988849848568abf2f335d1e48217e1e7371edb037b9f01d30fa9ff23de8d2'
    assert report['candidate_library_sha256'] == 'f9873ad7b0299cfe4df28f01ecbb56dd64329ca26de4e55e0847345741826723'
    sizes = sorted({r['N'] for r in report['rows']})
    assert len(sizes) == 25
    assert {(r['N'], r['direction']) for r in report['rows']} == {
        (n, direction) for n in sizes for direction in ['z2d', 'd2z']}

    offsets = {}
    for i, n in enumerate(sizes):
        before = math.log(n / sizes[i - 1]) if i else math.inf
        after = math.log(sizes[i + 1] / n) if i + 1 < len(sizes) else math.inf
        offsets[n] = min(.005, min(before, after) * .16)
    raw, medians, checked_files = [], [], {}
    for row in sorted(report['rows'], key=lambda x: (x['direction'], x['N'])):
        n = row['N']
        reference = statistics.median(row['previous']['samples_ms'])
        assert reference == row['previous']['median_ms']
        assert reference / row['candidate']['median_ms'] == row['speedup']
        for arm, sign in [('previous', -1), ('candidate', 1)]:
            data = row[arm]
            for kind in ['sample_file', 'check_file']:
                path = run / data[kind]
                assert path.resolve().is_relative_to(run.resolve())
                digest = sha(path)
                assert digest == evidence['files'][str(path.relative_to(root))]
                checked_files[str(path.relative_to(root))] = digest
            original = read_csv(run / data['sample_file'])
            assert len(original) == 30
            assert [int(r['sample_index']) for r in original] == list(range(1, 31))
            values = [float(r['elapsed_ms']) for r in original]
            assert values == data['samples_ms']
            assert all(int(r['N']) == n and r['func'] == row['func'] and int(r['batch']) == 1 for r in original)
            assert all(math.isfinite(t) and t > 0 for t in values)
            checks = read_csv(run / data['check_file'])
            assert len(checks) == 1 and checks[0]['check'] == 'PASS'
            assert int(checks[0]['N']) == n and checks[0]['func'] == row['func']
            assert all(0 <= float(checks[0][k]) < 1e-9 for k in ['err_a', 'err_b'] if float(checks[0][k]) != -1)
            assert statistics.median(values) == data['median_ms']
            assert math.isclose(percentile(values, .25), data['p25_ms'], rel_tol=1e-14)
            assert math.isclose(percentile(values, .75), data['p75_ms'], rel_tol=1e-14)
            offset = offsets[n]
            medians.append(dict(N=n, direction=row['direction'], arm=arm,
                version='EXP132' if arm == 'previous' else 'EXP133',
                structure=row['class_label'], elapsed_median_us=data['median_ms'] * 1000,
                reference_median_us=reference * 1000, speedup=reference / data['median_ms'],
                display_N=n * math.exp(sign * offset),
                iqr_low=reference / percentile(values, .75),
                iqr_high=reference / percentile(values, .25), status=row['status'],
                unclear=row['status'] == '差异不明确', iqr_overlap=row['iqr_overlap'],
                pair_drift=row['drift_flag'], arm_drift_percent=data['drift_percent']))
            for index, value in enumerate(values, 1):
                jitter = (((index + (n % 997) / 997) * .618033988749895) % 1 - .5) * 2 * offset * .55
                raw.append(dict(N=n, direction=row['direction'], arm=arm,
                    sample_index=index, elapsed_us=value * 1000,
                    reference_median_us=reference * 1000, speedup=reference / value,
                    display_N=n * math.exp(sign * offset + jitter), visible=reference / value >= .5))
    assert len(raw) == 3000 and len(medians) == 100
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / 'raw-samples.csv', raw)
    write_csv(args.out / 'medians.csv', medians)
    dump(args.out / 'raw-verification.json', dict(complete=True, files=checked_files,
        sample_files=100, correctness_files=100, samples_verified=3000))

    os.environ['MPLCONFIGDIR'] = str(args.out / '.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    font_manager.fontManager.addfont(str(args.font))
    font = font_manager.FontProperties(fname=str(args.font)).get_name()
    plt.rcParams.update({'font.family': font, 'font.size': 11, 'svg.fonttype': 'path',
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
        points = [r for r in raw if r['direction'] == direction and r['visible']]
        centers = [r for r in medians if r['direction'] == direction]
        assert len(centers) == 50 and len(points) == 1499
        assert all(.5 <= r['speedup'] <= 1.4 for r in points)
        assert all(.5 <= r['iqr_low'] <= r['iqr_high'] <= 1.4 for r in centers)
        plt.rcParams['svg.hashsalt'] = 'EXP133-trtrt-' + direction
        fig, ax = plt.subplots(figsize=(13.2, 6.2))
        fig.subplots_adjust(left=.09, right=.985, top=.86, bottom=.14)
        title = 'TRTRT前后处理融合' + direction
        ax.set_title(title, fontsize=20, fontweight='semibold', pad=18)
        ax.legend(handles=legend, loc='upper right', ncol=2, fontsize=13, frameon=True,
            facecolor='white', edgecolor='#d8dfe8', framealpha=.95)
        ax.set_xscale('log', base=2)
        ax.set_xlim(65536 * .985, max(sizes) * 1.04)
        ax.set_ylim(.5, 1.4)
        ax.xaxis.set_major_locator(FixedLocator([2 ** k for k in range(16, 23)]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x):,}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(FixedLocator([.5 + i * .1 for i in range(10)]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f'{y:.2f}×'))
        ax.grid(axis='y', color='#e5ebf2', lw=.8)
        ax.grid(axis='x', which='major', color='#edf1f5', lw=.65)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        ax.axhline(1, color='#6b7b8e', linestyle=(0, (5, 4)), lw=1.05, zorder=1)
        ax.set_xlabel('FFT点数 N', fontsize=14, labelpad=12)
        ax.set_ylabel('加速比', fontsize=14, labelpad=12)
        ax.tick_params(axis='x', labelsize=10)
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
        name = 'EXP133-TRTRT-fusion-' + direction
        for ext in ['.png', '.svg', '.pdf']:
            fig.savefig(args.out / (name + ext), dpi=200, metadata={'Title': title} if ext == '.pdf' else None)
        plt.close(fig)
        tree = ET.parse(args.out / (name + '.svg'))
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
                f'N={r["N"]:,}；{labels[r["arm"]]}；中位数耗时={r["elapsed_median_us"]:.6f}微秒；'
                f'加速比={r["speedup"]:.6f}×；{r["structure"]}；{r["status"]}')
        tree.write(args.out / (name + '.svg'), encoding='utf-8', xml_declaration=True)
        outputs.append(dict(direction=direction, sizes=25, raw_samples=1500, shown=1499,
            hidden_below_0p5=1, median_points=50, y_range=[.5, 1.4],
            files=[name + ext for ext in ['.png', '.svg', '.pdf']]))

    readme = '''# EXP133 TRTRT 前后处理融合散点图

每个方向25个尺寸。橙色“未优化”为EXP132，蓝色“优化后”为EXP133；两版保持相同复数分解和调优。数据来自正式性能任务1027963，每个尺寸、方向、版本均为10次预热和30次正式样本。

横轴按log2(N)绘制，刻度仍显示原始N。两版做微小横向错位以区分重叠点，横向抖动不改纵轴数据。标题、图例与坐标轴使用中文，无底部小字，不连接中位数。

每个原始点纵坐标＝该尺寸EXP132的30次耗时中位数／该次耗时。菱形纵坐标＝EXP132耗时中位数／本版耗时中位数。橙色中位数为1×，蓝色中位数为融合加速比；中位数不通过逐点加速比再取中位数计算。竖线为中间50%耗时区间的倒数映射[对照中位数/P75，对照中位数/P25]。

沿用原EXP133报告的分布标记：两版耗时IQR重叠，或任一版前十次与后十次的中位数变化绝对值达到5%，菱形为空心，表示“差异不明确”；否则为实心。这是描述性标记。原报告状态未修改。

显示范围0.5×至1.4×。每张图显示1499个原始点、50个中位数；各有1个低于0.5×的点暂不显示。全部3000个样本仍保存在raw-samples.csv中，中位数和区间使用全部样本；没有统计剔除。已逐一核对100份原始样本及100份正确性表的校验值和内容。

PNG用于直接查看，SVG/PDF可缩放。SVG各点保留悬停说明。压缩包同时保留原始样本、统计表、数据来源、校验记录和绘图脚本。
'''
    (args.out / 'README.md').write_text(readme, encoding='utf-8')
    (args.out / 'source-audit.json').write_bytes(report_path.read_bytes())
    (args.out / 'plot_trtrt_fusion.py').write_bytes(Path(__file__).read_bytes())
    files = [name for item in outputs for name in item['files']]
    files += ['raw-samples.csv', 'medians.csv', 'raw-verification.json', 'README.md',
              'source-audit.json', 'plot_trtrt_fusion.py']
    manifest = dict(complete=True, measurement_job='1027963', source_report=str(report_path),
        source_report_sha256=sha(report_path), previous_version='EXP132', candidate_version='EXP133',
        previous_library_sha256=report['previous_library_sha256'],
        candidate_library_sha256=report['candidate_library_sha256'],
        style_reference='EXP131 CC/radix Chinese compact scatter',
        source_points=3000, displayed_points=2998, statistically_removed_samples=0,
        x_scale='log2 N, ticks show original integer N', figure_inches=[13.2, 6.2],
        raw_point_area_pt2=8, raw_point_alpha=.45, median_marker='diamond',
        median_time_ratio=True, difference_status='unchanged EXP133 audited status', outputs=outputs,
        files={name: dict(bytes=(args.out / name).stat().st_size, sha256=sha(args.out / name)) for name in files})
    dump(args.out / 'rendering-manifest.json', manifest)
    with zipfile.ZipFile(args.out / 'EXP133-TRTRT-fusion-scatter.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in files + ['rendering-manifest.json']:
            archive.write(args.out / name, arcname=name)
    print(json.dumps(dict(complete=True, outputs=outputs, archive=str(args.out / 'EXP133-TRTRT-fusion-scatter.zip')), ensure_ascii=False))


if __name__ == '__main__':
    main()
