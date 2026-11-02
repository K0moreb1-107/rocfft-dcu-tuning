from pathlib import Path
import csv, html, json, math, re, zipfile, hashlib, os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib-cache"))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, MultipleLocator
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / 'plot-data.json').read_text())
RADICES = [11, 17, 13, 5, 10]
DIRECTIONS = ['z2d', 'd2z']
COLORS = {'z2d': '#2563a6', 'd2z': '#b7651a'}
RED = '#bf3d43'
X_TICKS = [65536, 131072, 262144, 524288, 1048576, 2097152]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.titleweight': 'semibold', 'axes.edgecolor': '#c6cdd6', 'axes.labelcolor': '#28374a', 'xtick.color': '#526175', 'ytick.color': '#526175', 'text.color': '#1f2d40', 'svg.fonttype': 'none', 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})

def group(radix, direction):
    return sorted([r for r in DATA['points'] if r['radix'] == radix and r['direction'] == direction], key=lambda r: r['N'])

def decorate(ax, radix, direction, rows, overview=False):
    ax.set_xscale('log')
    ax.set_xlim(62000, 2900000)
    ax.set_ylim(0.90, 1.36)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{int(x):,}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:.2f}'))
    ax.grid(axis='y', color='#e6ebf1', linewidth=0.75)
    ax.grid(axis='x', which='major', color='#edf0f4', linewidth=0.55)
    ax.axhline(1.0, color='#728096', linestyle=(0, (5, 4)), linewidth=1.05, zorder=2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.set_title(f'Radix {radix}  |  {direction}  |  {len(rows)} sizes', loc='left', fontsize=13 if overview else 17, pad=13)
    ax.set_xlabel('N (log scale)', fontsize=10 if overview else 12, labelpad=10)
    ax.set_ylabel('Speedup (EXP129 / EXP131)', fontsize=10 if overview else 12, labelpad=10)
    ax.tick_params(axis='x', labelsize=8 if overview else 10, rotation=16)
    ax.tick_params(axis='y', labelsize=9 if overview else 11)
    for r in rows:
        color = RED if r['speedup'] < 1.0 else COLORS[direction]
        ax.scatter(r['N'], r['speedup'], s=29 if overview else 50, facecolors='none' if r['unclear'] else color, edgecolors=color, linewidths=1.05, alpha=0.90, zorder=3, gid=f'point_r{radix}_{direction}_N{r["N"]}')
    if not overview:
        ax.text(1.0, 1.02, '> 1: EXP131 faster     < 1: EXP131 slower', transform=ax.transAxes, ha='right', va='bottom', fontsize=10, color='#66758a')

legend = [Line2D([0], [0], marker='o', linestyle='none', markerfacecolor='#718096', markeredgecolor='#718096', markersize=6, label='Filled: intervals separated; no drift flag'), Line2D([0], [0], marker='o', linestyle='none', markerfacecolor='none', markeredgecolor='#718096', markersize=6, label='Open: difference unclear (IQR overlap or drift)'), Line2D([0], [0], marker='o', linestyle='none', markerfacecolor='none', markeredgecolor=RED, markersize=6, label='Red: slower median')]
outputs = []
with PdfPages(ROOT / 'EXP131-radix-scatter-10-pages.pdf', metadata={'Title': 'EXP131 vs EXP129: radix-specific speedup scatter plots', 'Subject': 'All measured points retained; median of 30 samples per version'}) as pdf:
    for radix in RADICES:
        for direction in DIRECTIONS:
            rows = group(radix, direction)
            name = f'radix_{radix}_{direction}'
            plt.rcParams['svg.hashsalt'] = f'EXP131-{name}'
            fig, ax = plt.subplots(figsize=(11.8, 6.3))
            fig.subplots_adjust(left=0.10, right=0.98, bottom=0.25, top=0.85)
            decorate(ax, radix, direction, rows)
            fig.text(0.10, 0.96, 'EXP131 vs EXP129 stable  /  complete FFT', fontsize=11, color='#718096', ha='left', va='top')
            fig.legend(handles=legend, loc='lower left', bbox_to_anchor=(0.08, 0.065), frameon=False, fontsize=9.4, ncol=2, columnspacing=1.4)
            fig.text(0.10, 0.027, 'Each point: median(EXP129, 30 samples) / median(EXP131, 30 samples).  10 warm-ups.  All slow points retained.', fontsize=9, color='#66758a')
            fig.savefig(ROOT / (name + '.png'), dpi=220)
            fig.savefig(ROOT / (name + '.svg'))
            pdf.savefig(fig)
            plt.close(fig)
            p = ROOT / (name + '.svg')
            svg = p.read_text()
            for r in rows:
                tag = f'<g id="point_r{radix}_{direction}_N{r["N"]}">'
                if tag not in svg:
                    raise RuntimeError(f'Missing SVG marker: {tag}')
                title = f'N={r["N"]:,}; speedup={r["speedup"]:.6f}x; EXP129={r["previous_median_us"]:.3f} us; EXP131={r["candidate_median_us"]:.3f} us; column={r["column_factors"]}; row={r["row_factors"]}; ' + ('difference unclear' if r['unclear'] else 'intervals separated, no drift flag')
                svg = svg.replace(tag, tag + '<title>' + html.escape(title) + '</title>', 1)
            p.write_text(svg)
            columns = ['radix', 'direction', 'N', 'C', 'Q', 'column_factors', 'row_factors', 'previous_median_us', 'candidate_median_us', 'speedup', 'iqr_overlap', 'drift_flag', 'unclear']
            with (ROOT / (name + '.csv')).open('w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
                writer.writeheader(); writer.writerows(rows)
            outputs.append({'radix': radix, 'direction': direction, 'count': len(rows), 'min_N': min(r['N'] for r in rows), 'max_N': max(r['N'] for r in rows), 'below_one': sum(r['speedup'] < 1 for r in rows), 'files': [name + ext for ext in ['.png', '.svg', '.csv']]})

fig, axes = plt.subplots(5, 2, figsize=(17, 21), sharex=True, sharey=True)
fig.subplots_adjust(left=0.075, right=0.985, bottom=0.10, top=0.94, hspace=0.53, wspace=0.18)
for i, radix in enumerate(RADICES):
    for j, direction in enumerate(DIRECTIONS):
        decorate(axes[i, j], radix, direction, group(radix, direction), overview=True)
        axes[i, j].tick_params(axis='x', labelbottom=True)
fig.suptitle('EXP131 / radix arithmetic speedup vs EXP129 stable', x=0.075, ha='left', y=0.985, fontsize=22, fontweight='semibold')
fig.text(0.075, 0.958, 'Left: z2d   |   Right: d2z     Same axes in every panel.  Dashed line = 1.0.  Every measured point retained.', fontsize=12, color='#66758a')
fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(0.5, 0.012), ncol=2, frameon=False, fontsize=11)
fig.savefig(ROOT / 'EXP131-radix-scatter-overview.png', dpi=160)
fig.savefig(ROOT / 'EXP131-radix-scatter-overview.pdf')
plt.close(fig)

cards = []
for output in outputs:
    name = f'radix_{output["radix"]}_{output["direction"]}'
    svg = (ROOT / (name + '.svg')).read_text()
    svg = svg[svg.index('<svg'):]
    cards.append(f'<article data-radix="{output["radix"]}" data-direction="{output["direction"]}"><div class="links"><a href="{name}.png">PNG</a><a href="{name}.svg">SVG</a><a href="{name}.csv">数据 CSV</a></div>{svg}</article>')
page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EXP131 · 十份 radix 散点图</title><style>*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#243247;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1600px;padding:24px;margin:auto}h1{font-size:25px;margin:0 0 10px}p{margin:8px 0}.muted{color:#64748b}.controls{position:sticky;top:0;background:#f4f6f8ed;padding:12px 0;z-index:10;backdrop-filter:blur(8px)}select{font:inherit;padding:7px;border:1px solid #cbd5e1;border-radius:6px;margin-right:10px}a{color:#2563a6;text-decoration:none}.gallery{display:grid;grid-template-columns:1fr 1fr;gap:16px}article{background:#fff;border:1px solid #e0e6ee;border-radius:10px;padding:10px}.links{text-align:right;display:flex;gap:15px;justify-content:flex-end;padding-right:12px;font-size:13px}svg{width:100%;height:auto;display:block}.hidden{display:none}svg g[id^="point_"]{cursor:help}@media(max-width:1000px){.gallery{grid-template-columns:1fr}main{padding:14px}}</style><main><h1>EXP131 · radix 11、17、13、5、10 散点图</h1><p>横轴 N 使用对数刻度，纵轴为 EXP129／EXP131 的中位耗时加速比，全部图使用统一范围。每个点代表一次完整 FFT 对照，保留全部慢点。</p><p class="muted">按 CC 内核行／列分解中的 radix 分组；同一尺寸可同时出现在多个分组。实心点表示区间分离且未检测到首尾阶段变化，空心点标为“差异不明确”；红色表示候选中位耗时更高。鼠标停在点上可查看 N、加速比、耗时与分解。</p><p><a href="EXP131-radix-scatter-10-pages.pdf">下载十页 PDF</a> · <a href="EXP131-radix-scatter-overview.png">查看十图总览</a></p><div class="controls"><select id="radix"><option value="all">全部 radix</option><option>11</option><option>17</option><option>13</option><option>5</option><option>10</option></select><select id="direction"><option value="all">全部方向</option><option>z2d</option><option>d2z</option></select></div><div class="gallery">''' + ''.join(cards) + '''</div><p class="muted">数据：性能任务 1011530；10 次预热／30 次正式计时；EXP129 与 EXP131 同卡独占、紧邻交替。各点取未舍入样本中位数。分组图描述完整 FFT 的综合变化。</p></main><script>function filter(){var r=document.getElementById('radix').value,d=document.getElementById('direction').value;document.querySelectorAll('article').forEach(function(c){c.classList.toggle('hidden',!(r==='all'||c.dataset.radix===r)||!(d==='all'||c.dataset.direction===d))})}document.getElementById('radix').onchange=filter;document.getElementById('direction').onchange=filter;</script></html>'''
(ROOT / 'index.html').write_text(page)
readme = '# EXP131 radix 散点图\n\n共十张图：radix 11、17、13、5、10，各分 z2d、d2z。\n\n加速比 = EXP129 的 30 次未舍入样本中位数 / EXP131 的 30 次未舍入样本中位数。大于 1 表示 EXP131 更快。N 使用对数刻度，与原交互页一致；十图共用横纵轴范围。所有样本及慢点保留。\n\n按照已记录 CC 几何及构建 function_pool 中行／列的 radix 列表归组。5 与 10 分别识别；同一个 N 同时命中多种 radix 时会出现在多张图中。每个点表示完整 FFT 的综合收益。\n\n蓝／橙色为候选中位数不高于对照，红色为候选中位数更高。空心点表示两版本中间 50% 耗时区间重叠，或存在首尾阶段变化迹象，标为“差异不明确”。阶段变化沿用结果报告定义：某进程首 10 次与末 10 次样本的中间 50% 区间分离。\n\n每图有 PNG、SVG 和原始数值 CSV；index.html 可筛选分组，悬停查看具体点。另附十页 PDF 与十图总览。\n\n| radix | z2d 尺寸数 | d2z 尺寸数 |\n| --- | ---: | ---: |\n'
for r in RADICES:
    readme += f'| {r} | {len(group(r,"z2d"))} | {len(group(r,"d2z"))} |\n'
(ROOT / 'README.md').write_text(readme)
package = []
for o in outputs: package.extend(o['files'])
package += ['plot-data.json', 'README.md', 'index.html', 'EXP131-radix-scatter-10-pages.pdf', 'EXP131-radix-scatter-overview.png', 'EXP131-radix-scatter-overview.pdf', 'render_plots.py']
manifest = {'experiment': 'EXP-131', 'measurement_job': '1011530', 'radix_groups': outputs, 'plot_count': 10, 'N_scale': 'log', 'speedup': 'median(EXP129)/median(EXP131)', 'x_range': [62000, 2900000], 'y_range': [0.90, 1.36], 'source': DATA['sources'], 'files': {name: {'bytes': (ROOT/name).stat().st_size, 'sha256': hashlib.sha256((ROOT/name).read_bytes()).hexdigest()} for name in package}}
(ROOT / 'plot-manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
package.append('plot-manifest.json')
with zipfile.ZipFile(ROOT / 'EXP131-radix-scatter-plots.zip', 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for name in package: z.write(ROOT / name, arcname=name)
print(json.dumps({'plot_count': 10, 'groups': outputs, 'zip_bytes': (ROOT/'EXP131-radix-scatter-plots.zip').stat().st_size}, ensure_ascii=False))
