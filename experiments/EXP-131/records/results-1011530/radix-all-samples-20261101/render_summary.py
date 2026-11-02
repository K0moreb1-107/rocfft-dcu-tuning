from pathlib import Path
import os
ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.matplotlib-cache'))
import csv, hashlib, html, json, zipfile
import xml.etree.ElementTree as ET
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

DATA = json.loads((ROOT / 'combined-data.json').read_text())
SAMPLES = DATA['samples']
MEDIANS = DATA['medians']
VERSIONS = ['EXP129', 'EXP131']
COLORS = {'EXP129': '#f49a52', 'EXP131': '#509df0'}
DARK = {'EXP129': '#be651e', 'EXP131': '#1669bd'}
DIRECTIONS = ['z2d', 'd2z']
X_TICKS = [65536, 131072, 262144, 524288, 1048576, 2097152]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#c8cfd8', 'axes.labelcolor': '#26384b', 'xtick.color': '#56677b', 'ytick.color': '#56677b', 'text.color': '#203247', 'svg.fonttype': 'none', 'svg.hashsalt': 'EXP131-radix-all-samples', 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})

fig, axes = plt.subplots(2, 1, figsize=(18.8, 12.2), sharex=True, sharey=True)
fig.subplots_adjust(left=0.075, right=0.987, top=0.835, bottom=0.115, hspace=0.29)
fig.suptitle('Radix 5 / 10 / 11 / 13 / 17  |  all measured samples', x=0.075, y=0.975, ha='left', fontsize=23, fontweight='semibold')
fig.text(0.075, 0.933, 'EXP131 vs EXP129 stable  |  145 unique sizes  |  17,400 samples + 580 highlighted medians', fontsize=12, color='#64778c')
legend = [Line2D([0],[0], marker='o', linestyle='none', color=COLORS['EXP129'], markerfacecolor=COLORS['EXP129'], alpha=0.8, markersize=7, label='EXP129: radix unoptimized'), Line2D([0],[0], marker='o', linestyle='none', color=COLORS['EXP131'], markerfacecolor=COLORS['EXP131'], alpha=0.8, markersize=7, label='EXP131: radix optimized'), Line2D([0],[0], marker='D', linestyle='none', color='#30465e', markerfacecolor='white', markersize=7, label='Diamond: time median'), Line2D([0],[0], marker='|', linestyle='none', color='#73849a', markersize=13, label='Thin bar: middle 50%')]
fig.legend(handles=legend, loc='upper left', bbox_to_anchor=(0.065, 0.909), ncol=4, frameon=False, fontsize=11, handletextpad=0.7, columnspacing=2.5)

for ax, direction in zip(axes, DIRECTIONS):
    ax.set_title(f'{direction}  |  145 sizes; 30 samples per size and version', loc='left', fontsize=15, fontweight='semibold', pad=12)
    ax.set_xscale('log')
    ax.set_xlim(62000, 2920000)
    ax.set_ylim(0.18, 1.52)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: f'{int(x):,}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([0.25,0.5,0.75,1.0,1.25,1.5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p: f'{y:.2f}x'))
    ax.grid(axis='y', color='#e5ebf2', linewidth=0.8)
    ax.grid(axis='x', which='major', color='#edf1f5', linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(1.0, color='#6b7b8e', linestyle=(0,(5,4)), linewidth=1.05, zorder=1)
    ax.set_xlabel('FFT length N (log scale)', fontsize=12, labelpad=12)
    ax.set_ylabel('Normalized speedup\n(vs EXP129 median)', fontsize=12, labelpad=12)
    ax.tick_params(axis='x', labelbottom=True, labelsize=10)
    ax.tick_params(axis='y', labelsize=11)
    ax.text(1.0,1.015,'> 1: faster than EXP129 median   |   < 1: slower',transform=ax.transAxes,ha='right',va='bottom',fontsize=10,color='#66798e')
    for version in VERSIONS:
        raw = [r for r in SAMPLES if r['direction']==direction and r['version']==version]
        med = [r for r in MEDIANS if r['direction']==direction and r['version']==version]
        ax.scatter([r['display_N'] for r in raw], [r['speedup'] for r in raw], s=5.2, c=COLORS[version], alpha=0.26, linewidths=0, zorder=2, gid=f'raw_{direction}_{version}')
        bars = ax.vlines([r['display_N'] for r in med], [r['iqr_speedup_low'] for r in med], [r['iqr_speedup_high'] for r in med], colors=DARK[version], linewidths=0.85, alpha=0.62, zorder=3)
        bars.set_gid(f'iqr_{direction}_{version}')
        for r in med:
            ax.scatter(r['display_N'], r['speedup'], s=29, marker='D', facecolors='white' if r['unclear'] else DARK[version], edgecolors=DARK[version], linewidths=1.15, alpha=1.0, zorder=5, gid=f'median_{direction}_{version}_N{r["N"]}')
        for r in raw:
            if r['speedup']<0.5:
                ax.annotate(f'N={r["N"]:,}',(r['display_N'],r['speedup']),xytext=(0,9),textcoords='offset points',ha='center',va='bottom',fontsize=8.5,color=DARK[version])

fig.text(0.075, 0.050, 'Each raw dot = EXP129 time median / its own elapsed time. Each diamond = EXP129 time median / its version time median.', fontsize=10.3, color='#61768c')
fig.text(0.075, 0.030, 'Open diamonds: difference unclear (time IQR overlap or drift). Versions have a small horizontal offset; real N is unchanged.', fontsize=10.3, color='#61768c')
fig.text(0.075, 0.010, 'All 30 samples per version are retained. Medians are discrete markers; no median or trend curves are drawn.', fontsize=10.3, color='#61768c')
name = 'EXP131-radix-all-samples'
fig.savefig(ROOT / (name+'.png'), dpi=200)
fig.savefig(ROOT / (name+'.pdf'), metadata={'Title':'EXP131 radix optimization: all 30 samples per size and version'})
fig.savefig(ROOT / (name+'.svg'))
plt.close(fig)

svg_ns='http://www.w3.org/2000/svg'
ET.register_namespace('',svg_ns)
ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
tree=ET.parse(ROOT/(name+'.svg'))
svg_root=tree.getroot()
id_map={e.get('id'):e for e in svg_root.iter() if e.get('id')}
svg_counts={}
for direction in DIRECTIONS:
    for version in VERSIONS:
        raw=[r for r in SAMPLES if r['direction']==direction and r['version']==version]
        group=id_map[f'raw_{direction}_{version}']
        uses=list(group.iter('{'+svg_ns+'}use'))
        if len(uses)!=len(raw): raise RuntimeError('SVG sample count mismatch')
        svg_counts[f'{direction}_{version}']=len(uses)
        for use,r in zip(uses,raw):
            title=ET.SubElement(use,'{'+svg_ns+'}title')
            title.text=f'N={r["N"]:,}; {direction}; {version}; sample {r["sample_index"]}/30; elapsed={r["elapsed_us"]:.6f} us; normalized speedup={r["speedup"]:.6f}x; radix={r["radices"]}'
for r in MEDIANS:
    group=id_map[f'median_{r["direction"]}_{r["version"]}_N{r["N"]}']
    title=ET.SubElement(group,'{'+svg_ns+'}title')
    title.text=f'N={r["N"]:,}; {r["direction"]}; {r["version"]}; 30-time median={r["elapsed_median_us"]:.6f} us; median-based speedup={r["speedup"]:.6f}x; middle 50% time interval mapped to [{r["iqr_speedup_low"]:.6f},{r["iqr_speedup_high"]:.6f}]; '+('difference unclear' if r['unclear'] else 'intervals separated, no drift flag')
svg_root.set('id','all-samples-figure')
svg=ET.tostring(svg_root,encoding='unicode')
(ROOT/(name+'.svg')).write_text(svg)

with (ROOT/'raw-samples.csv').open('w',newline='',encoding='utf-8-sig') as f:
    fields=['N','direction','version','radices','sample_index','elapsed_us','reference_median_us','speedup','display_N']
    w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(SAMPLES)
with (ROOT/'median-and-iqr.csv').open('w',newline='',encoding='utf-8-sig') as f:
    fields=['N','direction','version','radices','elapsed_median_us','reference_median_us','speedup','iqr_speedup_low','iqr_speedup_high','iqr_overlap','drift_flag','unclear','display_N']
    w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(MEDIANS)

page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>EXP131 · 五种 radix 原始样本汇总</title><style>*{box-sizing:border-box}body{margin:0;background:#f4f6f9;color:#25374d;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1800px;padding:24px;margin:auto}h1{font-size:24px;margin:0 0 8px}p{margin:8px 0}.muted{color:#66798e}.controls{position:sticky;top:0;padding:12px 0;background:#f4f6f9ed;backdrop-filter:blur(8px);z-index:2}label{margin-right:24px}a{color:#1669bd;text-decoration:none;margin-right:15px}.figure{background:white;border:1px solid #dfe6ee;border-radius:10px;overflow:auto}svg{display:block;width:100%;height:auto;min-width:1100px}svg use,svg g[id^="median_"]{cursor:help}@media(max-width:900px){main{padding:12px}}</style><main><h1>五种 radix 合并 · 每个尺寸保留两版本各 30 次样本</h1><p>radix 5、10、11、13、17 合并去重，共 145 个尺寸。上下两栏分别为 z2d、d2z，共 17,400 个原始点和 580 个突出显示的中位数标记。</p><p class="muted">纵轴按每个 N／方向的 EXP129 中位耗时归一化：原始点＝该参照耗时／单次耗时；菱形＝该参照耗时／本版本的 30 次耗时中位数。薄竖线为中间 50% 耗时对应区间。空心菱形标为“差异不明确”。同一 N 的两版本做极小水平错位；悬停可查看真实 N 和样本。</p><div class="controls"><label style="color:#be651e"><input type="checkbox" id="EXP129" checked>EXP129 未优化</label><label style="color:#1669bd"><input type="checkbox" id="EXP131" checked>EXP131 已优化</label><a href="EXP131-radix-all-samples.png">PNG</a><a href="EXP131-radix-all-samples.svg">SVG</a><a href="EXP131-radix-all-samples.pdf">PDF</a><a href="raw-samples.csv">原始样本 CSV</a><a href="median-and-iqr.csv">中位数与区间 CSV</a></div><div class="figure">'''+svg+'''</div><p class="muted">全部样本保留，包含最慢的单次样本；中位数之间不连接曲线。计时任务 1011530，同卡独占、版本紧邻交替、10 次预热／30 次正式计时。</p></main><script>function update(){['EXP129','EXP131'].forEach(function(v){var show=document.getElementById(v).checked;document.querySelectorAll('[id^="raw_"][id$="_'+v+'"],[id^="iqr_"][id$="_'+v+'"],[id^="median_"][id*="_'+v+'_"]').forEach(function(e){e.style.display=show?'':'none'})})}document.getElementById('EXP129').onchange=update;document.getElementById('EXP131').onchange=update;</script></html>'''
(ROOT/'index.html').write_text(page)
readme='''# EXP131 五种 radix 原始样本汇总图

radix 5、10、11、13、17 合并去重后共有 145 个 N，图的上下两栏分别为 z2d 和 d2z。每个 N／方向保留 EXP129 和 EXP131 各 30 次样本，共 17,400 个原始点；580 个大菱形突出显示两版本的耗时中位数。

橙色为 EXP129（未优化），蓝色为 EXP131（已优化）。每个 N／方向使用同一个参照：EXP129 的 30 次耗时中位数。小点坐标为“参照耗时／该次耗时”；大菱形为“参照耗时／该版本的 30 次耗时中位数”。大于 1 表示比参照更快。原始样本在各自版本内归一化，没有按测量序号配对两个独立进程。

原始样本与中位数使用同一参照。对于 30 个样本，大菱形对应的是原始耗时中位数的变换值，保持既有加速比口径。薄竖线显示原始耗时中间 50% 区间所对应的比值范围。区间重叠或首尾阶段变化时，中位数标为空心菱形，标注“差异不明确”。

横轴为 N 的对数刻度。两个版本及其样本做极小的水平错位，以区分重合点；真实 N 在 CSV 和悬停提示中保留。纵轴完整覆盖所有样本，最小约 0.222，最大约 1.455。中位数之间不连曲线，不做平滑。

PNG／SVG／PDF 是同一张上下两栏的汇总图；index.html 支持悬停并切换显示版本。raw-samples.csv 保留 17,400 个原始样本，median-and-iqr.csv 保留 580 个中位数及区间。输入源与库身份记录在 combined-data.json。
'''
(ROOT/'README.md').write_text(readme)
files=[name+'.png',name+'.svg',name+'.pdf','index.html','raw-samples.csv','median-and-iqr.csv','combined-data.json','README.md','render_summary.py']
manifest={'experiment':'EXP-131','measurement_job':'1011530','size_count':145,'directions':DIRECTIONS,'samples_per_case_version':30,'raw_points':len(SAMPLES),'median_points':len(MEDIANS),'svg_raw_points_by_group':svg_counts,'y_range':[0.18,1.52],'normalization':DATA['normalization'],'sources':DATA['sources'],'files':{n:{'bytes':(ROOT/n).stat().st_size,'sha256':hashlib.sha256((ROOT/n).read_bytes()).hexdigest()} for n in files}}
(ROOT/'summary-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(ROOT/'EXP131-radix-all-samples.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for n in files+['summary-manifest.json']:z.write(ROOT/n,arcname=n)
print(json.dumps({'raw_points':len(SAMPLES),'median_points':len(MEDIANS),'svg_counts':svg_counts,'zip_bytes':(ROOT/'EXP131-radix-all-samples.zip').stat().st_size}))
