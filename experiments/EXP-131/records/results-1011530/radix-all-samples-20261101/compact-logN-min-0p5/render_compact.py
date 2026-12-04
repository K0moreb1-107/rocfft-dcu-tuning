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

DATA = json.loads((ROOT.parent / 'combined-data.json').read_text())
SAMPLES = DATA['samples']
VISIBLE_SAMPLES = [r for r in SAMPLES if r['speedup'] >= 0.5]
MEDIANS = DATA['medians']
VERSIONS = ['EXP129', 'EXP131']
COLORS = {'EXP129': '#f49a52', 'EXP131': '#509df0'}
DARK = {'EXP129': '#be651e', 'EXP131': '#1669bd'}
DIRECTIONS = ['z2d', 'd2z']
X_TICKS = [65536, 131072, 262144, 524288, 1048576, 2097152]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.edgecolor': '#c8cfd8', 'axes.labelcolor': '#26384b', 'xtick.color': '#56677b', 'ytick.color': '#56677b', 'text.color': '#203247', 'svg.fonttype': 'none', 'svg.hashsalt': 'EXP131-radix-all-samples', 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})

legend = [Line2D([0],[0], marker='o', linestyle='none', color=COLORS['EXP129'], markerfacecolor=COLORS['EXP129'], alpha=0.8, markersize=7, label='EXP129: radix unoptimized'), Line2D([0],[0], marker='o', linestyle='none', color=COLORS['EXP131'], markerfacecolor=COLORS['EXP131'], alpha=0.8, markersize=7, label='EXP131: radix optimized'), Line2D([0],[0], marker='D', linestyle='none', color='#30465e', markerfacecolor='white', markersize=7, label='Diamond: time median'), Line2D([0],[0], marker='|', linestyle='none', color='#73849a', markersize=13, label='Thin bar: middle 50%')]

outputs=[]
for direction in DIRECTIONS:
    displayed_count = sum(r["direction"] == direction for r in VISIBLE_SAMPLES)
    hidden_count = 8700 - displayed_count
    plt.rcParams["svg.hashsalt"]="EXP131-all-samples-"+direction
    fig, ax = plt.subplots(figsize=(13.2, 7.3))
    fig.subplots_adjust(left=0.105, right=0.987, top=0.75, bottom=0.22)
    fig.suptitle(f"Radix 5 / 10 / 11 / 13 / 17  |  {direction}", x=0.105, y=0.975, ha="left", fontsize=23, fontweight="semibold")
    fig.text(0.105, 0.915, f"EXP131 vs EXP129 stable  |  145 sizes  |  {displayed_count:,} visible samples + 290 highlighted medians", fontsize=12, color="#64778c")
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.095, 0.875), ncol=4, frameon=False, fontsize=11, handletextpad=0.7, columnspacing=2.5)
    ax.set_title(f'{direction}  |  145 sizes; raw samples >= 0.50x shown', loc='left', fontsize=15, fontweight='semibold', pad=12)
    ax.set_xscale('log', base=2)
    ax.set_xlim(64500, 2800000)
    ax.set_ylim(0.5, 1.5)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: f'{int(x):,}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p: f'{y:.2f}x'))
    ax.grid(axis='y', color='#e5ebf2', linewidth=0.8)
    ax.grid(axis='x', which='major', color='#edf1f5', linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(1.0, color='#6b7b8e', linestyle=(0,(5,4)), linewidth=1.05, zorder=1)
    ax.set_xlabel('FFT length N', fontsize=12, labelpad=12)
    ax.set_ylabel('Normalized speedup\n(vs EXP129 median)', fontsize=12, labelpad=12)
    ax.tick_params(axis='x', labelbottom=True, labelsize=10)
    ax.tick_params(axis='y', labelsize=11)
    ax.text(1.0,1.015,'> 1: faster than EXP129 median   |   < 1: slower',transform=ax.transAxes,ha='right',va='bottom',fontsize=10,color='#66798e')
    for version in VERSIONS:
        raw = [r for r in VISIBLE_SAMPLES if r['direction']==direction and r['version']==version]
        med = [r for r in MEDIANS if r['direction']==direction and r['version']==version]
        ax.scatter([r['display_N'] for r in raw], [r['speedup'] for r in raw], s=8.0, c=COLORS[version], alpha=0.45, linewidths=0, zorder=2, gid=f'raw_{direction}_{version}')
        bars = ax.vlines([r['display_N'] for r in med], [r['iqr_speedup_low'] for r in med], [r['iqr_speedup_high'] for r in med], colors=DARK[version], linewidths=0.85, alpha=0.62, zorder=3)
        bars.set_gid(f'iqr_{direction}_{version}')
        for r in med:
            ax.scatter(r['display_N'], r['speedup'], s=29, marker='D', facecolors='white' if r['unclear'] else DARK[version], edgecolors=DARK[version], linewidths=1.15, alpha=1.0, zorder=5, gid=f'median_{direction}_{version}_N{r["N"]}')



    fig.text(0.105,0.100,'Raw points: EXP129 median time / single-run time. Diamonds: EXP129 median time / version median time.',fontsize=10.3,color='#61768c')
    fig.text(0.105,0.065,'Open diamonds: IQR overlap or drift. Horizontal spacing is logarithmic; tick labels show original N.',fontsize=10.3,color='#61768c')
    fig.text(0.105,0.030,f'Below 0.50x hidden: {hidden_count} points. Medians and IQR use all 30 samples. Versions are slightly offset.',fontsize=10.3,color='#61768c')
    name='EXP131-radix-compact-logN-'+direction
    fig.savefig(ROOT/(name+'.png'),dpi=200)
    fig.savefig(ROOT/(name+'.svg'))
    fig.savefig(ROOT/(name+'.pdf'),metadata={'Title':'EXP131 radix all samples - '+direction})
    plt.close(fig)
    svg_ns='http://www.w3.org/2000/svg'
    ET.register_namespace('',svg_ns)
    ET.register_namespace('xlink','http://www.w3.org/1999/xlink')
    tree=ET.parse(ROOT/(name+'.svg'))
    svg_root=tree.getroot()
    id_map={e.get('id'):e for e in svg_root.iter() if e.get('id')}
    raw_count=0
    for version in VERSIONS:
        rows=[r for r in VISIBLE_SAMPLES if r['direction']==direction and r['version']==version]
        uses=list(id_map[f'raw_{direction}_{version}'].iter('{'+svg_ns+'}use'))
        if len(uses)!=len(rows): raise RuntimeError('Wrong displayed sample count')
        for use,r in zip(uses,rows):
            title=ET.SubElement(use,'{'+svg_ns+'}title')
            title.text=f'N={r["N"]:,}; {direction}; {version}; sample {r["sample_index"]}/30; elapsed={r["elapsed_us"]:.6f} us; speedup={r["speedup"]:.6f}x; radix={r["radices"]}'
        raw_count+=len(uses)
    med=[r for r in MEDIANS if r['direction']==direction]
    for r in med:
        title=ET.SubElement(id_map[f'median_{direction}_{r["version"]}_N{r["N"]}'],'{'+svg_ns+'}title')
        title.text=f'N={r["N"]:,}; {direction}; {r["version"]}; time median={r["elapsed_median_us"]:.6f} us; speedup={r["speedup"]:.6f}x; '+('difference unclear' if r['unclear'] else 'intervals separated, no drift flag')
    (ROOT/(name+'.svg')).write_text(ET.tostring(svg_root,encoding='unicode'))
    outputs.append({'direction':direction,'raw_points_shown':raw_count,'raw_points_hidden_below_0p5':hidden_count,'median_points':len(med),'files':[name+ext for ext in ['.png','.svg','.pdf']]})
files=[n for o in outputs for n in o['files']]
readme='''# 紧凑版 z2d／d2z 汇总图

横轴按 log2(N) 间距绘制，刻度仍显示原始 N：65,536、131,072、262,144、524,288、1,048,576、2,097,152。画布宽度由 18.8 英寸收窄至 13.2 英寸，横轴两端留白收紧。

纵轴范围 0.5×–1.5×。原始点面积 8.0 pt²、透明度 0.45；z2d 显示 8,698 个原始点，d2z 显示 8,697 个。低于 0.5× 的 2／3 个点暂时隐藏。每张图的 290 个中位数和中间 50% 区间使用每组原来的 30 次样本计算。

橙色为未优化 EXP129，蓝色为优化后 EXP131；空心菱形表示区间重叠或计时漂移。
'''
(ROOT/'README.md').write_text(readme)
manifest={'outputs':outputs,'source_data':str(ROOT.parent/'combined-data.json'),'source_data_sha256':hashlib.sha256((ROOT.parent/'combined-data.json').read_bytes()).hexdigest(),'x_range':[64500,2800000],'N_axis_scale':'log base 2','N_tick_labels':'original integer N','figure_inches':[13.2,7.3],'y_range':[0.5,1.5],'display_minimum_speedup':0.5,'raw_point_area_pt2':8.0,'raw_point_opacity':0.45,'files':{n:{'bytes':(ROOT/n).stat().st_size,'sha256':hashlib.sha256((ROOT/n).read_bytes()).hexdigest()} for n in files}}
(ROOT/'split-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(ROOT/'EXP131-radix-compact-logN.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for n in files+['README.md','split-manifest.json']:z.write(ROOT/n,arcname=n)
print(json.dumps({'outputs':outputs,'zip_bytes':(ROOT/'EXP131-radix-compact-logN.zip').stat().st_size}))
