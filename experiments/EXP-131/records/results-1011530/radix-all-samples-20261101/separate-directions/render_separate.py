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
    plt.rcParams["svg.hashsalt"]="EXP131-all-samples-"+direction
    fig, ax = plt.subplots(figsize=(18.8, 7.3))
    fig.subplots_adjust(left=0.075, right=0.987, top=0.75, bottom=0.22)
    fig.suptitle(f"Radix 5 / 10 / 11 / 13 / 17  |  {direction}", x=0.075, y=0.975, ha="left", fontsize=23, fontweight="semibold")
    fig.text(0.075, 0.915, "EXP131 vs EXP129 stable  |  145 sizes  |  8,700 samples + 290 highlighted medians", fontsize=12, color="#64778c")
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.065, 0.875), ncol=4, frameon=False, fontsize=11, handletextpad=0.7, columnspacing=2.5)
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


    fig.text(0.075,0.100,'Each raw dot = EXP129 time median / its own elapsed time. Each diamond = EXP129 time median / its version time median.',fontsize=10.3,color='#61768c')
    fig.text(0.075,0.065,'Open diamonds: difference unclear (time IQR overlap or drift). Versions have a small horizontal offset; real N is unchanged.',fontsize=10.3,color='#61768c')
    fig.text(0.075,0.030,'All 30 samples per version are retained. Medians are discrete markers; no median or trend curves are drawn.',fontsize=10.3,color='#61768c')
    name='EXP131-radix-all-samples-'+direction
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
        rows=[r for r in SAMPLES if r['direction']==direction and r['version']==version]
        uses=list(id_map[f'raw_{direction}_{version}'].iter('{'+svg_ns+'}use'))
        if len(uses)!=4350: raise RuntimeError('Wrong sample count')
        for use,r in zip(uses,rows):
            title=ET.SubElement(use,'{'+svg_ns+'}title')
            title.text=f'N={r["N"]:,}; {direction}; {version}; sample {r["sample_index"]}/30; elapsed={r["elapsed_us"]:.6f} us; speedup={r["speedup"]:.6f}x; radix={r["radices"]}'
        raw_count+=len(uses)
    med=[r for r in MEDIANS if r['direction']==direction]
    for r in med:
        title=ET.SubElement(id_map[f'median_{direction}_{r["version"]}_N{r["N"]}'],'{'+svg_ns+'}title')
        title.text=f'N={r["N"]:,}; {direction}; {r["version"]}; time median={r["elapsed_median_us"]:.6f} us; speedup={r["speedup"]:.6f}x; '+('difference unclear' if r['unclear'] else 'intervals separated, no drift flag')
    (ROOT/(name+'.svg')).write_text(ET.tostring(svg_root,encoding='unicode'))
    outputs.append({'direction':direction,'raw_points':raw_count,'median_points':len(med),'files':[name+ext for ext in ['.png','.svg','.pdf']]})
files=[n for o in outputs for n in o['files']]
readme='# 分开的 z2d／d2z 原始样本汇总图\n\n每张图包含 145 个 N、两个版本各 30 次计时，共 8,700 个原始点、290 个中位数标记。颜色、归一化方式、横纵轴范围以及中间 50% 区间与原汇总图一致。全部慢点保留，中位数不连线。\n'
(ROOT/'README.md').write_text(readme)
manifest={'outputs':outputs,'source_data':str(ROOT.parent/'combined-data.json'),'source_data_sha256':hashlib.sha256((ROOT.parent/'combined-data.json').read_bytes()).hexdigest(),'x_range':[62000,2920000],'y_range':[0.18,1.52],'files':{n:{'bytes':(ROOT/n).stat().st_size,'sha256':hashlib.sha256((ROOT/n).read_bytes()).hexdigest()} for n in files}}
(ROOT/'split-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(ROOT/'EXP131-radix-z2d-d2z-separate.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for n in files+['README.md','split-manifest.json']:z.write(ROOT/n,arcname=n)
print(json.dumps({'outputs':outputs,'zip_bytes':(ROOT/'EXP131-radix-z2d-d2z-separate.zip').stat().st_size}))
