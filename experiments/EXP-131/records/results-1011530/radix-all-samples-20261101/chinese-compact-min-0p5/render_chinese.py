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
from matplotlib import font_manager
font_path=ROOT/"fonts/SimHei.ttf"
font_manager.fontManager.addfont(str(font_path))
font_name=font_manager.FontProperties(fname=str(font_path)).get_name()
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

DATA = json.loads((ROOT.parent / 'combined-data.json').read_text())
SAMPLES = DATA['samples']
VISIBLE_SAMPLES = [r for r in SAMPLES if r['speedup'] >= 0.5]
MEDIANS = DATA['medians']
VERSIONS = ['EXP129', 'EXP131']
VERSION_LABELS = {'EXP129':'未优化','EXP131':'优化后'}
COLORS = {'EXP129': '#f49a52', 'EXP131': '#509df0'}
DARK = {'EXP129': '#be651e', 'EXP131': '#1669bd'}
DIRECTIONS = ['z2d', 'd2z']
X_TICKS = [65536, 131072, 262144, 524288, 1048576, 2097152]
plt.rcParams.update({'font.family': font_name, 'font.size': 11, 'axes.edgecolor': '#c8cfd8', 'axes.labelcolor': '#26384b', 'xtick.color': '#56677b', 'ytick.color': '#56677b', 'text.color': '#203247', 'svg.fonttype': 'path', 'pdf.fonttype': 42, 'svg.hashsalt': 'EXP131-radix-all-samples', 'savefig.facecolor': 'white', 'figure.facecolor': 'white'})

legend = [Line2D([0],[0],marker='o',linestyle='none',color=COLORS[v],markerfacecolor=COLORS[v],alpha=0.9,markersize=8,label=VERSION_LABELS[v]) for v in VERSIONS]

outputs=[]
for direction in DIRECTIONS:
    displayed_count = sum(r["direction"] == direction for r in VISIBLE_SAMPLES)
    hidden_count = 8700 - displayed_count
    plt.rcParams["svg.hashsalt"]="EXP131-all-samples-"+direction
    fig, ax = plt.subplots(figsize=(13.2, 6.2))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, bottom=0.14)
    ax.set_title(f'Radix5/10/11/13/17计算优化{direction}', fontsize=20, fontweight='semibold', pad=18)
    ax.legend(handles=legend, loc='upper right', ncol=2, fontsize=13, frameon=True, facecolor='white', edgecolor='#d8dfe8', framealpha=0.95, borderpad=0.55)
    ax.set_xscale('log', base=2)
    ax.set_xlim(64500, 2800000)
    ax.set_ylim(0.5, 1.5)
    ax.xaxis.set_major_locator(FixedLocator(X_TICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p: f'{int(x):,}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p: f'{y:.2f}×'))
    ax.grid(axis='y', color='#e5ebf2', linewidth=0.8)
    ax.grid(axis='x', which='major', color='#edf1f5', linewidth=0.65)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(1.0, color='#6b7b8e', linestyle=(0,(5,4)), linewidth=1.05, zorder=1)
    ax.set_xlabel('FFT点数 N', fontsize=14, labelpad=12)
    ax.set_ylabel('加速比', fontsize=14, labelpad=12)
    ax.tick_params(axis='x', labelbottom=True, labelsize=10)
    ax.tick_params(axis='y', labelsize=11)
    for version in VERSIONS:
        raw = [r for r in VISIBLE_SAMPLES if r['direction']==direction and r['version']==version]
        med = [r for r in MEDIANS if r['direction']==direction and r['version']==version]
        ax.scatter([r['display_N'] for r in raw], [r['speedup'] for r in raw], s=8.0, c=COLORS[version], alpha=0.45, linewidths=0, zorder=2, gid=f'raw_{direction}_{version}')
        bars = ax.vlines([r['display_N'] for r in med], [r['iqr_speedup_low'] for r in med], [r['iqr_speedup_high'] for r in med], colors=DARK[version], linewidths=0.85, alpha=0.62, zorder=3)
        bars.set_gid(f'iqr_{direction}_{version}')
        for r in med:
            ax.scatter(r['display_N'], r['speedup'], s=29, marker='D', facecolors='white' if r['unclear'] else DARK[version], edgecolors=DARK[version], linewidths=1.15, alpha=1.0, zorder=5, gid=f'median_{direction}_{version}_N{r["N"]}')



    name='EXP131-radix-zh-'+direction
    fig.savefig(ROOT/(name+'.png'),dpi=200)
    fig.savefig(ROOT/(name+'.svg'))
    fig.savefig(ROOT/(name+'.pdf'),metadata={'Title':f'Radix5/10/11/13/17计算优化{direction}'})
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
            title.text=f'N={r["N"]:,}；{direction}；{VERSION_LABELS[version]}；第{r["sample_index"]}/30次；耗时={r["elapsed_us"]:.6f}微秒；加速比={r["speedup"]:.6f}倍；基数={r["radices"]}'
        raw_count+=len(uses)
    med=[r for r in MEDIANS if r['direction']==direction]
    for r in med:
        title=ET.SubElement(id_map[f'median_{direction}_{r["version"]}_N{r["N"]}'],'{'+svg_ns+'}title')
        title.text=f'N={r["N"]:,}；{direction}；{VERSION_LABELS[r["version"]]}；耗时中位数={r["elapsed_median_us"]:.6f}微秒；加速比={r["speedup"]:.6f}倍；'+('差异不明确' if r['unclear'] else '区间分开且无计时漂移')
    (ROOT/(name+'.svg')).write_text(ET.tostring(svg_root,encoding='unicode'))
    outputs.append({'direction':direction,'raw_points_shown':raw_count,'raw_points_hidden_below_0p5':hidden_count,'median_points':len(med),'files':[name+ext for ext in ['.png','.svg','.pdf']]})
files=[n for o in outputs for n in o['files']]
readme='''# 中文版 radix 计算优化图

两张图标题分别为 Radix5/10/11/13/17计算优化z2d 和 Radix5/10/11/13/17计算优化d2z。图例仅保留橙色“未优化”和蓝色“优化后”，图中已删除底部说明及额外副标题。横轴为 FFT点数 N，按对数间距绘制，刻度显示原始 N；纵轴为加速比，范围 0.5×–1.5×。

原始点显示规则和中位数／区间数据沿用上一版：z2d 显示 8,698 个点、隐藏低于 0.5× 的 2 个点，d2z 显示 8,697 个点、隐藏 3 个点；每张图显示 290 个中位数标记。中位数及区间使用原来每组 30 次样本计算。

PNG、SVG、PDF 均支持中文。SVG 的文字转换为矢量轮廓，PDF 嵌入字体子集。
'''
(ROOT/'README.md').write_text(readme)
manifest={'outputs':outputs,'source_data':str(ROOT.parent/'combined-data.json'),'source_data_sha256':hashlib.sha256((ROOT.parent/'combined-data.json').read_bytes()).hexdigest(),'x_range':[64500,2800000],'N_axis_scale':'log base 2','N_tick_labels':'original integer N','figure_inches':[13.2,6.2],'font_family':font_name,'legend_labels':['未优化','优化后'],'title_pattern':'Radix5/10/11/13/17计算优化{direction}','y_range':[0.5,1.5],'display_minimum_speedup':0.5,'raw_point_area_pt2':8.0,'raw_point_opacity':0.45,'files':{n:{'bytes':(ROOT/n).stat().st_size,'sha256':hashlib.sha256((ROOT/n).read_bytes()).hexdigest()} for n in files}}
(ROOT/'split-manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
with zipfile.ZipFile(ROOT/'EXP131-radix-zh.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for n in files+['README.md','split-manifest.json']:z.write(ROOT/n,arcname=n)
print(json.dumps({'outputs':outputs,'zip_bytes':(ROOT/'EXP131-radix-zh.zip').stat().st_size}))
