"""Plot three full-size comparisons against the approved official baseline."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
import zipfile
from pathlib import Path

ROOT=Path('/public/home/zhangkewei/zr')
sys.path[:0]=[str(ROOT/'tools/fft_measurement')]
import cufft261012_contract as contract


def percentile(values,q):
    values=sorted(values)
    x=(len(values)-1)*q
    i=int(x)
    return values[i]+(values[min(i+1,len(values)-1)]-values[i])*(x-i)


def drift(values):
    first,last=values[:10],values[-10:]
    return percentile(first,.75)<percentile(last,.25) or percentile(last,.75)<percentile(first,.25)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--font',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    os.environ['MPLCONFIGDIR']=str(args.out/'.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter,MaxNLocator
    font_manager.fontManager.addfont(str(args.font))
    font=font_manager.FontProperties(fname=str(args.font)).get_name()
    plt.rcParams.update({'font.family':font,'font.size':11,'svg.fonttype':'path','pdf.fonttype':42,
                         'figure.facecolor':'white','savefig.facecolor':'white','text.color':'#203247',
                         'axes.edgecolor':'#c8cfd8','axes.labelcolor':'#26384b',
                         'xtick.color':'#56677b','ytick.color':'#56677b'})
    provenance=json.loads((args.run/'provenance.json').read_text())
    if provenance.get('complete') is not True:raise ValueError('measurement is incomplete')
    expected={'official':'3a8f9b03c069b3ff6c3a2ff93d4a90028ad1c248c01c6db34f99a4d84038cea5',
              'candidate':'becb5b9d4ecac74e010cb4a1d68477a3d4ac3fab086d8a6d21d9419421350ab2'}
    for arm,digest in expected.items():
        if provenance['arms'][arm]['library_sha256']!=digest:raise ValueError('wrong '+arm+' library')
    entries=json.loads((args.run/'processes.json').read_text())
    prereg=json.loads((args.run/'preregistration.json').read_text())
    wanted={(int(c['N']),c['func']) for c in prereg['cases']}
    if len(wanted)!=582 or len(entries)!=1164:raise ValueError('full matrix is incomplete')
    raw={}
    for e in entries:
        key=(e['N'],e['func'],e['arm'])
        if key in raw or e['returncode']!=0:raise ValueError('duplicate or failed process')
        for name in ('csv','samples','correctness'):
            p=args.run/e[name]
            if sha(p)!=e[name+'_sha256']:raise ValueError('raw evidence hash mismatch')
        row=contract.read_rows(args.run/e['csv'])[0]
        samples=contract.read_samples(args.run/e['samples'])
        check=contract.read_check(args.run/e['correctness'])
        contract.validate_process(row,samples,check,e['N'],e['func'],30)
        raw[key]=[float(s['elapsed_ms']) for s in samples]
    sizes=sorted({n for n,f in wanted})
    if len(sizes)!=194 or wanted!={(n,f) for n in sizes for f in ('z2d_1d','d2z_1d','z2z_1d')}:
        raise ValueError('three types must cover the same 194 sizes')
    offsets={}
    for i,n in enumerate(sizes):
        x=math.log(n)
        before=x-math.log(sizes[i-1]) if i else float('inf')
        after=math.log(sizes[i+1])-x if i+1<len(sizes) else float('inf')
        offsets[n]=min(.005,min(before,after)*.16)
    samples_out=[]
    medians=[]
    for n,func in sorted(wanted):
        baseline=raw[n,func,'official']
        current=raw[n,func,'candidate']
        reference=statistics.median(baseline)
        overlap=not(percentile(current,.75)<percentile(baseline,.25) or
                    percentile(baseline,.75)<percentile(current,.25))
        unclear=overlap or drift(baseline) or drift(current)
        for arm,values in [('official',baseline),('candidate',current)]:
            d=offsets[n]
            sign=1 if arm=='candidate' else -1
            medians.append(dict(N=n,func=func,arm=arm,elapsed_median_us=statistics.median(values)*1000,
                speedup=reference/statistics.median(values),display_N=n*math.exp(sign*d),
                iqr_low=reference/percentile(values,.75),iqr_high=reference/percentile(values,.25),
                unclear=unclear,iqr_overlap=overlap,drift=drift(values)))
            for index,value in enumerate(values,1):
                jitter=(((index+(n%997)/997)*.618033988749895)%1-.5)*2*d*.55
                samples_out.append(dict(N=n,func=func,arm=arm,sample_index=index,elapsed_us=value*1000,
                    reference_median_us=reference*1000,speedup=reference/value,
                    display_N=n*math.exp(sign*d+jitter)))
    visible=[r for r in samples_out if r['speedup']>=.5]
    highest=max([r['speedup'] for r in visible]+[r['iqr_high'] for r in medians])
    ymax=max(1.5,math.ceil(highest*1.03*10)/10)
    colors={'official':'#f49a52','candidate':'#509df0'}
    dark={'official':'#be651e','candidate':'#1669bd'}
    labels={'official':'官方基线','candidate':'当前版本'}
    legend=[Line2D([0],[0],marker='o',linestyle='none',color=colors[a],markerfacecolor=colors[a],
                   alpha=.9,markersize=8,label=labels[a]) for a in ('official','candidate')]
    outputs=[]
    for func in ('z2d_1d','d2z_1d','z2z_1d'):
        direction=func.replace('_1d','')
        fig,ax=plt.subplots(figsize=(13.2,6.2))
        fig.subplots_adjust(left=.09,right=.985,top=.86,bottom=.14)
        ax.set_title('当前版本相对官方基线加速比'+direction,fontsize=20,fontweight='semibold',pad=18)
        ax.legend(handles=legend,loc='upper right',ncol=2,fontsize=13,frameon=True,
                  facecolor='white',edgecolor='#d8dfe8',framealpha=.95)
        ax.set_xscale('log',base=2)
        ax.set_xlim(sizes[0]*.985,sizes[-1]*1.03)
        ax.set_ylim(.5,ymax)
        ticks=[2**k for k in range(int(math.log2(sizes[0])),int(math.log2(sizes[-1]))+1)]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{int(x):,}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        yticks=MaxNLocator(nbins=9).tick_values(.5,ymax)
        ax.yaxis.set_major_locator(FixedLocator(sorted({.5,1.0,*[v for v in yticks if .5<=v<=ymax]})))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,p:f'{y:.2f}×'))
        ax.grid(axis='y',color='#e5ebf2',linewidth=.8)
        ax.grid(axis='x',which='major',color='#edf1f5',linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.axhline(1,color='#6b7b8e',linestyle=(0,(5,4)),linewidth=1.05,zorder=1)
        ax.set_xlabel('FFT点数 N',fontsize=14,labelpad=12)
        ax.set_ylabel('加速比',fontsize=14,labelpad=12)
        shown=0
        for arm in ('official','candidate'):
            points=[r for r in visible if r['func']==func and r['arm']==arm]
            centers=[r for r in medians if r['func']==func and r['arm']==arm]
            shown+=len(points)
            ax.scatter([r['display_N'] for r in points],[r['speedup'] for r in points],s=8,
                       c=colors[arm],alpha=.45,linewidths=0,zorder=2)
            ax.vlines([r['display_N'] for r in centers],[r['iqr_low'] for r in centers],
                      [r['iqr_high'] for r in centers],colors=dark[arm],linewidths=.85,alpha=.62,zorder=3)
            for r in centers:
                ax.scatter(r['display_N'],r['speedup'],s=29,marker='D',
                           facecolors='white' if r['unclear'] else dark[arm],
                           edgecolors=dark[arm],linewidths=1.15,zorder=5)
        name='EXP131-official-full-'+direction
        for ext in ('.png','.svg','.pdf'):
            fig.savefig(args.out/(name+ext),dpi=200)
        plt.close(fig)
        outputs.append(dict(func=func,N_count=194,raw_points=11640,shown=shown,hidden_below_0p5=11640-shown,
                            medians=388,files=[name+e for e in ('.png','.svg','.pdf')]))
    for name,rows in [('raw-samples.csv',samples_out),('medians.csv',medians)]:
        with (args.out/name).open('w',newline='',encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    result=dict(complete=True,measurement_job=provenance['job_id'],policy=provenance['policy'],
                source_run=str(args.run),baseline='EXP096 approved official original',
                library_sha256=expected,raw_points=len(samples_out),medians=len(medians),
                normalization='official median time / each single time; center = official median / version median',
                y_range=[.5,ymax],outputs=outputs)
    (args.out/'plot-summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    files=[n for item in outputs for n in item['files']]+['raw-samples.csv','medians.csv','plot-summary.json']
    with zipfile.ZipFile(args.out/'EXP131-official-full-three-types.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for n in files:z.write(args.out/n,arcname=n)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
