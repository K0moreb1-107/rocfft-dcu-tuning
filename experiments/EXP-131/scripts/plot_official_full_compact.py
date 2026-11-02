"""Render the completed official comparison with a larger main distribution."""
import argparse
import csv
import hashlib
import json
import os
import zipfile
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--font', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(args.out / '.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    font_manager.fontManager.addfont(str(args.font))
    font = font_manager.FontProperties(fname=str(args.font)).get_name()
    plt.rcParams.update({'font.family': font, 'font.size': 11,
                         'svg.fonttype': 'path', 'pdf.fonttype': 42,
                         'axes.edgecolor': '#c8cfd8', 'text.color': '#203247',
                         'axes.labelcolor': '#26384b', 'xtick.color': '#56677b',
                         'ytick.color': '#56677b', 'savefig.facecolor': 'white'})
    original = json.loads((args.data / 'plot-summary.json').read_text())
    assert original['complete'] and original['measurement_job'] == '1012931'
    raw = read_csv(args.data / 'raw-samples.csv')
    medians = read_csv(args.data / 'medians.csv')
    assert len(raw) == 34920 and len(medians) == 1164
    colors = {'official': '#f49a52', 'candidate': '#509df0'}
    dark = {'official': '#be651e', 'candidate': '#1669bd'}
    legend = [Line2D([0], [0], marker='o', linestyle='none', color=colors[arm],
                     markersize=8, label=label)
              for arm, label in [('official', '官方基线'), ('candidate', '当前版本')]]
    outputs = []
    for func in ['z2d_1d', 'd2z_1d', 'z2z_1d']:
        points = [r for r in raw if r['func'] == func and float(r['speedup']) >= .5]
        centers = [r for r in medians if r['func'] == func]
        assert len({int(r['N']) for r in centers}) == 194
        broken = max(float(r['speedup']) for r in points) > 2.2
        if broken:
            assert not any(2.2 < float(r['speedup']) < 3.3 for r in points)
            assert not any(float(r['iqr_low']) < 3.3 and float(r['iqr_high']) > 2.2
                           for r in centers)
            fig, (upper, lower) = plt.subplots(2, 1, sharex=True, figsize=(13.2, 7.2),
                                              gridspec_kw={'height_ratios': [1, 3.7]})
            fig.subplots_adjust(left=.09, right=.985, top=.88, bottom=.13, hspace=.075)
            upper.set_ylim(3.3, 5.2)
            lower.set_ylim(.5, 2.2)
            upper.set_yticks([3.5, 4, 4.5, 5])
            upper.spines['bottom'].set_visible(False)
            lower.spines['top'].set_visible(False)
            upper.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
            for ax, y in [(upper, 0), (lower, 1)]:
                for x in [0, 1]:
                    ax.plot([x-.004, x+.004], [y-.012, y+.012],
                            transform=ax.transAxes, color='#56677b', lw=1.1, clip_on=False)
            axes = [upper, lower]
            fig.text(.023, .5, '加速比', rotation=90, va='center', fontsize=14)
        else:
            fig, lower = plt.subplots(figsize=(13.2, 6.2))
            fig.subplots_adjust(left=.09, right=.985, top=.86, bottom=.14)
            lower.set_ylim(.5, 2.2)
            lower.set_ylabel('加速比', fontsize=14, labelpad=12)
            axes = [lower]
        fig.suptitle('当前版本相对官方基线加速比' + func.replace('_1d', ''),
                     fontsize=20, fontweight='semibold', y=.965)
        axes[0].legend(handles=legend, loc='upper right', ncol=2, fontsize=13,
                       frameon=True, facecolor='white', edgecolor='#d8dfe8')
        lower.set_yticks([.5, .75, 1, 1.25, 1.5, 1.75, 2])
        lower.set_xlabel('FFT点数 N', fontsize=14, labelpad=12)
        lower.axhline(1, color='#6b7b8e', linestyle=(0, (5, 4)), lw=1.05, zorder=1)
        for ax in axes:
            ax.set_xscale('log', base=2)
            ax.set_xlim(65536*.985, 2725888*1.03)
            ax.xaxis.set_major_locator(FixedLocator([2**k for k in range(16, 22)]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f'{int(x):,}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, p: f'{y:.2f}×'))
            ax.grid(axis='y', color='#e5ebf2', lw=.8)
            ax.grid(axis='x', which='major', color='#edf1f5', lw=.65)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
            for arm in ['official', 'candidate']:
                pts = [r for r in points if r['arm'] == arm]
                mids = [r for r in centers if r['arm'] == arm]
                ax.scatter([float(r['display_N']) for r in pts],
                           [float(r['speedup']) for r in pts], s=8,
                           c=colors[arm], alpha=.45, linewidths=0, zorder=2)
                ax.vlines([float(r['display_N']) for r in mids],
                          [float(r['iqr_low']) for r in mids],
                          [float(r['iqr_high']) for r in mids],
                          colors=dark[arm], lw=.85, alpha=.62, zorder=3)
                for r in mids:
                    if ax.get_ylim()[0] <= float(r['speedup']) <= ax.get_ylim()[1]:
                        ax.scatter(float(r['display_N']), float(r['speedup']), s=29, marker='D',
                                   facecolors='white' if r['unclear'] == 'True' else dark[arm],
                                   edgecolors=dark[arm], linewidths=1.15, zorder=5)
        name = 'EXP131-official-full-' + func.replace('_1d', '')
        for ext in ['.png', '.svg', '.pdf']:
            fig.savefig(args.out / (name+ext), dpi=200)
        plt.close(fig)
        outputs.append({'func': func, 'shown_raw_points': len(points), 'broken_axis': broken,
                        'y_ranges': [[.5, 2.2], [3.3, 5.2]] if broken else [[.5, 2.2]],
                        'files': [name+ext for ext in ['.png', '.svg', '.pdf']]})
    receipt = {'complete': True, 'measurement_job': '1012931',
               'raw_values_unchanged': True,
               'hidden_below_0p5': len(raw)-sum(item['shown_raw_points'] for item in outputs),
               'break_contains_no_points_or_IQR': True, 'outputs': outputs,
               'source_sha256': {name: hashlib.sha256((args.data/name).read_bytes()).hexdigest()
                                 for name in ['raw-samples.csv', 'medians.csv', 'plot-summary.json']}}
    (args.out / 'compact-rendering.json').write_text(json.dumps(receipt, indent=2)+'\n')
    with zipfile.ZipFile(args.out/'EXP131-official-full-compact-three-types.zip', 'w',
                         compression=zipfile.ZIP_DEFLATED) as archive:
        for item in outputs:
            for name in item['files']:
                archive.write(args.out/name, arcname=name)
        archive.write(args.out/'compact-rendering.json', arcname='compact-rendering.json')
        for name in ['raw-samples.csv', 'medians.csv', 'plot-summary.json']:
            archive.write(args.data/name, arcname=name)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
