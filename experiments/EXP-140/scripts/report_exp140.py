"""Collect frozen v3 results, actual SBRR call evidence, and scatter plots."""

from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import statistics
import zipfile

from register_study import RECORD, ROOT, digest, read, run_name, run_path, save


FORMS = ('z2z_1d', 'd2z_1d', 'z2d_1d')
FONT = ROOT/'experiments/EXP-131/records/official-full-20261101/fonts/SimHei.ttf'


def key(case):
    return int(case['N']), case['func']


def write_table(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(path, rows):
    os.environ['MPLCONFIGDIR'] = str(path/'.matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter

    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(FONT)).get_name(),
                         'font.size': 11, 'svg.fonttype': 'path', 'pdf.fonttype': 42})
    both = [('speedup_previous_median', '相对 EXP139', '#247f9f', 'o'),
            ('speedup_official_median', '相对官方 rocFFT', '#cb6541', '^')]
    xmin, xmax = min(r['N'] for r in rows), max(r['N'] for r in rows)
    all_ratios = [r[field] for r in rows for field, _, _, _ in both] + [1.0]
    min_ratio, max_ratio = min(all_ratios), max(all_ratios)
    ticks = [int(n) for n in (125000, 250000, 500000, 1000000, 2000000, 4000000, 8000000, 16000000)
             if xmin * .94 <= n <= xmax * 1.08]
    ratio_ticks = [2.0 ** n for n in range(math.floor(math.log2(min_ratio)), math.ceil(math.log2(max_ratio)) + 1)
                   if min_ratio / 1.13 <= 2.0 ** n <= max_ratio * 1.13]
    if not ratio_ticks:
        ratio_ticks = [1.0]

    def scatter(ax, func):
        ax.set_xscale('log', base=2)
        ax.set_yscale('log', base=2)
        ax.set_xlim(xmin*.94, xmax*1.08)
        ax.set_ylim(min_ratio/1.13, max_ratio*1.13)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f'{int(n):,}'))
        ax.yaxis.set_major_locator(FixedLocator(ratio_ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda n, _: f'{n:g}×'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axhline(1, color='#66788a', lw=.9, dashes=(4, 3))
        ax.grid(color='#e6ebf0', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('父 FFT 长度 N')
        subset = [r for r in rows if r['func'] == func]
        for field, label, color, marker in both:
            ax.scatter([r['N'] for r in subset], [r[field] for r in subset], color=color, marker=marker,
                       alpha=.76, s=24, linewidth=.4, edgecolors='white', label=label)
        ax.set_title(func.partition('_')[0])

    def save_fig(fig, name):
        files = []
        for suffix in ('png', 'svg', 'pdf'):
            file = path/f'{name}.{suffix}'
            fig.savefig(file, dpi=220)
            files.append(file)
        plt.close(fig)
        return files

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), layout='constrained', sharex=True, sharey=True)
    for func, ax in zip(FORMS, axes):
        scatter(ax, func)
        ax.tick_params(axis='x', labelrotation=25)
    axes[0].set_ylabel('加速比')
    axes[0].legend(loc='best', framealpha=.95, fontsize=10)
    files = save_fig(fig, 'exp140-speedup')
    for func in FORMS:
        fig, ax = plt.subplots(figsize=(8.8, 4.9), layout='constrained')
        scatter(ax, func)
        ax.set_ylabel('加速比')
        ax.legend(loc='best', framealpha=.95)
        files += save_fig(fig, func.partition('_')[0])
    return files


def main():
    frozen = read(RECORD/'performance-matrix.json')
    receipt = read(RECORD/'submissions.json')
    selection = read(Path(frozen['source']['path']))
    assert selection['complete'] and frozen['source']['sha256'] == digest(Path(frozen['source']['path']))
    validate = read(run_path('validate')/'sbrr-validation.json')
    assert validate['complete'] and not validate['failures']
    before = {key(c):c for c in selection['cases']}
    after = {key(c):c for c in validate['cases']}
    assert set(before) == {key(c) for c in frozen['cases']} <= after.keys()
    rows = []
    source_files = []
    devices = {}
    sample_paths = []
    for stage, job in receipt['performance'].items():
        run = run_path(stage)
        proof = read(run/'provenance.json')
        data = read(run/'summary.json')
        arms = proof['arms']
        assert proof['complete'] and str(proof['job_id']) == job == str(data['job_id'])
        assert arms['candidate']['library_sha256'] == validate['library_sha256']
        assert arms['previous']['source_commit'] == selection['source_commit']
        assert set(arms) == {'official','previous','candidate'}
        devices[job] = data['gpu']
        processes = read(run/'processes.json')
        assert len(processes) == len(data['rows'])*3
        for process in processes:
            assert process['returncode'] == 0
            for filename in ('samples','correctness'):
                path = run/process[filename]
                assert digest(path) == process[filename+'_sha256']
                sample_paths.append((path, f'raw/{job}/{process[filename]}'))
        rows.extend(dict(row, job_id=job) for row in data['rows'])
        source_files.extend((run/f, f'batches/{job}/{f}') for f in ('comparison.csv','provenance.json','processes.json'))
    assert len(rows) == len(before) and {key(r) for r in rows} == before.keys()
    assert all(r['check'] == 'PASS' and r['events_per_arm'] == 30 for r in rows)
    rows.sort(key=key)
    proof_rows = []
    for a in selection['cases']:
        b = after[key(a)]
        manifest_before = [selection['catalogue'][sha] for sha in a['hits']]
        B = {validate['catalogue'][sha]['name']:validate['catalogue'][sha] for sha in b['objects']}
        for old in manifest_before:
            new = B[old['name']]
            assert old['sbrr_calls'] and not new['sbrr_calls']
            proof_rows.append(dict(N=a['N'], func=a['func'], kernel=old['name'], before_sha256=old['sha256'],
                after_sha256=new['sha256'], before_calls=len(old['sbrr_calls']), after_calls=len(new['sbrr_calls']),
                call_sites=';'.join(c['address']+'→'+c['target'] for c in old['sbrr_calls']),
                before_private_bytes=old['private_bytes'], after_private_bytes=new['private_bytes']))
    regressions = [r for r in rows if r['candidate_p25_ms'] > r['previous_p75_ms']]
    out = RECORD/'results'
    out.mkdir(exist_ok=True)
    all_data, evidence = out/'per-case.csv', out/'sbrr-calls.csv'
    write_table(all_data, rows)
    write_table(evidence, proof_rows)
    groups = {}
    for func in FORMS:
        group = [r for r in rows if r['func']==func]
        if group:
            ratios = [r['speedup_previous_median'] for r in group]
            groups[func] = dict(count=len(group), speedup_median=statistics.median(ratios), speedup_min=min(ratios),
                                speedup_max=max(ratios), faster=sum(v>1.0 for v in ratios),
                                separated_slower=sum(r['func']==func for r in regressions))
    summary = dict(submissions=receipt, source_before=selection['source_commit'], source_after=validate['source_commit'],
                   numerical_validated=len(validate['cases']), extra_validated=len(validate['extras']),
                   unique_parents=len({r['N'] for r in rows}), directional_cases=len(rows), devices=devices,
                   performance_by_type=groups, speedup_previous_median=statistics.median(r['speedup_previous_median'] for r in rows),
                   speedup_official_median=statistics.median(r['speedup_official_median'] for r in rows),
                   direction_counts=dict(Counter(r['func'] for r in rows)),
                   separated_slower=[(r['N'],r['func'],r['speedup_previous_median']) for r in regressions],
                   strongest=[{k:r[k] for k in ('N','func','speedup_previous_median','previous_median_ms','candidate_median_ms')}
                              for r in sorted(rows, key=lambda r:-r['speedup_previous_median'])[:5]])
    save(out/'summary.json', summary)
    figure_files = make_plots(out, rows)
    archive = out/'EXP140-SBRR-inline.zip'
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as package:
        for f in [all_data, evidence, out/'summary.json', *figure_files, RECORD/'performance-matrix.json']:
            package.write(f, f.name)
        for path, target in [*source_files, *sample_paths]:
            package.write(path, target)
    print(json.dumps(summary, ensure_ascii=False))
    print(archive, archive.stat().st_size, digest(archive))


if __name__ == '__main__':
    main()
