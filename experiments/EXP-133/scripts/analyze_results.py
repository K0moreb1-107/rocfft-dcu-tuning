"""Audit EXP133 evidence and produce a portable interactive performance report."""
from pathlib import Path
import csv
import datetime
import hashlib
import json
import math
import statistics
import tarfile

import numpy as np
import plotly
from plotly.offline import get_plotlyjs

ROOT = Path('/public/home/zhangkewei/zr')
EXP = ROOT/'experiments/EXP-133'
RUN = EXP/'runs/EXP-133-trtrt-real-performance-20261103'
VAL = EXP/'runs/EXP-133-trtrt-real-validate-20261103'
OUT = EXP/'records/results-1027963'
PREV = '74f988849848568abf2f335d1e48217e1e7371edb037b9f01d30fa9ff23de8d2'
CURR = 'f9873ad7b0299cfe4df28f01ecbb56dd64329ca26de4e55e0847345741826723'
CLASSES = {'TRTRT-TR0-RT0': '首尾独立', 'TRTRT-TR0-RT1': '仅末合并（RT）',
           'TRTRT-TR1-RT0': '仅首合并（TR）', 'TRTRT-TR1-RT1': '首末合并',
           'TRTRT-recursive-R1': '首段递归'}


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def check_numeric(row):
    need(row['check'] == 'PASS', 'numerical check failed')
    values = [float(row[k]) for k in ['err_a', 'err_b'] if float(row[k]) != -1]
    need(values and all(math.isfinite(x) and 0 <= x < 1e-9 for x in values),
         'numeric value exceeds strict threshold')
    return max(values)


def audit():
    OUT.mkdir(parents=True, exist_ok=True)
    config = load(RUN/'submit-manifest.json')
    vconfig = load(VAL/'submit-manifest.json')
    provenance, summary, processes, plan = [load(RUN/x) for x in
        ['provenance.json', 'summary.json', 'processes.json', 'plan.json']]
    validation, accepted = [load(VAL/x) for x in ['trtrt-real-validation.json', 'post-build-validation.json']]
    need(validation['complete'] and accepted['complete'] and not validation['failures'], 'validation incomplete')
    need(sha(VAL/'trtrt-real-validation.json') == accepted['evidence_sha256'], 'validation evidence checksum differs')
    need(provenance['complete'] and summary['processes'] == len(processes) == 100, 'measurement incomplete')
    need(provenance['policy'] == summary['policy'] == 'FFT-event-cufft261012-single-v3', 'wrong protocol')
    need(provenance['event_iterations'] == summary['events_per_arm'] == 30, 'wrong event count')
    need(provenance['timing_warmups'] == summary['timing_warmups'] == 10, 'wrong warmup count')
    need(provenance['source_sha256'] == 'b28fe276cf55c917c621820da9d0686289936434edbbb8bb25c40f89d28af771', 'wrong timer source')
    need(provenance['source_files_sha256']['rocfft_measurement_support_v3.h'] == '1c6bad63705e794472606ae9a106c60878d4fcf69112af9fbe5dd51be28499d6', 'wrong timer support')
    need(provenance['host'] == 'a01r4n08' and provenance['gpu']['count'] == 1, 'wrong device allocation')
    need(provenance['measurement_gpu'] == provenance['step_gpu'] == '0' or
         provenance['measurement_gpu'] == provenance['step_gpu'] == 0, 'wrong selected card')
    need('--exclusive' in load(RUN/'submission-command.json'), 'measurement was not node exclusive')
    need(accepted['library_sha256'] == validation['library_sha256'] == CURR, 'candidate identity differs')
    need(validation['reference_library_sha256'] == PREV, 'reference validation identity differs')
    need(validation['gpu'] == provenance['gpu'], 'validation and timing device differs')
    for arm, expected in [('previous', PREV), ('candidate', CURR)]:
        identity = provenance['arms'][arm]
        need(identity['library_sha256'] == expected, 'wrong arm identity')
        need(sha(ROOT/identity['install']/'lib/librocfft.so.0.1') == expected, 'installed library bytes differ')
    expected = {(c['N'], c['func']) for c in config['cases']}
    vexpected = {(c['N'], c['func']) for c in vconfig['validation']['cases']}
    need(expected == vexpected and len(expected) == 50, 'registered case set differs')
    classes = {c['N']: c['structure'] for c in vconfig['validation']['cases']}
    geometry = {}
    for item in validation['dispatch']:
        if item['mode'] != 'trtrt':
            continue
        key = (item['N'], item['func'])
        need(item['geometry'] == item['reference_geometry'], 'native FFT geometry or tuning changed')
        need(len(item['role_source_sha256']) == 3, 'missing dispatched role source')
        need(all(k in item['actual_names'] for k in item['role_source_sha256']), 'captured source not actually dispatched')
        need(item['geometry']['L']*item['geometry']['R']*2 == item['N'], 'wrong geometric product')
        geometry[key] = item['geometry']
    need(set(geometry) == expected, 'missing actual fused case')
    max_validation_error = max(check_numeric(n['check']) for n in validation['numerical'])
    need(len(validation['numerical']) == len(validation['dispatch']) == 53, 'validation coverage incomplete')
    schedule = plan['schedule']
    need(len(schedule) == 100 and plan['processes_per_case_arm'] == 1, 'wrong schedule')
    by_case = {}
    evidence = {}
    max_measurement_error = 0
    last_end = None
    for index, process in enumerate(processes):
        need(process['index'] == index and all(process[k] == schedule[index][k]
             for k in ['N', 'func', 'arm', 'round', 'slot']), 'actual process schedule differs')
        need(process['returncode'] == 0 and process['gpu'] == provenance['gpu'], 'process or device failed')
        need(process['host'] == provenance['host'] and str(process['job_id']) == '1027963', 'different allocation')
        need(process['library_sha256'] == (PREV if process['arm'] == 'previous' else CURR), 'wrong process library')
        begin = datetime.datetime.fromisoformat(process['start'])
        end = datetime.datetime.fromisoformat(process['end'])
        need(begin < end and (last_end is None or last_end <= begin), 'process windows overlap or reorder')
        last_end = end
        for name in ['csv', 'samples', 'correctness', 'stdout', 'stderr']:
            path = RUN/process[name]
            need(path.is_file() and sha(path) == process[name+'_sha256'], 'raw file checksum differs: '+str(path))
            evidence[str(path.relative_to(ROOT))] = process[name+'_sha256']
        fields, original = csv_rows(RUN/process['csv'])
        need(len(fields) == 39 and len(original) == 1, 'original 39-column row missing')
        original = original[0]
        need(int(original['warmup_times']) == 10 and int(original['test_times']) == 30 and int(original['is_warmup']) == 1, 'wrong raw 10/30 settings')
        _, raw = csv_rows(RUN/process['samples'])
        need(len(raw) == 30 and [int(x['sample_index']) for x in raw] == list(range(1, 31)), 'missing or reordered raw samples')
        samples = [float(x['elapsed_ms']) for x in raw]
        need(all(math.isfinite(x) and x > 0 for x in samples), 'invalid duration')
        need(all(int(x['N']) == process['N'] and x['func'] == process['func'] and int(x['batch']) == 1 for x in raw), 'wrong sample case')
        need(all(abs(float(original[f'time_{i+1}_ms'])-x) <= 5.01e-7 for i,x in enumerate(samples)), 'original rounded samples and raw samples differ')
        _, checks = csv_rows(RUN/process['correctness'])
        need(len(checks) == 1 and int(checks[0]['N']) == process['N'] and checks[0]['func'] == process['func'] and int(checks[0]['batch']) == 1, 'wrong correctness row')
        max_measurement_error = max(max_measurement_error, check_numeric(checks[0]))
        key = (process['N'], process['func'])
        by_case.setdefault(key, {})[process['arm']] = dict(samples_ms=samples, index=index,
            median_ms=statistics.median(samples), p25_ms=float(np.quantile(samples,.25)),
            p75_ms=float(np.quantile(samples,.75)),
            first10_median_ms=statistics.median(samples[:10]),
            last10_median_ms=statistics.median(samples[-10:]),
            process_start=process['start'], process_end=process['end'], check=checks[0],
            sample_file=process['samples'], csv_file=process['csv'], check_file=process['correctness'])
    need(set(by_case) == expected, 'missing case')
    rows = []
    existing = {(x['N'], x['func']): x for x in summary['rows']}
    need(set(existing) == expected, 'summary set differs')
    for key in [(c['N'],c['func']) for c in config['cases']]:
        arms = by_case[key]
        need(set(arms) == {'previous','candidate'}, 'missing version')
        previous, candidate = arms['previous'], arms['candidate']
        need(abs(previous['index'] - candidate['index']) == 1, 'versions are not adjacent')
        pair_index = min(previous['index'],candidate['index'])//2
        need((previous['index'] < candidate['index']) == (pair_index % 2 == 0), 'version order not alternating')
        for arm, data in arms.items():
            for metric in ['median_ms','p25_ms','p75_ms']:
                need(math.isclose(data[metric],existing[key][arm+'_'+metric], rel_tol=1e-12,abs_tol=1e-15), 'independent statistic differs')
            data['drift_percent'] = (data['last10_median_ms']/data['first10_median_ms']-1)*100
        ratio = previous['median_ms']/candidate['median_ms']
        need(math.isclose(ratio,existing[key]['speedup_previous_median'],rel_tol=1e-12), 'ratio differs')
        overlap = max(previous['p25_ms'],candidate['p25_ms']) <= min(previous['p75_ms'],candidate['p75_ms'])
        drift = max(abs(x['drift_percent']) for x in arms.values()) >= 5
        status = '差异不明确' if overlap or drift else ('当前更快' if ratio > 1 else '当前更慢')
        rows.append(dict(N=key[0],func=key[1],direction=key[1].split('_')[0],
            structure=classes[key[0]],class_label=CLASSES[classes[key[0]]],geometry=geometry[key],
            previous=previous,candidate=candidate,speedup=ratio,
            improvement_percent=(1-1/ratio)*100,iqr_overlap=overlap,drift_flag=drift,status=status,
            ambiguity_reason='；'.join((["中间50%区间重叠"] if overlap else [])+(["前后十次中位数变化≥5%"] if drift else [])),
            a100_median_ms=existing[key].get('a100_median_ms'),
            a100_performance_percent=existing[key].get('a100_performance_median_percent')))
    grouped=[]
    for direction in ['z2d','d2z']:
        for code,label in CLASSES.items():
            selected=[x for x in rows if x['direction']==direction and x['structure']==code]
            need(len(selected)==5,'class not covered by five N')
            grouped.append(dict(direction=direction,structure=code,class_label=label,count=len(selected),
                median_of_size_speedups=statistics.median(x['speedup'] for x in selected),
                min_speedup=min(x['speedup'] for x in selected), max_speedup=max(x['speedup'] for x in selected),
                clear_faster=sum(x['status']=='当前更快' for x in selected),
                clear_slower=sum(x['status']=='当前更慢' for x in selected),
                unclear=sum(x['status']=='差异不明确' for x in selected)))
    for path in [RUN/'provenance.json',RUN/'plan.json',RUN/'summary.json',RUN/'processes.json',RUN/'submit-manifest.json',
                 VAL/'trtrt-real-validation.json',VAL/'post-build-validation.json',VAL/'submit-manifest.json',
                 EXP/'records/tasks-20261103/submission.json',EXP/'records/tasks-20261103/performance-scope.json']:
        evidence[str(path.relative_to(ROOT))]=sha(path)
    report=dict(complete=True,job_id='1027963',policy=provenance['policy'],gpu=provenance['gpu'],host=provenance['host'],
        processes=100,formal_samples=3000,validation_combinations=53,actual_fused_combinations=50,
        max_validation_error=max_validation_error,max_measurement_error=max_measurement_error,
        native_fft_geometry_and_tuning_equal=True,raw_39_columns_verified=True,all_raw_hashes_verified=True,
        same_exclusive_device_and_adjacent_alternation_verified=True,removed_samples=0,
        candidate_library_sha256=CURR,previous_library_sha256=PREV,
        drift_definition='(last 10 sample median / first 10 sample median - 1)*100; flag if absolute value >=5%; descriptive heuristic, not a significance test.',
        difference_definition='Difference unclear when IQRs overlap or drift flag holds; otherwise compare median position. This is descriptive range separation, not a confidence interval.',
        groups=grouped,rows=rows)
    dump(OUT/'审计与分析.json',report)
    dump(OUT/'证据索引.json',dict(files=evidence,server_root=str(ROOT),run=str(RUN),validation_run=str(VAL)))
    fields=['N','direction','class_label','L','R','previous_median_us','candidate_median_us','speedup','improvement_percent','status',
            'previous_p25_us','previous_p75_us','candidate_p25_us','candidate_p75_us','previous_drift_percent','candidate_drift_percent']
    with (OUT/'全部尺寸中位数.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in rows:
            x={k:row[k] for k in ['N','direction','class_label','speedup','improvement_percent','status']}
            x.update(L=row['geometry']['L'],R=row['geometry']['R'])
            for arm in ['previous','candidate']:
                for name in ['median','p25','p75']:x[arm+'_'+name+'_us']=row[arm][name+'_ms']*1000
                x[arm+'_drift_percent']=row[arm]['drift_percent']
            writer.writerow(x)
    write_markdown(report)
    write_html(report)
    files=[x for x in OUT.iterdir() if x.is_file()]
    raw=[RUN/p[key] for p in processes for key in ['samples','csv','correctness','stdout','stderr']]
    metadata=[RUN/x for x in ['summary.json','provenance.json','processes.json','plan.json','submit-manifest.json']]
    metadata += [VAL/x for x in ['trtrt-real-validation.json','post-build-validation.json']]
    bundle=EXP/'artifacts/EXP133-results-1027963.tar.gz'
    with tarfile.open(bundle,'w:gz') as archive:
        for path in files:archive.add(path,arcname=path.name)
        for path in raw+metadata:archive.add(path,arcname='原始证据/'+str(path.relative_to(EXP)))
    print(json.dumps(dict(complete=True,groups=grouped,worst=min(rows,key=lambda x:x['speedup'])['N'],
        report=str(OUT),bundle=str(bundle),bundle_bytes=bundle.stat().st_size,
        directions={d:dict(median_speedup=statistics.median(x['speedup'] for x in rows if x['direction']==d),
            faster=sum(x['speedup']>1 for x in rows if x['direction']==d),
            clear_faster=sum(x['status']=='当前更快' for x in rows if x['direction']==d),
            clear_slower=sum(x['status']=='当前更慢' for x in rows if x['direction']==d),
            unclear=sum(x['status']=='差异不明确' for x in rows if x['direction']==d)) for d in ['z2d','d2z']}),ensure_ascii=False,indent=2))


def write_markdown(report):
    rows=report['rows']
    lines=['# EXP133：TRTRT 前后处理融合结果','',
        '构建 1027884、验证 1027958、性能 1027963 均成功。53 个数值／路径验证组合通过，50 个实际 TRTRT 融合组合的原复数分解与调优均与 EXP132 一致。',
        '',f"性能位于 {report['host']} 的同一张独占 gfx936；100 个进程、3000 个未剔除正式样本、每版每组合 10 次预热／30 次计时。对照为 EXP132，不是官方基线。",'',
        '加速比＝EXP132 样本中位数／EXP133 样本中位数。表中的“组内中位数”是五个尺寸加速比的中位数，不是耗时均值之比。','',
        '|方向|结构|组内中位数|范围|当前更快／更慢／差异不明确|','|---|---|---:|---:|---:|']
    for g in report['groups']:
        lines.append(f"|{g['direction']}|{g['class_label']}|{g['median_of_size_speedups']:.4f}×|{g['min_speedup']:.4f}～{g['max_speedup']:.4f}×|{g['clear_faster']}／{g['clear_slower']}／{g['unclear']}|")
    lines += ['', '## 主要结果', '',
        'z2d 的 25 个尺寸中，24 项中位数更快；尺寸加速比中位数为 1.057279×。d2z 有 19 项中位数更快；尺寸加速比中位数为 1.085809×。按下述区间与漂移规则，分别有 11 项、9 项呈现范围分离且未触发漂移提示。',
        '', '首段递归类的收益最一致：双向各五项均为范围分离且未触发漂移提示；z2d 为 1.040924～1.109219×，d2z 为 1.098425～1.154616×。仅末合并类收益较弱，双向各四项差异不明确；组内加速比中位数分别为 1.015495×、0.996622×。',
        '', '共有七项中位数变慢，包含 z2d 一项、d2z 六项。最慢为 135252 点 d2z，0.862007×；其 EXP132 前后十次中位数变化为 -7.003890%，触发漂移提示。这不抹去本次中位数变慢的事实，但本批数据不能把全部差额直接归因于固定硬件开销。全部七项都触发区间重叠或漂移提示，报告保留原始点和完整比值。']
    lines += ['', '## 逐项差异', '', '|N|方向|结构|EXP132 微秒|EXP133 微秒|加速比|分布判断|', '|---:|---|---|---:|---:|---:|---|']
    for x in sorted(rows,key=lambda x:x['speedup']):
        lines.append(f"|{x['N']}|{x['direction']}|{x['class_label']}|{x['previous']['median_ms']*1000:.6f}|{x['candidate']['median_ms']*1000:.6f}|{x['speedup']:.6f}×|{x['status']}|")
    lines += ['', '## 判断依据与范围','',
        '中间 50% 区间重叠，或任一版本前十次与后十次的中位数变化达到 5%，均标“差异不明确”。5% 是用于提示漂移的描述阈值；区间分离不代表统计显著性检验。完整散点与顺序图保留每个慢点。',
        '', '当前数据证明本轮紧凑 TRTRT 融合流水相对 EXP132 的端到端差异；两版保留同一复数计划，因此这些差异不来自改走 CC 分解。收益包含前后处理、相位、重排、访存及同步的合计变化。未采集本轮内核计数器，不能从总耗时单独断言某项硬件开销是退化根因。',
        '', f"数值检查最大误差：验证 {report['max_validation_error']:.17g}；正式计时程序独立校验 {report['max_measurement_error']:.17g}。全部严格小于 1e-9。",'',
        'HTML 嵌入全部 3000 点及绘图库，离线打开即可交互。原始 39 列、未舍入样本、正确性表、进程记录与校验值索引一并保存。没有精确匹配的 A100 时间留空。', '',
        '未晋升稳定版。性能变慢按结果保留，本轮不自动增加新优化。', '',
        '浏览器视觉验收未执行：浏览器安全策略阻止 file: 协议预览。报告的数据审计和离线脚本逻辑检查通过；没有绕过该限制。']
    (OUT/'结果分析.md').write_text('\n'.join(lines)+'\n')


def write_html(report):
    template = Path(__file__).with_name('performance_report.html').read_text()
    text=template.replace('__PLOTLY__',get_plotlyjs()).replace('__DATA__',json.dumps(report,ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    (OUT/'交互性能报告.html').write_text(text)
    dump(OUT/'报告生成记录.json',dict(script=str(Path(__file__)),script_sha256=sha(Path(__file__)),
        template_sha256=sha(Path(__file__).with_name('performance_report.html')),plotly_version=plotly.__version__,
        self_contained=True,external_network_requests=0,html_sha256=sha(OUT/'交互性能报告.html')))


if __name__ == '__main__':
    audit()
