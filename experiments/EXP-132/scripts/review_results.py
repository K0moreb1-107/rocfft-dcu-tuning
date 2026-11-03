"""Audit EXP132 raw evidence and report version/official speedups without filtering."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path('/public/home/zhangkewei/zr')
sys.path.insert(0, str(ROOT/'tools/fft_measurement'))
import cufft261012_contract as contract

EXP = ROOT/'experiments/EXP-132'
RUN = EXP/'runs/EXP-132-register-exchange-performance-20261102'
VALIDATION = EXP/'runs/EXP-132-register-exchange-validate-20261102-r2'
OUT = EXP/'records/results-1019360'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlap(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def iqr(values):
    return [contract.percentile(values, .25), contract.percentile(values, .75)]


def drift(values):
    return not overlap(iqr(values[:10]), iqr(values[-10:]))


def aggregate(rows):
    result = dict(cases=len(rows))
    for arm in ('previous', 'official'):
        ratios = [r['speedup_'+arm+'_median'] for r in rows]
        result[arm] = dict(geomean=math.exp(statistics.mean(map(math.log, ratios))),
            median=statistics.median(ratios), faster=sum(x > 1 for x in ratios),
            equal=sum(x == 1 for x in ratios), slower=sum(x < 1 for x in ratios),
            IQR_overlap=sum(r[arm+'_IQR_overlap'] for r in rows),
            drift=sum(r[arm+'_pair_drift'] for r in rows),
            unclear=sum(r[arm+'_unclear'] for r in rows))
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, provenance, processes, plan = [read(RUN/name) for name in
        ('summary.json', 'provenance.json', 'processes.json', 'plan.json')]
    validation, acceptance = [read(VALIDATION/name) for name in
        ('register-exchange-validation.json', 'post-build-validation.json')]
    assert provenance['complete'] and validation['complete'] and acceptance['complete']
    assert not validation['failures'] and len(validation['numerical']) == len(validation['dispatch']) == 79
    assert sha(VALIDATION/'register-exchange-validation.json') == acceptance['evidence_sha256']
    assert sha(VALIDATION/'logs/post-build-validation.txt') == acceptance['log_sha256']
    assert len(processes) == summary['processes'] == plan['processes'] == 1959
    assert len(summary['rows']) == plan['cases'] == 653
    assert provenance['source_sha256'] == contract.SOURCE_SHA
    assert provenance['timing_warmups'] == 10 and provenance['event_iterations'] == 30
    assert validation['library_sha256'] == provenance['arms']['candidate']['library_sha256']
    failures, integrity, by_case = [], [], {}
    maximum_error, count_samples = 0., 0
    for process, scheduled in zip(processes, plan['schedule']):
        try:
            for field in ('index','N','func','round','slot','arm'):
                assert process[field] == scheduled[field], ('schedule', field)
            assert process['returncode'] == 0 and process['gpu'] == provenance['gpu']
            assert process['host'] == provenance['host'] and process['job_id'] == '1019360'
            assert process['library_sha256'] == provenance['arms'][process['arm']]['library_sha256']
            for field in ('csv','samples','correctness','stdout','stderr'):
                path = RUN/process[field]
                assert path.resolve().is_relative_to(RUN)
                actual = sha(path)
                assert actual == process[field+'_sha256'], ('hash', field)
                integrity.append(dict(path=process[field], sha256=actual))
            rows = contract.read_rows(RUN/process['csv'])
            assert len(rows) == 1
            check = contract.read_check(RUN/process['correctness'])
            values = contract.validate_process(rows[0], contract.read_samples(RUN/process['samples']),
                check, process['N'], process['func'], 30)
            assert check['check'] == 'PASS' and len(values) == 30
            maximum_error = max(maximum_error, float(check['err_a']), float(check['err_b']))
            count_samples += len(values)
            by_case.setdefault((process['N'],process['func']), {})[process['arm']] = values
        except Exception as error:
            failures.append(dict(index=process['index'], N=process['N'], func=process['func'],
                                 arm=process['arm'], error=repr(error)))
    assert not failures, failures
    assert count_samples == 58770 and len(by_case) == 653
    assert len(plan['schedule']) == len(processes)
    reviewed = []
    for row in summary['rows']:
        item = dict(row)
        values = by_case[(row['N'],row['func'])]
        assert set(values) == {'official','previous','candidate'}
        for arm, samples in values.items():
            assert row[arm+'_median_ms'] == statistics.median(samples), (row['N'], arm)
            assert [row[arm+'_p25_ms'],row[arm+'_p75_ms']] == iqr(samples)
            item[arm+'_drift'] = drift(samples)
            item[arm+'_first10_median_us'] = 1000*statistics.median(samples[:10])
            item[arm+'_last10_median_us'] = 1000*statistics.median(samples[-10:])
        for arm in ('official','previous'):
            ratio = statistics.median(values[arm])/statistics.median(values['candidate'])
            assert row['speedup_'+arm+'_median'] == ratio
            item[arm+'_IQR_overlap'] = overlap(iqr(values[arm]), iqr(values['candidate']))
            item[arm+'_pair_drift'] = item[arm+'_drift'] or item['candidate_drift']
            item[arm+'_unclear'] = item[arm+'_IQR_overlap'] or item[arm+'_pair_drift']
            item[arm+'_time_increase_percent'] = (1/ratio-1)*100
        reviewed.append(item)
    big = [r for r in reviewed if r['N'] >= 65536]
    small = [r for r in reviewed if r['N'] < 65536 and r['func'] == 'z2z_1d']
    real_small = [r for r in reviewed if r['N'] < 65536 and r['func'] != 'z2z_1d']
    row243_real = {77760,81648,93312,97200,101088,104976,108864,116640,118098,136080,163296,166698,497664}
    row243 = [r for r in big if (r['N'] in row243_real and r['func'] != 'z2z_1d')
              or (r['N'] in (81648,248832) and r['func'] == 'z2z_1d')]
    assert len(big) == 582 and len(small) == 65 and len(real_small) == 6 and len(row243) == 28
    groups = dict(all=aggregate(reviewed), original_big=aggregate(big),
                  new_ordinary=aggregate(small), small_real_boundary=aggregate(real_small),
                  known_SBRC243=aggregate(row243))
    for func in ('z2d_1d','d2z_1d','z2z_1d'):
        groups['big_'+func] = aggregate([r for r in big if r['func'] == func])
    slow = sorted([r for r in reviewed if r['previous_time_increase_percent'] > 5],
                  key=lambda r: -r['previous_time_increase_percent'])
    slow_small = sorted([r for r in small if r['speedup_previous_median'] < 1],
                        key=lambda r: r['speedup_previous_median'])
    validation_max = max(float(c['check'][key]) for c in validation['numerical'] for key in ('err_a','err_b'))
    boundaries = {(s['tiling'],s['N'],e['stage']) for case in validation['dispatch']
                  for s in case['source'] for e in s['exchanges']}
    assert len(boundaries) == 75
    result = dict(complete=True, validation_job='1019356', performance_job='1019360',
        validation_cases=79, covered_kernels=validation['covered_kernels'],
        actual_exchange_boundaries=len(boundaries),
        numerical_processes=1959, samples=count_samples, checked_file_hashes=len(integrity),
        max_validation_error=validation_max, max_measurement_error=maximum_error,
        all_raw_medians_and_quartiles_match_summary=True, gpu=provenance['gpu'],
        host=provenance['host'], arms=provenance['arms'], groups=groups,
        regressions_over_5_percent=slow, all_slower_new_ordinary=slow_small,
        validation_library_sha256=validation['library_sha256'], stable_promotion=False,
        new_GPU_tasks=False)
    (OUT/'result-review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    with (OUT/'case-review.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(reviewed[0]));writer.writeheader();writer.writerows(reviewed)
    with (OUT/'evidence-integrity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','sha256']);writer.writeheader();writer.writerows(integrity)
    lines=['# EXP132 结果检查：1019356／1019360','',
        '数值与实际路径验证79项全部通过，覆盖65个普通小核、SBRC-243和SBCC-1024，共67个优化配置、75个实际阶段边界。',
        f'验证最大误差 {validation_max:.6g}；正式性能1959个独立进程全部PASS，最大误差 {maximum_error:.6g}。',
        f'58770个原始样本齐全，{len(integrity)}个原始输出文件的校验值一致；中位数和四分位数全部与原始样本一致。','',
        '加速比为对照中位耗时／EXP132中位耗时。下表对逐用例加速比取几何平均；大尺寸和新增小尺寸分别统计。','',
        '| 范围 | 组合数 | 对EXP131 | 对官方EXP096 | 比EXP131更快／相同／更慢 |',
        '|---|---:|---:|---:|---:|']
    for label,key in [('原194个N：z2d','big_z2d_1d'),('原194个N：d2z','big_d2z_1d'),
                      ('原194个N：z2z','big_z2z_1d'),('新增普通小核','new_ordinary'),
                      ('小尺寸实数边界','small_real_boundary'),('已知SBRC-243命中组','known_SBRC243')]:
        g=groups[key];p=g['previous'];lines.append(f'| {label} | {g["cases"]} | {p["geomean"]:.6f}× | {g["official"]["geomean"]:.6f}× | {p["faster"]}／{p["equal"]}／{p["slower"]} |')
    lines += ['',f'原582个大尺寸组合对EXP131的几何平均为 {groups["original_big"]["previous"]["geomean"]:.6f}×，中位加速比为1。',
              '', '新增普通小核中位数变慢的全部用例：','',
              '| N | EXP131 μs | EXP132 μs | 耗时增加 | 中间50%区间重叠 | 首尾漂移 |',
              '|---:|---:|---:|---:|---|---|']
    for r in slow_small:
        lines.append(f'| {r["N"]} | {r["previous_median_ms"]*1000:.4f} | {r["candidate_median_ms"]*1000:.4f} | {r["previous_time_increase_percent"]:.2f}% | {r["previous_IQR_overlap"]} | {r["previous_pair_drift"]} |')
    lines += ['',f'全部653组合中，有{len(slow)}项对EXP131耗时增加超过5%；其中{sum(not r["previous_unclear"] for r in slow)}项本轮中间50%区间分离且未检测到首尾漂移。全部保留，没有剔除慢点。',
              '', '区间分离且未检测到漂移的两项回退：','',
              '| N | 类型 | EXP131 μs | EXP132 μs | 耗时增加 |',
              '|---:|---|---:|---:|---:|']
    for r in slow:
        if not r['previous_unclear']:
            lines.append(f'| {r["N"]} | {r["func"]} | {r["previous_median_ms"]*1000:.4f} | {r["candidate_median_ms"]*1000:.4f} | {r["previous_time_increase_percent"]:.2f}% |')
    lines += [
              '', '按相对EXP131耗时增加排序的前十项：','',
              '| N | 类型 | EXP131 μs | EXP132 μs | 耗时增加 | 区间重叠／漂移 |',
              '|---:|---|---:|---:|---:|---|']
    for r in slow[:10]:
        lines.append(f'| {r["N"]} | {r["func"]} | {r["previous_median_ms"]*1000:.4f} | {r["candidate_median_ms"]*1000:.4f} | {r["previous_time_increase_percent"]:.2f}% | {r["previous_IQR_overlap"]}／{r["previous_pair_drift"]} |')
    lines += ['', '区间重叠或首尾漂移均标为“差异不明确”。漂移检查比较前10次和后10次样本的中间50%区间；两区间分离即记为漂移。该标记不删除数据。',
              '', '结论：正确性和实际优化路径通过；新增普通小核整体有收益，原大尺寸整体变化很小。保留EXP132实验状态，记录回退项；本次未修改生产代码、未提交新GPU任务、未晋升稳定版。',
              '', f'设备：{provenance["host"]}，单张 {provenance["gpu"]["arch"]}，UUID {provenance["gpu"]["uuid"]}。']
    (OUT/'result-review.md').write_text('\n'.join(lines)+'\n')
    small_fields=['N','func','previous_median_ms','candidate_median_ms','speedup_previous_median',
                  'previous_time_increase_percent','previous_IQR_overlap','previous_pair_drift',
                  'previous_first10_median_us','previous_last10_median_us',
                  'candidate_first10_median_us','candidate_last10_median_us']
    print(json.dumps(dict(groups=groups,files=len(integrity),samples=count_samples,
        validation_max_error=validation_max,measurement_max_error=maximum_error,
        slower_small=[{k:r[k] for k in small_fields} for r in slow_small],
        slower_over5_count=len(slow),slower_over5_clear_count=sum(not r['previous_unclear'] for r in slow),
        slower_over5_clear=[{k:r[k] for k in small_fields} for r in slow if not r['previous_unclear']]),ensure_ascii=False))


if __name__ == '__main__':
    main()
