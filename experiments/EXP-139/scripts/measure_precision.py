"""Supplemental bounded-input FP16/FP32 latency; gated on validated EXP139."""
import os
import statistics
import subprocess
from precision_study import args_parser, arguments, checked, mgr, read, save, setup
from tools.workspace_manager import revalidate


def quartile(values, fraction):
    ordered = sorted(values)
    pos = (len(ordered)-1)*fraction
    i = int(pos)
    return ordered[i] + (pos-i)*(ordered[min(i+1,len(ordered)-1)]-ordered[i])


def main():
    args = args_parser(False)
    cfg = read(args.config)
    settings = cfg['precision_study']
    spec = settings['acceptance']
    mgr.require(cfg['resources']['dependency'] == 'afterok:'+spec['validation_job_id'],
                'successful validation dependency required')
    prerequisite = revalidate.prerequisite(cfg, spec)
    acceptance = revalidate.verify_acceptance(prerequisite['paths'], prerequisite['built'],
        prerequisite['command'], prerequisite['filename'], prerequisite['job_id'])
    mgr.require(all(cfg['arms']['candidate'][k] == acceptance[k] for k in ('source_commit','library_sha256')),
                'validation belongs to a different candidate')
    arms = ('baseline','previous','candidate')
    setups = {arm:setup(settings,cfg['arms'][arm],args.cache) for arm in arms}
    probe, _, gpu, matrix = setups['candidate']
    mgr.require(all(entry[2] == gpu for entry in setups.values()), 'arms see different devices')
    cases = [case for case in matrix['validation'] if case['precision'] in ('fp16','fp32')]
    record = dict(complete=False, formal=False, protocol='bounded-real-native-events-10-30-v1',
                  gpu=gpu, job=os.environ['SLURM_JOB_ID'], acceptance=acceptance,
                  arms={key:{k:cfg['arms'][key][k] for k in ('source_commit','library_sha256')} for key in arms},
                  results=[], failures=[])
    out = args.run/'precision-performance.json'
    for i, case in enumerate(cases):
        order = list(arms if i%2 == 0 else reversed(arms))
        group = dict(case=case, order=order, arms={})
        for arm in order:
            label=f'{i:02d}-{case["N"]}-{case["precision"]}-{case["direction"]}-{arm}'
            raw = args.run/(label+'.json')
            env = dict(setups[arm][1], PRECISION_RESULT=str(raw))
            try:
                with (args.run/(label+'.log')).open('xb') as log:
                    subprocess.run(arguments(probe, case, 'time'), env=env, cwd=args.run,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                result = read(raw)
                samples = result['samples_us']
                mgr.require(result['pass'] and len(samples) == 30 and all(0 < v < float('inf') for v in samples),
                            'invalid bounded-input timing')
                group['arms'][arm] = dict(raw=raw.name,median_us=statistics.median(samples),
                                          q1_us=quartile(samples,.25),q3_us=quartile(samples,.75))
            except Exception as error:
                record['failures'].append(dict(case=case,arm=arm,error=str(error),
                                               returncode=getattr(error,'returncode',1)))
        if set(group['arms']) == set(arms):
            target = group['arms']['candidate']
            for arm in ('baseline','previous'):
                ref = group['arms'][arm]
                group['speedup_'+arm] = ref['median_us']/target['median_us']
                group['iqr_overlap_'+arm] = max(ref['q1_us'],target['q1_us']) <= min(ref['q3_us'],target['q3_us'])
        record['results'].append(group)
        save(out,record)
    mgr.require(not record['failures'],str(record['failures']))
    record['complete'] = True
    save(out,record)


if __name__ == '__main__':
    main()
