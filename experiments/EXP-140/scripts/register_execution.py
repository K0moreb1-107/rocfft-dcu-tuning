"""Submit EXP140's independent build, validation, and matched measurement batches."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

from register_study import (BASELINE, BRANCH, CONFIG_DIR, EXP, RECORD, REFERENCE_BIN, ROOT, SCRIPTS,
                            commit_inputs, digest, entry, git, measure_common, read, receipt,
                            run_name, run_path, save, submit)


BUILD_TEMPLATE = ROOT/'experiments/EXP-139/runs/EXP-139-cc-precision-build-20261119/submit-manifest.json'
PROBE = ROOT/'experiments/EXP-139/artifacts/preflight/gpu-probe/precision_gpu'
PILOT = run_path('pilot')/'sbrr-study/pilot.json'
SCREEN = run_path('screen')/'sbrr-study/selection.json'
PRODUCTION = (ROOT/'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/rtc_stockham_gen.cpp')
PRODUCTION_ENTRY = '        case PPT_NONE:\n'
CORE_LINE = '            device  = std::make_unique<Function>(kernel->generate_device_function());\n'


def verify_job(stage, evidence):
    raw = read(evidence)
    receipt_record = read(run_path(stage)/'diagnostic-validation.json')
    if not raw['complete'] or not receipt_record['complete'] or raw['job_id'] != receipt(stage):
        raise RuntimeError(f'Incomplete {stage}')
    if raw['source_commit'] != BASELINE:
        raise ValueError(f'Wrong diagnostic library for {stage}')
    return raw


def patch_and_build(execute):
    if (run_path('build')/'submission.json').is_file():
        print('existing build', receipt('build'), flush=True)
        return
    if git('branch', '--show-current') != BRANCH:
        raise ValueError('Expected EXP140 checked out')
    pilot = verify_job('pilot', PILOT)
    attrs = pilot['attributes']
    if not attrs or attrs[0] != 'core' or set(attrs) - {'core', 'load', 'store'}:
        raise ValueError(f'Unexpected pilot conclusion: {attrs}')
    before = git('show', 'eac978a2:'+str(PRODUCTION.relative_to(ROOT)))
    old = before+'\n'
    start = old.index(PRODUCTION_ENTRY)
    index = old.index(CORE_LINE, start) + len(CORE_LINE)
    if '        case PPT_SBRR:' not in old[index:index+200]:
        raise ValueError('Normal Stockham source layout differs from the planned patch')
    change = '            if(scheme == CS_KERNEL_STOCKHAM)\n'
    facilities = [symbol for kind, symbol in [('core','device'),('load','lds2reg'),('store','reg2lds')] if kind in attrs]
    if len(facilities) > 1:
        change += '            {\n'
    for symbol in facilities:
        change += f'                {symbol}->qualifier += " __forceinline__";\n'
    if len(facilities) > 1:
        change += '            }\n'
    patched = old[:index]+change+old[index:]
    if PRODUCTION.read_text() not in (old, patched):
        raise ValueError('Stockham worktree source has other changes')
    PRODUCTION.write_text(patched, encoding='utf-8')
    git('diff', '--check', 'eac978a2', '--', str(PRODUCTION.relative_to(ROOT)))
    record = RECORD/'implementation.json'
    save(record, dict(prior_commit=BASELINE, branch=BRANCH, pilot_job=pilot['job_id'],
                      pilot_sha256=digest(PILOT), attributes=attrs,
                      source_file=str(PRODUCTION), source_sha256=digest(PRODUCTION)))
    candidate = commit_inputs([PRODUCTION, record, *[SCRIPTS/f for f in (
        'register_execution.py', 'validate_inline.py', 'check_layout.cpp')]],
        'EXP140 force inline the ordinary SBRR device core')
    print('source commit', candidate, flush=True)
    cfg = read(BUILD_TEMPLATE)
    cfg.update(experiment='EXP-140', candidate_branch=BRANCH, run_id=run_name('build'),
               starting_experiment_commit=git('rev-parse', 'eac978a2'),
               acceptance='Build the normal Stockham RTC generator with the measured minimum inline attributes.')
    cfg['build'].update(build_id=run_name('build'), source_commit=candidate)
    submit('build', 'build', cfg, execute)


def get_build():
    record = run_path('build')/'build-provenance.json'
    if not record.is_file():
        return None
    build = read(record)
    return build if build['complete'] else None


def queue(execute):
    selection = verify_job('screen', SCREEN)
    pilot = verify_job('pilot', PILOT)
    if selection['failures']:
        raise ValueError('EXP139 screening has unresolved dispatch failures')
    cases = sorted((dict(N=row['N'], func=row['func']) for row in selection['cases']),
                   key=lambda row: (row['N'], row['func']))
    parents = {r['N'] for r in cases}
    if len(parents) != selection['unique_parents'] or len(parents) > 300:
        raise ValueError('Screening parent count differs from its evidence')
    if len(cases) != len({(r['N'],r['func']) for r in cases}) or not cases:
        raise ValueError('Screening cases are empty or contain duplicates')
    for row in selection['cases']:
        if not row['hits'] or any(not selection['catalogue'][key]['sbrr_calls'] for key in row['hits']):
            raise ValueError(f'Selected case has no resolved SBRR call: {row["N"]} {row["func"]}')
    frozen = RECORD/'performance-matrix.json'
    save(frozen, dict(screening_job=selection['job_id'], parent_count=len(parents),
                      directional_counts=dict(Counter(r['func'] for r in cases)),
                      source=entry(SCREEN), cases=cases))
    commit_inputs([frozen], 'EXP140 freeze actual-dispatch-qualified performance cases')
    previous = read(BUILD_TEMPLATE)['build']
    previous_library = read(ROOT/'experiments/EXP-139/runs'/previous['build_id']/'build-provenance.json')['arm']
    if previous_library['source_commit'] != BASELINE:
        raise ValueError('Wrong comparison library')
    building = run_path('build')/'submit-manifest.json'
    record_path = run_path('build')/'build-provenance.json'
    build = get_build()
    if not build:
        raise ValueError('Wait for the independently submitted build to complete')
    cfg = read(building)
    stage = 'validate'
    cfg.update(run_id=run_name(stage), resources=dict(partition='hx1hdnormal01', cpus=8,
               node_exclusive=True, exclude='a01r4n05', time_limit='02:00:00'),
               acceptance='Verify every selected numerical result and actual dispatch before measuring.',
               existing_build_validation=dict(build_record=str(record_path), evidence_record='sbrr-validation.json'),
               sbrr_validation=dict(binary=entry(REFERENCE_BIN/'fft_test_1d'), identity=entry(REFERENCE_BIN/'device_identity'),
                  selection=entry(SCREEN), pilot=entry(PILOT), precision_binary=entry(PROBE),
                  layout_source=entry(SCRIPTS/'check_layout.cpp')),
               post_build_validation=dict(script=str(SCRIPTS/'validate_inline.py'), sha256=digest(SCRIPTS/'validate_inline.py'),
                    inputs=[entry(p) for p in (SCRIPTS/'sbrr_study.py', SCRIPTS/'check_layout.cpp', SCREEN, PILOT, frozen)]))
    valjob = submit(stage, 'validate', cfg, execute)
    if not valjob:
        return
    formal_jobs = {}
    for i, start in enumerate(range(0, len(cases), 300), 1):
        batch = cases[start:start+300]
        stage = f'performance-{i:02d}'
        resources = dict(partition='hx1hdnormal01', cpus=8, node_exclusive=True, exclude='a01r4n05', time_limit='02:00:00')
        scope = 'The preregistered EXP139 code objects actually launch an outlined SBRR device call.'
        formal = dict(measure_common(), experiment='EXP-140', run_id=run_name(stage), resources=resources, cases=batch,
                      candidate_branch=BRANCH, case_scope=scope, coverage_path=str(frozen), coverage_sha256=digest(frozen),
                      comparison_kind='EXP140_SBRR_inline', comparison_description='EXP140 vs unmodified EXP139 and official rocFFT.',
                      arms=dict(official=dict(registry_id='install-exp096-official'), previous=previous_library,
                                candidate=build['arm']), arm_labels=dict(official='官方 rocFFT', previous='EXP139', candidate='EXP140'),
                      measurement_conditions=dict(geometry='Default plan, double precision, batch one, out of place.',
                                                  primary_reference='EXP139 69e23122'),
                      acceptance='Inspect each median and IQR; keep every preregistered measurement and repeat clear regressions.')
        source = CONFIG_DIR/(run_name(stage)+'.json')
        save(source, formal)
        queued = f'queue-{i:02d}'
        cfg = dict(schema_version=formal['schema_version'], experiment='EXP-140', gpu_arch='gfx936', run_id=run_name(queued),
                   resources=dict(resources, dependency='afterok:'+valjob),
                   revalidated_measurement=dict(validation_config=str(run_path('validate')/'submit-manifest.json'),
                                                validation_job_id=valjob, measurement_config=str(source),
                                                measurement_config_sha256=digest(source), validation_arm='candidate'))
        formal_jobs[stage] = submit(queued, 'measure', cfg, execute)
    save(RECORD/'submissions.json', dict(pilot=pilot['job_id'], screen=selection['job_id'], build=receipt('build'),
         validation=valjob, performance=formal_jobs, parents=len(parents), directional_cases=len(cases)))
    print('registered formal batches', formal_jobs, len(parents), len(cases), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('build', 'queue'))
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    (patch_and_build if args.stage == 'build' else queue)(args.execute)
