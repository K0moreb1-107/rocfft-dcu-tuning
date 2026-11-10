"""Check EXP136 numerical results and actual packed TR execution."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'experiments/EXP-133/scripts'))
import validate_trtrt_expanded as trtrt
from gate_validation_support import CaseError, write
from tools.workspace_manager import manager as mgr
from tools.workspace_manager.validation_finish import finish

PROFILE = 'exp136-packed-tr-numerical-path'
MARKER = '_packed_tr'


def check_path(case, names, plan, sources):
    expected = case['expected_names']
    mgr.require(names == expected, f'actual dispatch sequence differs: expected {expected}, got {names}')
    leaves = [node for node in trtrt.walk(trtrt.plan_nodes(plan)) if not node['children']]
    mgr.require(len(leaves) == len(names), 'actual launches do not match plan leaves')
    selected = []
    for target in case['packed_leaves']:
        pos = target['position']
        leaf, name = leaves[pos], names[pos]
        mgr.require(name.endswith(MARKER) and leaf['scheme'] == 'CS_KERNEL_STOCKHAM'
                    and leaf['length'] == target['length'] and leaf['batch'] == [1]
                    and leaf['radices'] == target['factors']
                    and leaf['workgroup_size'] == [target['wgs']]
                    and leaf['trans_per_block'] == [target['tpb']]
                    and leaf['direct'] == 'TRY_ENABLE_IF_SUPPORT',
                    'packed leaf geometry differs: ' + name)
        for field, key in [('iStrides', 'in_strides'), ('oStrides', 'out_strides')]:
            stride = re.search(r'^\s*' + field + r':\s*(\d+(?: +\d+)*) *$', leaf['text'], re.M)
            mgr.require(stride and list(map(int, stride[1].split())) == target[key],
                        'packed leaf layout differs: ' + field)
        blocks = set(sources.get(name, []))
        mgr.require(len(blocks) == 1, 'missing unique RTC source for ' + name)
        body = next(iter(blocks))
        mgr.require('load_inbound' in body and 'plane_gap' in body,
                    'packed leaf did not generate the registered indexing and load')
        selected.append(dict(position=pos, name=name, length=leaf['length'],
                             source_sha256=hashlib.sha256(body.encode()).hexdigest()))
    mgr.require([i for i, name in enumerate(names) if name.endswith(MARKER)]
                == [leaf['position'] for leaf in selected], 'unexpected packed TR dispatch')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('config', 'build-record', 'run', 'build', 'cache'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    settings = mgr.load(args.config)['validation']
    mgr.require(settings['profile'] == PROFILE, 'wrong validation profile')
    trtrt.check_dependencies(settings)
    matrix_file = mgr.inside(settings['matrix'])
    mgr.require(mgr.common.sha(matrix_file) == settings['matrix_sha256'], 'validation matrix differs')
    matrix = json.loads(matrix_file.read_text())
    cases = matrix['cases']
    keys = [(c['N'], c['func']) for c in cases]
    mgr.require(len(keys) == len(set(keys)) == settings['case_count']
                and matrix['smoke_count'] == 2
                and all(case['packed_leaves'] for case in cases[:matrix['smoke_count']]),
                'invalid validation cases')

    built = json.loads(args.build_record.read_text())
    mgr.require(built['complete'] and built['experiment'] == 'EXP-136'
                and built['job_id'] == settings['build_job_id'], 'wrong EXP136 build identity')
    arm = built['arm']
    binary, identity = (mgr.inside(settings[key]) for key in ('binary', 'identity_binary'))
    for key, path in [('binary', binary), ('identity_binary', identity)]:
        mgr.require(mgr.common.sha(path) == settings[key + '_sha256'], 'validation helper differs: ' + key)
    env, library = trtrt.library_environment(mgr.environment(args.cache), arm)
    env['FFT_TEST_ITERS'] = '30'
    gpu = json.loads(subprocess.check_output([str(identity)], env=env, text=True))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    folder = args.run / 'packed-tr-validation'
    folder.mkdir()
    loaded = subprocess.check_output(['ldd', str(binary)], env=env, text=True)
    (folder / 'ldd.txt').write_text(loaded)
    libraries = [Path(line.split('=>')[-1].split()[0]).resolve()
                 for line in loaded.splitlines() if 'librocfft.so' in line]
    mgr.require(libraries and all(path == library.resolve() for path in libraries), 'wrong candidate library load')

    started = time.monotonic()
    record = dict(complete=False, formal=False, profile=PROFILE, gpu=gpu,
                  source_commit=arm['source_commit'], library_sha256=arm['library_sha256'],
                  matrix_sha256=settings['matrix_sha256'], numerical=[], dispatch=[], failures=[])

    def save():
        record['elapsed_seconds'] = time.monotonic() - started
        write(args.run / 'packed-tr-validation.json', record)

    try:
        for index, case in enumerate(cases):
            n, func = case['N'], case['func']
            try:
                case_folder = folder / f'{n}-{func}'
                numerical, dispatch = trtrt.trace_case(binary, case, env, case_folder)
                record['numerical'].append(numerical)
                try:
                    metadata = case_folder / 'metadata'
                    sources = trtrt.kernel_blocks((metadata / 'rtc.txt').read_text())
                    dispatch['packed_leaves'] = check_path(
                        case, dispatch['actual_names'], (metadata / 'plan.txt').read_text(), sources)
                except Exception as error:
                    raise CaseError('actual packed TR dispatch', str(error)) from error
                record['dispatch'].append(dispatch)
                print('PACKED_TR_CHECK_PASS', n, func, flush=True)
            except Exception as error:
                record['failures'].append(dict(N=n, func=func, stage=getattr(error, 'stage', 'case'),
                    error=type(error).__name__, message=str(error),
                    returncode=getattr(error, 'returncode', None) or 1))
                print('PACKED_TR_CHECK_FAIL', n, func, str(error), flush=True)
                if index < matrix['smoke_count']:
                    raise RuntimeError('representative packed TR validation failed') from error
            save()
        mgr.require(not record['failures'] and len(record['dispatch']) == len(record['numerical']) == len(cases),
                    'independent validation failures: ' + str(record['failures']))
        finish(record, built, gpu, env, library, identity)
    except Exception as error:
        record['failure'] = dict(error=type(error).__name__, message=str(error))
        raise
    finally:
        save()
    print(json.dumps(dict(complete=True, cases=len(cases), elapsed_seconds=record['elapsed_seconds'])))


if __name__ == '__main__':
    main()
