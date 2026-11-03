from pathlib import Path
import hashlib
import json
import shutil
import subprocess

ROOT = Path('/public/home/zhangkewei/zr')
REC = ROOT / 'experiments/EXP-133/records/implementation-20261103'
DESIGN = ROOT / 'experiments/EXP-133/records/design-20261103'
SCRIPTS = ROOT / 'experiments/EXP-133/scripts'


def put_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def main():
    current = json.loads((DESIGN / 'preregistration.json').read_text())
    current['state'] = 'implementation and host/offline checks complete; device acceptance pending'
    current['user_confirmations'] = [
        'Inherit EXP132 optimizations; implement both compact TRTRT directions and all five structural classes.',
        'Latest user instruction: also submit numerical/actual-path validation and performance now, with explicit successful dependencies.',
    ]
    current['submission_boundary'] = 'independent build, separate numerical/path validation, then two-arm performance; stop after submission'
    put_json(DESIGN / 'preregistration.json', current)

    source_files = json.loads((REC / 'changed-files.json').read_text())
    commands = []
    for p in sorted(REC.glob('host-compile-attempt-*.json')):
        for c in json.loads(p.read_text()):
            commands.append(dict(record=str(p.relative_to(ROOT)), **c))
    last = {}
    for c in commands:
        last[c['label']] = c
    assert last and all(c['returncode'] == 0 for c in last.values()), last
    host = json.loads((REC / 'host-generation.json').read_text())
    device = json.loads((REC / 'device-compile.json').read_text())
    cpu = json.loads((REC / 'emitted-transpose-cpu.json').read_text())
    assert host['complete'] and cpu['complete']
    print('device record keys', list(device))
    base = '04719c7a174579d1b6d3e0f541d529a204c175bc'
    inherited = 'rocm-libraries-rocm-7.2.2/projects/rocfft/library/src/device/'
    # Verify the actual inherited production paths from the EXP132 checkpoint.
    prior_names = subprocess.check_output(
        ['git', 'diff', '--name-only', 'main', base, '--',
         'rocm-libraries-rocm-7.2.2/projects/rocfft/library'], cwd=ROOT, text=True).splitlines()
    preserved = {}
    for name in prior_names:
        saved = subprocess.check_output(['git', 'show', base + ':' + name], cwd=ROOT)
        now = (ROOT / name).read_bytes()
        assert saved == now, name
        preserved[name] = hashlib.sha256(now).hexdigest()

    # Ordinary CC numeric helpers and generated math only change their shared names.
    old_common = inherited + 'generator/stockham_gen_cc_real_common.h'
    old = subprocess.check_output(['git', 'show', base + ':' + old_common], cwd=ROOT, text=True)
    new = (ROOT / (inherited + 'generator/real_transform_common.h')).read_text()
    old_math = old.split('R"src(', 1)[1].split(')src"', 1)[0]
    new_math = new.split('R"src(', 1)[1].split(')src"', 1)[0]
    for a, b in [('cc_real_pointer', 'real_pointer'), ('cc_', 'real_')]:
        old_math = old_math.replace(a, b)
    math_equal = old_math == new_math
    assert math_equal, 'Shared numeric helper extraction changed arithmetic'

    free = shutil.disk_usage(ROOT).free
    result = {
        'experiment': 'EXP-133',
        'base_checkpoint': base,
        'branch': 'exp-133-trtrt-real-fusion',
        'production_files': len(source_files),
        'production_manifest': str((REC / 'changed-files.json').relative_to(ROOT)),
        'host_last_command_results': last,
        'host_generation': host,
        'offline_device_compile_record': str((REC / 'device-compile.json').relative_to(ROOT)),
        'emitted_transpose_cpu': {
            key: cpu[key] for key in ['complete', 'source_variants', 'stage_reference_comparisons',
                                      'full_pipeline_comparisons', 'max_scaled_error', 'limits']
        },
        'inherited_EXP132_library_changes_preserved': preserved,
        'CC_shared_numeric_helpers_equal_after_symbol_rename': math_equal,
        'device_execution_validated': False,
        'performance_validated': False,
        'production_resource_costs': {
            'middle_static_shared_bytes': 33792,
            'native_transpose_static_shared_bytes': 16896,
            'transpose_threads': 1024,
            'local_phase_total_complex_elements': 'ceil(L/2)+ceil(R/2)',
            'multiradix_endpoint_cache_bytes': '16*D, reused native allocation',
            'logical_removed_global_bytes_per_execution': '16*N; actual transfer and performance require device evidence',
        },
        'storage': {'free_bytes': free, 'new_artifact_peak_budget_bytes': 4 * 1024**3,
                    'estimate_basis': 'Prior EXP132 library build is about 80 MiB; allow 4 GiB for build, generated sources, caches and 100 process records.'},
        'submission_policy': 'No freeze or source-change checks; no branch switch after submission; do not promote stable or push.',
    }
    put_json(REC / 'implementation-summary.json', result)
    print(json.dumps({'production_files': len(source_files), 'host_commands': len(last),
                      'preserved_inherited_files': len(preserved), 'free_GiB': free / 1024**3}, indent=2))


if __name__ == '__main__':
    main()
