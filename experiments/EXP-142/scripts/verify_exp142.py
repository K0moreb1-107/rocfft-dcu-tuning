"""Reproduce the EXP142 host and gfx936 RTC preflight in a fresh artifact directory."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / 'experiments/EXP-142'
SOURCE = ROOT / 'rocm-libraries-rocm-7.2.2/projects/rocfft'
REFERENCE = ROOT / 'experiments/EXP-141/runs/EXP-141-p0-fix-build-20261123/build-provenance.json'
EMBED = SOURCE / 'library/src/device/kernel-generator-embed-cpp.py'
PROBE = Path(__file__).with_suffix('.cpp')
DTK = Path('/public/software/compiler/dtk-26.04')
HIPCC = DTK / 'bin/hipcc'
CLANG = DTK / 'llvm/bin/clang++'
BUNDLER = DTK / 'llvm/bin/clang-offload-bundler'
ARCH = 'gfx936'
HOST_UNITS = ('rtc_stockham_gen.cpp', 'rtc_stockham_kernel.cpp', 'tree_node.cpp', 'tree_node_1D.cpp')
LINK_UNITS = ('rtc_stockham_gen.cpp', 'generator.cpp', 'kernel-generator-embed.cpp',
              'load_store_ops_gen.cpp', 'rtc_test_harness.cpp', 'compute_scheme.cpp', 'rocfft_ostream.cpp')
METADATA = ('vgpr_count', 'sgpr_count', 'private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count')

def scoped(path, base=ROOT):
    path = Path(path).resolve()
    if not path.is_relative_to(base):
        raise ValueError(f'Path outside {base}: {path}')
    return path


def digest(path):
    with scoped(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def run(out, tag, args, env, *, check=True):
    argv = [str(arg) for arg in args]
    result = subprocess.run(argv, cwd=out, env=env, capture_output=True, text=True,
                            errors='replace', timeout=300)
    (out/f'{tag}.stdout').write_text(result.stdout, encoding='utf-8')
    (out/f'{tag}.stderr').write_text(result.stderr, encoding='utf-8')
    save(out/f'{tag}.command.json', dict(argv=argv, cwd=str(out), exit_code=result.returncode))
    if check and result.returncode:
        raise RuntimeError(f'{tag} exited {result.returncode}. See {out}/{tag}.stderr')
    return result


def embed_args(makefile, out):
    rule, = [line for line in makefile.read_text().splitlines()
             if f' {EMBED} --embed ' in line and ' --logic ' in line and ' --output ' in line]
    tokens = shlex.split(rule)
    args = tokens[tokens.index(str(EMBED)):]
    end = args.index('--output')
    inputs = [scoped(arg, SOURCE) for arg in args[:end] if not arg.startswith('--')]
    return [sys.executable, *args[:end], '--output', out/'kernel-generator-embed.cpp'], inputs


def compile_args(entry, source, output):
    args = shlex.split(entry['command'])
    if Path(args[0]) != HIPCC or args[-2:] != ['-c', entry['file']]:
        raise ValueError(f'Unexpected compile command for {entry["file"]}')
    args[args.index('-o') + 1] = str(output)
    args[-1] = str(scoped(source))
    return args


def check_kernel(source, out, env):
    tag = source.stem
    assembly = out/f'{tag}.s'
    bundle = out/f'{tag}.bundle'
    code_object = out/f'{tag}.hsaco'
    hip_input = out/f'{tag}.inc.hip'
    hip_input.write_bytes(b'#include <hip/hip_runtime.h>\n' + source.read_bytes())

    compile_command = [HIPCC, '-x', 'hip', '-O3', '-std=c++14', f'--offload-arch={ARCH}', '-mcumode']
    code = run(out, tag+'-code-object',
               [*compile_command, '--genco', hip_input, '-o', bundle], env, check=False)
    result = dict(tag=tag, source_sha256=digest(source), code_object_exit=code.returncode)
    if code.returncode == 0:
        extract = run(out, tag+'-unbundle',
                      [BUNDLER, '--unbundle', '--type=o', f'--input={bundle}',
                       f'--targets=hipv4-amdgcn-amd-amdhsa--{ARCH}', f'--output={code_object}'],
                      env, check=False)
        result['unbundle_exit'] = extract.returncode
        if extract.returncode == 0:
            with code_object.open('rb') as stream:
                header = stream.read(64)
            result['amdgpu_elf'] = (len(header) == 64 and header[:6] == b'\x7fELF\x02\x01'
                                    and struct.unpack_from('<HH', header, 16) == (3, 224))
            result['code_object_sha256'] = digest(code_object)

    asm = run(out, tag+'-assembly',
              [*compile_command, '--cuda-device-only', '-S', hip_input, '-o', assembly],
              env, check=False)
    result['assembly_exit'] = asm.returncode
    if asm.returncode == 0:
        text = assembly.read_text()
        scalar_fields = '|'.join(METADATA)
        result['resources'] = {key:int(value) for key, value in re.findall(
            rf'^\s*\.({scalar_fields}):\s*(\d+)', text, re.M)}
        result['barriers'] = len(re.findall(r'^\s*s_barrier\b', text, re.M))
        result['assembly_sha256'] = digest(assembly)

    resources = result.get('resources', {})
    result['passed'] = (result.get('amdgpu_elf', False) and not asm.returncode
                        and set(resources) == set(METADATA)
                        and (tag.endswith('_cb') or
                             (resources['private_segment_fixed_size'] == 0
                              and resources['vgpr_spill_count'] == 0)))
    print(f'{tag}: {"PASS" if result["passed"] else "FAIL"}', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path,
                        help='Fresh output directory under EXP-142 artifacts/preflight')
    parser.add_argument('--jobs', type=int, default=4, choices=range(1, 9))
    options = parser.parse_args()

    reference = json.loads(scoped(REFERENCE).read_text())
    plan = reference['plan']
    profile = plan['profile']
    if (not reference['complete'] or reference['job_id'] != '1194554'
        or profile['GPU_TARGETS'] != ARCH or profile['CMAKE_BUILD_TYPE'] != 'Release'
        or profile.get('ROCFFT_CC_REAL_FUSION') != 'ON'
        or profile.get('ROCFFT_TRTRT_REAL_FUSION') != 'ON'):
        raise ValueError('Expected the registered EXP141 gfx936 Release compilation profile')

    previous_build = scoped(plan['paths']['build'])
    database = scoped(previous_build/'compile_commands.json')
    embed_rule = scoped(previous_build/'library/src/CMakeFiles/rocfft-rtc-common.dir/build.make')
    entries = json.loads(database.read_text())
    units = dict.fromkeys((*HOST_UNITS, *LINK_UNITS))
    for name in units:
        entry, = [entry for entry in entries if Path(entry['file']).name == name]
        units[name] = entry

    preflight = scoped(EXPERIMENT/'artifacts/preflight')
    out = scoped(options.output, preflight)
    out.mkdir()
    temp = out/'tmp'
    temp.mkdir()
    env = dict(os.environ, TMPDIR=str(temp), AMD_COMGR_CACHE_DIR=str(temp), AMD_COMGR_CACHE='0',
               PYTHONDONTWRITEBYTECODE='1', HIP_PLATFORM='amd', HIP_PATH=str(DTK),
               ROCM_PATH=str(DTK),
               LD_LIBRARY_PATH=':'.join(str(DTK/path) for path in ('hip/lib', 'dcc/comgr/lib64', 'lib')))
    env.pop('LD_PRELOAD', None)

    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    tree = subprocess.check_output(['git', 'rev-parse', f'HEAD:{SOURCE.relative_to(ROOT)}'],
                                   cwd=ROOT, text=True).strip()
    embed_command, embed_inputs = embed_args(embed_rule, out)
    run(out, 'generate-embed', embed_command, env)

    changed_sources = [SOURCE/'library/src'/name for name in
                       ('include/sbrr_streaming_plan.h', 'device/generator/stockham_gen.h',
                        'device/generator/stockham_gen_base.h', 'device/generator/stockham_gen_rr.h',
                        *HOST_UNITS)]
    inputs = set([REFERENCE, database, embed_rule, PROBE, Path(__file__), *embed_inputs,
                  *changed_sources])
    sources = {name: scoped(entry['file']) for name, entry in units.items()}
    sources['kernel-generator-embed.cpp'] = out/'kernel-generator-embed.cpp'
    inputs.update(sources.values())
    compiler = run(out, 'compiler', [HIPCC, '--version'], env).stdout.strip()
    result = dict(complete=False, source_commit=rev, rocfft_tree=tree, gpu_arch=ARCH,
                  compiler=compiler, reference_job=reference['job_id'],
                  reference_source=reference['arm']['source_commit'],
                  inputs={str(scoped(path)):digest(path) for path in sorted(inputs)})
    report = out/'preflight.json'
    save(report, result)

    def compile_one(name):
        output = out/f'{name}.o'
        run(out, name, compile_args(units[name], sources[name], output), env)
        return output

    with ThreadPoolExecutor(max_workers=options.jobs) as executor:
        objects = dict(zip(units, executor.map(compile_one, units)))
    result['host_units'] = {name:digest(objects[name]) for name in HOST_UNITS}

    probe_obj = out/'verify_exp142.o'
    probe = out/'verify_exp142'
    probe_cmd = compile_args(units['rtc_stockham_gen.cpp'], PROBE, probe_obj)
    probe_cmd[0:1] = [CLANG, f'-I{SOURCE / "library/src"}', f'-I{DTK / "include"}']
    probe_cmd.remove('-DNDEBUG')
    run(out, 'compile-probe', probe_cmd, env)
    run(out, 'link-probe', [CLANG, probe_obj, *(objects[name] for name in LINK_UNITS),
                           '-lpthread', '-o', probe], env)
    execution = run(out, 'plan-and-generator', [probe, out], env)
    resolver_cases = re.findall(r'^\s+(\S+): pp=.* \[PASS\]$', execution.stdout, re.M)
    sources = sorted(out.glob('real_*.hip'))
    if len(resolver_cases) != 17 or len(sources) != 18:
        raise RuntimeError(f'Unexpected probe coverage ({len(resolver_cases)}, {len(sources)})')
    result['resolver_cases'] = resolver_cases

    with ThreadPoolExecutor(max_workers=options.jobs) as executor:
        result['kernels'] = list(executor.map(lambda source:check_kernel(source, out, env), sources))
    result['complete'] = all(item['passed'] for item in result['kernels'])
    save(report, result)
    if not result['complete']:
        raise RuntimeError(f'RTC preflight failed. See {report}')
    print(f'{len(resolver_cases)} host plan cases and {len(sources)} gfx936 code object and assembly checks passed. {report}', flush=True)


if __name__ == '__main__':
    main()
