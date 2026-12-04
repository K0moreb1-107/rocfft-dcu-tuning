from pathlib import Path
import json
import shlex
import subprocess
import sys
import time

ROOT = Path('/public/home/zhangkewei/zr')
SRC = ROOT / 'rocm-libraries-rocm-7.2.2/projects/rocfft'
BUILD = ROOT / 'experiments/EXP-132/artifacts/build/EXP-132-register-exchange-20261102'
ART = ROOT / 'experiments/EXP-133/artifacts/preflight/host-generator'
RECORD = ROOT / 'experiments/EXP-133/records/implementation-20261103'
sys.path.insert(0, str(ROOT))
from tools.workspace_manager import manager as mgr


def main():
    ART.mkdir(parents=True, exist_ok=True)
    RECORD.mkdir(parents=True, exist_ok=True)
    (ART / 'generated').mkdir(exist_ok=True)
    db = json.loads((BUILD / 'compile_commands.json').read_text())
    env = mgr.environment(ART)
    commands = []
    attempt = len(list(RECORD.glob('host-compile-attempt-*.json'))) + 1

    def run(args, label, cwd=None):
        started = time.monotonic()
        p = subprocess.run(list(map(str, args)), cwd=cwd or ART, env=env,
                           capture_output=True, text=True, timeout=240)
        (ART / (f'attempt-{attempt:02d}-' + label + '.out')).write_text(p.stdout)
        (ART / (f'attempt-{attempt:02d}-' + label + '.err')).write_text(p.stderr)
        commands.append(dict(label=label, command=list(map(str, args)), returncode=p.returncode,
                             elapsed_seconds=time.monotonic()-started))
        (RECORD / 'host-compile.json').write_text(json.dumps(commands, indent=2))
        (RECORD / f'host-compile-attempt-{attempt:02d}.json').write_text(json.dumps(commands, indent=2))
        if p.returncode:
            errors = [line for line in p.stderr.splitlines() if 'error:' in line]
            print('\n'.join(errors[:40]) if errors else p.stderr[-4000:], flush=True)
            raise RuntimeError(label + ' failed: ' + str(p.returncode))
        print(label + ' passed', flush=True)
        return p.stdout

    def compile_one(name, source, output, syntax_only=False):
        entry = next(x for x in db if x['file'].endswith('/' + name))
        args = shlex.split(entry['command'])
        args[args.index('-c') + 1] = str(source)
        args[args.index('-o') + 1] = str(output)
        args += ['--offload-arch=gfx936', '-mcumode', '-ferror-limit=0', '-I' + str(SRC / 'library/src'),
                 '-I' + str(BUILD / 'include')]
        if syntax_only:
            args.append('-fsyntax-only')
        run(args, 'compile-' + Path(source).name, Path(entry['directory']))

    fresh = []
    failures = []
    transpose_only = '--transpose-only' in sys.argv
    for name in ['generator.cpp', 'fftgenerator.cpp', 'rtc_stockham_gen.cpp', 'rtc_transpose_gen.cpp']:
        path = SRC / 'library/src' / ('device/generator/' if name in ['generator.cpp', 'fftgenerator.cpp'] else '') / name
        obj = ART / (name + '.o')
        if transpose_only and name != 'rtc_transpose_gen.cpp':
            assert obj.exists(), obj
            fresh.append(obj)
            continue
        try:
            compile_one(name, path, obj)
        except RuntimeError as error:
            failures.append(str(error))
        fresh.append(obj)
    if not transpose_only:
        try:
            compile_one('rtc_stockham_gen.cpp', ROOT / 'experiments/EXP-133/scripts/generate_trtrt.cpp', ART / 'driver.o')
        except RuntimeError as error:
            failures.append(str(error))
    for name in ['tree_node_real.cpp', 'tree_node.cpp', 'fuse_shim.cpp', 'assignment_policy.cpp',
                 'rtc_stockham_kernel.cpp', 'rtc_transpose_kernel.cpp']:
        if transpose_only:
            continue
        try:
            compile_one(name, SRC/'library/src'/name, ART/(name+'.unused.o'), syntax_only=True)
        except RuntimeError as error:
            failures.append(str(error))
    if failures:
        raise RuntimeError('; '.join(failures))
    objects = [p for p in (BUILD / 'library/src/CMakeFiles/rocfft-rtc-gen.dir').glob('*.o')
               if p.name not in ['rtc_stockham_gen.cpp.o', 'rtc_transpose_gen.cpp.o']]
    objects += list((BUILD / 'library/src/CMakeFiles/rocfft-rtc-common.dir').rglob('*.o'))
    run([mgr.DTK + '/bin/hipcc', '--offload-arch=gfx936', '-mcumode', ART/'driver.o',
         *fresh, *objects, '-pthread', '-ldl', '-lstdc++fs', '-o', ART/'generate'], 'link')
    lines = []
    for l, r in [(1, 1), (3, 5), (4, 6), (176, 187), (147, 238), (3179, 289)]:
        for role in [8, 9, 10]:
            for direction in [-1, 1]:
                for cb in [0, 1]:
                    case = f't-{l}-{r}-{role}-{direction}-{cb}'
                    lines.append(f'transpose {case} {l} {r} {role} {direction} {cb} - 1 1 0')
    configs = [(1, '1', 1, 64), (3, '3', 1, 64), (17, '17', 1, 64),
               (16, '4,4', 4, 64), (25, '5,5', 5, 80), (64, '8,8', 8, 64)]
    for d, factors, tpt, wgs in configs:
        for role in [8, 10]:
            l, r = (d, 7) if role == 8 else (7, d)
            for direction in [-1, 1]:
                for cb in [0, 1]:
                    for half in [0, 1] if ',' in factors else [0]:
                        case = f'r-{d}-{role}-{direction}-{cb}-{half}'
                        lines.append(f'rr {case} {l} {r} {role} {direction} {cb} {factors} {tpt} {wgs} {half}')
    (ART / 'matrix.txt').write_text('\n'.join(lines) + '\n')
    out = run([ART/'generate', ART/'matrix.txt', ART/'generated'], 'generate')
    assert len(out.splitlines()) == len(lines)
    for path in (ART/'generated').glob('*.cpp'):
        text = path.read_text()
        assert '_trtrt_real_v1_role' in text
        assert 'real_boundary_load<' in text and 'real_boundary_store<' in text
        assert 'cc_boundary_load<' not in text
    result = dict(complete=True, generated=len(lines), device_execution=False,
                  output=str(ART/'generated'), command_log=str(RECORD/'host-compile.json'))
    (RECORD / 'host-generation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
