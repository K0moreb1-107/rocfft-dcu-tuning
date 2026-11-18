"""Freeze the test harness, prove the address permutation and register the diagnosis."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path('/public/home/zhangkewei/zr')
REC = Path(__file__).resolve().parent
sys.path[:0] = [str(REC), str(ROOT)]
from odd_row_study import CASES, FUNC, change_output
from tools.workspace_manager import manager as mgr

ID = 'EXP-137-odd-row-store-diagnose-20261118'
EXP = ROOT/'experiments/EXP-137'
PREFLIGHT = EXP/'artifacts/preflight'/ID
SOURCE = ROOT/'tools/fft_measurement'
BASE = EXP/'runs/EXP-137-smooth100-performance-20261116'
PRIOR = ROOT/'configs/experiments/EXP-137-sbrr-inline-diagnose-20261117-r3.json'


def read(p):
    return json.loads(p.read_bytes())


def write(p, data):
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False)+'\n',encoding='utf-8')


def make_harness():
    base = read(BASE/'provenance.json')
    for name, digest in base['source_files_sha256'].items():
        assert mgr.common.sha(SOURCE/name) == digest
        (PREFLIGHT/name).write_bytes((SOURCE/name).read_bytes())
    header = PREFLIGHT/'rocfft_measurement_support_v3.h'
    text = header.read_text()
    start = text.index('static double check_z2d(')
    head, tail = text[:start], text[start:]
    anchor = '    double worst = 0.0;'
    original = 'checked_abs(hout[n] - want)'
    assert tail.count(anchor) == tail.count(original) == 1
    tail = tail.replace(anchor, '''    const bool paired = std::getenv("FFT_DIAGNOSTIC_PAIRED_ADDRESS") != nullptr;
    if(paired && (N != 2725888 || batch != 1)) throw std::runtime_error("invalid paired-address test");
    const auto physical_index = [paired](int n) {
        constexpr int c = 1024, q = 1331;
        if(!paired || n % (2*c) < c) return n;
        return ((n / (2*c) + (q+1)/2) % q) * (2*c) + n % (2*c);
    };
''' + anchor).replace(original, 'checked_abs(hout[physical_index(n)] - want)')
    header.write_text(head+tail)
    n = 2725888
    # These maps are independent formulations of the device and checking directions.
    for physical in range(n):
        block, col = divmod(physical, 2048)
        logical = physical if col < 1024 else ((2*block + 1331) % (2*1331))*1024 + (col-1024)
        back = logical if logical%2048 < 1024 else ((logical//2048 + 666)%1331)*2048 + logical%2048
        assert back == physical
    rtc = (EXP/'runs/EXP-137-smooth100-validate-20261116/odd-inverse-cc-validation/2725888-z2d_1d/metadata/rtc.txt').read_text()
    name = re.search(r'^// ROCFFT_RTC_BEGIN (\S+_role11_C1024_Q1331_N2725888_lds)$',rtc,re.M)[1]
    src = re.search(r'^// ROCFFT_RTC_BEGIN '+name+r'\n(.*?)\n// ROCFFT_RTC_END '+name+'$',rtc,re.M|re.S)[1]
    assert change_output(src,1024,1331) != src
    binary = PREFLIGHT/'fft_test_1d'
    cache = PREFLIGHT/'tmp'
    cache.mkdir(exist_ok=True)
    env = dict(mgr.environment(cache), HOME=str(cache), XDG_CACHE_HOME=str(cache))
    argv = list(base['compile_commands'][1])
    argv[argv.index(str(SOURCE/'fft_test_1d_cufft261012.cpp'))] = str(PREFLIGHT/'fft_test_1d_cufft261012.cpp')
    argv[-1] = str(binary)
    with (PREFLIGHT/'compile.log').open('w') as log:
        subprocess.run(argv,check=True,cwd=PREFLIGHT,env=env,stdout=log,stderr=subprocess.STDOUT)
    write(REC/'preflight.json',dict(verified_output_indices=n, expected_changed_store_statements=22,
          compiler_command=argv, binary_sha256=mgr.common.sha(binary), header_sha256=mgr.common.sha(header)))
    return binary


def main():
    assert Path.cwd() == ROOT and REC == EXP/'records/odd-row-store-20261118'
    PREFLIGHT.mkdir(parents=True,exist_ok=True)
    binary = make_harness()
    cfg = read(PRIOR)
    diag = cfg['diagnostic']
    old = cfg.pop('sbrr_inline_study')
    cfg.update(run_id=ID, cases=[dict(N=2*c*q,func=FUNC) for c,q in CASES],
               case_scope='2,725,888 z2d and two one-factor geometry controls',
               comparison_kind='EXP137_odd_row_store_diagnostic',
               comparison_description='EXP136, EXP137, and EXP137 with only the odd-stream store mapping changed at the target.',
               acceptance='Actual two launches, strict full-output error, verified RTC cache identity, paired repeats, matched counter windows. Layout probe is diagnostic only.')
    cfg['resources']['time_limit']='00:50:00'
    cfg['odd_row_study']=dict(binary=dict(path=str(binary),sha256=mgr.common.sha(binary)),
                                identity=old['identity'],rtc_helper=old['rtc_helper'])
    relative = [str(p.relative_to(ROOT)) for p in (Path(__file__).resolve(), REC/'odd_row_study.py')]
    git = ['git','-c','gc.auto=0','-c','core.fsmonitor=false','-c','submodule.recurse=false']
    def out(*args):
        return subprocess.check_output(git+list(args),cwd=ROOT,text=True).strip()
    assert out('symbolic-ref','--short','HEAD')=='exp-137-cc-odd-inverse-rows'
    if any(out('ls-files','--',p) != p or subprocess.call(git+['diff','--quiet','HEAD','--',p]) for p in relative):
        subprocess.run(git+['add','--']+relative,check=True)
        subprocess.run(git+['-c','user.name=Codex','-c','user.email=codex@localhost','commit','--only','-m',
                       'EXP137 register odd-row store-address and counter diagnosis','--']+relative,check=True)
    commit=out('rev-parse','HEAD')
    deps=read(ROOT/'configs/experiments/EXP-135-smooth1000-regression-diagnose-20261110.json')['diagnostic']['inputs']
    inputs={Path(e['path']) for e in deps if e['path'].endswith('.py')}
    inputs.update([Path(__file__).resolve(),ROOT/'experiments/EXP-135/scripts/diagnose_smooth1000_regressions.py',
                   SOURCE/'fft_test_1d_cufft261012.cpp',SOURCE/'rocfft_measurement_support_v3.h',ROOT/'jobs/workspace_task.slurm'])
    script=REC/'odd_row_study.py'
    cfg['diagnostic']=dict(script=str(script),sha256=mgr.common.sha(script),tool_source_commit=commit,
                           reason='Isolate odd inverse row output addressing from pre-processing and column execution.',
                           inputs=[dict(path=str(p),sha256=mgr.common.sha(p)) for p in sorted(inputs)])
    config=ROOT/'configs/experiments'/(ID+'.json')
    write(config,cfg)
    completed=subprocess.run([sys.executable,str(ROOT/'manage.py'),'diagnose','--config',str(config)],
                             stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    (REC/'preview.json').write_bytes(completed.stdout)
    (REC/'preview.stderr').write_bytes(completed.stderr)
    if completed.returncode: raise RuntimeError(completed.stderr.decode()[-2000:])
    plan=json.loads(completed.stdout)
    print(json.dumps(dict(commit=commit, cases=plan['cases'], binary_sha256=mgr.common.sha(binary),command=plan['submission_command'])))


if __name__=='__main__':
    main()
