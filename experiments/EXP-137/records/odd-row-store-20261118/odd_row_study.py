"""Paired EXP136/137 CC traces, counters and one output-address intervention."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from statistics import median

ROOT = Path('/public/home/zhangkewei/zr')
sys.path[:0] = [str(ROOT), str(ROOT / 'experiments/EXP-135/scripts'),
                str(ROOT / 'experiments/EXP-133/scripts')]
from diagnose_smooth1000_regressions import counter_case, captured_events
from diagnose_trtrt_regressions import collect, library_environments, PMC_FLAGS
from cc_dispatch import inspect_dispatch
from cc_regression_evidence import index
from gate_validation_support import write
from tools.workspace_manager import manager as mgr

CASES = [(1024, 1331), (512, 1331), (1024, 625)]
FUNC = 'z2d_1d'


def change_output(src, c, q):
    # Both direct-store branches in this generated kernel implement the same mapping.
    pattern = re.compile(r'^store_cb\(real_pointer\(buf_out\),cc_direct_row \+ (\d+) \+ (\d+) \* \(([^;]+?)\),R\[(\d+)\]\.y, store_cb_data, nullptr\);$', re.M)
    registers = []
    def replace(m):
        columns, pitch, expr, reg = m.groups()
        reg = int(reg)
        base = f'cc_direct_lane + 0 + {reg * 121}'
        mgr.require((int(columns), int(pitch), q) == (c, 2*c, 1331)
                    and base in expr and '+ 665' in expr, 'unexpected odd-store expression')
        registers.append(reg)
        return m[0].replace('(' + expr + ')', '(' + base + ')', 1)
    result = pattern.sub(replace, src)
    mgr.require(registers == list(range(11))*2, 'expected two complete 11-register store blocks')
    return result


def perturb_cache(srcdb, dstdb, name, text, helper, env, folder):
    replacement = change_output(text, 1024, 1331)
    (folder / 'native.hip').write_text(text)
    (folder / 'paired-address.hip').write_text(replacement)
    with closing(sqlite3.connect(srcdb.as_uri()+'?mode=ro', uri=True)) as src, closing(sqlite3.connect(dstdb)) as dst:
        src.backup(dst)
        rows = dst.execute('SELECT arch, code FROM cache_v1 WHERE kernel_name=?', (name,)).fetchall()
        mgr.require(len(rows) == 1 and rows[0][0] == 'gfx936', 'missing native row code')
        with (folder/'rtc-compile.stderr').open('wb') as err:
            new = subprocess.check_output([helper, 'gfx936'], input=replacement.encode(), stderr=err, env=env, cwd=folder)
        mgr.require(new.startswith(b'\x7fELF') and new != rows[0][1], 'invalid intervention object')
        dst.execute('UPDATE cache_v1 SET code=? WHERE kernel_name=?', (new, name))
        dst.commit()
        def keys(db):
            return {row[:4]: hashlib.sha256(row[4]).hexdigest() for row in db.execute(
                'SELECT kernel_name,arch,hip_version,generator_sum,code FROM cache_v1')}
        a, b = keys(src), keys(dst)
        changed = [k for k in a if a[k] != b[k]]
        mgr.require(a.keys() == b.keys() and [k[0] for k in changed] == [name], 'RTC intervention scope')
        return {'row': name, 'original_sha256': a[changed[0]], 'paired_sha256': b[changed[0]]}


def profile(binary, case, env, folder, cache, plan):
    collect(binary, case, env, folder, cache, [])
    events = captured_events(folder)
    launches, proof = inspect_dispatch(plan, events, FUNC)
    names = [v['name'] for v in launches]
    timers = sorted(index(e) for e in events if e.get('cat') == 'HIP' and e.get('name') == 'hipEventRecord')
    dev = sorted((e for e in events if e.get('cat') == 'HIPOPS'), key=index)
    windows = []
    for start, stop in zip(timers[20::2], timers[21::2]):
        group = [e for e in dev if start < index(e) < stop]
        mgr.require([e['name'] for e in group] == names, 'trace launch order')
        values = [float(e['dur']) for e in group]
        mgr.require(all(v > 0 for v in values), 'invalid device duration')
        windows.append(values)
    mgr.require(len(windows) == 30 and len(names) == 2, 'two stages, thirty windows required')
    return dict(names=names, proof=proof, windows_us=windows,
                median_stage_us=[median(col) for col in zip(*windows)])


def study(cfg, output, cache):
    settings = cfg['odd_row_study']
    def executable(key):
        entry = settings[key]
        file = mgr.inside(entry['path'])
        mgr.require(mgr.common.sha(file) == entry['sha256'], 'executable identity: '+key)
        return file
    binary, identity, helper = [executable(k) for k in ('binary','identity','rtc_helper')]
    case_list = [dict(N=2*c*q, func=FUNC) for c,q in CASES]
    mgr.require(case_list == cfg['cases'], 'matrix differs')
    env = dict(mgr.environment(cache), FFT_TEST_ITERS='30', HOME=str(cache), XDG_CACHE_HOME=str(cache))
    env.pop('ROCFFT_RTC_CACHE_READ_DISABLE', None)
    env.pop('FFT_DIAGNOSTIC_PAIRED_ADDRESS', None)
    env['ROCFFT_RTC_SYS_CACHE_PATH'] = str(cache/'unused-system.db')
    allocation = mgr.common.single_gpu_allocation(os.environ)
    gpu = json.loads(subprocess.check_output([identity], env=env))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'single gfx936 required')
    arm_env = library_environments(cfg, binary, identity, env, gpu, output)
    report = dict(complete=False, formal=False, job=os.environ['SLURM_JOB_ID'], gpu=gpu, allocation=allocation,
                  cases={}, errors=[])
    dest = output/'odd-row-result.json'
    for (c,q), case in zip(CASES, case_list):
        n = case['N']
        folder = output / str(n)
        folder.mkdir()
        plans, arms, names = {}, {}, {}
        row = dict(metadata={}, clean={}, trace={}, pmc={})
        report['cases'][n] = row
        for arm in ('previous','candidate'):
            db = folder/(arm+'.db')
            arms[arm] = dict(arm_env[arm], ROCFFT_RTC_CACHE_PATH=str(db))
            meta = folder/(arm+'-metadata')
            seed = dict(arms[arm], ROCFFT_LAYER='40', ROCFFT_LOG_PLAN_PATH=str(meta/'plan.txt'),
                        ROCFFT_LOG_RTC_PATH=str(meta/'rtc.txt'))
            seed.pop('ROCFFT_RTC_CACHE_WRITE_DISABLE', None)
            collect(binary, case, seed, meta, cache)
            plans[arm] = meta/'plan.txt'
            plan = plans[arm].read_text()
            trace = profile(binary, case, arms[arm], folder/(arm+'-dispatch'), cache, plan)
            names[arm] = trace['names']
            markers = [f'_role{x}_C{c}_Q{q}_N{n}_' for x in (4, 5 if arm=='previous' else 11)]
            mgr.require(all(m in s for m,s in zip(markers,names[arm])), 'unexpected default dispatch '+str(names[arm]))
            row['metadata'][arm] = dict(dispatch=trace, grid=re.findall(r'GridParams\n(.*?)End GridParams',plan,re.S)[-1])
        mgr.require(names['previous'][0] == names['candidate'][0] and
                    row['metadata']['previous']['grid'] == row['metadata']['candidate']['grid'], 'different column or launch geometry')
        if (c,q) == CASES[0]:
            name = names['candidate'][1]
            text = (folder/'candidate-metadata/rtc.txt').read_text()
            blocks = re.findall(r'^// ROCFFT_RTC_BEGIN '+re.escape(name)+r'\n(.*?)\n// ROCFFT_RTC_END '+re.escape(name)+r'\s*$',text,re.M|re.S)
            mgr.require(len(set(blocks)) == 1, 'ambiguous RTC source')
            dst = folder/'paired.db'
            row['changed_object'] = perturb_cache(folder/'candidate.db',dst,name,blocks[0],helper,arms['candidate'],folder)
            arms['paired'] = dict(arms['candidate'], ROCFFT_RTC_CACHE_PATH=str(dst), FFT_DIAGNOSTIC_PAIRED_ADDRESS='1')
            plans['paired'], names['paired'] = plans['candidate'], names['candidate']
            check = folder/'paired-cache-check'
            collect(binary,case,dict(arms['paired'],ROCFFT_LAYER='32',ROCFFT_LOG_RTC_PATH=str(check/'rtc.txt')),
                    check,cache)
            hits = set(re.findall(r'^// cache hit for (\S+)', (check/'rtc.txt').read_text(), re.M))
            mgr.require(set(names['paired']) <= hits, 'paired dispatch did not load the frozen objects')
        order = list(arms)
        for repeat, seq in enumerate((order, order[::-1])):
            for arm in seq:
                tag = f'{repeat+1}-{arm}'
                row['clean'][tag] = collect(binary,case,arms[arm],folder/('clean-'+tag),cache)
                row['trace'][tag] = profile(binary,case,arms[arm],folder/('trace-'+tag),cache,plans[arm].read_text())
                mgr.require(row['trace'][tag]['names'] == names[arm], 'dispatch changed')
                write(dest,report)
        for number, mode in enumerate(PMC_FLAGS):
            for arm in order[::1 if number%2==0 else -1]:
                tag = arm+'-'+mode
                try:
                    row['pmc'][tag] = counter_case(binary,case,arms[arm],folder/('pmc-'+tag),cache,
                                                   mode,plans[arm],names[arm])
                except Exception as exc:
                    report['errors'].append(dict(N=n,phase=tag,error=repr(exc)))
                write(dest,report)
        print(n, 'clean/trace complete;', len(row['pmc']), 'PMC passes', flush=True)
    report['complete'] = not report['errors']
    write(dest,report)
    mgr.require(report['complete'], 'see odd-row-result.json for missing PMC passes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('config','run','build','cache'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    study(mgr.load(args.config), mgr.inside(args.run), mgr.inside(args.cache))
