"""Inspect calls and private storage in the native gfx936 RTC caches."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import tempfile

from inspect_rtc import READELF, SYMBOL, TEXT, scan


ROOT = Path('/public/home/zhangkewei/zr')
NOTE = re.compile(r'^\s*\.(private_segment_fixed_size|[sv]gpr_spill_count|uses_dynamic_stack):\s*(\w+)', re.M)


def object_evidence(binary, name, scratch_file):
    scratch_file.write_bytes(binary)
    listing = subprocess.check_output([READELF, '--wide', '--section-headers', '--symbols', '--notes',
                                       scratch_file], text=True, timeout=15)
    props = dict(NOTE.findall(listing))
    text = TEXT.search(listing)
    if not text or 'private_segment_fixed_size' not in props:
        raise ValueError(f'Missing .text or kernel metadata for {name}')
    base, offset, size = (int(n, 16) for n in text.groups())
    functions = {}
    for address, length, symbol in SYMBOL.findall(listing):
        address, length = int(address, 16), int(length)
        pos = address - base
        if not (length and 0 <= pos and pos + length <= size):
            continue
        functions[address] = (symbol, length)
    entries = [(addr, span) for addr, (symbol, span) in functions.items() if symbol == name]
    if len(entries) != 1:
        raise ValueError(f'Missing or ambiguous kernel entry for {name}')

    called = []
    unmatched = []
    sites = []
    queue = [entries[0][0]]
    visited = set()
    while queue:
        address = queue.pop()
        if address in visited:
            continue
        visited.add(address)
        symbol, span = functions[address]
        start = offset + address - base
        instructions = scan(binary[start:start+span], address)
        sites.append(dict(symbol=symbol, scratch_matches=instructions['matched_private_load_store']))
        for call in instructions['s_swappc_sites']:
            relative_target = call['relative_target']
            target = int(relative_target, 16) if relative_target else None
            if target in functions:
                called.append(dict(caller=symbol, callee=functions[target][0], address=call['address'],
                                   target=relative_target))
                queue.append(target)
            else:
                unmatched.append(dict(caller=symbol, **call))
    return dict(private_bytes=int(props['private_segment_fixed_size']),
                vgpr_spills=int(props.get('vgpr_spill_count', 0)),
                sgpr_spills=int(props.get('sgpr_spill_count', 0)),
                uses_dynamic_stack=props.get('uses_dynamic_stack') == 'true',
                linked_calls=called, unmatched_call_words=unmatched, function_sites=sites,
                extra_function_symbols=sorted(symbol for symbol, _ in functions.values() if symbol != name))


def cache_entries(path):
    database = path.resolve()
    if not database.is_relative_to(ROOT):
        raise ValueError(f'Cache outside experiment workspace: {database}')
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)) as connection:
        yield from connection.execute('SELECT kernel_name, arch, code FROM cache_v1 ORDER BY kernel_name')


def audit(caches, work):
    objects = {}
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        scratch_file = Path(tmp) / 'kernel.hsaco'
        for path, origin in caches:
            for name, arch, blob in cache_entries(path):
                if arch != 'gfx936' or not blob.startswith(b'\x7fELF'):
                    continue
                key = hashlib.sha256(blob).hexdigest()
                if key not in objects:
                    objects[key] = dict(name=name, sha256=key, **object_evidence(blob, name, scratch_file),
                                        sources=[])
                if name != objects[key]['name']:
                    raise ValueError(f'Kernel name aliases identical cache object: {name}')
                objects[key]['sources'].append(dict(origin, db=str(path.relative_to(ROOT))))
    return list(objects.values())


def prior_study(run, work):
    study = run.resolve() / 'inline-study'
    data = json.loads((study / 'results.json').read_bytes())
    if not data['complete']:
        raise ValueError('The source diagnosis is incomplete')
    cases = [case for case in data['cases'] if case['state'] == 'paired']
    caches = [(study / str(case['N']) / 'native.db', dict(N=case['N'], origin='TRTRT trace')) for case in cases]
    return dict(case_count=len(cases), traced_kernel_names={str(c['N']): c['kernel_names'] for c in cases},
                source_job=data['job_id'], source_commit=data['library']['source_commit'],
                objects=audit(caches, work))


def additional_study(path, work):
    data = json.loads(path.read_bytes())
    cases = [row for row in data['cases'] if row['status'] == 'captured']
    caches = [(ROOT / row['cache'], {k: row[k] for k in ('N', 'func', 'length', 'type') if k in row})
              for row in cases]
    return dict(case_count=len(cases), source_job=data['job_id'], source_commit=data['source_commit'],
                capture_complete=data['complete'], cases=data['cases'], objects=audit(caches, work))


def kernel_family(name):
    if name.startswith('transpose'):
        return 'Transpose'
    if name.startswith('twiddle'):
        return 'Twiddle'
    for kind in ('sbcc', 'sbrc', 'sbcr', 'sbrr'):
        if '_' + kind in name:
            return kind.upper()
    if 'blue' in name or name.startswith('chirp'):
        return 'Bluestein'
    if name.startswith('fft_rtc'):
        return 'Stockham other'
    if 'real' in name or 'hermitian' in name:
        return 'Real pre/post or copy'
    return 'Other'


def show(result):
    groups = defaultdict(list)
    for row in result['objects']:
        groups[kernel_family(row['name'])].append(row)
    for family, rows in groups.items():
        print(family, len(rows), 'private', sum(x['private_bytes'] > 0 for x in rows),
              'linked calls', sum(bool(x['linked_calls']) for x in rows),
              'other symbols or possible calls',
              sum(bool(x['extra_function_symbols'] or x['unmatched_call_words']) for x in rows))
        for row in rows:
            new_call = any('_SBRR_device' not in call['callee'] for call in row['linked_calls'])
            if new_call or (family != 'SBRR' and (row['private_bytes'] or row['extra_function_symbols'])):
                print(row['name'], row['private_bytes'], row['linked_calls'], row['extra_function_symbols'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path)
    source.add_argument('--captures', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    work = args.output.parent.resolve()
    result = prior_study(args.run, work) if args.run else additional_study(args.captures, work)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    show(result)


if __name__ == '__main__':
    main()
