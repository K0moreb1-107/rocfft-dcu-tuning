"""Check the symbols and selected gfx936 instructions in the loaded RTC objects."""

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path


READELF = '/public/software/compiler/dtk-26.04/llvm/bin/llvm-readelf'
SYMBOL = re.compile(r'^\s*\d+:\s+([0-9a-f]+)\s+(\d+)\s+FUNC\s+\w+\s+\w+\s+\d+\s+(\S+)', re.M)
TEXT = re.compile(r'^\s*\[\s*\d+\]\s+\.text\s+PROGBITS\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)', re.M)
R_DEVICE = ('_SBRR_device', 'lds_to_reg_input_length', 'lds_from_reg_output_length')


def resolve_call(words, index, address):
    pc = words[index] & 0xff
    # The linked call sequence gets PC and adds a 64-bit offset in an SGPR pair.
    getpc = 0xbe801c00 | (pc << 16)
    add = 0x8000ff00 | (pc << 16) | pc
    high = pc + 1
    addc = 0x8200ff00 | (high << 16) | high
    for start in range(index-5, max(index-24, -1), -1):
        if words[start] == getpc and words[start+1] == add and words[start+3] == addc:
            delta = (words[start+4] << 32) | words[start+2]
            return hex((address + (start + 1) * 4 + delta) % (1 << 64))
    return None


def scan(data, address):
    words = [word for (word,) in struct.iter_unpack('<I', data)]
    calls = []
    private_ops = []
    for i, word in enumerate(words):
        at = address + i * 4
        if word & 0xff80ff00 == 0xbe801e00:
            calls.append(dict(address=hex(at), opcode=hex(word), pc_sgpr=word & 0xff,
                              relative_target=resolve_call(words, i, address),
                              nearby=[f'{w:08x}' for w in words[max(0, i-10):i+1]]))
        if i + 1 == len(words) or not 0x14 <= ((word >> 18) & 0x7f) <= 0x1f:
            continue
        operands = words[i+1]
        # Encodings checked with DTK clang's gfx936 assembler. MUBUF uses
        # the ABI private buffer resource in s[0:3]; FLAT has a scratch segment.
        if ((word & 0xfc000000) == 0xe0000000 and ((operands >> 16) & 0x1f) == 0
                or (word & 0xfc00c000) == 0xdc004000):
            private_ops.append(dict(address=hex(at), opcode=f'{word:08x} {operands:08x}'))
    return dict(s_swappc_sites=calls, matched_private_load_store=len(private_ops),
                private_load_store_examples=private_ops[:8])


def inspect(file, symbol, expected_sha):
    blob = file.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha:
        raise ValueError(f'wrong RTC object: {file}')
    listing = subprocess.check_output([READELF, '--wide', '--section-headers', '--symbols', file], text=True)
    text = TEXT.search(listing)
    if not text:
        raise ValueError(f'missing .text: {file}')
    base, offset, sizes = [int(value, 16) for value in text.groups()]
    bounds = sorted({(int(addr, 16), int(length), name) for addr, length, name in SYMBOL.findall(listing)
                     if length != '0' and (name == symbol or any(i in name for i in R_DEVICE))})
    if sum(name == symbol for _, _, name in bounds) != 1:
        raise ValueError(f'missing or ambiguous kernel symbol: {file}')
    functions = []
    for address, size, name in bounds:
        relative = address - base
        if not (0 <= relative <= relative + size <= sizes):
            raise ValueError(f'function outside .text: {file} {name}')
        data = blob[offset + relative:offset + relative + size]
        functions.append(dict(symbol=name, address=hex(address), size_bytes=size, **scan(data, address)))
    kernel = next(item for item in functions if item['symbol'] == symbol)
    devices = [item for item in functions if item['symbol'] != symbol]
    addresses = {item['address']: item['symbol'] for item in devices}
    for call in kernel['s_swappc_sites']:
        call['r_device_target'] = addresses.get(call['relative_target'])
    return dict(kernel=kernel, r_device=devices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.input.read_bytes())
    if not results['complete']:
        raise ValueError('the paired study is still incomplete')
    seen = {}
    for case in results['cases']:
        if case['state'] != 'paired':
            continue
        for obj in case['objects']:
            folder = args.input.parent / str(case['N']) / 'objects' / obj['name']
            for key, filename in [('before', 'before'), ('after', 'inline')]:
                metadata = obj[key]
                digest = metadata['sha256']
                if digest not in seen:
                    seen[digest] = inspect(folder / (filename + '.hsaco'), obj['name'], digest)
                metadata['rtc_isa'] = seen[digest]
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'{len(seen)} distinct loaded RTC objects verified', flush=True)


if __name__ == '__main__':
    main()
