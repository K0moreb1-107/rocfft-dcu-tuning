from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import re
import subprocess
import sys
import time

ROOT = Path('/public/home/zhangkewei/zr')
ART = ROOT / 'experiments/EXP-133/artifacts/preflight/host-generator'
RECORD = ROOT / 'experiments/EXP-133/records/implementation-20261103'
sys.path.insert(0, str(ROOT))
from tools.workspace_manager import manager as mgr


def main():
    env = mgr.environment(ART)
    sources = sorted((ART / 'generated').glob('*.cpp'))
    assert len(sources) == 144
    folder = ART / 'device-syntax'
    folder.mkdir(exist_ok=True)

    def check(path):
        unit = folder / (path.stem + '.hip.cpp')
        asm = unit.with_suffix('.s')
        unit.write_text('#include <hip/hip_runtime.h>\n' + path.read_text())
        command = [mgr.DTK+'/bin/hipcc', '-O3', '-std=c++17', '--offload-arch=gfx936',
                   '--cuda-device-only', '-mcumode', '-ferror-limit=0', '-DROCFFT_CALLBACKS_ENABLED',
                   '-S', str(unit), '-o', str(asm)]
        started = time.monotonic()
        p = subprocess.run(command, env=env, capture_output=True, text=True, timeout=180)
        unit.with_suffix('.err').write_text(p.stderr)
        result = dict(source=str(path), complete=p.returncode == 0, returncode=p.returncode,
                      elapsed_seconds=time.monotonic()-started, command=command)
        if p.returncode:
            result['errors'] = [x for x in p.stderr.splitlines() if 'error:' in x]
        else:
            text = asm.read_text()
            for key in ['group_segment_fixed_size', 'private_segment_fixed_size', 'next_free_vgpr', 'next_free_sgpr']:
                values = re.findall(r'\.amdhsa_' + key + r'\s+(\d+)', text)
                if values:
                    result[key] = max(map(int, values))
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(check, sources))
    failed = [x for x in results if not x['complete']]
    report = dict(complete=not failed, count=len(results), failed=len(failed),
                  device_execution=False, method='offline device assembly compilation', results=results)
    (RECORD / 'device-compile.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(dict(count=len(results), failed=len(failed), examples=failed[:12])), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
