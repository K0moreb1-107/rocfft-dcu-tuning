"""Shared experiment-local checks for EXP139 real precision runs."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.workspace_manager import manager as mgr


def read(path):
    return json.loads(mgr.inside(path).read_bytes())


def save(path, data):
    mgr.inside(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def checked(item):
    path = mgr.inside(item['path'])
    mgr.require(mgr.common.sha(path) == item['sha256'], 'changed input: ' + str(path))
    return path


def setup(settings, arm, cache):
    probe, identity, matrix = [checked(settings[k]) for k in ('probe', 'identity', 'matrix')]
    library = mgr.inside(Path(arm['install'])/'lib/librocfft.so.0.1')
    mgr.require(mgr.common.sha(library) == arm['library_sha256'], 'library checksum differs')
    env = mgr.environment(cache)
    env.update(LD_PRELOAD=str(library), LD_LIBRARY_PATH=str(library.parent)+':'+env['LD_LIBRARY_PATH'])
    linked = subprocess.check_output(['ldd', str(probe)], env=env, text=True)
    matches = {Path(line.split('=>')[-1].split()[0]).resolve() for line in linked.splitlines()
               if 'librocfft.so' in line}
    mgr.require('not found' not in linked and matches == {library}, 'unexpected library resolution: '+linked)
    gpu = json.loads(subprocess.check_output([str(identity)], env=env))
    mgr.require(gpu['count'] == 1 and gpu['arch'].split(':')[0] == 'gfx936', 'expected one gfx936')
    return probe, env, gpu, read(matrix)


def args_parser(validation):
    import argparse
    parser = argparse.ArgumentParser()
    for field in ['config', 'run', 'build', 'cache'] + (['build-record'] if validation else []):
        parser.add_argument('--'+field, type=Path, required=True)
    return parser.parse_args()


def arguments(probe, case, mode):
    return [str(probe), str(case['N']), case['precision'], case['direction'], mode]
