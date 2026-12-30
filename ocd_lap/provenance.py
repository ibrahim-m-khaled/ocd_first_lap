"""Content fingerprints for reproducible evaluations, including the actual native model.

This records source and loaded binary identities; it does not assert that an unrebuilt binary
matches edited sources. The build/QA gate supplies that check.
"""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import ocd_native
from .backend import CONFIG
from .track import ROOT, file_hash

ENGINE_SOURCE = {
    'repository': 'https://github.com/TUMFTM/laptime-simulation',
    'commit': 'afa0aa710adb9fdd23fa3d6fbdd6a13664253616',
    'file': 'laptimesim/input/vehicles/F1_Shanghai.ini',
    'implementation': 'ocd_lap/powertrain.py',
}


def _git_state(path):
    def git(*args):
        result = subprocess.run(['git', '-C', str(path), *args], capture_output=True,
                                text=True, check=False)
        return result.stdout.strip() if result.returncode == 0 else None
    return {'commit': git('rev-parse', 'HEAD'), 'tree': git('rev-parse', 'HEAD^{tree}'),
            'status': git('status', '--porcelain', '--untracked-files=no'),
            'submodules': git('submodule', 'status', '--recursive')}


def capture_provenance(track=None):
    from .simulation import SOURCES
    paths = set(SOURCES + ['ocd_lap/evaluate.py', 'ocd_lap/provenance.py',
                          'requirements-lock.txt', str(CONFIG.relative_to(ROOT))])
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT / 'patches').glob('*.patch'))
    source_hashes = {p: file_hash(ROOT / p) for p in sorted(paths)}
    native_root = ROOT / 'vendor/Open-Car-Dynamics'
    native_sources = {
        str(p.relative_to(native_root)): file_hash(p)
        for p in sorted(native_root.rglob('*'))
        if p.is_file() and p.suffix in ('.hpp', '.h', '.cpp', '.c', '.inl')
    }
    native_source_hash = hashlib.sha256(json.dumps(native_sources, sort_keys=True).encode()).hexdigest()
    track_hashes = {}
    if track is not None:
        for folder in ('tracks', 'racelines'):
            p = ROOT / 'vendor/racetrack-database' / folder / f'{track}.csv'
            if p.is_file():
                track_hashes[str(p.relative_to(ROOT))] = file_hash(p)
    packages = ('numpy', 'scipy', 'shapely', 'quadprog', 'trajectory-planning-helpers', 'gymnasium')
    return {
        'schema': 1,
        'source_sha256': source_hashes,
        'native_binary_sha256': file_hash(Path(ocd_native.__file__)),
        'native_source_sha256': native_source_hash,
        'model_refs': {'ocd': _git_state(native_root),
                       'track_database': _git_state(ROOT / 'vendor/racetrack-database'),
                       'engine_data': ENGINE_SOURCE},
        'track_sha256': track_hashes,
        'runtime': {'python': platform.python_version(), 'platform': platform.platform(),
                    'dependencies': {p: importlib.metadata.version(p) for p in packages}},
    }


def provenance_digest(provenance):
    return hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
