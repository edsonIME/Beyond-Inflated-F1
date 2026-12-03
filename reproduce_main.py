#!/usr/bin/env python3
"""Replay the recorded main campaign in an isolated workspace.

Dry-run is the default. No data are downloaded; the user must acquire them.
The historical Python sources and argument vectors are never modified.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys


REPO = Path(__file__).resolve().parent
HISTORICAL_PREFIX = '/home/utilizador/Doutorado/datasets/'
INVOCATIONS = {'classical': 'invocation_02', 'neural': 'invocation_03'}


def digest(path: Path) -> str:
    """Return the SHA-256 digest of a source file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    """Verify the source files and replay a recorded invocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--phase', choices=INVOCATIONS, required=True)
    parser.add_argument('--execute', action='store_true',
                        help='Actually run the campaign; otherwise print its plan.')
    args = parser.parse_args()
    data_root = args.datasets.expanduser().resolve()
    work = args.workspace.expanduser().resolve()
    # Keep generated files outside the Git checkout and original dataset tree.
    if (work == REPO or REPO in work.parents or work in REPO.parents
            or work == data_root or data_root in work.parents
            or work in data_root.parents):
        raise SystemExit('Choose an independent workspace outside the repository and datasets.')
    if ',' in str(data_root):
        raise SystemExit('Dataset root cannot contain commas (historical input syntax).')
    history = REPO / 'reproducibility/main'
    manifest = history / 'code_hashes.txt'
    sources = {}
    for line in manifest.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        if not name.endswith('.py'):
            continue
        if Path(name).name != name:
            raise SystemExit(f'Unexpected source path: {name}')
        source = REPO / 'src/main' / name
        if not source.is_file() or digest(source) != expected:
            raise SystemExit(f'Source verification failed: {name}')
        target = work / name
        if target.exists() and (not target.is_file() or digest(target) != expected):
            raise SystemExit(f'Existing workspace source differs: {target}')
        sources[source] = target
    if len(sources) != 7:
        raise SystemExit('Expected seven historically verified Python scripts.')
    # Read the original one-argument-per-line invocation. Do not split spaces.
    recorded = (history / INVOCATIONS[args.phase] / 'experiment_argv.txt')
    argv = recorded.read_text(encoding='utf-8').splitlines()
    if argv[:3] != ['python', '-u', 'run_all.py']:
        raise SystemExit('Unexpected historical command prefix.')
    start = argv.index('--input') + 1
    stop = argv.index('--prepare-args')
    files = []
    for index in range(start, stop):
        name, paths = argv[index].split('=', 1)
        mapped = []
        for original in paths.split(','):
            if not original.startswith(HISTORICAL_PREFIX):
                raise SystemExit(f'Unexpected historical input: {original}')
            path = data_root / original[len(HISTORICAL_PREFIX):]
            mapped.append(str(path))
            files.append(path)
        argv[index] = name + '=' + ','.join(mapped)
    if args.execute:
        missing = sorted({str(p) for p in files if not p.is_file()})
        if missing:
            raise SystemExit('Missing dataset inputs:\n' + '\n'.join(missing))
    else:
        argv.append('--dry-run')
    # Copy verified sources to the independent workspace, never into raw data.
    work.mkdir(parents=True, exist_ok=True)
    for source, target in sources.items():
        if not target.exists():
            shutil.copy2(source, target)
    print(f'Workspace: {work}', flush=True)
    print(f'Phase: {args.phase}; execute: {args.execute}', flush=True)
    print(f'Input paths: {len(set(files))} distinct files', flush=True)
    subprocess.run([sys.executable, *argv[1:]], cwd=work, check=True)


if __name__ == '__main__':
    main()
