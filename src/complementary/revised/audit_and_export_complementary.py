#!/usr/bin/env python3
"""Audit definitive Block P and export the complementary campaign without refits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCHMARKS = ('synthetic', 'tqhc2_loto_A', 'tqhc2_loto_C', 'doh',
              'doh_loro_adguard', 'doh_loro_cloudflare', 'hikari', 'pqc_shift')
MODELS = ('logreg', 'rf', 'xgb')
SEEDS = set(range(42, 72))
TOL = 1e-6
SCORE_TOL = 1e-9
EXPECTED_HASHES = {
    'check_reliance.py': '7ef901a666ab9e4bce2b2ce5e4e9f9302ec0a7040ca1ec36a60f7a3fb606f150',
    'validate_reliance.py': '9bcbd497289f3a08109a2b4a6bc38239ee91608ebceebaf8eb4f68ec95150284',
    'feature_ablation.py': '70ad79ca14fe91b3035e1e3305e190e7e51f24f58cf971f4234e2c2a324fa5f3',
    'run_block_p.py': '6e02be75402828f125d42241a053d885cfef61ca236b9d9824d235e1534d58d2',
    'refit_diagnosis.py': '89c558bbf0bbd73a0b0881216b5bb7230818975638de979bec5c2a012fdfc665',
}
ENGINE_HASH = 'b199492f53872d26d1821f9f08a19f52f659b03a9c3b02a4b3a4c55a4b8b8eed'
FIDS = ('refit_gap', 'refit_gap_reconciled', 'refit_status', 'tie_rows',
        'tie_flips', 'refit_brier_gap', 'refit_auroc_gap', 'auroc_status',
        'faithful', 'baseline_macro_f1', 'baseline_auroc')


def require(condition: bool, message: str) -> None:
    """Raise on any failed audit condition; never silently accept missing data."""
    if not condition:
        raise ValueError(message)


def sha(path: Path) -> str:
    """Hash a file incrementally, including potentially large archives."""
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a nonempty CSV and reject malformed headers or rows."""
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        require(len(fields) == len(set(fields)), f'Duplicate columns: {path}')
        rows = list(reader)
    require(bool(rows), f'Empty CSV: {path}')
    require(all(None not in row and None not in row.values() for row in rows),
            f'Malformed CSV rows: {path}')
    return rows


def number(row: dict[str, str], key: str) -> float:
    """Read a finite numeric field."""
    value = float(row[key])
    require(math.isfinite(value), f'Nonfinite field {key}')
    return value


def plan() -> dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...]]]:
    """Define the 30 intended experiments independently of the manifest."""
    result = {f'{b}_{m}': (b, m, ('B', 'B+ID'), ())
              for b, m in itertools.product(BENCHMARKS, MODELS)}
    for b, m in itertools.product(('pqc_shift', 'bccc_quic'), MODELS):
        extra = ('--pipelines', 'B', '--features', 'e2c_total_bytes', '--each-feature') if b == 'pqc_shift' else ('--pipelines', 'B', '--features', 'PacketsCount')
        result[f'{b}_{m}_features'] = (b, m, ('B',), extra)
    return result


def groups_from_log(path: Path) -> dict[str, int]:
    """Read the complete declared group list in the experiment log."""
    text = path.read_text(encoding='utf-8')
    match = re.search(r';\s*(\d+) groups:\s*\n((?:  [^\n]+: \d+ columns\s*\n)+)', text)
    require(match is not None, f'Group declaration missing: {path}')
    pairs = re.findall(r'^  (.+): (\d+) columns\s*$', match.group(2), re.M)
    result = {name: int(count) for name, count in pairs}
    require(len(result) == int(match.group(1)) == len(pairs), f'Invalid group list: {path}')
    require(all(v > 0 for v in result.values()), f'Empty group: {path}')
    return result


def audit_experiment(name: str, spec: tuple, entry: dict, out: Path,
                     campaign: Path) -> dict[str, Any]:
    """Check CSV identity, every key, group, fidelity field and metric delta."""
    benchmark, model, pipelines, extra = spec
    path = out / f'{name}.csv'
    require(entry['status'] == 'accepted', f'{name}: not accepted')
    require(entry['sha256'] == sha(path), f'{name}: CSV hash mismatch')
    require(entry['check_reliance_sha256'] == EXPECTED_HASHES['check_reliance.py'], f'{name}: scorer version mismatch')
    require(entry['settings'] == {'seeds': 'all', 'repeats': 5}, f'{name}: wrong settings')
    require(entry['seeds'] == 30 and set(entry['pipelines']) == set(pipelines), f'{name}: wrong manifest coverage')
    command = entry['command']
    require('--all-seeds' in command and '--seeds' not in command and '--allow-other-data' not in command, f'{name}: invalid command')
    require(command[command.index('--repeats') + 1] == '5', f'{name}: command repeats')
    require(Path(command[command.index('--root') + 1]).resolve() == campaign.resolve(), f'{name}: command root')
    require(Path(command[command.index('--results') + 1]).resolve() == campaign / 'results' / benchmark / model, f'{name}: command results')
    require(tuple(command[command.index('--repeats') + 2:command.index('--out')]) == extra, f'{name}: wrong feature arguments')
    declared = groups_from_log(out / f'{name}.txt')
    expected_by_pipe = {p: {g: n for g, n in declared.items() if p == 'B+ID' or not (g.startswith('candidates: ') or g == 'shortcut candidates (all)')} for p in pipelines}
    require(all(expected_by_pipe.values()), f'{name}: no groups')
    require('behaviour (all)' in declared, f'{name}: missing behavioural group')
    if extra:
        require('feature: ' + extra[3] in declared, f'{name}: missing named feature')
    base_rows = read_csv(campaign / 'results' / benchmark / model / 'runs.csv')
    historical = {(r['pipeline'], int(r['seed'])): r for r in base_rows}
    require(len(historical) == len(base_rows), f'{name}: duplicate historical runs')
    expected = set(itertools.product(pipelines, SEEDS, ('test', 'external')))
    rows = read_csv(path)
    actual: dict[tuple, list] = defaultdict(list)
    for r in rows:
        require(r['benchmark'] == benchmark and r['model'] == model, f'{name}: wrong model identity')
        require(int(r['repeats']) == 5, f'{name}: wrong repeats')
        key = (r['pipeline'], int(r['seed']), r['scope'])
        require(key in expected, f'{name}: unexpected key {key}')
        require(r['faithful'] == 'True', f'{name}: unfaithful row {key}')
        for metric in ('macro_f1', 'auroc'):
            b = number(r, 'baseline_' + metric)
            p = number(r, 'permuted_' + metric)
            d = number(r, 'drop_' + metric)
            require(0 <= b <= 1 and 0 <= p <= 1 and abs(b-p-d) <= 1e-10, f'{name}: invalid {metric} delta {key}')
        sd = number(r, 'sd_over_repeats')
        require(0 <= sd <= 1, f'{name}: invalid repeat SD')
        actual[key].append(r)
    require(set(actual) == expected, f'{name}: missing pipeline/seed/scope keys')
    exact = ties = auc_ties = 0
    exceptions = []
    brier_warnings = []
    for key, group_rows in sorted(actual.items()):
        p, seed, scope = key
        r = group_rows[0]
        observed_groups = {g['group']: int(g['columns']) for g in group_rows}
        require(len(observed_groups) == len(group_rows) and observed_groups == expected_by_pipe[p], f'{name}: incomplete or duplicate groups {key}')
        require(all(tuple(g[f] for f in FIDS) == tuple(r[f] for f in FIDS) for g in group_rows), f'{name}: inconsistent repeated fidelity fields {key}')
        gap, reconciled, aucgap = (number(r, f) for f in ('refit_gap', 'refit_gap_reconciled', 'refit_auroc_gap'))
        brier = number(r, 'refit_brier_gap')
        require(min(gap, reconciled, aucgap, brier) >= 0 and reconciled <= TOL, f'{name}: invalid fidelity gaps {key}')
        old = historical[(p, seed)]
        prefix = 'rep' if scope == 'test' else 'ext'
        require(abs(abs(float(old[prefix+'_macro_f1'])-float(r['baseline_macro_f1']))-gap) <= 1e-10, f'{name}: historical F1 gap mismatch {key}')
        require(abs(abs(float(old[prefix+'_auroc'])-float(r['baseline_auroc']))-aucgap) <= 1e-10, f'{name}: historical AUROC gap mismatch {key}')
        n_tie, flips = int(r['tie_rows']), int(r['tie_flips'])
        require(0 <= flips <= n_tie, f'{name}: invalid tie counts {key}')
        if r['refit_status'] == 'exact':
            require(gap <= TOL and abs(reconciled-gap) <= 1e-12 and flips == 0, f'{name}: invalid exact status {key}')
            exact += 1
        elif r['refit_status'] == 'ties':
            require(gap > TOL and flips > 0 and brier <= SCORE_TOL + 5e-13, f'{name}: invalid tie status {key}')
            ties += 1
        else:
            raise ValueError(f'{name}: invalid F1 status {key}')
        if r['auroc_status'] == 'exact':
            require(aucgap <= TOL, f'{name}: invalid exact AUROC {key}')
        elif r['auroc_status'] == 'ties':
            require(aucgap > TOL and brier <= SCORE_TOL + 5e-13, f'{name}: invalid AUROC tie {key}')
            auc_ties += 1
        else:
            raise ValueError(f'{name}: unexpected AUROC status {key}')
        record = {'experiment': name, 'pipeline': p, 'seed': seed, 'scope': scope, **{f: r[f] for f in FIDS}}
        if r['refit_status'] == 'ties' or r['auroc_status'] == 'ties':
            exceptions.append(record)
        if brier > SCORE_TOL + 5e-13:
            brier_warnings.append(record)
    require((exact, ties, auc_ties, len(actual)) == (entry['exact'], entry['ties'], entry['auroc_ties'], entry['refits']), f'{name}: manifest totals mismatch')
    return {'records': len(actual), 'csv_rows': len(rows), 'exact': exact, 'ties': ties, 'auroc_ties': auc_ties, 'exceptions': exceptions, 'brier_warnings': brier_warnings, 'sha256': sha(path)}


def main() -> None:
    """Audit the completed run and optionally build a fresh evidence archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home()/'Doutorado/complementary_original_20261202')
    parser.add_argument('--campaign', type=Path, default=Path.home()/'Doutorado/beyond_inflated_f1_v3.0')
    parser.add_argument('--export', action='store_true')
    args = parser.parse_args()
    root, campaign = args.root.resolve(), args.campaign.resolve()
    out, scripts = root/'block_P_v2', root/'scripts_20261203b'
    manifest = json.loads((out/'block_P_manifest.json').read_text())
    require(Path(manifest['root']).resolve() == campaign, 'Wrong campaign root')
    require(sha(campaign/'https_ids_leakage_experiment.py') == ENGINE_HASH, 'Frozen engine hash mismatch')
    for name, expected in EXPECTED_HASHES.items():
        require(sha(scripts/name) == expected, f'Script hash mismatch: {name}')
    for name, expected in manifest['scripts'].items():
        require(sha(scripts/name) == expected, f'Manifest script hash mismatch: {name}')
    # Reconstruct the precise documented Cloudflare-only extension.
    original = (scripts/'run_block_p.py').read_text(encoding='utf-8')
    old = '"doh_loro_adguard", "hikari", "pqc_shift")'
    require(original.count(old) == 1, 'Unexpected original benchmark list')
    extended = original.replace(old, '"doh_loro_adguard", "doh_loro_cloudflare", "hikari", "pqc_shift")', 1).replace('27 experiments', '30 experiments').replace('21 experiments: seven benchmarks', '24 experiments: eight benchmarks')
    require((scripts/'run_block_p_extended.py').read_text(encoding='utf-8') == extended, 'Extended runner differs from documented patch')
    expected_plan = plan()
    require(set(manifest['runs']) == set(expected_plan), 'Unexpected manifest experiment list')
    final_names = {p.stem for p in out.glob('*.csv') if '.' not in p.stem}
    require(final_names == set(expected_plan), 'Unexpected or missing final CSVs')
    sm = json.loads((root/'reproducibility/audit_SM.json').read_text())
    require(sm['status'] == 'PASS' and sm['valid_experiments'] == 210 and sm['observed_rows'] == 29340, 'S/M audit not approved')
    for block, count in [('block_S', 186), ('block_M', 24)]:
        require(len(list((root/block/'results').rglob('summary.json'))) == count, f'{block}: summary count changed')
    require('30 of 30 experiments accepted, 0 not accepted, 0 not run' in (out/'fidelity.txt').read_text(), 'Final fidelity report not complete')
    results = {}
    for name, spec in expected_plan.items():
        results[name] = audit_experiment(name, spec, manifest['runs'][name], out, campaign)
        print(f'[PASS] {name}: {results[name]["records"]} scope records', flush=True)
    totals = {k: sum(v[k] for v in results.values()) for k in ('records', 'csv_rows', 'exact', 'ties', 'auroc_ties')}
    require(totals['records'] == 3240 and totals['exact'] + totals['ties'] == 3240, 'Wrong final totals')
    exceptions = [r for v in results.values() for r in v['exceptions']]
    warnings = [r for v in results.values() for r in v['brier_warnings']]
    report = {'status': 'PASS_WITH_BRIER_REVIEW' if warnings else 'PASS', 'scope': 'CSV integrity, coverage, recorded metrics and consistency; not model refitting', 'experiments': len(results), 'totals': totals, 'exceptions': exceptions, 'brier_warnings': warnings, 'extended_runner_sha256': sha(scripts/'run_block_p_extended.py'), 'manifest_sha256': sha(out/'block_P_manifest.json'), 'results': results, 'sm_audit_sha256': sha(root/'reproducibility/audit_SM.json')}
    stamp = time.strftime('%Y%m%d_%H%M%S')
    audit = root/'reproducibility'/f'audit_P_v2_{stamp}.json'
    with audit.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({k: report[k] for k in ('status', 'experiments', 'totals')}, indent=2))
    print(f'Audit: {audit}')
    for r in exceptions:
        print('TIE:', r['experiment'], r['pipeline'], r['seed'], r['scope'], r['refit_status'], r['auroc_status'], 'raw F1 gap=', r['refit_gap'])
    if warnings:
        print(f'REVIEW: {len(warnings)} Brier gaps exceed 1e-9; inspect audit before export.')
        return
    if not args.export:
        return
    # Keep original and revised evidence, but exclude datasets and caches.
    dirs = ('block_S', 'block_M', 'block_P_v2', 'block_P_v2_pilot', 'reliance', 'scripts', 'scripts_20261203b', 'scripts_20261203a', 'reliance_20261203a', 'trial', 'logs', 'reproducibility')
    suffixes = {'.csv', '.json', '.txt', '.log', '.py', '.md', '.tex', '.pdf', '.png', '.svg', '.yml', '.yaml', '.sha256', '.zip'}
    files = {p for d in dirs for p in (root/d).rglob('*') if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.suffix in suffixes}
    files.update(p for p in root.iterdir() if p.is_file() and not p.is_symlink() and p.suffix in suffixes and not p.name.startswith('COMPLEMENTARY_FINAL_'))
    files.add(Path(__file__).resolve())
    archive = root.parent/f'COMPLEMENTARY_FINAL_{stamp}.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in sorted(files):
            name = str(path.relative_to(root)) if path.is_relative_to(root) else 'audit_tools/'+path.name
            z.write(path, name)
    with zipfile.ZipFile(archive) as z:
        require(z.testzip() is None, 'ZIP integrity failure')
    digest = sha(archive)
    with archive.with_suffix('.zip.sha256').open('x', encoding='utf-8') as handle:
        handle.write(f'{digest}  {archive.name}\n')
    print(f'ZIP: {archive}\nFiles: {len(files)}\nSize: {archive.stat().st_size/2**20:.2f} MiB\nSHA-256: {digest}')


if __name__ == '__main__':
    main()
