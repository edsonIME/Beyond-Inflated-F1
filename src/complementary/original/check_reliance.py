#!/usr/bin/env python3
"""Which feature groups do the fitted models of the campaign rely on?

The identifier-only baseline shows what a block of features suffices for.
It does not show what a model that was given every feature actually uses.
This script measures that on the models of the campaign themselves, with
no retraining on other inputs:

1. it reads ``summary.json`` and ``runs.csv`` of one experiment folder and
   checks that the prepared files have the SHA-256 recorded there;
2. it loads the frozen experiment script as a module and rebuilds the
   dataset, the partition and the fitted model of a run with the
   experiment's own functions (classical families; the refitted score is
   compared with the recorded one, as ``check_partitions.py`` does);
3. for one group of columns at a time it permutes the rows of that group,
   jointly for all its columns, in the test part and in the external set,
   and scores the unchanged model again.  The drop of the score is the
   reliance of that model on the group in that scope (permutation
   importance of a group: Breiman, 2001; Fisher et al., 2019).

Groups: the shortcut-candidate groups declared in ``feature_ablation.py``
(time, addresses, ports, ...), the two blocks as wholes, the behavioural
features named with ``--features``, the behavioural features that are
undefined in at least one row (``incomplete``) and, with
``--each-feature``, every behavioural feature on its own.

Reading the result.  A large drop shows that the model uses the group.
A small drop does not show that the group is irrelevant: when two groups
carry the same information a model may use either, and permuting one
leaves the other.  The retrained arms of ``feature_ablation.py`` answer
that side of the question; the two are meant to be read together.

Scores: Macro-F1 on the test part of the pipeline as it is (the reported
score) and on the external set at the reference prevalence, and the AUROC
on both, as in ``runs.csv``.

Nothing is written unless ``--out`` is given, and nothing inside the
campaign folder is touched.

Examples (CAMPAIGN holds prepared/, results/ and the frozen script):
    python check_reliance.py --root CAMPAIGN \\
        --results CAMPAIGN/results/tqhc2_loto_A/xgb --all-seeds \\
        --out reliance_tqhc2_loto_A_xgb.csv
    python check_reliance.py --root CAMPAIGN \\
        --results CAMPAIGN/results/pqc_shift/rf --pipelines B \\
        --features e2c_total_bytes --each-feature --all-seeds \\
        --out reliance_pqc_shift_rf.csv
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import fnmatch
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
# The fidelity check compares a refitted score with the recorded one.
TOLERANCE = 1e-6
SCOPES = ("test", "external")


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(path: Path, name: str) -> ModuleType:
    """Import a script as a module without writing a bytecode cache."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def restore_config(module: ModuleType, stored: dict[str, Any]) -> Any:
    """Rebuild the ``ExperimentConfig`` that ``summary.json`` recorded."""
    names = {f.name for f in dataclasses.fields(module.ExperimentConfig)}
    unknown = sorted(set(stored) - names)
    if unknown:
        raise SystemExit("summary.json was written by another version of "
                         f"the experiment (unknown settings: {unknown}).")
    values = {name: tuple(value) if isinstance(value, list) else value
              for name, value in stored.items()}
    return module.ExperimentConfig(**values)


def read_runs(path: Path) -> dict[str, dict[int, dict[str, str]]]:
    """Read runs.csv as ``{pipeline: {seed: row}}``."""
    table: dict[str, dict[int, dict[str, str]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table.setdefault(row["pipeline"], {})[int(row["seed"])] = row
    return table


def build_datasets(module: ModuleType, cfg: Any, manifest: dict[str, Any],
                   args: argparse.Namespace) -> tuple[Any, Any]:
    """The benchmark and the external set, built as the experiment did."""
    recorded = manifest.get("inputs") or []
    if not recorded and args.csv is None:
        # Synthetic control: the experiment generated its data.
        stored = manifest.get("synthetic_config") or {}
        synthetic = module.SyntheticConfig(**{
            key: tuple(value) if isinstance(value, list) else value
            for key, value in stored.items()})
        options = module.build_schema_options(
            module.parse_args(["--model", cfg.model]))
        frame = module.generate_synthetic_https_flows(
            synthetic, cfg.data_seed)
        other = module.generate_synthetic_https_flows(
            synthetic, cfg.data_seed + 1, external=True)
    else:
        csv_path = args.csv or args.root / recorded[0]["path"]
        external = args.external_csv
        if external is None and len(recorded) > 1:
            external = args.root / recorded[1]["path"]
        schema_path = args.schema or csv_path.with_name(
            csv_path.name.replace("_benchmark.csv", "_schema.json"))
        for path, entry in zip((csv_path, external), recorded):
            if path is None:
                continue
            if not path.exists():
                raise SystemExit(f"{path} not found; pass --root or --csv.")
            same = sha256_of(path) == entry["sha256"]
            print(f"{path}: SHA-256 "
                  + ("as recorded by the campaign" if same else
                     "DIFFERS from the one recorded by the campaign"))
            if not same and not args.allow_other_data:
                raise SystemExit("These are not the files of the campaign; "
                                 "pass --allow-other-data to continue.")
        options = module.build_schema_options(module.parse_args(
            ["--csv", str(csv_path), "--schema", str(schema_path),
             "--model", cfg.model]))
        frame = module.read_flow_csvs([csv_path])
        other = (None if external is None
                 else module.read_flow_csvs([external]))
    schema = module.resolve_schema(frame, options)
    dataset = module.build_dataset(frame, schema, options, cfg, "benchmark")
    outside = None
    if other is not None:
        outside = module.build_dataset(
            other, schema, options, cfg, "external capture",
            dataset.info["identifier_kinds"])
    return dataset, outside


def encoded_names(column: str, kind: str) -> list[str]:
    """Names of the model inputs that one identifier column becomes."""
    if kind == "ipv4":
        return [f"{column}_octet{i}" for i in range(1, 5)]
    return [f"{column}_hash"] if kind == "hash" else [column]


def column_groups(dataset: Any, outside: Any, declared: dict[str, Any],
                  args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Groups of columns of the design matrix, as index lists.

    The design matrix is the behavioural block followed by the block of
    shortcut candidates, in the order of ``behavior_names`` and
    ``identifier_names``.
    """
    behaviour = list(dataset.behavior_names)
    names = behaviour + list(dataset.identifier_names)
    position = {name: index for index, name in enumerate(names)}
    groups: dict[str, dict[str, Any]] = {}

    def add(label: str, members: Sequence[str], block: str) -> None:
        if members:
            groups[label] = {"block": block,
                             "columns": [position[m] for m in members]}

    add("behaviour (all)", behaviour, "behaviour")
    add("shortcut candidates (all)", dataset.identifier_names, "shortcut")
    kinds = dataset.info["identifier_kinds"]
    for group, patterns in declared.items():
        members = [name for column, kind in kinds.items()
                   if any(fnmatch.fnmatchcase(column, p) for p in patterns)
                   for name in encoded_names(column, kind)]
        add(f"candidates: {group}", members, "shortcut")
    for feature in args.features or []:
        if feature not in behaviour:
            raise SystemExit(f"{feature!r} is not a behavioural feature.")
        add(f"feature: {feature}", [feature], "behaviour")
    undefined = np.isnan(dataset.behavior).any(axis=0)
    if outside is not None:
        undefined |= np.isnan(outside.behavior).any(axis=0)
    add("incomplete (behavioural features with an undefined value)",
        [name for name, flag in zip(behaviour, undefined) if flag],
        "behaviour")
    if args.each_feature:
        if len(behaviour) > args.max_features:
            raise SystemExit(
                f"--each-feature: {len(behaviour)} behavioural features "
                f"exceed --max-features {args.max_features}.")
        for feature in behaviour:
            add(f"feature: {feature}", [feature], "behaviour")
    return groups


def scores_of(module: ModuleType, labels: np.ndarray, logits: np.ndarray,
              scope: str, prevalence: float) -> tuple[float, float]:
    """(Macro-F1, AUROC) of a scored scope, as the experiment records them.

    The test part is scored as it is (the reported score), the external
    set at the reference prevalence.
    """
    decided = module.to_labels(logits)
    macro = (module.f1_pair(labels, decided)[0] if scope == "test"
             else module.standardised_f1(labels, decided, prevalence)[0])
    return float(macro), float(module.operating_point(labels, logits)[2])


def reliance(module: ModuleType, cfg: Any, dataset: Any, outside: Any,
             spec: Any, seed: int, groups: dict[str, dict[str, Any]],
             runs: dict[str, dict[int, dict[str, str]]], prevalence: float,
             repeats: int) -> list[dict[str, Any]]:
    """Refit one pipeline for one seed and permute one group at a time."""
    import torch  # Imported here: only needed when models are refitted.

    prepared = module.prepare_data(dataset, spec, seed, cfg)
    score, _ = module.fit_model(prepared, seed, cfg, torch.device("cpu"))
    inputs = {"test": (prepared.x_test, prepared.y_test)}
    if outside is not None:
        inputs["external"] = (
            prepared.preprocessor.transform(outside.design_matrix(
                spec.use_identifiers, spec.use_behaviour)
            ).astype(np.float32), outside.labels)
    run = runs.get(spec.key, {}).get(seed, {})
    records: list[dict[str, Any]] = []
    for scope_index, (scope, (matrix, labels)) in enumerate(inputs.items()):
        base_f1, base_auc = scores_of(module, labels, score(matrix), scope,
                                      prevalence)
        column = "rep_macro_f1" if scope == "test" else "ext_macro_f1"
        note, gap = "no record in runs.csv", float("nan")
        if run.get(column, "") != "":
            gap = abs(float(run[column]) - base_f1)
            note = (f"recorded {float(run[column]):.6f}, difference "
                    f"{gap:.2e}" + ("" if gap <= TOLERANCE else
                                    "  <-- NOT the campaign's model"))
        print(f"    {spec.key}, seed {seed}, {scope}: refitted Macro-F1 "
              f"{base_f1:.6f} ({note})")
        for group_index, (label, group) in enumerate(groups.items()):
            # A block that the pipeline masks is constant: nothing to
            # permute, and no reliance to measure.
            if group["block"] == "shortcut" and not spec.use_identifiers:
                continue
            if group["block"] == "behaviour" and not spec.use_behaviour:
                continue
            columns = group["columns"]
            f1s, aucs = [], []
            for repeat in range(repeats):
                rng = np.random.default_rng(
                    [seed, scope_index, group_index, repeat])
                shuffled = matrix.copy()
                order = rng.permutation(matrix.shape[0])
                # One permutation of the rows for all columns of the
                # group: the group keeps its internal structure and
                # loses its link with the label and the other columns.
                shuffled[:, columns] = matrix[order][:, columns]
                f1, auc = scores_of(module, labels, score(shuffled), scope,
                                    prevalence)
                f1s.append(f1)
                aucs.append(auc)
            records.append({
                "pipeline": spec.key, "seed": seed, "scope": scope,
                "refit_gap": gap, "group": label, "columns": len(columns),
                "baseline_macro_f1": base_f1,
                "permuted_macro_f1": float(np.mean(f1s)),
                "drop_macro_f1": base_f1 - float(np.mean(f1s)),
                "sd_over_repeats": float(np.std(f1s, ddof=1))
                if repeats > 1 else float("nan"),
                "baseline_auroc": base_auc,
                "permuted_auroc": float(np.mean(aucs)),
                "drop_auroc": base_auc - float(np.mean(aucs)),
                "repeats": repeats,
            })
    return records


def print_summary(table: pd.DataFrame) -> None:
    """Mean drop per group over the seeds, largest first."""
    for (pipeline, scope), part in table.groupby(["pipeline", "scope"],
                                                 sort=False):
        seeds = part["seed"].nunique()
        base = part.groupby("seed")["baseline_macro_f1"].first()
        print(f"\n  {pipeline}, {scope} ({seeds} seeds): Macro-F1 "
              f"{base.mean():.3f} unpermuted")
        print(f"    {'group':<58}{'cols':>5}{'drop':>9}{'min':>9}{'max':>9}"
              f"{'AUROC drop':>12}")
        stats = part.groupby("group", sort=False).agg(
            columns=("columns", "first"), drop=("drop_macro_f1", "mean"),
            low=("drop_macro_f1", "min"), high=("drop_macro_f1", "max"),
            auroc=("drop_auroc", "mean"))
        for label, row in stats.sort_values("drop", ascending=False
                                            ).iterrows():
            print(f"    {str(label):<58}{int(row['columns']):>5}"
                  f"{row['drop']:>+9.3f}{row['low']:>+9.3f}"
                  f"{row['high']:>+9.3f}{row['auroc']:>+12.3f}")


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Refit runs of the campaign and measure, by permuting "
        "one group of columns at a time, what the fitted models rely on.")
    parser.add_argument("--results", type=Path, required=True,
                        help="folder of one experiment, with summary.json "
                        "and runs.csv (e.g. results/tqhc2_loto_A/xgb)")
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="folder that the recorded input paths are "
                        "relative to (default: current folder)")
    parser.add_argument("--experiment", type=Path, default=None,
                        help="the frozen experiment script (default: "
                        "<root>/https_ids_leakage_experiment.py)")
    parser.add_argument("--groups-from", type=Path,
                        default=HERE / "feature_ablation.py",
                        help="script that declares the groups of shortcut "
                        "candidates (default: feature_ablation.py next to "
                        "this file)")
    parser.add_argument("--benchmark", default=None,
                        help="benchmark name, which selects the declared "
                        "groups (default: the folder above the family, "
                        "e.g. tqhc2_loto_A)")
    parser.add_argument("--pipelines", nargs="+", default=["B+ID", "B"],
                        choices=["B", "B+ID", "ID-ONLY"],
                        help="pipelines to refit (default: B+ID and B)")
    parser.add_argument("--seeds", type=int, nargs="*", default=None,
                        help="seeds to refit (default: the first three)")
    parser.add_argument("--all-seeds", action="store_true",
                        help="refit every run of runs.csv")
    parser.add_argument("--repeats", type=int, default=5,
                        help="permutations per group, scope and run "
                        "(default 5)")
    parser.add_argument("--features", nargs="+", default=None,
                        help="behavioural features to permute one by one")
    parser.add_argument("--each-feature", action="store_true",
                        help="permute every behavioural feature on its own")
    parser.add_argument("--max-features", type=int, default=60,
                        help="refuse --each-feature above this many "
                        "behavioural features (default 60)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="benchmark file, if not the recorded one")
    parser.add_argument("--external-csv", type=Path, default=None)
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--allow-other-data", action="store_true",
                        help="continue although a file does not have the "
                        "recorded SHA-256")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the records to this CSV file")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Refit the chosen runs and tabulate the reliance on every group."""
    args = parse(argv)
    manifest = json.loads(
        (args.results / "summary.json").read_text(encoding="utf-8"))
    runs = read_runs(args.results / "runs.csv")
    module = load_module(
        args.experiment or args.root / "https_ids_leakage_experiment.py",
        "frozen_experiment")
    cfg = restore_config(module, manifest["config"])
    if cfg.model in module.NETWORK_FAMILIES:
        raise SystemExit("Refits support logreg, rf and xgb; the networks "
                         "need the campaign's graphics processor.")
    benchmark = args.benchmark or args.results.resolve().parent.name
    declared = load_module(args.groups_from, "ablation_plan").GROUPS.get(
        benchmark.split("_")[0], {})
    dataset, outside = build_datasets(module, cfg, manifest, args)
    groups = column_groups(dataset, outside, declared, args)
    prevalence = float(manifest["reference_prevalence"])
    seeds = sorted(runs.get("B", {}))
    if not args.all_seeds:
        seeds = args.seeds if args.seeds else seeds[:3]
    specs = {spec.key: spec for spec in module.DESIGNS["full"]}
    print(f"\nExperiment: {args.results} (benchmark {benchmark}, model "
          f"{cfg.model}); {len(seeds)} seeds, {args.repeats} permutations "
          f"per group; {len(groups)} groups:")
    for label, group in groups.items():
        print(f"  {label}: {len(group['columns'])} columns")
    records: list[dict[str, Any]] = []
    for seed in seeds:
        for key in args.pipelines:
            records += reliance(module, cfg, dataset, outside, specs[key],
                                seed, groups, runs, prevalence, args.repeats)
    table = pd.DataFrame(records)
    table.insert(0, "model", cfg.model)
    table.insert(0, "benchmark", benchmark)
    print_summary(table)
    # Fidelity: one refit per pipeline, seed and scope.
    refits = table.groupby(["pipeline", "seed", "scope"])["refit_gap"].first()
    faithful = int((refits <= TOLERANCE).sum())
    print(f"\nFidelity of the refits: {faithful} of {len(refits)} scores "
          "equal the recorded ones"
          + ("." if faithful == len(refits) else
             "; THE OTHERS ARE NOT THE MODELS OF THE CAMPAIGN (other "
             "library versions or other data): do not use their rows."))
    print("\nA drop is the Macro-F1 of the unchanged model minus its "
          "Macro-F1 after the rows of the group were permuted (mean over "
          "the permutations of a run; then mean, minimum and maximum over "
          "the runs).  A negative drop means that the model scores higher "
          "without the link between the group and the other columns: at "
          "the fixed threshold the group moved its decisions the wrong "
          "way in that scope; the AUROC column separates ranking from "
          "threshold.")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.out, index=False)
        print(f"Records written to {args.out}")


if __name__ == "__main__":
    main()
