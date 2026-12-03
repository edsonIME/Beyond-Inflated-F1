#!/usr/bin/env python3
"""Reconstruct the partitions of selected runs and show what they contain.

``runs.csv`` records, for every run and pipeline, the size and the class
ratio of the test part, but not which traffic families the test part
holds.  Where the attack class of a benchmark sits in a few large sessions
(BCCC-UDP-QUIC-IDS-2025: one flood and seven small attack families), that
is the missing piece: a session-level test part that receives none of the
large sessions is scored on other attacks than a test part that does.

This script rebuilds the partitions with the experiment's own code, so that
nothing is re-implemented:

1. it reads ``summary.json`` of one experiment folder and checks that the
   prepared files on disk have the SHA-256 recorded there;
2. it loads the frozen experiment script as a module, restores the stored
   configuration and builds the dataset exactly as the experiment did;
3. for every requested seed it calls ``make_split`` for the session split
   (control) and for the row split, and tabulates rows, sessions and attack
   share per traffic family and partition;
4. it compares the reconstructed sizes and class ratios with ``runs.csv``
   (fidelity check: a mismatch means that the reconstruction is not the
   partition of the campaign and its output must not be used);
5. with ``--retrain`` it also refits the control and the row-split ablation
   for those seeds (classical families only) and reports the share of rows
   flagged as attack per traffic family, on the test part and on the
   external set, under the two decision rules of the experiment: the fixed
   threshold and the prior-corrected rule.  The refitted score and the
   refitted true positive rates are compared with those in ``runs.csv``.

Nothing is written unless ``--out`` is given: the experiment's results are
never touched and no bytecode cache is created next to the experiment
script, so the script can be kept outside the campaign folder and pointed
at it with ``--root``.  Without ``--retrain`` it only reads files and takes
seconds.

Example (CAMPAIGN is the folder with prepared/, results/ and the frozen
experiment script):
    python check_partitions.py --root CAMPAIGN \\
        --results CAMPAIGN/results/bccc_udp/logreg
    python check_partitions.py --root CAMPAIGN \\
        --results CAMPAIGN/results/bccc_quic/logreg --retrain \\
        --out bccc_quic_logreg.csv
    python check_partitions.py --root CAMPAIGN \\
        --results CAMPAIGN/results/pqc_shift/xgb --retrain --all-seeds \\
        --pipelines B --brief --out pqc_shift_xgb.csv
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.util
import json
import statistics
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

import numpy as np
import pandas as pd

CONTROL = "B"
ROW_SPLIT = "B+ROWSPLIT"
PARTS = ("train", "val", "test")
# A run is selected by default when the control's reported Macro-F1 lies
# more than this far below the median of its runs.
LOW_RUN_MARGIN = 0.10
# The fidelity check compares floats written to runs.csv with recomputed ones.
TOLERANCE = 1e-9


def large_attack_sessions(labels: np.ndarray, groups: np.ndarray,
                          coverage: float) -> pd.Series:
    """The largest attack sessions that together hold ``coverage`` of the
    attack rows, as a series ``session -> rows`` (largest first)."""
    sizes = pd.Series(groups[labels == 1]).value_counts()
    reached = sizes.cumsum() / max(1, int(sizes.sum()))
    count = int((reached < coverage).sum()) + 1
    return sizes.head(count)


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_experiment(path: Path) -> ModuleType:
    """Import the frozen experiment script as a module.

    The script runs nothing on import.  It is registered in ``sys.modules``
    before execution because its dataclasses look their module up there.
    Writing a bytecode cache is switched off, so that importing leaves the
    folder of a frozen campaign exactly as it was.
    """
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozen_experiment", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import the experiment script {path}.")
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


def low_runs(runs: dict[str, dict[int, dict[str, str]]]) -> list[int]:
    """Seeds whose control score lies far below the median of the runs."""
    scores = {seed: float(row["rep_macro_f1"])
              for seed, row in runs.get(CONTROL, {}).items()}
    if not scores:
        return []
    floor = statistics.median(scores.values()) - LOW_RUN_MARGIN
    return sorted(seed for seed, score in scores.items() if score < floor)


class Benchmark:
    """The dataset as the experiment built it, with the family of each row."""

    def __init__(self, module: ModuleType, cfg: Any, csv_path: Path,
                 external_path: Path | None, schema_path: Path,
                 family_col: str) -> None:
        arguments = ["--csv", str(csv_path), "--schema", str(schema_path),
                     "--model", cfg.model]
        if external_path is not None:
            arguments += ["--external-csv", str(external_path)]
        self.module, self.cfg = module, cfg
        self.options = module.build_schema_options(
            module.parse_args(arguments))
        frame = module.read_flow_csvs([csv_path])
        self.schema = module.resolve_schema(frame, self.options)
        self.dataset = module.build_dataset(
            frame, self.schema, self.options, cfg, "benchmark")
        self.family = self._families(frame, self.dataset, family_col)
        self.external = None
        self.external_family = np.zeros(0, dtype=object)
        if external_path is not None:
            other = module.read_flow_csvs([external_path])
            self.external = module.build_dataset(
                other, self.schema, self.options, cfg, "external capture",
                self.dataset.info["identifier_kinds"])
            self.external_family = self._families(
                other, self.external, family_col)

    def _families(self, frame: pd.DataFrame, dataset: Any,
                  family_col: str) -> np.ndarray:
        """Family of every row that the experiment kept, in its row order.

        ``build_dataset`` drops the rows without a single finite
        behavioural feature.  The same rule is applied here, and the
        labels of the kept rows are compared with the dataset's, so that a
        misalignment cannot go unnoticed.
        """
        if family_col not in frame.columns:
            raise SystemExit(f"The prepared file has no column "
                             f"{family_col!r}; pass --family-col.")
        behaviour = frame[list(self.schema.features)].apply(
            pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        keep = np.isfinite(behaviour).any(axis=1)
        labels = self.module.binarise_labels(
            frame[self.schema.label], self.options.benign_labels)[keep]
        if (labels.size != dataset.labels.size
                or not np.array_equal(labels, dataset.labels)):
            raise SystemExit(
                "The rows of the prepared file could not be aligned with "
                "the dataset of the experiment (the experiment kept "
                f"{dataset.labels.size} rows, this script {labels.size}).")
        return frame.loc[keep, family_col].astype(str).to_numpy()


def describe_benchmark(bench: Benchmark, coverage: float) -> str:
    """Rows, sessions and the largest sessions of every traffic family."""
    data = bench.dataset
    frame = pd.DataFrame({"family": bench.family, "session": data.groups,
                          "label": data.labels})
    lines = [f"Benchmark: {len(frame):,} rows, {frame['session'].nunique():,}"
             f" sessions, attack share {100 * data.labels.mean():.2f}%",
             "", f"{'family':<18s}{'label':>6s}{'rows':>9s}{'sessions':>10s}"
             f"{'largest sessions (rows)':>28s}"]
    for family, group in sorted(frame.groupby("family"),
                                key=lambda item: -len(item[1])):
        sizes = group["session"].value_counts()
        head = ", ".join(str(int(size)) for size in sizes.head(5))
        lines.append(f"{family:<18s}{int(group['label'].max()):>6d}"
                     f"{len(group):>9,d}{sizes.size:>10,d}   {head}")
    large = large_attack_sessions(data.labels, data.groups, coverage)
    lines += ["", f"Large attack sessions: the {large.size} largest hold "
              f"{100 * coverage:.0f}% of the {int(data.labels.sum()):,} "
              f"attack rows (sizes {int(large.iloc[0]):,} .. "
              f"{int(large.iloc[-1]):,} rows)."]
    return "\n".join(lines)


def composition(bench: Benchmark, split: Any,
                coverage: float) -> pd.DataFrame:
    """Rows and sessions per family and partition, and seen-session shares."""
    data = bench.dataset
    large = set(large_attack_sessions(data.labels, data.groups,
                                      coverage).index)
    train_sessions = np.unique(data.groups[split.train])
    records = []
    for part, rows in zip(PARTS, split):
        families, sessions = bench.family[rows], data.groups[rows]
        for family in sorted(set(bench.family)):
            mask = families == family
            if not mask.any():
                continue
            own = sessions[mask]
            records.append({
                "part": part, "family": family, "rows": int(mask.sum()),
                "sessions": int(np.unique(own).size),
                "large_attack_sessions": int(len(large & set(own))),
                "rows_from_train_sessions": float(
                    np.isin(own, train_sessions).mean()),
            })
    return pd.DataFrame(records)


def print_composition(table: pd.DataFrame, labels: np.ndarray,
                      split: Any) -> None:
    """Print the composition of one reconstructed partition."""
    for part, rows in zip(PARTS, split):
        subset = table[table["part"] == part]
        print(f"    {part:<5s} {rows.size:>8,d} rows, attack share "
              f"{100 * labels[rows].mean():6.2f}%, large attack sessions "
              f"{int(subset['large_attack_sessions'].sum())}")
        for row in subset.sort_values("rows", ascending=False).itertuples():
            seen = ("" if part == "train" else
                    f"   {100 * row.rows_from_train_sessions:5.1f}% of rows "
                    "from sessions seen in training")
            print(f"        {row.family:<18s}{row.rows:>8,d} rows in "
                  f"{row.sessions:>6,d} sessions{seen}")


def fidelity(runs: dict[str, dict[int, dict[str, str]]], pipeline: str,
             seed: int, labels: np.ndarray, split: Any) -> bool:
    """Compare a reconstructed partition with the record of the campaign."""
    row = runs.get(pipeline, {}).get(seed)
    if row is None:
        print(f"    fidelity: no record of {pipeline} for seed {seed} in "
              "runs.csv; NOT CHECKED")
        return False
    checks = {
        "n_val": (float(row["n_val"]), float(split.val.size)),
        "n_test": (float(row["n_test"]), float(split.test.size)),
        "test_attack_frac": (float(row["test_attack_frac"]),
                             float(labels[split.test].mean())),
    }
    failed = [name for name, (recorded, rebuilt) in checks.items()
              if abs(recorded - rebuilt) > TOLERANCE]
    verdict = "FAILED for " + ", ".join(failed) if failed else "passed"
    print(f"    fidelity against runs.csv ({pipeline}): {verdict} "
          f"(n_val {split.val.size:,}, n_test {split.test.size:,}, "
          f"attack share of the test part "
          f"{100 * labels[split.test].mean():.2f}%)")
    return not failed


def rates_by_family(predictions: np.ndarray, labels: np.ndarray,
                    family: np.ndarray) -> list[dict[str, Any]]:
    """Share of rows flagged as attack, per traffic family.

    For an attack family this is its true positive rate, for a benign
    family its false positive rate.
    """
    records = []
    for name in sorted(set(family)):
        mask = family == name
        records.append({"family": name, "rows": int(mask.sum()),
                        "label": int(labels[mask].max()),
                        "flagged": float(predictions[mask].mean())})
    return records


def retrain(bench: Benchmark, spec: Any, seed: int, split: Any,
            runs: dict[str, dict[int, dict[str, str]]],
            prevalence: float) -> pd.DataFrame:
    """Refit one pipeline for one seed and score it per traffic family.

    Two decision rules are recorded, as in the experiment: the fixed
    threshold (``fixed``) and the same scores after the offset that moves
    the class prior of the balanced training data to ``prevalence``
    (``prior_corrected``).
    """
    import torch  # Imported here: only needed when models are refitted.

    module, cfg, data = bench.module, bench.cfg, bench.dataset
    prepared = module.prepare_data(data, spec, seed, cfg)
    if not np.array_equal(prepared.y_test, data.labels[split.test]):
        raise SystemExit(f"{spec.key}: the test part of the refit is not "
                         "the reconstructed one.")
    score, _ = module.fit_model(prepared, seed, cfg, torch.device("cpu"))
    offset = module.prior_shift_offset(
        prepared.audit["train_attack_frac"], prevalence)
    logits = score(prepared.x_test)
    decisions = {"fixed": module.to_labels(logits),
                 "prior_corrected": module.to_labels(logits + offset)}
    macro_f1 = module.f1_pair(prepared.y_test, decisions["fixed"])[0]
    run = runs.get(spec.key, {}).get(seed, {})
    recorded = run.get("rep_macro_f1")
    note = "no record in runs.csv"
    if recorded is not None:
        gap = abs(float(recorded) - macro_f1)
        note = (f"recorded {float(recorded):.6f}, difference {gap:.2e}"
                + ("" if gap <= 1e-6 else "  <-- NOT the campaign's model"))
    print(f"    {spec.key}: refitted Macro-F1 on its test part "
          f"{macro_f1:.6f} ({note})")
    records = [dict(record, scope="test", rule=rule)
               for rule, decided in decisions.items()
               for record in rates_by_family(
                   decided, prepared.y_test, bench.family[split.test])]
    if bench.external is not None:
        inputs = prepared.preprocessor.transform(
            bench.external.design_matrix(
                spec.use_identifiers, spec.use_behaviour)).astype(np.float32)
        logits = score(inputs)
        attack = bench.external.labels == 1
        for rule, column in (("fixed", "ext_tpr"),
                             ("prior_corrected", "ext_pc_tpr")):
            decided = module.to_labels(
                logits + (offset if rule == "prior_corrected" else 0.0))
            records += [dict(record, scope="external", rule=rule)
                        for record in rates_by_family(
                            decided, bench.external.labels,
                            bench.external_family)]
            if attack.any() and run.get(column, "") != "":
                rate = float(decided[attack].mean())
                gap = abs(rate - float(run[column]))
                print(f"    {spec.key}: true positive rate on the external "
                      f"set, {rule.replace('_', '-')} rule {rate:.6f} "
                      f"(recorded {float(run[column]):.6f}"
                      + (")" if gap <= 1e-6 else
                         ")  <-- NOT the campaign's model"))
    table = pd.DataFrame(records)
    for scope in ("test", "external"):
        subset = table[table["scope"] == scope]
        if subset.empty:
            continue
        wide = subset.pivot(index=["family", "rows", "label"], columns="rule",
                            values="flagged").reset_index()
        print(f"      {scope} part: share of rows flagged as attack "
              "(fixed threshold; after the prior correction)")
        for row in wide.sort_values(["rows", "family"],
                                    ascending=[False, True]).itertuples():
            kind = "TPR" if row.label == 1 else "FPR"
            print(f"        {row.family:<18s}{row.rows:>8,d} rows   "
                  f"{kind} {row.fixed:.3f}   {row.prior_corrected:.3f}")
    return table


def resolve_inputs(args: argparse.Namespace, manifest: dict[str, Any]
                   ) -> tuple[Path, Path | None, Path]:
    """Locate the prepared files and check them against the recorded hashes."""
    recorded = manifest.get("inputs") or []
    if not recorded and args.csv is None:
        raise SystemExit("summary.json records no input file (synthetic "
                         "control?); pass --csv and --schema.")
    csv_path = args.csv or args.root / recorded[0]["path"]
    external = args.external_csv
    if external is None and len(recorded) > 1:
        external = args.root / recorded[1]["path"]
    schema = args.schema or csv_path.with_name(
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
                             "pass --allow-other-data to continue anyway.")
    return csv_path, external, schema


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Reconstruct the partitions of selected runs with the "
        "experiment's own code and show the traffic families in each part.")
    parser.add_argument("--results", type=Path, required=True,
                        help="folder of one experiment, with summary.json "
                        "and runs.csv (e.g. results/bccc_udp/logreg)")
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="folder that the recorded input paths are "
                        "relative to (default: current folder)")
    parser.add_argument("--experiment", type=Path, default=None,
                        help="the frozen experiment script (default: "
                        "<root>/https_ids_leakage_experiment.py)")
    parser.add_argument("--seeds", type=int, nargs="*", default=None,
                        help="seeds to reconstruct (default: the runs whose "
                        "control score lies more than "
                        f"{LOW_RUN_MARGIN:.2f} below the median)")
    parser.add_argument("--all-seeds", action="store_true",
                        help="reconstruct every run of runs.csv")
    parser.add_argument("--pipelines", nargs="+", default=[CONTROL, ROW_SPLIT],
                        choices=[CONTROL, ROW_SPLIT],
                        help="pipelines to reconstruct (default: both)")
    parser.add_argument("--brief", action="store_true",
                        help="do not print the traffic families of every "
                        "part (they are still written with --out)")
    parser.add_argument("--family-col", default="attack_family",
                        help="column with the traffic family of a row")
    parser.add_argument("--large-coverage", type=float, default=0.95,
                        help="'large' attack sessions are the largest ones "
                        "that together hold this share of the attack rows "
                        "(default 0.95)")
    parser.add_argument("--retrain", action="store_true",
                        help="also refit the control and the row-split "
                        "ablation and report rates per traffic family "
                        "(logreg, rf and xgb only)")
    parser.add_argument("--csv", type=Path, default=None,
                        help="benchmark file, if not the recorded one")
    parser.add_argument("--external-csv", type=Path, default=None)
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--allow-other-data", action="store_true",
                        help="continue although a file does not have the "
                        "recorded SHA-256")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the tables to this CSV file")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Reconstruct, check and describe the partitions of the chosen seeds."""
    args = parse(argv)
    manifest = json.loads(
        (args.results / "summary.json").read_text(encoding="utf-8"))
    runs = read_runs(args.results / "runs.csv")
    csv_path, external, schema = resolve_inputs(args, manifest)
    module = load_experiment(
        args.experiment or args.root / "https_ids_leakage_experiment.py")
    cfg = restore_config(module, manifest["config"])
    if args.retrain and cfg.model in module.NETWORK_FAMILIES:
        raise SystemExit("--retrain supports logreg, rf and xgb; the "
                         "networks need the campaign's graphics processor.")
    bench = Benchmark(module, cfg, csv_path, external, schema,
                      args.family_col)
    print(f"\nExperiment: {args.results} (model {cfg.model}, "
          f"{cfg.n_runs} runs from seed {cfg.base_seed})\n")
    print(describe_benchmark(bench, args.large_coverage))
    seeds = args.seeds if args.seeds else low_runs(runs)
    if args.all_seeds:
        seeds = sorted(runs.get(CONTROL, {}))
    if not seeds:
        print("\nNo run of the control lies far below the median; pass "
              "--seeds to choose runs.")
        return
    specs = {spec.key: spec for spec in module.DESIGNS["full"]}
    labels, groups = bench.dataset.labels, bench.dataset.groups
    tables, all_passed = [], True
    for seed in seeds:
        print(f"\n=== seed {seed} " + "=" * 60)
        for key in args.pipelines:
            spec = specs[key]
            unit = "session" if spec.group_split else "row"
            split = module.make_split(labels, groups, seed, cfg,
                                      by_group=spec.group_split)
            print(f"\n  {key} ({unit}-level split)")
            all_passed &= fidelity(runs, key, seed, labels, split)
            table = composition(bench, split, args.large_coverage)
            if not args.brief:
                print_composition(table, labels, split)
            table.insert(0, "pipeline", key)
            table.insert(0, "seed", seed)
            table.insert(0, "table", "composition")
            tables.append(table)
            if args.retrain:
                rates = retrain(bench, spec, seed, split, runs,
                                float(manifest["reference_prevalence"]))
                rates.insert(0, "pipeline", key)
                rates.insert(0, "seed", seed)
                rates.insert(0, "table", "rates")
                tables.append(rates)
    print("\nFidelity of the reconstruction: "
          + ("every checked partition matches runs.csv." if all_passed else
             "AT LEAST ONE PARTITION DOES NOT MATCH runs.csv; do not use "
             "this output."))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(tables, ignore_index=True).to_csv(args.out, index=False)
        print(f"Tables written to {args.out}")


if __name__ == "__main__":
    main()
