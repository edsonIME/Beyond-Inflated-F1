#!/usr/bin/env python3
"""Check how much the results of a campaign vary between the paired runs.

The tables of the paper report means over 30 paired runs.  A mean is a poor
summary in two situations that the classical campaign showed:

* two or three runs dominate it.  This happens where the attack class sits
  in a few large sessions: a session-level test part can then miss that
  class almost entirely, and the control reports a very low score in that
  run although the model is the same as in the others;
* a score varies strongly between runs.  This happens on scenario
  hold-outs, where runs with identical internal scores can reach very
  different external scores.

This script reads ``<results>/<benchmark>/<model>/runs.csv`` (one row per
run and pipeline) and prints three diagnostics:

1. the composition of the control's own test part over the runs, and the
   runs whose reported Macro-F1 lies far below the median;
2. the paired differences against the control whose mean and median
   disagree;
3. the pipelines whose external Macro-F1 varies strongly between runs.

It only reads files; it is safe to run while experiments are still being
computed (folders without a ``runs.csv`` are skipped).

Example:
    python check_run_spread.py --results results
    python check_run_spread.py --results results --models logreg rf xgb
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path
from typing import Sequence

CONTROL = "B"
# Pipelines compared with the control, in the order of the paper.
PIPELINES = ("B+PREP", "B+SMOTE", "B+ROWSPLIT", "A", "B+ID", "A+ID",
             "ID-ONLY")
SCOPES = ("rep", "real", "ext")
MODEL_ORDER = ("logreg", "rf", "xgb", "mlp", "cnn")

Table = dict[str, dict[int, dict[str, str]]]


def read_runs(path: Path) -> Table:
    """Read one runs.csv as ``{pipeline: {seed: row}}``."""
    table: Table = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            table.setdefault(row["pipeline"], {})[int(row["seed"])] = row
    return table


def number(row: dict[str, str], column: str) -> float:
    """Return one cell as a float; missing or empty cells become NaN."""
    try:
        return float(row.get(column, ""))
    except ValueError:
        return math.nan


def column_of(table: Table, pipeline: str, column: str) -> dict[int, float]:
    """Finite values of one column of one pipeline, by seed."""
    values = {seed: number(row, column)
              for seed, row in table.get(pipeline, {}).items()}
    return {seed: value for seed, value in values.items()
            if math.isfinite(value)}


def discover(results: Path, models: Sequence[str]) -> list[tuple[str, str, Path]]:
    """List ``(benchmark, model, runs.csv)`` for every finished experiment."""
    found = []
    for path in sorted(results.glob("*/*/runs.csv")):
        benchmark, model = path.parent.parent.name, path.parent.name
        if not models or model in models:
            found.append((benchmark, model, path))
    rank = {model: index for index, model in enumerate(MODEL_ORDER)}
    found.sort(key=lambda item: (item[0], rank.get(item[1], len(rank))))
    return found


def points(value: float) -> str:
    """Format a Macro-F1 value or difference in percentage points."""
    return f"{100 * value:+7.2f}"


def test_part_composition(experiments: Sequence[tuple[str, str, Path]],
                          margin: float) -> None:
    """Diagnostic 1: what the control's test part contains, run by run.

    The composition depends on the partition only, so it is printed once
    per benchmark; the low runs are printed for every classifier family.
    """
    print("1. Test part of the control over the runs")
    print("   (rows and attack share: min .. max; low run = reported "
          f"Macro-F1 more than {margin:.2f} below the median)")
    printed: set[str] = set()
    for benchmark, model, path in experiments:
        table = read_runs(path)
        if CONTROL not in table:
            continue
        rows = column_of(table, CONTROL, "n_test")
        share = column_of(table, CONTROL, "test_attack_frac")
        reported = column_of(table, CONTROL, "rep_macro_f1")
        if not rows or not share or not reported:
            continue
        if benchmark not in printed:
            printed.add(benchmark)
            print(f"\n   {benchmark}: {min(rows.values()):,.0f} .. "
                  f"{max(rows.values()):,.0f} rows, attack share "
                  f"{100 * min(share.values()):.1f}% .. "
                  f"{100 * max(share.values()):.1f}% "
                  f"(mean {100 * statistics.mean(share.values()):.1f}%)")
        median = statistics.median(reported.values())
        low = sorted(seed for seed, value in reported.items()
                     if value < median - margin)
        spread = (statistics.stdev(reported.values())
                  if len(reported) > 1 else 0.0)
        line = (f"     {model:6s} reported: mean "
                f"{statistics.mean(reported.values()):.3f}, median "
                f"{median:.3f}, sd {spread:.3f}, low runs {len(low)}")
        print(line)
        for seed in low:
            row = table[CONTROL][seed]
            print(f"       seed {seed}: reported {reported[seed]:.3f}, "
                  f"{number(row, 'n_test'):,.0f} test rows, attack share "
                  f"{100 * number(row, 'test_attack_frac'):.1f}%, "
                  f"TPR {number(row, 'rep_tpr'):.3f} on its test part "
                  f"and {number(row, 'ext_tpr'):.3f} on the external set")


def mean_against_median(experiments: Sequence[tuple[str, str, Path]],
                        gap: float) -> None:
    """Diagnostic 2: paired differences whose mean and median disagree."""
    print("\n2. Paired differences against the control whose mean and "
          f"median differ by more than {100 * gap:.1f} points")
    print("   (percentage points of Macro-F1; 'higher' = runs in which "
          "the pipeline is above the control)\n")
    count = 0
    for benchmark, model, path in experiments:
        table = read_runs(path)
        for pipeline in PIPELINES:
            for scope in SCOPES:
                column = f"{scope}_macro_f1"
                control = column_of(table, CONTROL, column)
                other = column_of(table, pipeline, column)
                seeds = sorted(set(control) & set(other))
                if len(seeds) < 3:
                    continue
                diffs = [other[seed] - control[seed] for seed in seeds]
                mean, median = statistics.mean(diffs), statistics.median(diffs)
                if abs(mean - median) <= gap:
                    continue
                count += 1
                higher = sum(diff > 0 for diff in diffs)
                print(f"   {benchmark:24s} {model:6s} {pipeline:10s} "
                      f"{scope:4s} mean {points(mean)}  median "
                      f"{points(median)}  min {points(min(diffs))}  max "
                      f"{points(max(diffs))}  higher {higher}/{len(diffs)}")
    if not count:
        print("   none")


def external_spread(experiments: Sequence[tuple[str, str, Path]],
                    spread: float) -> None:
    """Diagnostic 3: external scores that vary strongly between runs.

    All runs of an experiment are scored on the same external rows, so the
    variation comes from the training partition and the seed alone.
    """
    print("\n3. External Macro-F1 with a standard deviation above "
          f"{spread:.2f} over the runs\n")
    count = 0
    for benchmark, model, path in experiments:
        table = read_runs(path)
        for pipeline in (CONTROL,) + PIPELINES:
            external = column_of(table, pipeline, "ext_macro_f1")
            if len(external) < 3:
                continue
            values = sorted(external.values())
            deviation = statistics.stdev(values)
            if deviation <= spread:
                continue
            count += 1
            reported = column_of(table, pipeline, "rep_macro_f1")
            internal = (f"{statistics.stdev(reported.values()):.3f}"
                        if len(reported) > 1 else "--")
            print(f"   {benchmark:24s} {model:6s} {pipeline:10s} mean "
                  f"{statistics.mean(values):.3f}  median "
                  f"{statistics.median(values):.3f}  min {values[0]:.3f}  "
                  f"max {values[-1]:.3f}  sd {deviation:.3f}  "
                  f"(sd of the reported score: {internal})")
    if not count:
        print("   none")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and print the three diagnostics."""
    parser = argparse.ArgumentParser(
        description="Spread of the results over the paired runs: test-part "
        "composition of the control, means against medians, and external "
        "scores that vary between runs.")
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="folder with <benchmark>/<model>/runs.csv")
    parser.add_argument("--models", nargs="*", default=[],
                        help="classifier families to include (default: all)")
    parser.add_argument("--low-run-margin", type=float, default=0.10,
                        help="a run is 'low' if its reported Macro-F1 is "
                        "this far below the median (default 0.10)")
    parser.add_argument("--mean-median-gap", type=float, default=0.01,
                        help="report a contrast if its mean and median "
                        "differ by more than this (default 0.01)")
    parser.add_argument("--external-sd", type=float, default=0.05,
                        help="report an external score if its standard "
                        "deviation over the runs exceeds this (default 0.05)")
    args = parser.parse_args(argv)
    experiments = discover(args.results, args.models)
    if not experiments:
        raise SystemExit(f"No runs.csv under {args.results}.")
    print(f"{len(experiments)} experiments under {args.results}\n")
    test_part_composition(experiments, args.low_run_margin)
    mean_against_median(experiments, args.mean_median_gap)
    external_spread(experiments, args.external_sd)


if __name__ == "__main__":
    main()
