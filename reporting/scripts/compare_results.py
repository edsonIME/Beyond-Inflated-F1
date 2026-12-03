#!/usr/bin/env python3
"""Compare the results of the same experiments from two machines or versions.

A campaign is reproducible to the extent that a second run of the same code
on the same input files gives the same numbers.  This script measures that
extent.  For every ``<benchmark>/<model>`` folder that exists under both
roots it reports:

* whether the two runs read the same input files (SHA-256 recorded in
  ``summary.json``) and with which settings and library versions;
* the largest absolute difference between the two runs in any mean score,
  in any mean Macro-F1 and in any paired contrast against the control;
* how many of the individual runs (seed and pipeline) have an identical
  reported Macro-F1, and an identical number of training iterations.

With ``--identical`` it instead checks that the ``runs.csv`` files of the
given folders are identical cell by cell (used for repeated runs on one
machine, e.g. with different numbers of threads).

Nothing is written unless ``--out`` is given.

Example:
    python compare_results.py --reference results --other second_machine/results
    python compare_results.py --identical xgb_threads/t1 xgb_threads/t2 xgb_threads/t24
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

CONTRASTS = ("A", "B+PREP", "B+SMOTE", "B+ROWSPLIT", "B+ID", "A+ID",
             "ID-ONLY")
QUANTITIES = ("rep", "real", "ext", "opt")
LIBRARIES = ("python", "numpy", "scikit-learn", "scipy", "xgboost", "torch")


def load(folder: Path) -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, str]]]:
    """Read summary.json and runs.csv (keyed by seed and pipeline)."""
    manifest = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with (folder / "runs.csv").open(newline="", encoding="utf-8") as handle:
        runs = {(row["seed"], row["pipeline"]): row
                for row in csv.DictReader(handle)}
    return manifest, runs


def mean_differences(first: dict[str, Any], second: dict[str, Any]
                     ) -> list[tuple[float, str, str]]:
    """Absolute differences of every mean score present in both summaries."""
    found = []
    for pipeline, entry in first["analysis"]["summary"].items():
        other = second["analysis"]["summary"].get(pipeline, {})
        for name, stats in entry.items():
            twin = other.get(name)
            if (isinstance(stats, dict) and isinstance(twin, dict)
                    and isinstance(stats.get("mean"), float)
                    and isinstance(twin.get("mean"), float)):
                found.append((abs(stats["mean"] - twin["mean"]), pipeline, name))
    return sorted(found, reverse=True)


def contrast(manifest: dict[str, Any], pipeline: str, quantity: str) -> float | None:
    """Mean paired difference against the control for Macro-F1."""
    for item in manifest["analysis"]["comparisons"]:
        if (item["pipeline"] == pipeline and item["quantity"] == quantity
                and item["metric"] == "macro_f1"):
            return float(item["mean_diff"])
    return None


def compare(reference: Path, other: Path) -> list[dict[str, Any]]:
    """Compare every experiment folder that exists under both roots."""
    records = []
    for folder in sorted(other.glob("*/*")):
        twin = reference / folder.parent.name / folder.name
        if not (folder / "summary.json").exists() or not (
                twin / "summary.json").exists():
            continue
        ref, ref_runs = load(twin)
        new, new_runs = load(folder)
        hashes = [a["sha256"] == b["sha256"] for a, b in zip(
            ref.get("inputs", []), new.get("inputs", []))]
        settings = sorted(key for key in ref["config"]
                          if ref["config"][key] != new["config"].get(key))
        gaps = mean_differences(ref, new)
        macro = [gap for gap in gaps if gap[2].endswith("macro_f1")]
        pairs = [(contrast(ref, p, q), contrast(new, p, q))
                 for p in CONTRASTS for q in QUANTITIES]
        worst = max((abs(a - b) for a, b in pairs
                     if a is not None and b is not None), default=float("nan"))
        keys = sorted(set(ref_runs) & set(new_runs))
        same_score = sum(ref_runs[k]["rep_macro_f1"] == new_runs[k]["rep_macro_f1"]
                         for k in keys)
        same_iterations = sum(
            float(ref_runs[k]["epochs_run"]) == float(new_runs[k]["epochs_run"])
            for k in keys)
        versions = {name: (ref.get("environment", {}).get(name),
                           new.get("environment", {}).get(name))
                    for name in LIBRARIES}
        records.append({
            "benchmark": folder.parent.name, "model": folder.name,
            "same_inputs": ("generated" if not hashes else
                            "yes" if all(hashes) else "NO"),
            "settings_that_differ": " ".join(settings) or "none",
            "versions_that_differ": "; ".join(
                f"{name} {a} vs {b}" for name, (a, b) in versions.items()
                if a != b) or "none",
            "max_diff_any_mean": gaps[0][0] if gaps else float("nan"),
            "where": f"{gaps[0][1]} {gaps[0][2]}" if gaps else "",
            "max_diff_macro_f1_mean": macro[0][0] if macro else float("nan"),
            "max_diff_contrast": worst,
            "runs_compared": len(keys),
            "runs_same_reported_score": same_score,
            "runs_same_iterations": same_iterations,
        })
    return records


def identical(folders: Sequence[Path]) -> bool:
    """Check that the runs.csv of all folders equal the first one's."""
    first = (folders[0] / "runs.csv").read_bytes()
    equal = True
    for folder in folders[1:]:
        same = (folder / "runs.csv").read_bytes() == first
        equal &= same
        print(f"{folders[0]} vs {folder}: runs.csv "
              + ("identical" if same else "DIFFERENT"))
    return equal


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and print the comparison."""
    parser = argparse.ArgumentParser(
        description="Compare results of the same experiments from two "
        "machines, library versions or repeated runs.")
    parser.add_argument("--reference", type=Path,
                        help="results root of the campaign")
    parser.add_argument("--other", type=Path,
                        help="results root of the second run")
    parser.add_argument("--identical", type=Path, nargs="+", default=None,
                        help="experiment folders whose runs.csv must be "
                        "identical cell by cell")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the comparison to this CSV file")
    args = parser.parse_args(argv)
    if args.identical:
        raise SystemExit(0 if identical(args.identical) else 1)
    if args.reference is None or args.other is None:
        parser.error("give --reference and --other, or --identical")
    records = compare(args.reference, args.other)
    if not records:
        raise SystemExit("No experiment folder exists under both roots.")
    for record in records:
        print(f"{record['benchmark']:14s} {record['model']:6s} same inputs: "
              f"{record['same_inputs']:9s} max |diff|: any mean "
              f"{record['max_diff_any_mean']:.5f}, Macro-F1 mean "
              f"{record['max_diff_macro_f1_mean']:.5f}, contrast "
              f"{record['max_diff_contrast']:.5f}; identical reported score "
              f"in {record['runs_same_reported_score']}/"
              f"{record['runs_compared']} runs, same iterations in "
              f"{record['runs_same_iterations']}/{record['runs_compared']}")
        print(f"{'':21s} settings that differ: "
              f"{record['settings_that_differ']}; versions that differ: "
              f"{record['versions_that_differ']}")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"Comparison written to {args.out}")


if __name__ == "__main__":
    main()
