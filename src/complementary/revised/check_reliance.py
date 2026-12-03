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

Fidelity.  Every refit is compared with the record of the campaign, and
its Macro-F1 gets one of three statuses (column ``refit_status``):

* ``exact``: the refit gives the recorded score (difference up to 1e-6);
* ``ties``: it gives the recorded score once some rows whose score lies ON
  the decision threshold are decided as benign.  This is the same model.
  A random forest adds the outputs of its trees with several threads, in
  the order in which the threads finish; when leaves hold both classes the
  outputs are fractions, the sum of a row differs in its last bits from
  call to call, and a row whose trees are split evenly falls on either
  side of the threshold.  The status is given only if two things hold.
  First, the recorded TPR and TNR say how many such rows the record
  decided as benign: that number must be whole, no larger than the number
  of rows of that class on the threshold, and must reproduce the recorded
  Macro-F1 (``refit_gap_reconciled``).  Second, the scores themselves
  must be the record's: the Brier score, which does not depend on the
  threshold and which rounding moves by about 1e-15, must equal the
  recorded one up to 1e-9 (``refit_brier_gap``, written to 12 decimals);
* ``mismatch``: neither.  Not the model of the campaign: do not use it.

The AUROC is compared too (``auroc_status``): ``exact`` (difference up to
1e-6); ``ties`` when the recorded value lies within what the pairs of
equal scores can give and the Brier score is the recorded one up to
1e-9; ``mismatch`` otherwise.  The first condition of ``ties`` is an
interval test, because the record does not say how the campaign ordered
equal scores (``refit_auroc_gap`` is the difference itself); the second
makes sure that the scores are the record's.  The column ``faithful`` is
true when both the score and the ranking pass; ``--strict`` makes the
script fail otherwise.

So that the result does not depend on the order of addition, a score
within 1e-9 of the threshold counts as lying on it and is decided as an
attack, which is what the rule of the experiment (logit >= 0) gives when
the sum is exact, and scores closer than 1e-9 count as equal in the
AUROC.  For a model whose scores are the same in every call this changes
nothing, except where two distinct scores, or a score and the threshold,
are closer than 1e-9.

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
# Two scores this close are one score, and a score this close to the
# decision threshold lies on it.  A forest with leaves of both classes
# moves a logit by about 1e-14 from call to call; distinct scores of a
# model are much farther apart than 1e-9.
EDGE = 1e-9
# A refit that differs from the record only in rows on the threshold has
# the scores of the record.  The Brier score does not depend on the
# threshold, and the rounding of a forest moves it by about 1e-15: a
# difference of the Macro-F1 or of the AUROC is put down to rows on the
# threshold or to equal scores only if the Brier score agrees this well.
SAME_SCORES = 1e-9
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


def decide(module: ModuleType, logits: np.ndarray) -> np.ndarray:
    """Decisions of the experiment, with a score on the threshold an attack.

    The experiment decides ``logit >= 0``.  A score within ``EDGE`` of the
    threshold is taken as lying on it, so that the decision of a row does
    not depend on the order in which a forest added its trees.
    """
    return module.to_labels(np.where(np.abs(logits) <= EDGE, 0.0, logits))


def macro_of(module: ModuleType, labels: np.ndarray, decided: np.ndarray,
             scope: str, prevalence: float) -> float:
    """Macro-F1 of decisions: as it is on the test part, and at the
    reference prevalence on the external set, as in ``runs.csv``."""
    if scope == "test":
        return float(module.f1_pair(labels, decided)[0])
    return float(module.standardised_f1(labels, decided, prevalence)[0])


def tied_auroc(labels: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    """AUROC with scores closer than ``EDGE`` counted as equal.

    Returns the AUROC (a pair of one attack and one benign row with equal
    scores counts one half, as in scikit-learn) and the half-width of the
    interval that the equal pairs span: rounding in the last bits can
    order such a pair either way, so the AUROC of one call of the model
    lies within that distance of the returned value.
    """
    positive = labels == 1
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan"), float("nan")
    order = np.argsort(logits, kind="stable")
    # Consecutive scores closer than EDGE form one group of equal scores.
    group = np.concatenate(([0], np.cumsum(np.diff(logits[order]) > EDGE)))
    sizes = np.bincount(group).astype(np.float64)
    last = np.cumsum(sizes)
    mean_rank = (last - sizes + 1.0 + last) / 2.0   # Ranks start at one.
    attacks = np.bincount(group, weights=positive[order].astype(np.float64))
    value = ((mean_rank * attacks).sum() - n_pos * (n_pos + 1) / 2.0
             ) / (float(n_pos) * n_neg)
    half = float((attacks * (sizes - attacks)).sum()
                 ) / (2.0 * float(n_pos) * n_neg)
    return float(value), half


def scores_of(module: ModuleType, labels: np.ndarray, logits: np.ndarray,
              scope: str, prevalence: float) -> tuple[float, float]:
    """Macro-F1 and AUROC of one scope, as the experiment computes them.

    Test part: the Macro-F1 of the rows as they are (``rep_macro_f1``).
    External set: the Macro-F1 at the reference prevalence
    (``ext_macro_f1``).  Scores on the threshold and equal scores are
    treated as ``decide`` and ``tied_auroc`` say.
    """
    return (macro_of(module, labels, decide(module, logits), scope,
                     prevalence), tied_auroc(labels, logits)[0])


def fidelity(module: ModuleType, labels: np.ndarray, logits: np.ndarray,
             scope: str, prevalence: float, run: dict[str, str], bins: int
             ) -> dict[str, Any]:
    """Compare the refitted scores of one scope with the recorded ones.

    The Macro-F1 is ``exact``, ``ties`` or ``mismatch`` (see the module
    docstring).  ``ties`` is not an interval test: the recorded TPR and
    TNR fix how many rows on the threshold the record decided as benign,
    the Macro-F1 of the refit with exactly that many of them decided as
    benign must be the recorded one, and the Brier score of the refit
    must be the recorded one (``SAME_SCORES``).
    """
    prefix = "rep" if scope == "test" else "ext"
    edge = np.abs(logits) <= EDGE
    result: dict[str, Any] = {
        "refit_gap": float("nan"), "refit_gap_reconciled": float("nan"),
        "refit_status": "no record", "tie_rows": int(edge.sum()),
        "tie_flips": 0, "refit_brier_gap": float("nan"),
        "refit_auroc_gap": float("nan"),
        "auroc_status": "no record", "faithful": False}

    def recorded(name: str) -> float:
        text = run.get(f"{prefix}_{name}", "")
        return float(text) if text not in ("", None) else float("nan")

    # The Brier score as the experiment records it: at the class share of
    # the test part itself, and at the reference prevalence on the
    # external set (``run_single``).  NaN if a class is absent.
    share = float(labels.mean()) if scope == "test" else prevalence
    brier_gap = abs(recorded("brier")
                    - float(module.calibration_at(labels, logits, share,
                                                  bins)[1]))
    # Written to 12 decimals: the rounding of a forest (about 1e-16) would
    # otherwise make two runs of this script write different files.
    result["refit_brier_gap"] = round(brier_gap, 12)
    same_scores = bool(brier_gap <= SAME_SCORES)   # False if undefined.
    target = recorded("macro_f1")
    decided = decide(module, logits)
    if not np.isnan(target):
        gap = abs(target - macro_of(module, labels, decided, scope,
                                    prevalence))
        result.update(refit_gap=gap, refit_gap_reconciled=gap,
                      refit_status="exact" if gap <= TOLERANCE
                      else "mismatch")
        tpr, tnr = recorded("tpr"), recorded("tnr")
        if gap > TOLERANCE and edge.any() and not np.isnan([tpr, tnr]).any():
            positive = labels == 1
            tie_attack = np.flatnonzero(edge & positive)
            tie_benign = np.flatnonzero(edge & ~positive)
            # Above, every row on the threshold was decided as an attack.
            # Each one that the record decided as benign lowers the TPR
            # (an attack row) or raises the TNR (a benign row) by one row.
            lost = (decided[positive].mean() - tpr) * positive.sum()
            won = (tnr - (1.0 - decided[~positive].mean())) * (~positive).sum()
            whole = (abs(lost - round(lost)) <= 1e-6
                     and abs(won - round(won)) <= 1e-6)
            lost, won = int(round(lost)), int(round(won))
            if (whole and 0 <= lost <= tie_attack.size
                    and 0 <= won <= tie_benign.size):
                moved = decided.copy()
                moved[tie_attack[:lost]] = 0
                moved[tie_benign[:won]] = 0
                left = abs(target - macro_of(module, labels, moved, scope,
                                             prevalence))
                if left <= TOLERANCE:
                    # The decisions are explained; the status also needs
                    # the scores to be those of the record.
                    result.update(refit_gap_reconciled=left,
                                  tie_flips=lost + won)
                    if same_scores:
                        result["refit_status"] = "ties"
    ranking = recorded("auroc")
    value, half = tied_auroc(labels, logits)
    if not np.isnan(ranking) and not np.isnan(value):
        gap = abs(ranking - value)
        result.update(refit_auroc_gap=gap, auroc_status=(
            "exact" if gap <= TOLERANCE
            else "ties" if gap <= half + 1e-12 and same_scores
            else "mismatch"))
    elif result["refit_status"] != "no record":
        # One class is absent from the scope: no AUROC on either side.
        result["auroc_status"] = ("undefined" if np.isnan(ranking)
                                  and np.isnan(value) else "mismatch")
    # One verdict for a refit: its score and its ranking are the record's,
    # up to rows on the threshold and equal scores.
    result["faithful"] = (
        result["refit_status"] in ("exact", "ties")
        and result["auroc_status"] in ("exact", "ties", "undefined"))
    return result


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
        logits = np.asarray(score(matrix), dtype=np.float64)
        base_f1, base_auc = scores_of(module, labels, logits, scope,
                                      prevalence)
        check = fidelity(module, labels, logits, scope, prevalence, run,
                         cfg.calibration_bins)
        gap = check["refit_gap"]
        column = "rep_macro_f1" if scope == "test" else "ext_macro_f1"
        note = "no record in runs.csv"
        if check["refit_status"] != "no record":
            note = (f"recorded {float(run[column]):.6f}, difference "
                    f"{gap:.2e}")
            if check["refit_status"] == "ties":
                note += (f": same model, the record decides "
                         f"{check['tie_flips']} of {check['tie_rows']} rows "
                         "on the threshold as benign")
            elif check["refit_status"] == "mismatch":
                note += "  <-- NOT the campaign's model"
                if (check["tie_flips"]
                        and check["refit_gap_reconciled"] <= TOLERANCE):
                    # Rows on the threshold would explain the decisions,
                    # but the scores are not the record's.
                    note += (" (Brier score differs by "
                             f"{check['refit_brier_gap']:.1e})")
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
                "refit_gap": gap, "refit_status": check["refit_status"],
                "refit_gap_reconciled": check["refit_gap_reconciled"],
                "tie_rows": check["tie_rows"],
                "tie_flips": check["tie_flips"],
                "refit_brier_gap": check["refit_brier_gap"],
                "refit_auroc_gap": check["refit_auroc_gap"],
                "auroc_status": check["auroc_status"],
                "faithful": check["faithful"],
                "group": label, "columns": len(columns),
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
    parser.add_argument("--strict", action="store_true",
                        help="exit with an error unless every refit is "
                        "faithful: its Macro-F1 is the recorded one or the "
                        "same model with rows on the threshold decided "
                        "otherwise, and its AUROC is the recorded one up "
                        "to equal scores")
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
    refits = table.groupby(["pipeline", "seed", "scope"])[
        ["refit_status", "auroc_status", "faithful", "refit_brier_gap"]
    ].first()
    faithful = int((refits["refit_status"] == "exact").sum())
    ties = int((refits["refit_status"] == "ties").sum())
    others = len(refits) - faithful - ties
    print(f"\nFidelity of the refits: {faithful} of {len(refits)} scores "
          "equal the recorded ones"
          + (f"; {ties} more: the same model, rows on the decision "
             "threshold decided otherwise (refit_status ties)" if ties
             else "")
          + ("." if not others else
             f"; {others}: NOT THE MODEL OF THE CAMPAIGN (other library "
             "versions, other data or another machine); do not use their "
             "rows."))
    ranking = refits["auroc_status"].value_counts()
    print(f"Ranking (AUROC): {int(ranking.get('exact', 0))} of "
          f"{len(refits)} equal the recorded ones, "
          f"{int(ranking.get('ties', 0))} within what equal scores span, "
          f"{int(ranking.get('mismatch', 0))} outside it.")
    same = int((refits["refit_brier_gap"] <= SAME_SCORES).sum())
    print(f"Scores (Brier score, independent of the threshold): {same} of "
          f"{len(refits)} equal the recorded ones up to {SAME_SCORES:g} "
          f"(largest difference {refits['refit_brier_gap'].max():.1e}).")
    unfaithful = int((~refits["faithful"].astype(bool)).sum())
    print(f"Faithful refits (score and ranking): "
          f"{len(refits) - unfaithful} of {len(refits)}.")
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
    if args.strict and unfaithful:
        raise SystemExit(f"--strict: {unfaithful} of {len(refits)} refits "
                         "are not faithful to the record (column faithful).")


if __name__ == "__main__":
    main()
