#!/usr/bin/env python3
"""Why does a refit of the campaign not give the recorded score?

``check_reliance.py`` refits a run of the campaign and compares the
Macro-F1 of the refit with the recorded one.  When the two differ, this
script says which of three things happened, for chosen seeds and
pipelines of one recorded experiment.  It reads the campaign and writes
nothing.

1. Training is not repeatable.  The pipeline is fitted twice with the
   same seed; if the two models score the rows differently, no refit can
   be expected to reproduce the record bit for bit.
2. Scoring is not repeatable.  The same fitted model scores the same rows
   several times.  A random forest adds the outputs of its trees with
   ``n_jobs`` threads, in the order in which the threads finish; the sum
   of a row can then differ in its last bits from call to call.
3. Decisions at the threshold.  A row whose score lies on the decision
   threshold up to rounding can fall on either side.  The script counts
   such rows and computes the interval of Macro-F1 that their decisions
   span (every such row decided correctly, or every one wrongly).  If the
   recorded score lies in that interval, record and refit are the same
   model that decided ties differently.  The same is done for the AUROC,
   where equal scores of an attack and a benign row can be ordered
   either way.
4. The scores themselves.  The Brier score does not depend on the
   threshold, and rounding moves it by about 1e-15.  If the Brier score
   of the refit is the recorded one, the refit has the scores of the
   record, whatever was decided for the rows on the threshold.

Usage:
  python refit_diagnosis.py --root CAMPAIGN \
      --results CAMPAIGN/results/<benchmark>/<model> \
      --pipelines B+ID --seeds 55 [--calls 8] [--edge 1e-9]

It must be in the folder of ``check_reliance.py``, whose loader it uses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_reliance as rel  # noqa: E402


def estimator_of(score):
    """The fitted estimator that a scorer of the experiment closes over."""
    for cell in score.__closure__ or ():
        if hasattr(cell.cell_contents, "predict_proba"):
            return cell.cell_contents
    return None


def digest(values: np.ndarray) -> str:
    """A short fingerprint of an array, bit for bit."""
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()
                          ).hexdigest()[:12]


def macro_f1(module, labels, decided, scope: str, prevalence: float) -> float:
    """The Macro-F1 of the experiment for decisions on one scope."""
    if scope == "test":
        return float(module.f1_pair(labels, decided)[0])
    return float(module.standardised_f1(labels, decided, prevalence)[0])


def auroc_span(labels: np.ndarray, logits: np.ndarray, edge: float
               ) -> tuple[float, float, float]:
    """AUROC with equal scores counted as ties, and what the ties span.

    Scores that agree to ``edge`` are treated as equal.  A pair of one
    attack and one benign row with equal scores counts one half; rounding
    in the last bits can order such a pair either way, so the AUROC of a
    call can lie anywhere between "every tied pair ordered wrongly" and
    "every tied pair ordered correctly".  Returns (value, low, high).
    """
    from scipy.stats import rankdata

    positive = labels == 1
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan"), float("nan"), float("nan")
    grid = np.round(logits / edge).astype(np.int64)
    ranks = rankdata(grid, method="average")
    value = (ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    _, inverse = np.unique(grid, return_inverse=True)
    tied = float((np.bincount(inverse, weights=positive.astype(float))
                  * np.bincount(inverse, weights=(~positive).astype(float))
                  ).sum())
    half = tied / (2.0 * n_pos * n_neg)
    return float(value), float(value - half), float(value + half)


def report_environment(manifest: dict) -> None:
    """Recorded against installed versions, processors and thread pools.

    A refit can differ from the record because a library was updated
    after the campaign, or because the number of processors that the
    process may use has changed.  Both are shown, so that they can be
    excluded before anything else.
    """
    import os
    from importlib import metadata

    recorded = manifest.get("environment", {})
    print("Environment (recorded by the campaign -> installed now):")
    for name in ("numpy", "pandas", "torch", "scikit-learn", "xgboost"):
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed = "not installed"
        was = str(recorded.get(name, "not recorded"))
        # The campaign names the build of torch (2.7.1+cu126).
        same = was.split("+")[0] == installed.split("+")[0]
        print(f"  {name:<14}{was:<16}-> {installed:<16}"
              + ("" if same else "  <-- DIFFERENT"))
    print(f"  {'python':<14}{recorded.get('python', 'not recorded'):<16}-> "
          f"{sys.version.split()[0]}")
    # Not in the summaries of the campaign; compare with its
    # reproducibility record (environment.yml, requirements_frozen.txt).
    for name in ("scipy", "joblib", "threadpoolctl", "imbalanced-learn"):
        try:
            print(f"  {name:<14}{'(see record)':<16}-> "
                  f"{metadata.version(name)}")
        except metadata.PackageNotFoundError:
            pass
    usable = (len(os.sched_getaffinity(0))
              if hasattr(os, "sched_getaffinity") else os.cpu_count())
    print(f"  processors: {os.cpu_count()} present, {usable} usable by "
          "this process")
    try:
        from threadpoolctl import threadpool_info
        for pool in threadpool_info():
            print(f"  thread pool: {pool.get('user_api')} "
                  f"{pool.get('internal_api')} {pool.get('version')}, "
                  f"{pool.get('num_threads')} threads"
                  + (f", {pool.get('architecture')}"
                     if pool.get("architecture") else ""))
    except ImportError:
        pass
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "MKL_NUM_THREADS", "OMP_DYNAMIC", "PYTHONHASHSEED"):
        if name in os.environ:
            print(f"  {name}={os.environ[name]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--pipelines", nargs="+", default=["B+ID", "B"])
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--calls", type=int, default=8,
                        help="how often the same model scores the rows")
    parser.add_argument("--edge", type=float, default=1e-9,
                        help="a score this close to the threshold counts "
                        "as lying on it")
    parser.add_argument("--allow-other-data", action="store_true",
                        help="continue although a file does not have the "
                        "recorded SHA-256 (the record then cannot match)")
    args = parser.parse_args()
    import torch

    loader = rel.parse(["--root", str(args.root),
                        "--results", str(args.results)]
                       + (["--allow-other-data"] if args.allow_other_data
                          else []))
    manifest = json.loads((args.results / "summary.json").read_text(
        encoding="utf-8"))
    runs = rel.read_runs(args.results / "runs.csv")
    module = rel.load_module(args.root / "https_ids_leakage_experiment.py",
                             "frozen_experiment")
    cfg = rel.restore_config(module, manifest["config"])
    dataset, outside = rel.build_datasets(module, cfg, manifest, loader)
    prevalence = float(manifest["reference_prevalence"])
    specs = {spec.key: spec for spec in module.DESIGNS["full"]}
    print()
    report_environment(manifest)
    print(f"\n{args.results}: model {cfg.model}, n_jobs {cfg.n_jobs}; "
          f"{args.calls} scoring calls; edge {args.edge:g}")
    for seed in args.seeds:
        for key in args.pipelines:
            spec = specs[key]
            prepared = module.prepare_data(dataset, spec, seed, cfg)
            device = torch.device("cpu")
            first, fitted = module.fit_model(prepared, seed, cfg, device)
            second, _ = module.fit_model(prepared, seed, cfg, device)
            # The partition and the length of the training are recorded
            # too: if they agree and the scores do not, the difference
            # arose after the data were prepared.
            row = runs[key][seed]
            sizes = all(
                abs(float(row[name]) - float(prepared.audit[name])) <= 1e-12
                for name in ("n_train", "n_val", "n_test",
                             "train_attack_frac", "test_attack_frac"))
            print(f"  {key}, seed {seed}: partition as recorded: {sizes}; "
                  f"training length (iterations, rounds or trees) "
                  f"{fitted.get('epochs_run')} against the recorded "
                  f"{row.get('epochs_run')}", flush=True)
            inputs = {"test": (prepared.x_test, prepared.y_test)}
            if outside is not None:
                inputs["external"] = (
                    prepared.preprocessor.transform(outside.design_matrix(
                        spec.use_identifiers, spec.use_behaviour)
                    ).astype(np.float32), outside.labels)
            for scope, (matrix, labels) in inputs.items():
                column = "rep_macro_f1" if scope == "test" else "ext_macro_f1"
                recorded = float(runs[key][seed][column])
                recorded_auc = float(runs[key][seed][
                    "rep_auroc" if scope == "test" else "ext_auroc"])
                logits = [np.asarray(first(matrix), dtype=np.float64)
                          for _ in range(args.calls)]
                other = np.asarray(second(matrix), dtype=np.float64)
                decided = [module.to_labels(v) for v in logits]
                scores = [macro_f1(module, labels, d, scope, prevalence)
                          for d in decided]
                vectors = len({digest(v) for v in logits})
                moving = int((np.stack(decided) != decided[0]).any(0).sum())
                # Two fits are compared on one call each; a difference
                # larger than the call-to-call one is the training's.
                refit_gap = float(np.abs(other - logits[0]).max())
                call_gap = float(max(np.abs(v - logits[0]).max()
                                     for v in logits))
                # Rows on the threshold, and what their decisions span.
                edge = np.abs(logits[0]) <= args.edge
                best, worst = decided[0].copy(), decided[0].copy()
                best[edge] = labels[edge]
                worst[edge] = 1 - labels[edge]
                low = macro_f1(module, labels, worst, scope, prevalence)
                high = macro_f1(module, labels, best, scope, prevalence)
                inside = low - 1e-12 <= recorded <= high + 1e-12
                gap = abs(recorded - scores[0])
                verdict = ("refit equals the record" if gap <= rel.TOLERANCE
                           else "SAME MODEL, ties decided differently"
                           if inside else
                           "NOT explained by rows on the threshold")
                print(f"  {key}, seed {seed}, {scope} ({len(labels)} rows)\n"
                      f"    recorded {recorded:.12f}; refit "
                      f"{scores[0]:.12f}; gap {gap:.3e} -> {verdict}\n"
                      f"    two fits: largest score difference "
                      f"{refit_gap:.1e}; {args.calls} calls of one model: "
                      f"{vectors} distinct score vectors, largest "
                      f"difference {call_gap:.1e}, decisions that change "
                      f"{moving}, Macro-F1 from {min(scores):.12f} to "
                      f"{max(scores):.12f}\n"
                      f"    rows on the threshold: {int(edge.sum())}; "
                      f"their decisions span Macro-F1 {low:.12f} to "
                      f"{high:.12f}; record inside: {inside}", flush=True)
                # The ranking: AUROC of every call, and what equal scores
                # can do to it.
                aucs = [float(module.operating_point(labels, v)[2])
                        for v in logits]
                value, auc_low, auc_high = auroc_span(labels, logits[0],
                                                      args.edge)
                auc_gap = abs(recorded_auc - aucs[0])
                auc_inside = auc_low - 1e-12 <= recorded_auc <= auc_high + 1e-12
                print(f"    AUROC: recorded {recorded_auc:.12f}; refit "
                      f"{aucs[0]:.12f}; gap {auc_gap:.3e}; calls from "
                      f"{min(aucs):.12f} to {max(aucs):.12f}; equal scores "
                      f"span {auc_low:.12f} to {auc_high:.12f}; record "
                      f"inside: {auc_inside}", flush=True)
                # The scores themselves: the Brier score as the experiment
                # records it (class share of the test part itself, the
                # reference prevalence on the external set).
                share = (float(labels.mean()) if scope == "test"
                         else prevalence)
                briers = [float(module.calibration_at(
                    labels, v, share, cfg.calibration_bins)[1])
                    for v in logits]
                text = runs[key][seed].get(
                    "rep_brier" if scope == "test" else "ext_brier", "")
                recorded_brier = float(text) if text else float("nan")
                brier_gap = abs(recorded_brier - briers[0])
                print(f"    Brier score: recorded {recorded_brier:.15f}; "
                      f"refit {briers[0]:.15f}; gap {brier_gap:.1e}; the "
                      f"calls differ by at most "
                      f"{max(briers) - min(briers):.1e} -> the scores are "
                      + ("the record's" if brier_gap <= rel.SAME_SCORES
                         else "NOT the record's (tolerance "
                         f"{rel.SAME_SCORES:g})"), flush=True)
            estimator = estimator_of(first)
            if estimator is not None and hasattr(estimator, "estimators_"):
                # A forest: are the leaf frequencies whole numbers?  If
                # every leaf is pure, the trees' outputs are 0 or 1 and
                # their sum is exact in any order.
                impure = sum(int(((tree.tree_.value[:, 0, :].max(axis=1)
                                   < tree.tree_.value[:, 0, :].sum(axis=1))
                                  & (tree.tree_.children_left == -1)).sum())
                             for tree in estimator.estimators_)
                leaves = sum(int((tree.tree_.children_left == -1).sum())
                             for tree in estimator.estimators_)
                print(f"    forest: {impure} of {leaves} leaves hold both "
                      "classes (their frequencies are fractions, whose sum "
                      "depends on the order of addition)", flush=True)


if __name__ == "__main__":
    main()
