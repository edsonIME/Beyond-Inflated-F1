#!/usr/bin/env python3
"""Turn experiment results into LaTeX tables, number macros and figures.

Results are read from ``<results>/<benchmark>/<model>/summary.json``, as
written by ``run_all.py`` (a ``summary.json`` directly inside the
benchmark folder is also accepted and filed under its own model).  For
every benchmark and classifier family, with ``<run>`` =
``<benchmark>_<model>``, the script writes:

* ``scores_<run>.tex``      Macro-F1 and attack-class F1 per test scope
* ``optimism_<run>.tex``    optimism of the reported score, decomposed
* ``audit_<run>.tex``       measured contamination of each pipeline
* ``rates_<run>.tex``       TPR, TNR and AUROC on real rows and externally
* ``calib_<run>.tex``       calibration and the prior-corrected rule
* ``tests_<run>.tex``       paired differences against the control (matrix)
* ``tests_long_<run>.tex``  one row per test (Macro-F1), for the supplement
* ``tests_attack_<run>.tex`` the same for the attack-class F1
* ``numbers_<run>.tex``     ``\\newcommand`` macros for numbers in the text:
                            means from ``summary.json``, and the median,
                            the extremes and the lowest run of every
                            pipeline from ``runs.csv``
* ``fig_scopes_<run>.pdf``  reported, real-row and external Macro-F1

and, across all benchmarks and families:

* ``numbers_grid.tex``       counts, ranges and means over the whole grid
* ``grid_aggregation.tex``   grid means under three weightings
* ``numbers_diagnostics.tex``, ``diag_families.tex``,
  ``diag_rules_<run>.tex`` and ``diag_rowsplit_<run>.tex``
                             composition and rates per traffic family of
                             reconstructed partitions (control and
                             row-split ablation), and undefined values by
                             class (``--diagnostics``)
* ``diag_composition_<benchmark>.tex``
                             what the test part of every run holds, where
                             a record of all partitions exists
* ``GENERATED_BY.txt``       version and hash of this script, and the inputs
* ``datasets.tex``           the benchmarks as the experiment saw them
* ``audit_all.tex``          measured contamination per benchmark
* ``cross_protocol.tex``     protocol effect and optimism of Pipeline A
* ``cross_components.tex``   effect of each single protocol flaw
* ``cross_shortcut.tex``     shortcut candidates and the ID-ONLY baseline
* ``cross_calibration.tex``  operating point, calibration, prior correction
* ``cross_<name>_a.tex``, ``cross_<name>_b.tex``
                             the same four tables in two parts, when they
                             have more rows than fit a page
* ``fig_overview.pdf``       reported against external Macro-F1
* ``supplement_runs.tex``    one section per run for the supplement

Every number in the paper's result section comes from these files, so the
text cannot drift from the data.  Run it again after each experiment:

    python make_paper_tables.py --results results --out paper/tables
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

# Version of the reporting code.  The experiments of a campaign are run with
# a frozen experiment script; this generator only reads their records, and is
# versioned on its own.  ``GENERATED_BY.txt`` in the output folder states
# which version and which file produced the tables.
GENERATOR_VERSION = "3.0.2-dev"

# Order in which pipelines are shown: control, single switches, the full
# leakage-prone protocol, then the two pipelines with shortcut candidates.
ORDER = ("B", "B+PREP", "B+SMOTE", "B+ROWSPLIT", "A", "B+ID", "A+ID",
         "ID-ONLY")
# Classifier families, in the order of the tables, and the configuration
# entry that bounds their training iterations (none for the forest).
MODELS = {"logreg": "LogReg", "rf": "RF", "xgb": "XGBoost", "mlp": "MLP",
          "cnn": "CNN"}
ITERATION_LIMIT = {"mlp": "max_epochs", "cnn": "max_epochs",
                   "xgb": "xgb_rounds", "logreg": "logreg_max_iter"}
# Benchmarks, in the order of the tables: folder-name pattern and label.
BENCHMARKS = (
    (r"synthetic", "Synthetic control"),
    (r"pqc", "PQC-OAV, later runs"),
    (r"pqc_shift", "PQC-OAV, unseen scenarios"),
    (r"tqhc2", "TQH-C2, held-out cells"),
    (r"tqhc2_loto_([A-Za-z])", "TQH-C2, unseen testbed {0}"),
    (r"hikari", "HIKARI-2021, later flows"),
    (r"hikari_loco_bruteforce", "HIKARI-2021, unseen brute force"),
    (r"hikari_loco_probing", "HIKARI-2021, unseen probing"),
    (r"hikari_loco_miner", "HIKARI-2021, unseen miner"),
    (r"hikari_loco_(\w+)", "HIKARI-2021, unseen {0}"),
    (r"doh_strat", "DoHBrw-2020, later flows per resolver"),
    (r"doh", "DoHBrw-2020, later flows in time order"),
    (r"doh_loro_adguard", "DoHBrw-2020, unseen AdGuard"),
    (r"doh_loro_cloudflare", "DoHBrw-2020, unseen Cloudflare"),
    (r"doh_loro_google", "DoHBrw-2020, unseen Google"),
    (r"doh_loro_quad9", "DoHBrw-2020, unseen Quad9"),
    (r"doh_loro_(\w+)", "DoHBrw-2020, unseen {0}"),
    (r"bccc_udp", "BCCC UDP"),
    (r"bccc_quic", "BCCC QUIC"),
)
QUANTITIES = (("rep", "Rep", "Reported"), ("real", "Real", "Real rows"),
              ("ext", "Ext", "External"), ("opt", "Opt", "Optimism"))
SCOPES = (("rep", "Rep"), ("int", "Int"), ("real", "Real"), ("ext", "Ext"))
# Categorical colours (blue, orange, aqua): distinguishable under the
# common colour-vision deficiencies; marker shapes repeat the encoding so
# that the figure also survives a greyscale print.
FIGURE_SERIES = (
    ("rep_macro_f1", "Reported", "#257de0", "o"),
    ("real_macro_f1", r"Real test rows at $\pi_0$", "#f47230", "s"),
    ("ext_macro_f1", r"External capture at $\pi_0$", "#00b894", "^"),
)


# ==========================================================================
# 1. Formatting helpers
# ==========================================================================


def is_number(value: Any) -> bool:
    """True for a finite int or float (JSON stores NaN as ``null``)."""
    return isinstance(value, (int, float)) and math.isfinite(value)


def ordered(keys: Sequence[str]) -> list[str]:
    """Sort pipeline keys by ``ORDER``; unknown keys keep their order."""
    rank = {key: index for index, key in enumerate(ORDER)}
    return sorted(keys, key=lambda key: rank.get(key, len(rank)))


def cell(entry: dict[str, float] | None, digits: int = 3) -> str:
    """Format a mean/std entry as ``0.820 $\\pm$ 0.026``."""
    if not entry or not is_number(entry.get("mean")):
        return "--"
    return f"{entry['mean']:.{digits}f} $\\pm$ {entry['std']:.{digits}f}"


def mean_of(entry: dict[str, float] | None, digits: int = 3,
            sign: bool = False) -> str:
    """Format only the mean of an entry, optionally with its sign."""
    if not entry or not is_number(entry.get("mean")):
        return "--"
    return signed(entry["mean"], digits) if sign else (
        f"{entry['mean']:.{digits}f}")


def signed_text(value: float, digits: int = 3) -> str:
    """``+0.123`` or ``-0.123``; a value that rounds to zero has no sign."""
    if round(value, digits) == 0:
        return f"{0:.{digits}f}"
    return f"{value:+.{digits}f}"


def signed(value: Any, digits: int = 3) -> str:
    """Format a signed number in math mode."""
    return f"${signed_text(value, digits)}$" if is_number(value) else "--"


def percent(value: Any) -> str:
    """Format a fraction as a percentage."""
    return f"{100 * value:.1f}\\%" if is_number(value) else "--"


def thousands(value: int) -> str:
    """Format an integer with LaTeX-safe thousands separators."""
    return f"{value:,}".replace(",", "{,}")


def p_value(value: Any) -> str:
    """Format a p-value, in scientific notation when it is tiny."""
    if not is_number(value):
        return "--"
    if value >= 0.001:
        return f"{value:.3f}"
    if value <= 0.0:
        return "$<10^{-300}$"
    exponent = math.floor(math.log10(value))
    mantissa = value / 10 ** exponent
    if round(mantissa, 1) >= 10.0:  # 9.96e-5 must not print as 10.0e-5.
        mantissa, exponent = 1.0, exponent + 1
    return f"${mantissa:.1f}\\times10^{{{exponent}}}$"


def interval(low_high: Sequence[float], digits: int = 3) -> str:
    """Format a confidence interval."""
    low, high = low_high
    return (f"[${signed_text(low, digits)}$, "
            f"${signed_text(high, digits)}$]")


def statistic(comparison: dict[str, Any]) -> str:
    """Format the test statistic with its symbol (t with df, or W)."""
    if not is_number(comparison["statistic"]) or (
            comparison["test"].startswith("none")):
        return "--"  # Undefined, or all paired differences are zero.
    if comparison["test"].startswith("paired t"):
        return (f"$t({comparison['n_pairs'] - 1}) = "
                f"{comparison['statistic']:.2f}$")
    return f"$W = {comparison['statistic']:.1f}$"


def name_of(key: str) -> str:
    """Typeset a pipeline key (``B+ID`` -> ``\\textsc{b+id}``)."""
    return "\\textsc{" + key.lower() + "}"


def tag_of(key: str) -> str:
    """Macro-safe tag of a key (``B+ROWSPLIT`` -> ``BRowsplit``)."""
    return "".join(part.capitalize()
                   for part in re.split(r"[^A-Za-z]+", key) if part)


def tabular(spec: str, header: Sequence[str],
            rows: Sequence[Sequence[str]]) -> str:
    """Assemble a booktabs tabular; header lines are given verbatim."""
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", *header,
             "\\midrule"]
    # A one-cell row that is a command (e.g. \\addlinespace) is kept as is.
    lines += [row[0] if len(row) == 1 and row[0].startswith("\\")
              else " & ".join(row) + " \\\\" for row in rows]
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)


# ==========================================================================
# 2. Tables
# ==========================================================================


def scores_table(summary: dict[str, Any]) -> str:
    """Macro-F1 and attack F1 on the reported, real-row and external scope."""
    rows = []
    for key in ordered(list(summary)):
        entry = summary[key]
        rows.append([name_of(key), *(
            cell(entry.get(f"{scope}_{metric}"))
            for metric in ("macro_f1", "attack_f1")
            for scope in ("rep", "real", "ext"))])
    header = [
        " & \\multicolumn{3}{c}{Macro-F1} & "
        "\\multicolumn{3}{c}{Attack-class F1} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Pipeline & Reported & Real rows@$\\pi_0$ & External@$\\pi_0$ & "
        "Reported & Real rows@$\\pi_0$ & External@$\\pi_0$ \\\\",
    ]
    return tabular("lcccccc", header, rows)


def optimism_table(summary: dict[str, Any]) -> str:
    """Optimism of the reported Macro-F1 and its three components."""
    rows = []
    for key in ordered(list(summary)):
        entry = summary[key]
        rows.append([
            name_of(key), cell(entry.get("opt_macro_f1")),
            *(mean_of(entry.get(f"opt_{part}_macro_f1"), sign=True)
              for part in ("prior", "synth", "real")),
        ])
    header = ["Pipeline & Optimism $O$ & $O_{\\text{prior}}$ & "
              "$O_{\\text{synth}}$ & $O_{\\text{resid}}$ \\\\"]
    return tabular("lcccc", header, rows)


def audit_table(summary: dict[str, Any], audit: dict[str, Any]) -> str:
    """Measured contamination of every pipeline (means over runs)."""
    rows = []
    for key in ordered(list(summary)):
        row = audit[key]
        hit = row.get("hit_real")
        rows.append([
            name_of(key),
            percent(row.get("test_rows_from_train_sessions")),
            percent(row.get("test_synth_frac")),
            percent(row.get("train_synth_eval_parent_frac")),
            percent(row.get("test_synth_train_parent_frac")),
            f"{hit:.3f}" if is_number(hit) else "--",
            f"{row['epochs_run']:.0f}",
        ])
    header = ["Pipeline & Seen & Synth. & Eval. & Train & Hit & Ep. \\\\",
              " & sess. & test & parent & parent & real & \\\\"]
    return tabular("lcccccc", header, rows)


def rates_table(summary: dict[str, Any],
                diagnostics: dict[str, Any]) -> str:
    """Operating point (TPR, TNR at p = 0.5) and AUROC, means over runs."""
    rows = []
    for key in ordered(list(summary)):
        row = diagnostics[key]
        rows.append([name_of(key), *(
            mean_of(row.get(f"{scope}_{name}"))
            for scope in ("real", "ext")
            for name in ("tpr", "tnr", "auroc"))])
    header = [
        " & \\multicolumn{3}{c}{Real test rows} & "
        "\\multicolumn{3}{c}{External} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Pipeline & TPR & TNR & AUROC & TPR & TNR & AUROC \\\\",
    ]
    return tabular("lcccccc", header, rows)


def tests_matrix(comparisons: Sequence[dict[str, Any]],
                 metric: str = "macro_f1") -> str:
    """Paired differences against the control, pipelines by quantities.

    A cell shows the mean paired difference and its 95% confidence
    interval.  ``*`` marks a difference that is robust: significant
    after the Holm adjustment and under the corrected resampled t-test;
    ``o`` one that is significant in the primary test but not robust.
    """
    table: dict[str, dict[str, str]] = {}
    for c in comparisons:
        if c["metric"] != metric:
            continue
        mark = ("$^{\\ast}$" if c["robust"] else
                "$^{\\circ}$" if c["significant"] else "")
        table.setdefault(c["pipeline"], {})[c["quantity"]] = (
            f"{signed(c['mean_diff'])} {interval(c['ci95'])}{mark}")
    rows = [[name_of(key), *(table[key].get(q, "--")
                             for q, _, _ in QUANTITIES)]
            for key in ordered(list(table))]
    header = ["Pipeline & " + " & ".join(
        f"$\\Delta$ {title}" for _, _, title in QUANTITIES) + " \\\\"]
    return tabular("lcccc", header, rows)


def tests_long(comparisons: Sequence[dict[str, Any]],
               metric: str = "macro_f1") -> str:
    """One row per test of one metric with every statistic (supplement)."""
    titles = {q: title for q, _, title in QUANTITIES}
    rank = {key: index for index, key in enumerate(ORDER)}
    header = ["Pipeline & Quantity & $\\bar{d}$ & 95\\% CI & "
              "$p_{\\text{SW}}$ & Statistic & $p$ & $p_{\\text{Holm}}$ & "
              "$p_{\\text{corr}}$ & $d_z$ & $r_{\\text{rb}}$ \\\\"]
    rows = []
    for c in sorted((c for c in comparisons if c["metric"] == metric),
                    key=lambda c: rank.get(c["pipeline"], 99)):
        rows.append([
            name_of(c["pipeline"]), titles[c["quantity"]],
            signed(c["mean_diff"]), interval(c["ci95"]),
            p_value(c["shapiro_p"]), statistic(c),
            p_value(c["p_value"]), p_value(c["p_holm"]),
            p_value(c["corrected_p"]),
            *(f"{c[name]:+.2f}" if is_number(c[name]) else "--"
              for name in ("cohens_dz", "rank_biserial")),
        ])
    return tabular("llccccccccc", header, rows)


# ==========================================================================
# 3. Number macros
# ==========================================================================


def runs_at_epoch_limit(runs_csv: Path,
                        max_epochs: int | None) -> dict[str, int]:
    """Count, per pipeline, the runs that used every allowed iteration."""
    counts: dict[str, int] = {}
    if max_epochs is None or not runs_csv.exists():
        return counts
    with runs_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            at_limit = float(row["epochs_run"]) >= max_epochs
            counts[row["pipeline"]] = counts.get(row["pipeline"], 0) + (
                int(at_limit))
    return counts


SPREAD_COLUMNS = ("rep_macro_f1", "real_macro_f1", "ext_macro_f1",
                  "test_attack_frac", "n_test")
# Columns quoted for the run with the lowest reported Macro-F1.
LOW_RUN_COLUMNS = ("seed", "rep_macro_f1", "rep_tpr", "rep_tnr", "ext_tpr",
                   "ext_macro_f1", "test_attack_frac", "n_test")
# A run counts as "low" when its reported Macro-F1 lies more than this far
# below the median of the runs of the same pipeline.
LOW_RUN_MARGIN = 0.10
# The runs with the fewest attack flows in the test part that are quoted.
RANK_WORDS = ("One", "Two", "Three", "Four")


def rank_correlation(first: Sequence[float],
                     second: Sequence[float]) -> float | None:
    """Spearman's rank correlation (ties share their mean rank)."""

    def ranks(values: Sequence[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda index: values[index])
        out = [0.0] * len(values)
        position = 0
        while position < len(order):
            last = position
            while (last + 1 < len(order)
                   and values[order[last + 1]] == values[order[position]]):
                last += 1
            for index in order[position:last + 1]:
                out[index] = (position + last) / 2 + 1
            position = last + 1
        return out

    if len(first) < 3:
        return None
    one, two = ranks(first), ranks(second)
    mean_one, mean_two = statistics.mean(one), statistics.mean(two)
    spread = math.sqrt(sum((a - mean_one) ** 2 for a in one)
                       * sum((b - mean_two) ** 2 for b in two))
    if spread == 0:
        return None
    return sum((a - mean_one) * (b - mean_two)
               for a, b in zip(one, two)) / spread


def spread_over_runs(runs_csv: Path) -> dict[str, dict[str, float]]:
    """Median and extremes over the runs of what the text quotes as such.

    ``summary.json`` keeps means and standard deviations.  Where two or
    three runs dominate a mean, or a score varies strongly between runs,
    the text also quotes the median and the extremes, and the composition
    of each pipeline's own test part; they are read from ``runs.csv``.
    The optimism of a run is its reported minus its external Macro-F1.
    """
    values: dict[str, dict[str, list[float]]] = {}
    lowest: dict[str, dict[str, float]] = {}
    # Reported score and true positive rate of every run, to describe the
    # runs that lie far below the median.
    pairs: dict[str, list[tuple[float, float, float]]] = {}
    # Attack flows of the test part, seed, reported score and true
    # positive rate of every run.
    held: dict[str, list[tuple[float, float, float, float]]] = {}
    # External Macro-F1 under the prior-corrected rule minus the same
    # score at the fixed threshold, per run.
    gains: dict[str, list[float]] = {}
    if not runs_csv.exists():
        return {}
    with runs_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            store = values.setdefault(row["pipeline"], {})
            # Keep the whole record of the run with the lowest reported score.
            try:
                record = {name: float(row[name]) for name in LOW_RUN_COLUMNS
                          if row.get(name, "") != ""}
            except ValueError:
                record = {}
            reported = record.get("rep_macro_f1")
            if reported is not None and math.isfinite(reported) and (
                    row["pipeline"] not in lowest or reported
                    < lowest[row["pipeline"]]["rep_macro_f1"]):
                lowest[row["pipeline"]] = record
            rate = record.get("rep_tpr")
            if (reported is not None and rate is not None
                    and math.isfinite(reported) and math.isfinite(rate)):
                pairs.setdefault(row["pipeline"], []).append(
                    (reported, rate, float(row["seed"])))
                size, share = record.get("n_test"), record.get(
                    "test_attack_frac")
                if (size is not None and share is not None
                        and math.isfinite(size) and math.isfinite(share)):
                    held.setdefault(row["pipeline"], []).append(
                        (float(round(size * share)), float(row["seed"]),
                         reported, rate))
            numbers: dict[str, float] = {}
            for name in SPREAD_COLUMNS:
                try:
                    number = float(row.get(name, ""))
                except ValueError:
                    continue
                if math.isfinite(number):
                    numbers[name] = number
                    store.setdefault(name, []).append(number)
            if "rep_macro_f1" in numbers and "ext_macro_f1" in numbers:
                store.setdefault("opt_macro_f1", []).append(
                    numbers["rep_macro_f1"] - numbers["ext_macro_f1"])
            try:
                change = (float(row.get("ext_pc_macro_f1", ""))
                          - float(row.get("ext_macro_f1", "")))
            except ValueError:
                change = math.nan
            if math.isfinite(change):
                gains.setdefault(row["pipeline"], []).append(change)
    spread: dict[str, dict[str, float]] = {}
    for pipeline, store in values.items():
        row_out = spread.setdefault(pipeline, {})
        for name, column in store.items():
            row_out[f"{name}_median"] = statistics.median(column)
            row_out[f"{name}_min"] = min(column)
            row_out[f"{name}_max"] = max(column)
        reported_scores = store.get("rep_macro_f1", [])
        if reported_scores:
            floor = statistics.median(reported_scores) - LOW_RUN_MARGIN
            row_out["low_runs"] = float(sum(
                score < floor for score in reported_scores))
            low = [(seed, rate) for score, rate, seed in pairs.get(
                pipeline, []) if score < floor]
            if low:
                row_out["low_runs_tpr_min"] = min(rate for _, rate in low)
                row_out["low_runs_tpr_max"] = max(rate for _, rate in low)
                for index, (seed, _) in enumerate(sorted(low)):
                    row_out[f"low_runs_seed_{index:03d}"] = seed
        for name, number in lowest.get(pipeline, {}).items():
            row_out[f"low_run_{name}"] = number
        # The runs with the fewest attack flows in the test part, and how
        # closely the true positive rate follows that number over all runs.
        by_flows = sorted(held.get(pipeline, []))
        for index, (flows, seed, reported, rate) in enumerate(
                by_flows[:len(RANK_WORDS)]):
            row_out[f"attack_rank_{index:03d}"] = flows
            row_out[f"attack_rank_{index:03d}_seed"] = seed
            row_out[f"attack_rank_{index:03d}_rep"] = reported
            row_out[f"attack_rank_{index:03d}_tpr"] = rate
        if by_flows:
            row_out["attack_flows_max"] = by_flows[-1][0]
            rho = rank_correlation([entry[0] for entry in by_flows],
                                   [entry[3] for entry in by_flows])
            if rho is not None:
                row_out["attack_tpr_rho"] = rho
        changes = gains.get(pipeline, [])
        if changes:
            row_out["ext_pc_higher_runs"] = float(sum(
                change > 0 for change in changes))
            row_out["ext_pc_lower_runs"] = float(sum(
                change < 0 for change in changes))
    return spread


def number_macros(prefix: str, manifest: dict[str, Any],
                  at_limit: dict[str, int],
                  spread: dict[str, dict[str, float]] | None = None) -> str:
    """Macros ``\\<Prefix><Pipeline><Quantity>`` for numbers in the text."""
    spread = spread or {}
    analysis = manifest["analysis"]
    lines = [f"% Generated by make_paper_tables.py from the {prefix} "
             "results; do not edit by hand."]

    def define(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{prefix}{name}}}{{{value}}}")

    data, external = manifest["dataset"], manifest.get("external")
    define("Model", MODELS.get(manifest.get("model", "mlp"), "MLP"))
    define("Runs", str(manifest["config"]["n_runs"]))
    define("MaxEpochs", str(manifest["config"]["max_epochs"]))
    define("Prevalence", percent(manifest["reference_prevalence"]))
    define("Flows", thousands(data["rows"]))
    define("Sessions", thousands(data["sessions"]))
    define("AttackSessions", thousands(data["attack_sessions"]))
    define("Features", str(len(data["behavior_features"])))
    define("Shortcuts", str(len(data["identifier_features"])))
    if external:
        define("ExtFlows", thousands(external["rows"]))
        define("ExtSessions", thousands(external["sessions"]))
        define("ExtPrevalence", percent(external["attack_fraction"]))

    for key, entry in analysis["summary"].items():
        tag = tag_of(key)
        for scope, label in SCOPES:
            for metric, suffix in (("macro_f1", ""), ("attack_f1", "Attack")):
                value = entry.get(f"{scope}_{metric}")
                define(f"{tag}{label}{suffix}", cell(value))
                define(f"{tag}{label}{suffix}Mean", mean_of(value))
        define(f"{tag}Opt", cell(entry.get("opt_macro_f1")))
        define(f"{tag}OptMean",
               mean_of(entry.get("opt_macro_f1"), sign=True))
        for part, label in (("prior", "Prior"), ("synth", "Synth"),
                            ("real", "Resid")):
            define(f"{tag}Opt{label}", mean_of(
                entry.get(f"opt_{part}_macro_f1"), sign=True))
        row = analysis["audit"][key]
        define(f"{tag}Seen", percent(row.get("test_rows_from_train_sessions")))
        define(f"{tag}SynthTest", percent(row.get("test_synth_frac")))
        define(f"{tag}TestPrevalence", percent(row.get("test_attack_frac")))
        define(f"{tag}EvalParent",
               percent(row.get("train_synth_eval_parent_frac")))
        define(f"{tag}TrainParent",
               percent(row.get("test_synth_train_parent_frac")))
        hit = row.get("hit_real")
        define(f"{tag}HitReal", f"{hit:.3f}" if is_number(hit) else "--")
        define(f"{tag}Epochs", f"{row['epochs_run']:.0f}")
        rates = analysis.get("diagnostics", {}).get(key, {})
        for scope, label in (("rep", "Rep"), ("real", "Real"),
                             ("ext", "Ext")):
            for name, suffix in (("tpr", "Tpr"), ("tnr", "Tnr"),
                                 ("auroc", "Auroc")):
                define(f"{tag}{label}{suffix}",
                       mean_of(rates.get(f"{scope}_{name}")))
        define(f"{tag}AtCap", str(at_limit[key]) if key in at_limit
               else "--")
        for scope, label in (("real", "Real"), ("ext", "Ext")):
            define(f"{tag}{label}Pc",
                   mean_of(entry.get(f"{scope}_pc_macro_f1")))
            define(f"{tag}{label}PcTnr", mean_of(rates.get(f"{scope}_pc_tnr")))
            define(f"{tag}{label}PcTpr", mean_of(rates.get(f"{scope}_pc_tpr")))
            define(f"{tag}{label}Ece", mean_of(rates.get(f"{scope}_ece")))
            define(f"{tag}{label}EcePc", mean_of(rates.get(f"{scope}_ece_pc")))
        define(f"{tag}RepEce", mean_of(rates.get("rep_ece")))
        # Spread over the runs: median and extremes of Macro-F1 by scope,
        # median optimism, and the composition of the pipeline's test part.
        over_runs = spread.get(key, {})
        for scope, label in (("rep", "Rep"), ("real", "Real"),
                             ("ext", "Ext")):
            for stat, suffix in (("median", "Median"), ("min", "Min"),
                                 ("max", "Max")):
                number = over_runs.get(f"{scope}_macro_f1_{stat}")
                define(f"{tag}{label}{suffix}", f"{number:.3f}"
                       if is_number(number) else "--")
        define(f"{tag}OptMedian",
               signed(over_runs.get("opt_macro_f1_median")))
        # Runs far below the median, and the record of the lowest one.
        low_runs = over_runs.get("low_runs")
        define(f"{tag}RepLowRuns", str(int(low_runs))
               if low_runs is not None and is_number(low_runs) else "--")
        for stat, suffix in (("min", "Min"), ("max", "Max")):
            number = over_runs.get(f"low_runs_tpr_{stat}")
            define(f"{tag}LowRunsTpr{suffix}", f"{number:.3f}"
                   if is_number(number) else "--")
        seeds = [str(int(over_runs[name])) for name in sorted(over_runs)
                 if name.startswith("low_runs_seed_")]
        define(f"{tag}LowRunsSeeds", "--" if not seeds else (
            " and ".join(seeds) if len(seeds) < 3 else ", ".join(seeds)))
        for name, suffix in (("rep_macro_f1", "Rep"), ("rep_tpr", "Tpr"),
                             ("rep_tnr", "Tnr"), ("ext_tpr", "ExtTpr"),
                             ("ext_macro_f1", "Ext")):
            number = over_runs.get(f"low_run_{name}")
            define(f"{tag}LowRun{suffix}", f"{number:.3f}"
                   if is_number(number) else "--")
        define(f"{tag}LowRunTestPrevalence",
               percent(over_runs.get("low_run_test_attack_frac")))
        rows_low = over_runs.get("low_run_n_test")
        share_low = over_runs.get("low_run_test_attack_frac")
        define(f"{tag}LowRunTestAttacks",
               thousands(round(rows_low * share_low))
               if rows_low is not None and share_low is not None
               and is_number(rows_low) and is_number(share_low) else "--")
        for name, suffix in (("n_test", "TestRows"), ("seed", "Seed")):
            number = over_runs.get(f"low_run_{name}")
            text = "--"
            if number is not None and is_number(number):
                text = (thousands(int(number)) if name == "n_test"
                        else str(int(number)))
            define(f"{tag}LowRun{suffix}", text)
        if key == "B":
            # The control only: its test part is the one that a split by
            # session composes differently from run to run.
            median = over_runs.get("rep_macro_f1_median")
            for index, word in enumerate(RANK_WORDS):
                flows = over_runs.get(f"attack_rank_{index:03d}")
                if flows is None:
                    continue
                name = f"{tag}TestAttacksRank{word}"
                reported = over_runs[f"attack_rank_{index:03d}_rep"]
                define(name, thousands(int(flows)))
                define(name + "Seed", str(int(
                    over_runs[f"attack_rank_{index:03d}_seed"])))
                define(name + "Rep", f"{reported:.3f}")
                rate = over_runs[f"attack_rank_{index:03d}_tpr"]
                define(name + "Tpr", f"{rate:.3f}")
                define(name + "Gap", f"{median - reported:.3f}"
                       if is_number(median) else "--")
            most = over_runs.get("attack_flows_max")
            if most is not None:
                define(f"{tag}TestAttacksMax", thousands(int(most)))
            define(f"{tag}TestAttacksTprRho",
                   signed(over_runs.get("attack_tpr_rho"), 2))
            for name, suffix in (("higher", "Higher"), ("lower", "Lower")):
                count = over_runs.get(f"ext_pc_{name}_runs")
                if count is not None:
                    define(f"{tag}ExtPc{suffix}Runs", str(int(count)))
        for stat, suffix in (("min", "Min"), ("max", "Max")):
            define(f"{tag}TestPrevalence{suffix}",
                   percent(over_runs.get(f"test_attack_frac_{stat}")))
            rows = over_runs.get(f"n_test_{stat}")
            define(f"{tag}TestRows{suffix}", thousands(int(rows))
                   if rows is not None and is_number(rows) else "--")

    labels = {q: label for q, label, _ in QUANTITIES}
    for c in analysis["comparisons"]:
        suffix = "" if c["metric"] == "macro_f1" else "Attack"
        base = f"{tag_of(c['pipeline'])}Delta{labels[c['quantity']]}{suffix}"
        define(base, signed(c["mean_diff"]))
        define(base + "CI", interval(c["ci95"]))
        define(base + "Stat", statistic(c))
        define(base + "P", p_value(c["p_value"]))
        define(base + "PHolm", p_value(c["p_holm"]))
        define(base + "PCorr", p_value(c["corrected_p"]))
        define(base + "Median", signed(c.get("median_diff")))
        define(base + "Sd", f"{c['sd_diff']:.3f}"
               if is_number(c.get("sd_diff")) else "--")
        define(base + "Higher", str(c["pairs_flawed_higher"])
               if is_number(c.get("pairs_flawed_higher")) else "--")
        define(base + "Dz", f"{c['cohens_dz']:.2f}"
               if is_number(c["cohens_dz"]) else "--")
        define(base + "ShapiroP", p_value(c["shapiro_p"]))
    for c in analysis.get("secondary", []):
        scope = "Real" if c["quantity"].startswith("real") else "Ext"
        base = f"{tag_of(c['pipeline'])}Delta{scope}Pc"
        define(base, signed(c["mean_diff"]))
        define(base + "CI", interval(c["ci95"]))
        define(base + "PHolm", p_value(c["p_holm"]))
        define(base + "PCorr", p_value(c["corrected_p"]))
    for c in analysis.get("interaction", []):
        base = f"Inter{labels[c['quantity']]}"
        define(base + "Without", signed(c["protocol_effect_without_ids"]))
        define(base + "With", signed(c["protocol_effect_with_ids"]))
        define(base, signed(c["mean_diff"]))
        define(base + "CI", interval(c["ci95"]))
        define(base + "Stat", statistic(c))
        define(base + "P", p_value(c["p_value"]))
        define(base + "PCorr", p_value(c["corrected_p"]))
    return "\n".join(lines) + "\n"


# ==========================================================================
# 4. Figure
# ==========================================================================


def scopes_figure(summary: dict[str, Any], path: Path) -> bool:
    """Dot plot of reported, real-row and external Macro-F1 per pipeline.

    Markers show the mean over runs and whiskers one standard deviation.
    The three scopes of a pipeline are drawn on slightly different
    heights so that coinciding scores stay visible, and a grey segment
    joins the reported and the external score: its length is the
    optimism of the reported score.

    Returns:
        False if matplotlib is not installed (the figure is skipped).
    """
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix",
        "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    })
    keys = ordered(list(summary))
    figure, axis = plt.subplots(figsize=(3.45, 0.36 * len(keys) + 0.95))
    offsets = (-0.22, 0.0, 0.22)  # Reported above, external below.

    def mean_std(key: str, name: str) -> tuple[float, float] | None:
        entry = summary[key].get(name)
        if not entry or not is_number(entry.get("mean")):
            return None
        return entry["mean"], entry["std"]

    for row, key in enumerate(keys):
        reported = mean_std(key, "rep_macro_f1")
        external = mean_std(key, "ext_macro_f1")
        if reported and external:
            axis.plot([reported[0], external[0]], [row, row],
                      color="#b5b5b5", linewidth=2.2, zorder=1,
                      solid_capstyle="butt")
    handles = []
    for (name, label, colour, marker), offset in zip(FIGURE_SERIES,
                                                     offsets):
        points: list[tuple[float, tuple[float, float]]] = []
        for row, key in enumerate(keys):
            value = mean_std(key, name)
            if value is not None:
                points.append((row + offset, value))
        if not points:
            continue
        axis.errorbar(
            [value[0] for _, value in points],
            [height for height, _ in points],
            xerr=[value[1] for _, value in points],
            linestyle="none", marker=marker, markersize=5.5, color=colour,
            markeredgecolor="white", markeredgewidth=0.7, ecolor=colour,
            elinewidth=0.9, capsize=1.6, zorder=3)
        handles.append(Line2D([], [], linestyle="none", marker=marker,
                              markersize=5.5, color=colour, label=label))
    axis.set_yticks(range(len(keys)), keys)
    axis.set_ylim(len(keys) - 0.45, -0.55)
    axis.set_xlim(0.0, 1.03)
    axis.set_xlabel("Macro-F1 (mean and one standard deviation over runs)")
    axis.grid(axis="x", color="#e3e3e3", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(length=2.5, width=0.6)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.legend(handles=handles, loc="lower center",
                bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False,
                handletextpad=0.1, columnspacing=0.8, borderaxespad=0.2,
                fontsize=7)
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return True


# ==========================================================================
# 5. Tables and figure across benchmarks and classifier families
# ==========================================================================


class Run(NamedTuple):
    """One experiment: a benchmark scored with one classifier family."""

    name: str
    model: str
    folder: Path
    manifest: dict[str, Any]

    @property
    def key(self) -> str:
        return f"{self.name}_{self.model}"

    @property
    def analysis(self) -> dict[str, Any]:
        return self.manifest["analysis"]


def benchmark_rank(name: str) -> tuple[int, str]:
    """Position of a benchmark in the tables (unknown names go last)."""
    for rank, (pattern, _) in enumerate(BENCHMARKS):
        if re.fullmatch(pattern, name):
            return rank, name
    return len(BENCHMARKS), name


def benchmark_label(name: str) -> str:
    """Printable name of a benchmark folder."""
    for pattern, label in BENCHMARKS:
        match = re.fullmatch(pattern, name)
        if match:
            # A single letter is a testbed; longer parts are names.
            return label.format(*(
                g.upper() if len(g) == 1 else g.replace("_", " ")
                for g in match.groups()))
    return name.replace("_", r"\_")


def discover(results: Path) -> list[Run]:
    """Find every summary.json, in table order."""
    runs = []
    for path in sorted(results.glob("*/summary.json")) + sorted(
            results.glob("*/*/summary.json")):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        nested = path.parent.parent != results
        name = path.parent.parent.name if nested else path.parent.name
        model = manifest.get("model") or (
            path.parent.name if nested else "mlp")
        runs.append(Run(name, model, path.parent, manifest))
    order = list(MODELS)
    runs.sort(key=lambda run: (benchmark_rank(run.name), order.index(
        run.model) if run.model in order else len(order)))
    keys = [run.key for run in runs]
    if len(set(keys)) != len(keys):
        raise SystemExit("Two result folders hold the same benchmark and "
                         "model: " + ", ".join(sorted(
                             {key for key in keys if keys.count(key) > 1})))
    return runs


def same_data(runs: Sequence[Run]) -> list[str]:
    """Benchmarks whose classifier families did not see the same data.

    A benchmark is one prepared pair of files.  If its result folders
    were computed from different files (other prepare options, another
    version of the adapter, ``--max-rows``) or scored at another
    reference prevalence, its tables would compare unlike things.  The
    experiment stores the SHA-256 of the files it read; the row and
    session counts are compared as well, which also covers the synthetic
    control.

    Returns:
        One message per benchmark that mixes data (empty if none does).
    """
    problems = []
    for name in sorted({run.name for run in runs}):
        seen: dict[tuple[Any, ...], list[str]] = {}
        for run in (run for run in runs if run.name == name):
            data = run.manifest["dataset"]
            external = run.manifest.get("external") or {}
            hashes = tuple(sorted(str(item.get("sha256")) for item in (
                run.manifest.get("inputs") or [])))
            signature = (
                data.get("rows"), data.get("sessions"),
                data.get("attack_sessions"), external.get("rows"),
                round(float(run.manifest["reference_prevalence"]), 9),
                tuple(digest[:12] for digest in hashes))
            seen.setdefault(signature, []).append(run.model)
        if len(seen) > 1:
            problems.append(f"{name}: " + "; ".join(
                f"{', '.join(models)} -> {rows} flows, {sessions} sessions "
                f"({attacks} with attacks), external {outside}, "
                f"pi0 {prior:.4f}" + (f", files {' '.join(files)}"
                                      if files else "")
                for (rows, sessions, attacks, outside, prior, files), models
                in seen.items()))
    return problems


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment (non-finite p-values count as 1)."""
    clean = [p if is_number(p) else 1.0 for p in p_values]
    order = sorted(range(len(clean)), key=clean.__getitem__)
    adjusted = [1.0] * len(clean)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(clean) - rank) * clean[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def readjust(runs: Sequence[Run]) -> dict[str, int]:
    """Adjust the p-values of a benchmark across its classifier families.

    Each experiment adjusts its own tests.  The paper draws conclusions
    per benchmark from all families together, so the family of tests is
    widened here to every run of a benchmark: the Holm-adjusted p-value
    and the ``robust`` flag of every stored test are recomputed in
    memory (the result files are not changed).  The primary family
    (comparisons and interaction) and the secondary one are adjusted
    separately, as in the experiment.

    Returns:
        The size of the primary family of every benchmark.
    """
    sizes: dict[str, int] = {}
    for name in sorted({run.name for run in runs}):
        group = [run for run in runs if run.name == name]
        for families in (("comparisons", "interaction"), ("secondary",)):
            items = [(item, run.manifest["config"]["alpha"])
                     for run in group for family in families
                     for item in run.analysis.get(family, [])]
            adjusted = holm([item["p_value"] for item, _ in items])
            for (item, alpha), p_holm in zip(items, adjusted):
                item["p_holm"] = p_holm
                item["robust"] = bool(
                    p_holm < alpha and is_number(item["corrected_p"])
                    and item["corrected_p"] < alpha)
            if families[0] == "comparisons":
                sizes[name] = len(items)
    return sizes


def comparison(run: Run, pipeline: str, quantity: str,
               metric: str = "macro_f1",
               family: str = "comparisons") -> dict[str, Any] | None:
    """The stored paired test of one pipeline against the control."""
    for item in run.analysis.get(family, []):
        if (item.get("pipeline") == pipeline and item["quantity"] == quantity
                and item["metric"] == metric):
            return item
    return None


def delta(run: Run, pipeline: str, quantity: str,
          family: str = "comparisons") -> str:
    """Mean paired difference against the control, with its marker."""
    item = comparison(run, pipeline, quantity, family=family)
    if item is None:
        return "--"
    mark = ("$^{\\ast}$" if item["robust"] else
            "$^{\\circ}$" if item["significant"] else "")
    return signed(item["mean_diff"]) + mark


def score(run: Run, pipeline: str, column: str, sign: bool = False) -> str:
    """Mean of a summary column of one pipeline, or a dash."""
    entry = run.analysis["summary"].get(pipeline)
    return "--" if entry is None else mean_of(entry.get(column), sign=sign)


def rate(run: Run, pipeline: str, column: str) -> str:
    """Mean of a diagnostic of one pipeline, or a dash."""
    row = run.analysis.get("diagnostics", {}).get(pipeline, {})
    return mean_of(row.get(column))


def grouped(runs: Sequence[Run],
            cells: Callable[[Run], Sequence[str]]) -> list[list[str]]:
    """One table row per run; the benchmark is named on its first row."""
    rows: list[list[str]] = []
    previous = None
    for run in runs:
        first = benchmark_label(run.name) if run.name != previous else ""
        if first and rows:
            rows.append(["\\addlinespace"])  # gap between benchmarks
        rows.append([first, MODELS.get(run.model, run.model), *cells(run)])
        previous = run.name
    return rows


def cross_protocol(runs: Sequence[Run]) -> str:
    """Protocol effect and the optimism of the leakage-prone pipeline."""
    def cells(run: Run) -> list[str]:
        return [score(run, "B", "rep_macro_f1"),
                score(run, "A", "rep_macro_f1"),
                delta(run, "A", "rep"), delta(run, "A", "real"),
                delta(run, "A", "ext"),
                score(run, "B", "ext_macro_f1"),
                score(run, "B", "opt_macro_f1", sign=True),
                score(run, "A", "opt_macro_f1", sign=True),
                score(run, "A", "opt_prior_macro_f1", sign=True),
                score(run, "A", "opt_synth_macro_f1", sign=True),
                score(run, "A", "opt_real_macro_f1", sign=True)]

    header = [
        " & & \\multicolumn{2}{c}{Reported} & \\multicolumn{3}{c}"
        "{\\textsc{a} $-$ \\textsc{b}} & Ext. & Opt. & "
        "\\multicolumn{4}{c}{Optimism of \\textsc{a}} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){10-13}",
        "Benchmark & Model & \\textsc{b} & \\textsc{a} & rep. & real & "
        "ext. & \\textsc{b} & \\textsc{b} & total & prior & synth. & "
        "resid. \\\\"]
    return tabular("llccccccccccc", header, grouped(runs, cells))


def cross_components(runs: Sequence[Run]) -> str:
    """Effect of each single protocol flaw added to the control."""
    def cells(run: Run) -> list[str]:
        return [delta(run, key, quantity)
                for quantity in ("rep", "real", "ext")
                for key in ("B+PREP", "B+SMOTE", "B+ROWSPLIT")]

    names = ("\\textsc{prep}", "\\textsc{smote}", "\\textsc{rowsplit}")
    header = [
        " & & \\multicolumn{3}{c}{$\\Delta$ reported} & \\multicolumn{3}{c}"
        "{$\\Delta$ real rows at $\\pi_0$} & \\multicolumn{3}{c}"
        "{$\\Delta$ external at $\\pi_0$} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-11}",
        "Benchmark & Model & " + " & ".join(names * 3) + " \\\\"]
    return tabular("llccccccccc", header, grouped(runs, cells))


def cross_shortcut(runs: Sequence[Run]) -> str:
    """Shortcut candidates added to the control, and on their own."""
    def cells(run: Run) -> list[str]:
        inter = comparison(run, "", "rep", family="interaction")
        for item in run.analysis.get("interaction", []):
            if item["quantity"] == "rep":
                inter = item
        mark = "" if inter is None else (
            "$^{\\ast}$" if inter["robust"] else
            "$^{\\circ}$" if inter["significant"] else "")
        return [score(run, "B", "rep_macro_f1"),
                score(run, "B", "ext_macro_f1"),
                score(run, "B+ID", "rep_macro_f1"),
                score(run, "B+ID", "ext_macro_f1"),
                delta(run, "B+ID", "ext"),
                score(run, "ID-ONLY", "rep_macro_f1"),
                score(run, "ID-ONLY", "ext_macro_f1"),
                rate(run, "ID-ONLY", "ext_auroc"),
                "--" if inter is None else signed(inter["mean_diff"]) + mark]

    header = [
        " & & \\multicolumn{2}{c}{\\textsc{b}} & \\multicolumn{3}{c}"
        "{\\textsc{b+id}} & \\multicolumn{3}{c}{\\textsc{id-only}} & "
        "\\textsc{a}$\\times$\\textsc{id} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
        "Benchmark & Model & rep. & ext. & rep. & ext. & $\\Delta$ ext. & "
        "rep. & ext. & AUROC & rep. \\\\"]
    return tabular("llccccccccc", header, grouped(runs, cells))


def cross_calibration(runs: Sequence[Run]) -> str:
    """Operating point, calibration and the prior-corrected rule."""
    def cells(run: Run) -> list[str]:
        return [rate(run, "B", "real_tpr"), rate(run, "B", "real_tnr"),
                rate(run, "B", "real_auroc"), rate(run, "A", "real_auroc"),
                rate(run, "B", "real_ece"), rate(run, "B", "real_ece_pc"),
                score(run, "B", "real_macro_f1"),
                score(run, "B", "real_pc_macro_f1"),
                score(run, "A", "real_macro_f1"),
                score(run, "A", "real_pc_macro_f1"),
                delta(run, "A", "real"),
                delta(run, "A", "real_pc", family="secondary")]

    header = [
        " & & \\multicolumn{2}{c}{Rates, \\textsc{b}} & \\multicolumn{2}{c}"
        "{AUROC} & \\multicolumn{2}{c}{ECE, \\textsc{b}} & "
        "\\multicolumn{2}{c}{F1, \\textsc{b}} & \\multicolumn{2}{c}"
        "{F1, \\textsc{a}} & \\multicolumn{2}{c}{\\textsc{a} $-$ "
        "\\textsc{b}} \\\\",
        "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}"
        "\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-14}",
        "Benchmark & Model & TPR & TNR & \\textsc{b} & \\textsc{a} & 0.5 & "
        "p.c. & 0.5 & p.c. & 0.5 & p.c. & 0.5 & p.c. \\\\"]
    return tabular("llcccccccccccc", header, grouped(runs, cells))


# Mean differences smaller than this (one hundredth of Macro-F1) are not
# counted as "above" or "below" the control in the grid summaries.
GRID_MARGIN = 0.01
# The dataset that is generated and not released by anyone.
SYNTHETIC = "synthetic"


def dataset_of(name: str) -> str:
    """The release a benchmark is built from (``doh_loro_x`` -> ``doh``)."""
    return name.split("_")[0]


def incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function (continued fraction)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - incomplete_beta(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1.0 - x)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    fraction = d
    for m in range(1, 400):
        for numerator in (
                m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                -(a + m) * (a + b + m) * x
                / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            fraction *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return front * fraction


def student_t_quantile(probability: float, df: int) -> float:
    """Quantile of Student's t for a probability above one half."""

    def upper_tail(t: float) -> float:
        return 0.5 * incomplete_beta(df / 2.0, 0.5, df / (df + t * t))

    low, high = 0.0, 1e3
    for _ in range(200):
        middle = (low + high) / 2
        if upper_tail(middle) > 1.0 - probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def corrected_interval(item: dict[str, Any], config: dict[str, Any]
                       ) -> tuple[float, float]:
    """95% interval of a mean paired difference with the variance of the
    corrected resampled test (Nadeau and Bengio): the runs re-split one
    dataset, so the variance of the mean is taken as
    ``(1 / n + test share / training share) * sd**2``."""
    pairs, mean, sd = item["n_pairs"], item["mean_diff"], item["sd_diff"]
    if not is_number(sd) or sd == 0 or pairs < 2:
        return mean, mean
    half = (student_t_quantile(0.975, pairs - 1) * sd * math.sqrt(
        1.0 / pairs + config["test_frac"] / config["train_frac"]))
    return mean - half, mean + half


def is_scenario_holdout(name: str) -> bool:
    """True if the external set of a benchmark is a whole capture scenario."""
    return ("_" in name and dataset_of(name) != "bccc"
            and name != "doh_strat")


def grid_macros(runs: Sequence[Run], sizes: dict[str, int]) -> str:
    """Macros ``\\Grid...`` with descriptive summaries of the whole grid.

    The text quotes how often and how much a contrast against the control
    moves over all benchmark x classifier combinations.  These numbers
    are counts and unweighted means of the stored mean differences: they
    describe the grid that was run and are not estimates for a
    population of intrusion-detection problems.  ``...Datasets`` gives
    one weight to every release (the mean over releases of the mean over
    the combinations of a release), because the releases contribute
    different numbers of benchmarks.

    Per pipeline ``P`` and quantity ``Q`` (Macro-F1):
    ``Grid<P>Delta<Q>`` mean; ``...Datasets`` mean with one weight per
    release; ``...Min``/``...Max`` extremes; ``...Pos``/``...Neg`` number
    of positive and negative mean differences; ``...Holm`` number
    significant after the Holm adjustment; ``...Robust`` number that are
    also significant under the corrected test, and of these
    ``...RobustPos`` with a positive difference; ``...Above`` and
    ``...Below`` number of mean differences beyond ``GRID_MARGIN``.

    ``GridBOpt...``: extremes of the mean optimism of the control over
    all combinations, over the ordered hold-outs and over the scenario
    hold-outs, and ``GridBExtScenarioMin`` its lowest external score.
    """
    lines = ["% Generated by make_paper_tables.py from all results; do not "
             "edit by hand."]

    def define(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\Grid{name}}}{{{value}}}")

    families = [model for model in MODELS
                if any(run.model == model for run in runs)]
    benchmarks = one_per_benchmark(runs)
    datasets = sorted({dataset_of(run.name) for run in runs})
    releases = [dataset for dataset in datasets if dataset != SYNTHETIC]
    define("GeneratorVersion", GENERATOR_VERSION)
    define("Benchmarks", str(len(benchmarks)))
    define("Datasets", str(len(datasets)))
    define("Releases", str(len(releases)))
    define("ScenarioHoldouts", str(sum(
        1 for run in benchmarks if is_scenario_holdout(run.name))))
    define("Families", str(len(families)))
    define("FamilyNames", ", ".join(MODELS[m] for m in families))
    define("Combos", str(len(runs)))
    define("PipelineRuns", thousands(sum(
        run.manifest["config"]["n_runs"] * len(run.analysis["summary"])
        for run in runs)))
    tests = sorted(set(sizes.values()))
    define("TestsPerBenchmark", "/".join(str(n) for n in tests))
    define("TestsPerFamily", str(tests[0] // len(families))
           if len(tests) == 1 and tests[0] % len(families) == 0 else "--")
    for pipeline in ORDER[1:]:
        for quantity, tag, _ in QUANTITIES:
            items: list[tuple[Run, dict[str, Any]]] = []
            for run in runs:
                found = comparison(run, pipeline, quantity)
                if found is not None:
                    items.append((run, found))
            if not items:
                continue
            name = f"{tag_of(pipeline)}Delta{tag}"
            values = [item["mean_diff"] for _, item in items]
            per_dataset = [
                sum(v for (run, _), v in zip(items, values)
                    if dataset_of(run.name) == dataset)
                / max(1, sum(1 for run, _ in items
                             if dataset_of(run.name) == dataset))
                for dataset in datasets]
            alpha = items[0][0].manifest["config"]["alpha"]
            define(name, signed(sum(values) / len(values)))
            define(name + "Datasets",
                   signed(sum(per_dataset) / len(per_dataset)))
            # One weight per release, without the synthetic control.
            per_release = [mean for dataset, mean in zip(datasets,
                                                         per_dataset)
                           if dataset != SYNTHETIC]
            if per_release:
                define(name + "Releases",
                       signed(sum(per_release) / len(per_release)))
            # Intervals widened for the dependence between re-split runs:
            # their extremes, and how many lie inside the margin.
            bounds = [corrected_interval(item, run.manifest["config"])
                      for run, item in items]
            define(name + "CorrCiMin", signed(min(low for low, _ in bounds)))
            define(name + "CorrCiMax",
                   signed(max(high for _, high in bounds)))
            define(name + "CorrCiInside", str(sum(
                -GRID_MARGIN < low and high < GRID_MARGIN
                for low, high in bounds)))
            # The same counts for each classifier family on its own.
            for model in families:
                own = [item for run, item in items if run.model == model]
                if not own:
                    continue
                base = tag_of(model) + name
                define(base + "Combos", str(len(own)))
                define(base + "Holm", str(sum(
                    item["p_holm"] < alpha for item in own)))
                define(base + "Robust", str(sum(
                    bool(item["robust"]) for item in own)))
                define(base + "Min", signed(min(
                    item["mean_diff"] for item in own)))
                define(base + "Max", signed(max(
                    item["mean_diff"] for item in own)))
            define(name + "Min", signed(min(values)))
            define(name + "MinFine", signed(min(values), 5))
            define(name + "Max", signed(max(values)))
            define(name + "Pos", str(sum(v > 0 for v in values)))
            define(name + "Neg", str(sum(v < 0 for v in values)))
            define(name + "Above", str(sum(
                v > GRID_MARGIN for v in values)))
            define(name + "Below", str(sum(
                v < -GRID_MARGIN for v in values)))
            define(name + "Holm", str(sum(
                item["p_holm"] < alpha for _, item in items)))
            define(name + "Robust", str(sum(
                bool(item["robust"]) for _, item in items)))
            define(name + "RobustPos", str(sum(
                bool(item["robust"]) and item["mean_diff"] > 0
                for _, item in items)))
            define(name + "RobustNeg", str(sum(
                bool(item["robust"]) and item["mean_diff"] < 0
                for _, item in items)))
    # Optimism of the control (reported minus external Macro-F1), by kind
    # of hold-out, and its lowest external score under a scenario hold-out.
    optimism: dict[str, list[float]] = {"": [], "Ordered": [], "Scenario": []}
    external: list[float] = []
    for run in runs:
        entry = run.analysis["summary"].get("B", {})
        value = (entry.get("opt_macro_f1") or {}).get("mean")
        if value is None or not is_number(value):
            continue
        kind = "Scenario" if is_scenario_holdout(run.name) else "Ordered"
        optimism[""].append(float(value))
        optimism[kind].append(float(value))
        score_ext = (entry.get("ext_macro_f1") or {}).get("mean")
        if kind == "Scenario" and score_ext is not None and is_number(
                score_ext):
            external.append(float(score_ext))
    for kind, numbers in optimism.items():
        if numbers:
            define(f"BOpt{kind}Min", signed(min(numbers)))
            define(f"BOpt{kind}Max", signed(max(numbers)))
            define(f"BOpt{kind}Above", str(sum(
                v > GRID_MARGIN for v in numbers)))
            define(f"BOpt{kind}Combos", str(len(numbers)))
    if external:
        define("BExtScenarioMin", f"{min(external):.3f}")
        define("BExtScenarioMax", f"{max(external):.3f}")
    # Largest prior-shift term of the leakage-prone pipeline: what scoring
    # the same model on a balanced test part adds, by metric.
    for metric, suffix in (("macro_f1", ""), ("attack_f1", "Attack")):
        terms = [(run.analysis["summary"].get("A", {}).get(
            f"opt_prior_{metric}") or {}).get("mean") for run in runs]
        finite = [float(term) for term in terms
                  if term is not None and is_number(term)]
        if finite:
            define(f"APrior{suffix}Max", signed(max(finite)))
            define(f"APrior{suffix}Min", signed(min(finite)))
    # Over both metrics and all four quantities: is any difference of
    # the preprocessing ablation significant after the adjustment?
    prep = [item for run in runs for item in run.analysis["comparisons"]
            if item.get("pipeline") == "B+PREP"]
    if prep:
        alpha = runs[0].manifest["config"]["alpha"]
        define("BPrepTests", str(len(prep)))
        define("BPrepAnyHolm", str(sum(
            item["p_holm"] < alpha for item in prep)))
    # The control on the external scope: the prior-corrected rule and
    # the two ways of failing under a shift (ranking, operating point).
    for model in families:
        group = [run for run in runs if run.model == model]
        tag = tag_of(model)
        better_real = better_ext = lower_ece = total = 0
        for run in group:
            summary = run.analysis["summary"].get("B", {})
            diag = run.analysis.get("diagnostics", {}).get("B", {})
            # Means of the control under the fixed and the corrected
            # rule, and its calibration error before and after.
            names = ("real_macro_f1", "real_pc_macro_f1", "ext_macro_f1",
                     "ext_pc_macro_f1")
            scores = [(summary.get(name) or {}).get("mean")
                      for name in names]
            errors = [(diag.get(name) or {}).get("mean")
                      for name in ("real_ece", "real_ece_pc")]
            numbers = [float(value) for value in scores + errors
                       if value is not None and is_number(value)]
            if len(numbers) != 6:
                continue
            real, real_pc, ext, ext_pc, ece, ece_pc = numbers
            total += 1
            better_real += real_pc > real + 5e-4
            better_ext += ext_pc > ext + 5e-4
            lower_ece += ece_pc < ece - 5e-4
        define(f"{tag}PcBenchmarks", str(total))
        define(f"{tag}PcRealUp", str(better_real))
        define(f"{tag}PcExtUp", str(better_ext))
        define(f"{tag}PcEceDown", str(lower_ece))
    return "\n".join(lines) + "\n"


def grid_means(runs: Sequence[Run], pipeline: str,
               quantity: str) -> tuple[float, float, float | None] | None:
    """Mean of a contrast over the grid under three weightings.

    Returns the mean over all benchmark x classifier combinations, the
    mean with one weight per dataset (the mean over the datasets of the
    mean over the combinations of a dataset; the synthetic control is one
    of them) and the same mean over the releases alone, without the
    synthetic control.  They differ because the datasets contribute
    different numbers of benchmark configurations, and because the
    synthetic control is built to show the mechanisms at full size.
    """
    values: dict[str, list[float]] = {}
    for run in runs:
        found = comparison(run, pipeline, quantity)
        if found is not None and is_number(found["mean_diff"]):
            values.setdefault(dataset_of(run.name), []).append(
                float(found["mean_diff"]))
    if not values:
        return None
    flat = [value for group in values.values() for value in group]
    per_dataset = [sum(group) / len(group) for group in values.values()]
    per_release = [sum(group) / len(group)
                   for dataset, group in values.items()
                   if dataset != SYNTHETIC]
    return (sum(flat) / len(flat), sum(per_dataset) / len(per_dataset),
            sum(per_release) / len(per_release) if per_release else None)


def grid_aggregation(runs: Sequence[Run]) -> str:
    """Grid means of the paired differences under the three weightings."""
    rows = []
    for pipeline in ORDER[1:]:
        cells = [name_of(pipeline)]
        for quantity in ("rep", "real", "ext"):
            means = grid_means(runs, pipeline, quantity)
            cells += ["--"] * 3 if means is None else [
                signed(mean) for mean in means]
        rows.append(cells)
    header = [
        " & \\multicolumn{3}{c}{$\\Delta$ reported} & \\multicolumn{3}{c}"
        "{$\\Delta$ real rows at $\\pi_0$} & \\multicolumn{3}{c}"
        "{$\\Delta$ external at $\\pi_0$} \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}",
        "Pipeline" + " & comb. & datasets & releases" * 3 + " \\\\"]
    return tabular("l" + "ccc" * 3, header, rows)


def provenance(runs: Sequence[Run], diagnostics: Path | None = None) -> str:
    """Which reporting code and which records made the tables.

    The file holds no date, so that the same records always give the same
    file.
    """
    own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    lines = [
        "Tables, number macros and figures in this folder were generated by",
        f"make_paper_tables.py, reporting code version {GENERATOR_VERSION}",
        f"sha256 of the script: {own}",
        "",
        f"{len(runs)} experiments of {len(one_per_benchmark(runs))} "
        "benchmarks; classifier families: " + ", ".join(
            model for model in MODELS
            if any(run.model == model for run in runs)),
        "",
        "Experiment records read (benchmark, model, runs, library versions "
        "of the run, sha256 of its input files):",
    ]
    for run in runs:
        environment = run.manifest.get("environment", {})
        versions = ", ".join(
            f"{name} {environment[name]}" for name in (
                "python", "numpy", "scikit-learn", "xgboost", "torch")
            if environment.get(name))
        inputs = ", ".join(
            f"{Path(entry['path']).name} {entry['sha256'][:16]}"
            for entry in run.manifest.get("inputs", [])) or "generated"
        lines.append(f"  {run.name} {run.model}: "
                     f"{run.manifest['config']['n_runs']} runs; {versions}; "
                     f"{inputs}")
    if diagnostics is not None:
        lines += ["", "Diagnostic records read (check_partitions.py --out "
                  "and check_missingness.py --out; file, sha256):"]
        for path in sorted(diagnostics.glob("*.csv")):
            data = path.read_bytes()
            origin = sorted({
                row.get("text", "") for row in csv.DictReader(
                    data.decode("utf-8").splitlines())
                if row.get("item") == "transcribed_from_text"})
            lines.append(f"  {path.name} {hashlib.sha256(data).hexdigest()}"
                         + ("".join(f"; transcribed from the print {text}"
                                    for text in origin)))
    return "\n".join(lines) + "\n"


ORDINALS = ("First", "Second", "Third", "Fourth", "Fifth", "Sixth")
PartitionRecords = dict[tuple[str, str], list[dict[str, str]]]
MissingRecords = dict[str, list[dict[str, str]]]
CompositionRecords = dict[str, list[dict[str, str]]]
# Columns of a composition row that hold numbers.
COMPOSITION_VALUES = ("rows", "sessions", "large_attack_sessions",
                      "rows_from_train_sessions")
# Largest difference tolerated between a Macro-F1 recomputed from the
# partition records and the Macro-F1 recorded for the same run.
RECORD_TOLERANCE = 1e-6
# Labels that mark benign traffic where a record gives no class per family.
BENIGN_FAMILIES = ("benign", "normal")
# A family counts as detected (missed) by a rule if at least (at most) this
# share of its flows is flagged in every reconstructed run.
DETECTED_SHARE, MISSED_SHARE = 0.95, 0.05


def rule_of(row: dict[str, str]) -> str:
    """Decision rule of a rate: ``fixed`` or ``prior_corrected``.

    Records written before the rule was recorded hold the fixed threshold
    only.
    """
    return row.get("rule") or "fixed"


def partition_records(folder: Path | None) -> PartitionRecords:
    """Records written by ``check_partitions.py --out``.

    A file is named ``<benchmark>_<model>.csv``; files with another name
    or without the columns of that script are ignored.
    """
    found: PartitionRecords = {}
    if folder is None:
        return found
    for path in sorted(folder.glob("*.csv")):
        for model in MODELS:
            suffix = f"_{model}"
            if not path.stem.endswith(suffix):
                continue
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            if rows and {"table", "seed", "pipeline", "family",
                         "rows"} <= set(rows[0]):
                found[(path.stem[:-len(suffix)], model)] = rows
    return found


def missingness_records(folder: Path | None) -> MissingRecords:
    """Records written by ``check_missingness.py --out``
    (``<benchmark>_missingness.csv``)."""
    found: MissingRecords = {}
    if folder is None:
        return found
    suffix = "_missingness"
    for path in sorted(folder.glob(f"*{suffix}.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows and {"file", "section", "item", "group",
                     "value"} <= set(rows[0]):
            found[path.stem[:-len(suffix)]] = rows
    return found


def check_missingness_records(records: MissingRecords,
                              runs: Sequence[Run]) -> dict[str, str]:
    """Compare the files that the missingness records describe with the
    files that the experiments read.

    A record written with ``--summary`` carries the SHA-256 of each
    prepared file.  It must be the hash that the experiments of that
    benchmark recorded for the file of the same name; a mismatch stops the
    generator.  Returns, per benchmark, how its record identifies the
    files: ``hashes as recorded`` or ``no hash in the record`` (a record
    transcribed from a print of an earlier version).
    """
    status: dict[str, str] = {}
    for benchmark, rows in sorted(records.items()):
        hashes = {row["file"]: row.get("text", "") for row in rows
                  if (row["section"], row["item"]) == (
                      "file", "sha256_as_recorded")}
        if not hashes:
            status[benchmark] = "no hash in the record"
            continue
        recorded = {Path(entry["path"]).stem: entry["sha256"]
                    for run in runs if run.name == benchmark
                    for entry in run.manifest.get("inputs", [])}
        if not recorded:
            raise SystemExit(f"The missingness record of {benchmark} has "
                             "no experiment under --results.")
        for file, digest in sorted(hashes.items()):
            if recorded.get(file) != digest:
                raise SystemExit(
                    f"The missingness record of {benchmark} describes "
                    f"{file}.csv with sha256 {digest[:16]}...; the "
                    f"experiments read {str(recorded.get(file))[:16]}...")
        status[benchmark] = "hashes as recorded"
    return status


def composition_records(folder: Path | None) -> CompositionRecords:
    """Records written by ``check_partitions.py --all-seeds --out`` without
    ``--retrain`` (``<benchmark>_composition.csv``): what every part of
    every partition of an experiment holds.  No model is fitted for them;
    a partition depends on the seed and not on the classifier."""
    found: CompositionRecords = {}
    if folder is None:
        return found
    suffix = "_composition"
    for path in sorted(folder.glob(f"*{suffix}.csv")):
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.DictReader(handle)
                    if row.get("table") == "composition"]
        if rows and {"seed", "pipeline", "part", "family",
                     *COMPOSITION_VALUES} <= set(rows[0]):
            found[path.stem[:-len(suffix)]] = rows
    return found


def family_labels(records: PartitionRecords,
                  benchmark: str) -> dict[str, int]:
    """Class of every traffic family of a benchmark, from its partition
    records (a composition record does not hold it)."""
    labels: dict[str, int] = {}
    for (name, _), rows in records.items():
        if name == benchmark:
            for row in rows:
                if row["table"] == "rates":
                    labels[row["family"]] = int(float(row["label"]))
    return labels


def composition_by_run(rows: Sequence[dict[str, str]],
                       labels: dict[str, int], dominant: str
                       ) -> dict[tuple[str, str], dict[str, float]]:
    """Per seed and pipeline: the rows of the dominant attack family, of
    the other attack families and of the benign families in every part
    (``<kind>_<part>``), the large attack sessions of every part
    (``large_<part>``), and the rows of each kind that come from sessions
    with training rows (``seen_<kind>_<part>``)."""
    out: dict[tuple[str, str], dict[str, float]] = {}
    for row in rows:
        stat = out.setdefault((row["seed"], row["pipeline"]), {})
        part, size = row["part"], float(row["rows"])
        kind = ("benign" if labels[row["family"]] != 1 else
                "dominant" if row["family"] == dominant else "other")
        for name, value in (
                (f"{kind}_{part}", size),
                (f"large_{part}", float(row["large_attack_sessions"])),
                (f"seen_{kind}_{part}",
                 size * float(row["rows_from_train_sessions"]))):
            stat[name] = stat.get(name, 0.0) + value
    return out


def runs_without_large(per: dict[tuple[str, str], dict[str, float]]
                       ) -> list[str]:
    """Seeds whose test part of the control holds no large attack
    session."""
    return sorted((seed for (seed, pipeline), stat in per.items()
                   if pipeline == "B" and not stat.get("large_test")),
                  key=int)


def check_composition_records(compositions: CompositionRecords,
                              records: PartitionRecords,
                              runs: Sequence[Run]) -> dict[str, int]:
    """Compare the composition records with the run records and with the
    partition records of the same benchmark.

    The class of a traffic family is taken from a partition record of the
    benchmark, so one must exist.  For every seed and pipeline the test
    part must have the number of rows and the attack share of ``runs.csv``,
    in every experiment of the benchmark.  Every composition row that a
    partition record also holds must have the same values.  Where the
    attack class of a benchmark is mostly one family, the runs of its
    partition records must be the runs whose test part of the control
    holds no large attack session, as the paper says of them.  Returns
    the number of partitions compared per benchmark; a mismatch stops the
    generator.
    """
    checked: dict[str, int] = {}
    for benchmark, rows in sorted(compositions.items()):
        title = f"composition record of {benchmark}"
        labels = family_labels(records, benchmark)
        unknown = sorted({row["family"] for row in rows} - set(labels))
        if unknown:
            raise SystemExit(
                f"The {title}: no partition record of the benchmark gives "
                f"the class of the traffic families {', '.join(unknown)}.")
        experiments = [run for run in runs if run.name == benchmark]
        if not experiments:
            raise SystemExit(f"The {title} has no experiment under "
                             "--results.")
        test: dict[tuple[str, str], list[int]] = {}
        for row in rows:
            if row["part"] == "test":
                count = test.setdefault((row["seed"], row["pipeline"]),
                                        [0, 0])
                count[0] += int(float(row["rows"]))
                count[1] += int(float(row["rows"])) * (
                    labels[row["family"]] == 1)
        for run in experiments:
            recorded = recorded_runs(run)
            for (seed, pipeline), (n_test, attacks) in sorted(test.items()):
                where = f"{title}, seed {seed}, {pipeline}"
                if (seed, pipeline) not in recorded:
                    raise SystemExit(f"The {where}: no such run in "
                                     f"runs.csv of {run.model}.")
                run_row = recorded[(seed, pipeline)]
                if n_test != int(float(run_row["n_test"])) or abs(
                        attacks / n_test
                        - float(run_row["test_attack_frac"])) > 1e-9:
                    raise SystemExit(
                        f"The {where}: the test part has {n_test} rows and "
                        f"{attacks} attack rows; runs.csv of {run.model} "
                        f"records {run_row['n_test']} rows with an attack "
                        f"share of {run_row['test_attack_frac']}.")
        table = {(row["seed"], row["pipeline"], row["part"], row["family"]):
                 row for row in rows}
        for (name, model), other in sorted(records.items()):
            if name != benchmark:
                continue
            for row in other:
                if row["table"] != "composition":
                    continue
                twin = table.get((row["seed"], row["pipeline"], row["part"],
                                  row["family"]))
                if twin is None or any(
                        abs(float(twin[column]) - float(row[column])) > 1e-12
                        for column in COMPOSITION_VALUES):
                    raise SystemExit(
                        f"The {title} and the partition record of "
                        f"{benchmark} {model} disagree on seed "
                        f"{row['seed']}, {row['pipeline']}, {row['part']} "
                        f"part, family {row['family']}.")
            if has_dominant_family(other):
                refitted = sorted({row["seed"] for row in other}, key=int)
                expected = runs_without_large(composition_by_run(
                    rows, labels, dominant_family(other)))
                if refitted != expected:
                    raise SystemExit(
                        f"The partition record of {benchmark} {model} "
                        f"holds the seeds {', '.join(refitted)}; the test "
                        "part of the control holds no large attack "
                        f"session in the seeds {', '.join(expected)} "
                        f"({title}).")
        checked[benchmark] = len(test)
    return checked


def words_of(items: Sequence[str]) -> str:
    """``a``, ``a and b`` or ``a, b and c``."""
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def composition_macros(compositions: CompositionRecords,
                       records: PartitionRecords,
                       runs: Sequence[Run]) -> str:
    """Macros ``\\Comp<Benchmark><Name>`` from the composition records,
    for the benchmarks whose attack class is mostly one family.

    Over all runs: the large attack sessions in the test part of the
    control (``BTestLarge...``), the runs in which it holds none
    (``BTestNoLarge...``, with the composition of each:
    ``NoLarge<Ordinal>...``), the flows of the other attack families in it
    and their share of its attack flows, with and without a large session
    (``BTestOtherShareLarge...``, ``BTestOtherShareNoLarge...``), the rank
    correlation of that share with the true positive rate of the control
    over the runs, smallest and largest over the classifier families
    (``BTestOtherShareTprRho...``), and the same shares for the row-split
    ablation with the share of those flows that come from sessions with
    training rows (``RowTest...``).
    """
    lines: list[str] = []
    for benchmark, rows in sorted(compositions.items()):
        sources = [other for (name, _), other in sorted(records.items())
                   if name == benchmark]
        if not sources or not has_dominant_family(sources[0]):
            continue
        prefix = "Comp" + tag_of(benchmark)

        def define(name: str, value: str) -> None:
            lines.append(f"\\expandafter\\newcommand\\csname {prefix}{name}"
                         f"\\endcsname{{{value}}}")

        per = composition_by_run(rows, family_labels(records, benchmark),
                                 dominant_family(sources[0]))
        seeds = sorted({seed for seed, _ in per}, key=int)
        control = {seed: per[(seed, "B")] for seed in seeds
                   if (seed, "B") in per}

        def share(stat: dict[str, float]) -> float:
            """The other families among the attack flows of a test part."""
            return stat.get("other_test", 0.0) / (
                stat.get("dominant_test", 0.0) + stat.get("other_test", 0.0))

        define("Runs", str(len(seeds)))
        totals = {int(sum(stat.get(f"large_{part}", 0.0)
                          for part in ("train", "val", "test")))
                  for stat in control.values()}
        if len(totals) == 1:
            define("LargeSessions", str(totals.pop()))
        held = [int(stat.get("large_test", 0.0))
                for stat in control.values()]
        define("BTestLargeMin", str(min(held)))
        define("BTestLargeMax", str(max(held)))
        without = runs_without_large(per)
        define("BTestNoLargeRuns", str(len(without)))
        define("BTestLargeRuns", str(len(control) - len(without)))
        define("BTestNoLargeSeeds", words_of(without))
        for ordinal, seed in zip(ORDINALS, without):
            stat = control[seed]
            define(f"NoLarge{ordinal}Seed", seed)
            define(f"NoLarge{ordinal}Dominant",
                   thousands(int(stat.get("dominant_test", 0.0))))
            define(f"NoLarge{ordinal}Other",
                   thousands(int(stat.get("other_test", 0.0))))
            define(f"NoLarge{ordinal}OtherShare", percent(share(stat)))
        flows = [int(stat.get("other_test", 0.0))
                 for stat in control.values()]
        define("BTestOtherMin", thousands(min(flows)))
        define("BTestOtherMax", thousands(max(flows)))
        for tag, chosen in (
                ("Large", [seed for seed in control if seed not in without]),
                ("NoLarge", without)):
            if chosen:
                values = [share(control[seed]) for seed in chosen]
                define(f"BTestOtherShare{tag}Min", percent(min(values)))
                define(f"BTestOtherShare{tag}Max", percent(max(values)))
        rhos = []
        for run in runs:
            if run.name != benchmark:
                continue
            recorded = recorded_runs(run)
            rho = rank_correlation(
                [share(control[seed]) for seed in control],
                [float(recorded[(seed, "B")]["rep_tpr"])
                 for seed in control])
            if rho is not None:
                rhos.append(rho)
        if rhos:
            define("BTestOtherShareTprRhoMin", signed(min(rhos), 2))
            define("BTestOtherShareTprRhoMax", signed(max(rhos), 2))
        split = [per[(seed, "B+ROWSPLIT")] for seed in seeds
                 if (seed, "B+ROWSPLIT") in per]
        if split:
            values = [share(stat) for stat in split]
            define("RowTestOtherShareMin", percent(min(values)))
            define("RowTestOtherShareMax", percent(max(values)))
            seen = [stat.get("seen_other_test", 0.0) / stat["other_test"]
                    for stat in split if stat.get("other_test")]
            define("RowTestOtherSeenMin", percent(min(seen)))
            define("RowTestOtherSeenMax", percent(max(seen)))
            define("RowTestLargeMin", str(int(min(
                stat.get("large_test", 0.0) for stat in split))))
    return "\n".join(lines) + ("\n" if lines else "")


def composition_table(compositions: CompositionRecords,
                      records: PartitionRecords, runs: Sequence[Run],
                      benchmark: str) -> str:
    """One row per run of a benchmark whose attack class is mostly one
    family: the large attack sessions in the three parts of the control,
    the flows of the dominant attack family and of the other attack
    families in the test part of the control and of the row-split
    ablation, and the reported Macro-F1 of the control for every
    classifier family."""
    sources = [other for (name, _), other in sorted(records.items())
               if name == benchmark]
    if not sources or not has_dominant_family(sources[0]):
        return ""
    dominant = dominant_family(sources[0])
    per = composition_by_run(compositions[benchmark],
                             family_labels(records, benchmark), dominant)
    name = f"\\texttt{{{dominant}}}".replace("_", "\\_")
    seeds = sorted({seed for seed, _ in per}, key=int)
    scores = {run.model: recorded_runs(run) for run in runs
              if run.name == benchmark}
    models = [model for model in MODELS if model in scores]

    def flows(stat: dict[str, float]) -> list[str]:
        first = stat.get("dominant_test", 0.0)
        rest = stat.get("other_test", 0.0)
        return [thousands(int(first)), thousands(int(rest)),
                percent(rest / (first + rest))]

    body: list[list[str]] = []
    for seed in seeds:
        control = per[(seed, "B")]
        split = per.get((seed, "B+ROWSPLIT"))
        cells = [seed, "/".join(str(int(control.get(f"large_{part}", 0.0)))
                                for part in ("train", "val", "test")),
                 *flows(control)]
        cells += ([*flows(split), percent(
            split.get("seen_other_test", 0.0) / split["other_test"])]
            if split and split.get("other_test") else ["--"] * 4)
        cells += [f"{float(scores[model][(seed, 'B')]['rep_macro_f1']):.3f}"
                  for model in models]
        body.append(cells)
    header = [
        " & & \\multicolumn{3}{c}{test part, \\textsc{b}}"
        " & \\multicolumn{4}{c}{test part, \\textsc{b+rowsplit}}"
        + (f" & \\multicolumn{{{len(models)}}}{{c}}{{reported Macro-F1, "
           "\\textsc{b}}" if models else "") + " \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-9}"
        + (f"\\cmidrule(lr){{10-{9 + len(models)}}}" if models else ""),
        f"Seed & large sessions & {name} & other & other / attacks"
        f" & {name} & other & other / attacks & other, seen"
        + "".join(f" & {MODELS[model]}" for model in models) + " \\\\"]
    return tabular("rc" + "rrr" + "rrrr" + "c" * len(models), header, body)


def recorded_runs(run: Run) -> dict[tuple[str, str], dict[str, str]]:
    """The rows of ``runs.csv`` of an experiment by seed and pipeline."""
    with (run.folder / "runs.csv").open(newline="",
                                        encoding="utf-8") as handle:
        return {(row["seed"], row["pipeline"]): row
                for row in csv.DictReader(handle)}


def check_partition_records(records: PartitionRecords, runs: Sequence[Run]
                            ) -> dict[tuple[str, str], float]:
    """Compare the partition records with the run records they describe.

    For every reconstructed run and pipeline, the test part of the record
    must have the number of rows and the attack share of ``runs.csv``, and
    the Macro-F1 that follows from the flagged flows per family must be
    the recorded one.  On the external set the flagged flows must give the
    recorded true positive and true negative rates under each decision
    rule that the record holds.  Returns the largest difference of the
    Macro-F1 per experiment; any mismatch stops the generator.
    """
    by_key = {(run.name, run.model): run for run in runs}
    worst: dict[tuple[str, str], float] = {}
    for key, rows in sorted(records.items()):
        title = f"partition records of {key[0]} {key[1]}"
        run = by_key.get(key)
        if run is None:
            raise SystemExit(f"The {title} have no experiment under "
                             "--results.")
        recorded = recorded_runs(run)
        labels = {row["family"]: int(float(row["label"]))
                  for row in rows if row["table"] == "rates"}
        worst[key] = 0.0
        for seed, pipeline in sorted({(r["seed"], r["pipeline"])
                                      for r in rows}):
            where = f"{title}, seed {seed}, {pipeline}"
            if (seed, pipeline) not in recorded:
                raise SystemExit(f"The {where}: no such run in runs.csv.")
            run_row = recorded[(seed, pipeline)]
            test = [r for r in rows if r["table"] == "composition"
                    and (r["seed"], r["pipeline"], r["part"]) == (
                        seed, pipeline, "test")]
            n_test = sum(int(float(r["rows"])) for r in test)
            attacks = sum(int(float(r["rows"])) for r in test
                          if labels.get(r["family"]) == 1)
            if test and (n_test != int(float(run_row["n_test"])) or abs(
                    attacks / n_test - float(run_row["test_attack_frac"])
                    ) > 1e-9):
                raise SystemExit(
                    f"The {where}: the test part has {n_test} rows and "
                    f"{attacks} attack rows; runs.csv records "
                    f"{run_row['n_test']} rows with an attack share of "
                    f"{run_row['test_attack_frac']}.")
            scored = [r for r in rows if r["table"] == "rates"
                      and rule_of(r) == "fixed"
                      and (r["seed"], r["pipeline"], r["scope"]) == (
                          seed, pipeline, "test")]
            if not scored:
                continue
            count = {0: [0, 0], 1: [0, 0]}  # label -> [flagged, rows]
            for r in scored:
                label, size = int(float(r["label"])), int(float(r["rows"]))
                count[label][0] += round(float(r["flagged"]) * size)
                count[label][1] += size
            tp, fp = count[1][0], count[0][0]
            fn, tn = count[1][1] - tp, count[0][1] - fp
            f1_attack = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
            f1_benign = 2 * tn / (2 * tn + fp + fn) if tn else 0.0
            difference = abs((f1_attack + f1_benign) / 2
                             - float(run_row["rep_macro_f1"]))
            if difference > RECORD_TOLERANCE:
                raise SystemExit(
                    f"The {where}: the flagged flows give a Macro-F1 of "
                    f"{(f1_attack + f1_benign) / 2:.6f}; runs.csv records "
                    f"{float(run_row['rep_macro_f1']):.6f}.")
            worst[key] = max(worst[key], difference)
            for rule, columns in (("fixed", ("ext_tpr", "ext_tnr")),
                                  ("prior_corrected",
                                   ("ext_pc_tpr", "ext_pc_tnr"))):
                outside = [r for r in rows if r["table"] == "rates"
                           and rule_of(r) == rule
                           and (r["seed"], r["pipeline"], r["scope"]) == (
                               seed, pipeline, "external")]
                if not outside:
                    continue
                count = {0: [0, 0], 1: [0, 0]}
                for r in outside:
                    label, size = (int(float(r["label"])),
                                   int(float(r["rows"])))
                    count[label][0] += round(float(r["flagged"]) * size)
                    count[label][1] += size
                derived = (count[1][0] / count[1][1] if count[1][1]
                           else math.nan,
                           1.0 - count[0][0] / count[0][1] if count[0][1]
                           else math.nan)
                for column, value in zip(columns, derived):
                    stored = run_row.get(column, "")
                    if stored == "" or math.isnan(value):
                        continue
                    if abs(value - float(stored)) > RECORD_TOLERANCE:
                        raise SystemExit(
                            f"The {where}: on the external set the flagged "
                            f"flows give {column} = {value:.6f}; runs.csv "
                            f"records {float(stored):.6f}.")
    return worst


def dominant_family(rows: Sequence[dict[str, str]]) -> str:
    """The attack family with the most rows on the external set."""
    sizes: dict[str, float] = {}
    for row in rows:
        if (row["table"] == "rates" and row["scope"] == "external"
                and float(row["label"]) == 1):
            sizes[row["family"]] = max(sizes.get(row["family"], 0.0),
                                       float(row["rows"]))
    if not sizes:
        raise SystemExit("The partition records hold no rates on the "
                         "external set; rerun check_partitions.py with "
                         "--retrain.")
    return max(sizes, key=lambda family: sizes[family])


def family_counts(rows: Sequence[dict[str, str]], seed: str, pipeline: str,
                  scope: str, dominant: str, rule: str = "fixed"
                  ) -> dict[str, float]:
    """Flows and flagged flows of one refit under one decision rule: the
    dominant attack family, the other attack families and the benign
    families."""
    out = {"dominant": 0.0, "dominant_hit": 0.0, "other": 0.0,
           "other_hit": 0.0, "benign": 0.0, "benign_hit": 0.0}
    for row in rows:
        if (row["table"] != "rates" or row["seed"] != seed
                or row["pipeline"] != pipeline or row["scope"] != scope
                or rule_of(row) != rule):
            continue
        kind = ("benign" if float(row["label"]) != 1 else
                "dominant" if row["family"] == dominant else "other")
        out[kind] += float(row["rows"])
        out[kind + "_hit"] += round(float(row["flagged"]) * float(row["rows"]))
    return out


def has_dominant_family(rows: Sequence[dict[str, str]]) -> bool:
    """True if one attack family holds most attack flows of the external
    set (as the flood of BCCC-UDP-QUIC-IDS-2025 does)."""
    seeds = sorted({row["seed"] for row in rows}, key=int)
    outside = family_counts(rows, seeds[0], "B", "external",
                            dominant_family(rows))
    return outside["dominant"] > outside["other"]


def residual_auroc(rows: Sequence[dict[str, str]],
                   recorded: dict[tuple[str, str], dict[str, str]],
                   pipeline: str = "B") -> dict[str, dict[str, Any]]:
    """AUROC, on the external set, of the attack families that a decision
    rule does not flag completely.

    The AUROC of a set of attack flows against the benign flows is the
    mean of the AUROCs of its parts, weighted by their sizes.  In a run in
    which a rule flags every flow of some attack families and no benign
    flow, each of those flows has a higher score than every benign flow, so
    that their AUROC is one and the AUROC of the other attack flows follows
    from the recorded AUROC of the whole external set::

        AUROC_rest = (AUROC * (n1 + n2) - n1) / n2

    Returns, per rule, the values of the runs in which this applies and the
    pairs ``(n1, n2)`` that occur.
    """
    out: dict[str, dict[str, Any]] = {}
    seeds = sorted({row["seed"] for row in rows}, key=int)
    for rule in ("fixed", "prior_corrected"):
        values: list[float] = []
        sizes: set[tuple[int, int]] = set()
        for seed in seeds:
            stored = recorded.get((seed, pipeline), {}).get("ext_auroc", "")
            chosen = [row for row in rows if row["table"] == "rates"
                      and (row["seed"], row["pipeline"], row["scope"]) == (
                          seed, pipeline, "external")
                      and rule_of(row) == rule]
            if not chosen or stored == "" or not math.isfinite(
                    float(stored)):
                continue
            first = rest = false_alarms = 0
            for row in chosen:
                size = int(float(row["rows"]))
                hits = round(float(row["flagged"]) * size)
                if float(row["label"]) != 1:
                    false_alarms += hits
                elif hits == size:
                    first += size
                else:
                    rest += size
            if false_alarms or not first or not rest:
                continue
            values.append((float(stored) * (first + rest) - first) / rest)
            sizes.add((first, rest))
        if values:
            out[rule] = {"values": values, "sizes": sizes}
    return out


def incomplete_families(rows: Sequence[dict[str, str]],
                        suffix: str) -> set[str] | None:
    """The traffic families of a prepared file whose rows all have an
    undefined cell, provided that no other row of the file has one (so
    that "has an undefined cell" and "belongs to one of these families"
    name the same rows); ``None`` where the record does not show that."""
    table = {(row["section"], row["item"], row["group"]): row["value"]
             for row in rows if row["file"].endswith(suffix)}
    sizes = {group[len("family:"):]: float(value)
             for (section, item, group), value in table.items()
             if (section, item) == ("cells", "rows")
             and group.startswith("family:") and value != ""}
    try:
        with_missing = sum(float(table[("count", "rows_with_missing", group)])
                           for group in ("benign", "attack"))
        partial = {family for family in sizes if float(
            table[("cells", "missing_share", f"family:{family}")]) > 0}
    except (KeyError, ValueError):
        return None
    if not sizes or sum(sizes[family] for family in partial) != with_missing:
        return None
    return partial


def share_text(hits: float, total: float) -> str:
    """A share with three decimals, or a dash when nothing was counted."""
    return f"{hits / total:.3f}" if total else "--"


def diagnostic_macros(records: PartitionRecords,
                      runs: Sequence[Run] = (),
                      missing: MissingRecords | None = None) -> str:
    """Macros ``\\Diag<Benchmark><Model><Name>`` from the partition records.

    Per reconstructed run (``First``, ``Second``, ... in the order of the
    seeds): what the control's test part holds, the large attack sessions
    per part, and how many flows of the attack families other than the
    dominant one are flagged, for the control (``B``) and the row-split
    ablation (``Row``), on the test part and on the external set, with the
    false positive rate (``Fpr``).  The prefix ``Pc`` marks the same
    quantities under the prior-corrected rule.  Without an ordinal: the
    smallest and the largest value over the reconstructed runs.
    ``<Pipeline>TestExtOtherDiff``: for one refit, its flagged share of
    the other families on the test part minus that on the external set.
    ``\\Diag<Benchmark>Models<Name>``: the smallest and the largest value
    over the runs and the classifier families of a benchmark.

    With the run records: ``<Rule>ExtRestAuroc...``, the AUROC of the
    attack families that a rule does not flag completely (see
    ``residual_auroc``; ``...Runs`` is the number of runs in which the
    derivation applies).  With a missingness record of the benchmark:
    ``<Rule><Scope>EqualsIncompleteRuns``, the number of runs in which the
    flagged rows are exactly the rows that have an undefined cell.
    """
    lines: list[str] = []
    experiments = {(run.name, run.model): run for run in runs}
    # Per benchmark: the values of every classifier family, by kind of
    # number ("rate" or "gap") and name.
    pooled: dict[str, dict[tuple[str, str], list[float]]] = {}

    for (benchmark, model), rows in sorted(records.items()):
        prefix = "Diag" + tag_of(benchmark) + tag_of(model)

        def define(name: str, value: str) -> None:
            lines.append(f"\\expandafter\\newcommand\\csname {prefix}{name}"
                         f"\\endcsname{{{value}}}")

        dominant = dominant_family(rows)
        labels = {row["family"]: int(float(row["label"]))
                  for row in rows if row["table"] == "rates"}
        seeds = sorted({row["seed"] for row in rows}, key=int)
        define("Runs", str(len(seeds)))
        for name, value in rule_macros(rows, labels).items():
            define(name, value)
        if (benchmark, model) in experiments:
            rests = residual_auroc(rows, recorded_runs(
                experiments[(benchmark, model)]))
            for rule, rule_tag in (("fixed", "Fixed"),
                                   ("prior_corrected", "Pc")):
                if rule not in rests:
                    continue
                values = rests[rule]["values"]
                name = f"{rule_tag}ExtRestAuroc"
                define(name + "Runs", str(len(values)))
                define(name + "Mean", f"{statistics.mean(values):.3f}")
                define(name + "Min", f"{min(values):.3f}")
                define(name + "Max", f"{max(values):.3f}")
                if len(rests[rule]["sizes"]) == 1:
                    first, rest = next(iter(rests[rule]["sizes"]))
                    define(f"{rule_tag}ExtRestFlaggedRows", thousands(first))
                    define(f"{rule_tag}ExtRestRows", thousands(rest))
        for scope, scope_tag, suffix in (("test", "Test", "_benchmark"),
                                         ("external", "Ext", "_external")):
            partial = incomplete_families(
                (missing or {}).get(benchmark, []), suffix)
            if partial is None:
                continue
            for rule, rule_tag in (("fixed", "Fixed"),
                                   ("prior_corrected", "Pc")):
                equal = 0
                for seed in seeds:
                    chosen = [row for row in rows if row["table"] == "rates"
                              and (row["seed"], row["pipeline"],
                                   row["scope"]) == (seed, "B", scope)
                              and rule_of(row) == rule]
                    equal += bool(chosen) and all(
                        round(float(row["flagged"]) * float(row["rows"]))
                        == (float(row["rows"]) if row["family"] in partial
                            else 0) for row in chosen)
                if any(rule_of(row) == rule for row in rows):
                    define(f"{rule_tag}{scope_tag}EqualsIncompleteRuns",
                           str(equal))
        if len(seeds) > len(ORDINALS) or not has_dominant_family(rows):
            # The summaries below describe a benchmark whose attack class
            # is mostly one family, for a handful of reconstructed runs.
            continue
        define("Seeds", " and ".join(seeds) if len(seeds) < 3
               else ", ".join(seeds))
        define("Dominant", dominant.replace("_", "\\_"))
        define("OtherFamilies", str(sum(
            1 for family, label in labels.items()
            if label == 1 and family != dominant)))
        rates: dict[str, list[float]] = {}
        gaps: dict[str, list[float]] = {}
        shares: dict[str, list[float]] = {}
        counts: dict[str, list[int]] = {}
        # Records written before the rule was recorded hold one rule.
        corrected = any(rule_of(row) == "prior_corrected" for row in rows)

        def note(name: str, hits: float, total: float) -> str:
            if total:
                rates.setdefault(name, []).append(hits / total)
            return share_text(hits, total)

        def whole(name: str, value: float) -> str:
            counts.setdefault(name, []).append(int(value))
            return thousands(int(value))

        def gap(name: str, inside: dict[str, float],
                beyond: dict[str, float]) -> None:
            """Same refit: test part minus external set, other families."""
            if inside["other"] and beyond["other"]:
                gaps.setdefault(name, []).append(
                    inside["other_hit"] / inside["other"]
                    - beyond["other_hit"] / beyond["other"])

        for ordinal, seed in zip(ORDINALS, seeds):
            define(f"{ordinal}Seed", seed)
            large = {part: int(sum(
                float(row["large_attack_sessions"]) for row in rows
                if row["table"] == "composition" and row["seed"] == seed
                and row["pipeline"] == "B" and row["part"] == part))
                for part in ("train", "val", "test")}
            for part, label in (("train", "Train"), ("val", "Val"),
                                ("test", "Test")):
                define(f"{ordinal}BLarge{label}",
                       whole(f"BLarge{label}", large[part]))
            if seed == seeds[0]:
                define("LargeSessions", str(sum(large.values())))
            for pipeline, tag in (("B", "B"), ("B+ROWSPLIT", "Row")):
                test = family_counts(rows, seed, pipeline, "test", dominant)
                outside = family_counts(rows, seed, pipeline, "external",
                                        dominant)
                attacks = test["dominant"] + test["other"]
                define(f"{ordinal}{tag}TestAttacks",
                       whole(f"{tag}TestAttacks", attacks))
                define(f"{ordinal}{tag}TestDominant",
                       whole(f"{tag}TestDominant", test["dominant"]))
                define(f"{ordinal}{tag}TestOther",
                       whole(f"{tag}TestOther", test["other"]))
                define(f"{ordinal}{tag}TestOtherDetected",
                       whole(f"{tag}TestOtherDetected", test["other_hit"]))
                define(f"{ordinal}{tag}TestOtherTpr", note(
                    f"{tag}TestOtherTpr", test["other_hit"], test["other"]))
                define(f"{ordinal}{tag}TestDominantTpr", note(
                    f"{tag}TestDominantTpr", test["dominant_hit"],
                    test["dominant"]))
                define(f"{ordinal}{tag}ExtOtherDetected",
                       whole(f"{tag}ExtOtherDetected", outside["other_hit"]))
                define(f"{ordinal}{tag}ExtOtherTpr", note(
                    f"{tag}ExtOtherTpr", outside["other_hit"],
                    outside["other"]))
                define(f"{ordinal}{tag}ExtDominantTpr", note(
                    f"{tag}ExtDominantTpr", outside["dominant_hit"],
                    outside["dominant"]))
                # False positive rate, and the same quantities under the
                # prior-corrected rule (prefix Pc) where the record has it.
                define(f"{ordinal}{tag}TestFpr", note(
                    f"{tag}TestFpr", test["benign_hit"], test["benign"]))
                define(f"{ordinal}{tag}ExtFpr", note(
                    f"{tag}ExtFpr", outside["benign_hit"],
                    outside["benign"]))
                gap(f"{tag}TestExtOtherDiff", test, outside)
                by_scope: dict[str, dict[str, float]] = {}
                for scope, scope_tag in ((("test", "Test"),
                                          ("external", "Ext"))
                                         if corrected else ()):
                    counted = family_counts(rows, seed, pipeline, scope,
                                            dominant, "prior_corrected")
                    by_scope[scope] = counted
                    name = f"Pc{tag}{scope_tag}"
                    define(f"{ordinal}{name}OtherDetected", whole(
                        f"{name}OtherDetected", counted["other_hit"]))
                    define(f"{ordinal}{name}OtherTpr", note(
                        f"{name}OtherTpr", counted["other_hit"],
                        counted["other"]))
                    define(f"{ordinal}{name}DominantTpr", note(
                        f"{name}DominantTpr", counted["dominant_hit"],
                        counted["dominant"]))
                    define(f"{ordinal}{name}Fpr", note(
                        f"{name}Fpr", counted["benign_hit"],
                        counted["benign"]))
                if corrected:
                    gap(f"Pc{tag}TestExtOtherDiff", by_scope["test"],
                        by_scope["external"])
                if seed == seeds[0] and pipeline == "B":
                    define("ExtDominantRows",
                           thousands(int(outside["dominant"])))
                    define("ExtOtherRows", thousands(int(outside["other"])))
                if attacks:
                    # The other families as a share of the attack flows of
                    # the test part.
                    shares.setdefault(f"{tag}TestOtherShare", []).append(
                        test["other"] / attacks)
                # Share of the other families' test flows whose session also
                # has training rows (zero by construction for the control).
                seen = total = 0.0
                for row in rows:
                    if (row["table"] == "composition" and row["seed"] == seed
                            and row["pipeline"] == pipeline
                            and row["part"] == "test"
                            and labels.get(row["family"]) == 1
                            and row["family"] != dominant):
                        total += float(row["rows"])
                        seen += float(row["rows"]) * float(
                            row["rows_from_train_sessions"])
                if total:
                    shares.setdefault(f"{tag}TestOtherSeen", []).append(
                        seen / total)
                define(f"{ordinal}{tag}TestOtherSeen",
                       percent(seen / total) if total else "--")
        for name, values in sorted(rates.items()):
            define(name + "Min", f"{min(values):.3f}")
            define(name + "Max", f"{max(values):.3f}")
        for name, values in sorted(gaps.items()):
            define(name + "Min", signed(min(values)))
            define(name + "Max", signed(max(values)))
        group = pooled.setdefault(benchmark, {})
        for kind, table in (("rate", rates), ("gap", gaps)):
            for name, values in table.items():
                group.setdefault((kind, name), []).extend(values)
        for name, values in sorted(shares.items()):
            define(name + "Min", percent(min(values)))
            define(name + "Max", percent(max(values)))
        for name, numbers in sorted(counts.items()):
            define(name + "Min", thousands(min(numbers)))
            define(name + "Max", thousands(max(numbers)))
    for benchmark, group in sorted(pooled.items()):
        # Over the runs and the classifier families of a benchmark.
        prefix = "Diag" + tag_of(benchmark) + "Models"
        for (kind, name), values in sorted(group.items()):
            for end, value in (("Min", min(values)), ("Max", max(values))):
                text = signed(value) if kind == "gap" else f"{value:.3f}"
                lines.append(f"\\expandafter\\newcommand\\csname "
                             f"{prefix}{name}{end}\\endcsname{{{text}}}")
    if records:
        # Over all records: a refit is one pipeline fitted on one
        # reconstructed partition.
        refits = sum(len({(row["seed"], row["pipeline"]) for row in rows
                          if row["table"] == "rates"})
                     for rows in records.values())
        for name, value in (("Records", len(records)), ("Refits", refits)):
            lines.append(f"\\expandafter\\newcommand\\csname DiagAll{name}"
                         f"\\endcsname{{{thousands(value)}}}")
    return "\n".join(lines) + ("\n" if lines else "")


def flagged_by_rule(rows: Sequence[dict[str, str]], pipeline: str = "B"
                    ) -> dict[tuple[str, str, str], dict[str, list[float]]]:
    """Per scope, family and rule: the flagged shares, the numbers of rows
    and the seeds of the reconstructed runs of one pipeline (three lists
    in the same order; a family that a test part does not hold has no
    entry for that run)."""
    found: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for row in rows:
        if row["table"] != "rates" or row["pipeline"] != pipeline:
            continue
        entry = found.setdefault(
            (row["scope"], row["family"], rule_of(row)),
            {"flagged": [], "rows": [], "seed": []})
        entry["flagged"].append(float(row["flagged"]))
        entry["rows"].append(float(row["rows"]))
        entry["seed"].append(float(row["seed"]))
    return found


def rule_macros(rows: Sequence[dict[str, str]],
                labels: dict[str, int]) -> dict[str, str]:
    """Counts of families that the control detects or misses in every run.

    ``<Rule><Scope>DetectedFamilies`` and ``...Rows`` count the attack
    families (and their flows) of which the control flags at least 95% in
    every reconstructed run, ``...Missed...`` those of which it flags at
    most 5%, and ``...FalseFamilies`` the benign families of which it
    flags at least 95%.  ``<Rule>`` is ``Fixed`` or ``Pc`` (prior
    correction), ``<Scope>`` is ``Test`` or ``Ext``.

    How sharp the division is: ``...DetectedMin`` is the smallest flagged
    share of a detected family in a run and ``...MissedMax`` the largest
    of a missed one.  False alarms: ``...FalseAlarmRuns`` is the number of
    runs in which at least one benign flow is flagged, ``...FalseAlarmMin``
    and ``...FalseAlarmMax`` the smallest and the largest number of
    flagged benign flows in a run; ``...WorstBenign`` names the benign
    family with the largest flagged share in a run, ``...WorstBenignMin``
    and ``...WorstBenignMax`` are its smallest and largest share over the
    runs.  ``ExtBenignRows`` and, per rule, ``...ExtWorstBenignRows`` are
    numbers of flows of the external set.
    """
    out: dict[str, str] = {"DetectedShare": f"{DETECTED_SHARE:.2f}",
                           "MissedShare": f"{MISSED_SHARE:.2f}"}
    found = flagged_by_rule(rows)
    for scope, scope_tag in (("test", "Test"), ("external", "Ext")):
        families = sorted({family for part, family, _ in found
                           if part == scope})
        if not families:
            continue
        attacks = [f for f in families if labels.get(f) == 1]
        benign = [f for f in families if labels.get(f) == 0]
        out[f"{scope_tag}AttackFamilies"] = str(len(attacks))
        out[f"{scope_tag}BenignFamilies"] = str(len(benign))
        if scope == "external":
            # The external set is the same in every run.
            out["ExtAttackRows"] = thousands(int(sum(
                found[(scope, family, "fixed")]["rows"][0]
                for family in attacks)))
            out["ExtBenignRows"] = thousands(int(sum(
                found[(scope, family, "fixed")]["rows"][0]
                for family in benign)))
        for rule, rule_tag in (("fixed", "Fixed"), ("prior_corrected", "Pc")):
            if not any((scope, family, rule) in found for family in families):
                continue
            detected = [f for f in attacks if min(
                found[(scope, f, rule)]["flagged"]) >= DETECTED_SHARE]
            missed = [f for f in attacks if max(
                found[(scope, f, rule)]["flagged"]) <= MISSED_SHARE]
            false = [f for f in benign if min(
                found[(scope, f, rule)]["flagged"]) >= DETECTED_SHARE]
            tag = rule_tag + scope_tag
            out[f"{tag}DetectedFamilies"] = str(len(detected))
            out[f"{tag}MissedFamilies"] = str(len(missed))
            out[f"{tag}FalseFamilies"] = str(len(false))
            if scope == "external":
                for name, chosen in (("Detected", detected),
                                     ("Missed", missed), ("False", false)):
                    out[f"{tag}{name}Rows"] = thousands(int(sum(
                        found[(scope, family, rule)]["rows"][0]
                        for family in chosen)))
            lowest = [min(found[(scope, f, rule)]["flagged"])
                      for f in detected]
            highest = [max(found[(scope, f, rule)]["flagged"])
                       for f in missed]
            out[f"{tag}DetectedMin"] = (f"{min(lowest):.3f}" if lowest
                                        else "--")
            out[f"{tag}MissedMax"] = (f"{max(highest):.3f}" if highest
                                      else "--")
            if not benign:
                continue
            # Flagged benign flows per run.  A record holds shares; a count
            # is the share times the rows, a whole number up to rounding.
            alarms: dict[float, int] = {}
            for family in benign:
                entry = found[(scope, family, rule)]
                for seed, share, size in zip(entry["seed"], entry["flagged"],
                                             entry["rows"]):
                    alarms[seed] = alarms.get(seed, 0) + round(share * size)
            out[f"{tag}FalseAlarmRuns"] = str(sum(
                1 for count in alarms.values() if count))
            out[f"{tag}FalseAlarmMin"] = thousands(min(alarms.values()))
            out[f"{tag}FalseAlarmMax"] = thousands(max(alarms.values()))
            # Ties (as where no benign flow is flagged) go to the first name.
            worst = min(benign, key=lambda family: (
                -max(found[(scope, family, rule)]["flagged"]), family))
            shares = found[(scope, worst, rule)]["flagged"]
            out[f"{tag}WorstBenign"] = worst.replace("_", "\\_")
            out[f"{tag}WorstBenignMin"] = f"{min(shares):.3f}"
            out[f"{tag}WorstBenignMax"] = f"{max(shares):.3f}"
            if scope == "external":
                out[f"{tag}WorstBenignRows"] = thousands(int(
                    found[(scope, worst, rule)]["rows"][0]))
    return out


def diagnostic_rules_table(records: PartitionRecords, missing: MissingRecords,
                           benchmark: str, model: str,
                           pipeline: str = "B") -> str:
    """Share of flagged flows per traffic family under the two decision
    rules, for one pipeline (the control unless stated): its own test part
    and the external set, with the share of undefined cells of each family
    where a missingness record of the benchmark exists.  Smallest and
    largest value over the reconstructed runs."""
    rows = records[(benchmark, model)]
    found = flagged_by_rule(rows, pipeline)
    if not any(rule == "prior_corrected" for _, _, rule in found):
        return ""
    labels = {row["family"]: int(float(row["label"]))
              for row in rows if row["table"] == "rates"}
    undefined: dict[tuple[str, str], str] = {}
    for row in missing.get(benchmark, []):
        scope = ("test" if row["file"].endswith("_benchmark") else
                 "external" if row["file"].endswith("_external") else "")
        if (scope and (row["section"], row["item"]) == (
                "cells", "missing_share")
                and row["group"].startswith("family:")
                and row["value"] != ""):
            undefined[(scope, row["group"][len("family:"):])] = percent(
                float(row["value"]))

    def spread(values: Sequence[float], digits: int = 3) -> str:
        low, high = f"{min(values):.{digits}f}", f"{max(values):.{digits}f}"
        return low if low == high else f"{low}--{high}"

    def count_spread(values: Sequence[float]) -> str:
        low, high = thousands(int(min(values))), thousands(int(max(values)))
        return low if low == high else f"{low}--{high}"

    body: list[list[str]] = []
    for scope, title in (("test", "Test part of the benchmark"),
                         ("external", "External set")):
        families = sorted(
            {family for part, family, _ in found if part == scope},
            key=lambda family: (
                -labels.get(family, 0),
                -max(found[(scope, family, "fixed")]["rows"]), family))
        if not families:
            continue
        if body:
            body.append(["\\addlinespace"])
        body.append([f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\"])
        for family in families:
            fixed = found[(scope, family, "fixed")]
            corrected = found.get((scope, family, "prior_corrected"))
            body.append([
                f"\\texttt{{{family}}}".replace("_", "\\_"),
                count_spread(fixed["rows"]),
                undefined.get((scope, family), "--"),
                spread(fixed["flagged"]),
                spread(corrected["flagged"]) if corrected else "--"])
    header = ["Traffic family & rows & undefined & fixed & prior-corrected "
              "\\\\"]
    return tabular("lrrcc", header, body)


def diagnostic_family_table(records: PartitionRecords,
                            order: Sequence[str]) -> str:
    """Flows per traffic family on the external set and the share that a
    refitted model flags as attack at the fixed threshold: the control and
    the row-split ablation (smallest and largest value over the
    reconstructed runs), with one group of columns per benchmark, in the
    given order of benchmarks, and one block of rows per classifier family.
    After the attack families of a block, one row gives the families other
    than the dominant one together.  Only benchmarks whose attack class is
    mostly one family are shown."""
    chosen = {key: rows for key, rows in records.items()
              if has_dominant_family(rows)}
    names = sorted({benchmark for benchmark, _ in chosen},
                   key=list(order).index)
    models = [model for model in MODELS
              if any(family == model for _, family in chosen)]
    pipelines = (("B", "\\textsc{b}"), ("B+ROWSPLIT", "\\textsc{b+rowsplit}"))
    if not names:
        return ""

    def spread(values: Sequence[float]) -> str:
        if not values:
            return "--"
        low, high = f"{min(values):.3f}", f"{max(values):.3f}"
        return low if low == high else f"{low}--{high}"

    # Flows of every family (the external set is the same for every run,
    # pipeline and classifier) and the order of the rows.
    sizes: dict[str, dict[str, int]] = {}
    labels: dict[str, int] = {}
    for (benchmark, _), rows in chosen.items():
        for row in rows:
            if row["table"] == "rates" and row["scope"] == "external":
                labels[row["family"]] = int(float(row["label"]))
                sizes.setdefault(row["family"], {})[benchmark] = int(
                    float(row["rows"]))
    attacks = sorted((family for family in sizes if labels[family] == 1),
                     key=lambda family: (-max(sizes[family].values()),
                                         family))
    benign = sorted(family for family in sizes if labels[family] == 0)
    width = 1 + len(pipelines)
    body: list[list[str]] = []
    for model in models:
        flagged: dict[tuple[str, str, str], list[float]] = {}
        together: dict[tuple[str, str], list[float]] = {}
        rest: dict[str, int] = {}
        for benchmark in names:
            rows = chosen.get((benchmark, model), [])
            if not rows:
                continue
            for row in rows:
                if (row["table"] == "rates" and row["scope"] == "external"
                        and rule_of(row) == "fixed"):
                    flagged.setdefault(
                        (row["family"], benchmark, row["pipeline"]),
                        []).append(float(row["flagged"]))
            dominant = dominant_family(rows)
            for seed in sorted({row["seed"] for row in rows}, key=int):
                for key, _ in pipelines:
                    counted = family_counts(rows, seed, key, "external",
                                            dominant)
                    if counted["other"]:
                        rest[benchmark] = int(counted["other"])
                        together.setdefault((benchmark, key), []).append(
                            counted["other_hit"] / counted["other"])
        if body:
            body.append(["\\addlinespace"])
        first = True
        for family in attacks + ["", *benign]:
            cells = [MODELS[model] if first else "",
                     f"\\texttt{{{family}}}".replace("_", "\\_") if family
                     else "\\emph{small families}"]
            first = False
            for benchmark in names:
                size = (sizes[family].get(benchmark) if family
                        else rest.get(benchmark))
                if size is None or (benchmark, model) not in chosen:
                    cells += ["--"] * width
                    continue
                cells.append(thousands(size))
                cells += [spread(flagged.get((family, benchmark, key), [])
                                 if family
                                 else together.get((benchmark, key), []))
                          for key, _ in pipelines]
            body.append(cells)
    header = [
        " & & " + " & ".join(
            f"\\multicolumn{{{width}}}{{c}}{{{benchmark_label(name)}}}"
            for name in names) + " \\\\",
        "".join(f"\\cmidrule(lr){{{3 + width * i}-{2 + width * (i + 1)}}}"
                for i in range(len(names))),
        "Model & Traffic family" + (" & flows" + "".join(
            f" & {label}" for _, label in pipelines)) * len(names)
        + " \\\\"]
    return tabular("ll" + ("r" + "c" * len(pipelines)) * len(names),
                   header, body)


def whole_percent(value: float, printed: bool) -> str:
    """A fraction as a whole percentage.

    ``printed`` says that the value was transcribed from a print with two
    decimals of a percentage.  Such a value cannot be rounded safely when
    it lies on a rounding boundary, and the generator stops instead of
    guessing.
    """
    points = 100 * value
    if printed and abs(points % 1 - 0.5) < 0.0051:
        raise SystemExit(
            f"A transcribed value of {points:.2f}% cannot be rounded to a "
            "whole percentage without the full precision; rerun "
            "check_missingness.py with --out.")
    return f"{math.floor(points + 0.5):d}\\%"


def missingness_macros(records: MissingRecords) -> str:
    """Macros ``\\Miss<Benchmark><File><Name>`` from the missingness records.

    ``<File>`` is ``Bench`` or ``Ext`` for the two prepared files,
    ``Pooled`` for both together and ``Raw`` for the table before the cap.
    Shares of undefined cells are whole percentages; for a named feature
    ``Feat<Feature>`` gives the rows with a value and the correlation with
    the label.
    """
    lines: list[str] = []
    for benchmark, rows in sorted(records.items()):
        prefix = "Miss" + tag_of(benchmark)

        def define(name: str, value: str) -> None:
            lines.append(f"\\expandafter\\newcommand\\csname {prefix}{name}"
                         f"\\endcsname{{{value}}}")

        for file in dict.fromkeys(row["file"] for row in rows):
            role = ("Bench" if file.endswith("_benchmark") else
                    "Ext" if file.endswith("_external") else
                    "Pooled" if file == "pooled" else
                    "Raw" if file == "raw_table" else "")
            if not role:
                continue
            table = {(row["section"], row["item"], row["group"]): row
                     for row in rows if row["file"] == file}
            printed = ("file", "transcribed_from_text", "all") in table

            def number(section: str, item: str,
                       group: str = "all") -> float | None:
                entry = table.get((section, item, group))
                if entry is None or entry["value"] == "":
                    return None
                return float(entry["value"])

            def share(name: str, value: float | None) -> None:
                if value is not None:
                    define(role + name, whole_percent(value, printed))

            def count(name: str, value: float | None) -> None:
                if value is not None:
                    define(role + name, thousands(int(value)))

            count("Rows", number("rows", "rows"))
            count("Features", number("rows", "features"))
            for group, name in (("all", "CellsAll"), ("benign", "CellsBenign"),
                                ("attack", "CellsAttack")):
                share(name, number("cells", "missing_share", group))
            # Families: the largest attack family and the range of the rest.
            families = [key[2][len("family:"):] for key in table
                        if key[:2] == ("cells", "rows")
                        and key[2].startswith("family:")]
            attack_families = []
            for family in families:
                group = f"family:{family}"
                attack_share = number("cells", "attack_share", group)
                is_attack = (attack_share > 0.5 if attack_share is not None
                             else family.lower() not in BENIGN_FAMILIES)
                if is_attack:
                    attack_families.append((
                        number("cells", "rows", group) or 0.0, family,
                        number("cells", "missing_share", group)))
            attack_families.sort(key=lambda entry: (-entry[0], entry[1]))
            if attack_families:
                # Attack families, and those with undefined cells at all.
                count("AttackFamilies", len(attack_families))
                count("AttackFamiliesMissing", sum(
                    1 for entry in attack_families if (entry[2] or 0.0) > 0))
                share("CellsDominant", attack_families[0][2])
                rest = [entry[2] for entry in attack_families[1:]
                        if entry[2] is not None]
                if rest:
                    share("CellsOtherMin", min(rest))
                    share("CellsOtherMax", max(rest))
                    count("OtherFamilies", len(rest))
            area = number("count", "auroc")
            if area is not None:
                define(role + "CountAuroc", f"{area:.3f}")
            count("CountMedianBenign", number("count", "median", "benign"))
            count("CountMedianAttack", number("count", "median", "attack"))
            for group, name in (("benign", "Benign"), ("attack", "Attack")):
                total = number("count", "rows", group)
                count(name + "Rows", total)
                for item, label in (("rows_with_missing", "Any"),
                                    ("one_class_rows", "Only")):
                    section = "count" if label == "Any" else "pattern"
                    rows_of_kind = number(section, item, group)
                    if rows_of_kind is None or not total:
                        continue
                    # Counts are exact, so a decimal is safe here.
                    count(label + name + "Rows", rows_of_kind)
                    define(role + label + name, percent(rows_of_kind / total))
            count("Patterns", number("pattern", "distinct"))
            share("PatternAccuracy", number("pattern", "accuracy"))
            share("PatternBase", number("pattern", "base_rate"))
            count("GapFeatures", number("gap", "features"))
            # The feature whose share of undefined values differs most
            # between the classes (the first of several with the same gap).
            gaps: dict[str, dict[str, float]] = {}
            for (section, item, group), entry in table.items():
                if section == "gap_feature" and entry["value"] != "":
                    gaps.setdefault(item, {})[group] = float(entry["value"])
            complete = {name: shares for name, shares in gaps.items()
                        if {"benign", "attack"} <= set(shares)}
            if complete:
                top = max(complete.values(), key=lambda shares: abs(
                    shares["attack"] - shares["benign"]))
                share("GapTopBenign", top["benign"])
                share("GapTopAttack", top["attack"])
                for group, name in (("benign", "Benign"),
                                    ("attack", "Attack")):
                    total = number("count", "rows", group)
                    if total is not None:
                        # Flows of the class without a value of that feature.
                        count("GapTop" + name + "Rows",
                              round(top[group] * total))
            proxies = number("proxy", "features")
            if proxies is not None:
                # In words, because the text uses it in a sentence.
                define(role + "ProxyFeatures", "no feature" if proxies == 0
                       else "one feature" if proxies == 1
                       else f"{int(proxies)} features")
            # Named features (section 6 of the diagnostic, and its repeat
            # of the adapter's check on the raw table).
            for section in dict.fromkeys(key[0] for key in table):
                if not section.startswith("feature:"):
                    continue
                feature = role + "Feat" + tag_of(section[len("feature:"):])
                if role == "Raw":
                    for group, name in (("all_rows", "All"),
                                        ("adapter_sample", "Sample")):
                        for item, label in (
                                ("defined", "Defined"),
                                ("defined_benign", "DefinedBenign"),
                                ("defined_attack", "DefinedAttack")):
                            value = number(section, item, group)
                            if value is not None:
                                define(feature + label + name,
                                       thousands(int(value)))
                        r = number(section, "r", group)
                        define(feature + "R" + name,
                               "--" if r is None else signed(r))
                    continue
                groups = [
                    ("all", ""), ("benign", "Benign"), ("attack", "Attack"),
                    ("benign_complete", "BenignComplete"),
                    ("benign_missing", "BenignMissing"),
                    ("attack_complete", "AttackComplete"),
                    ("attack_missing", "AttackMissing")]
                dominant = (f"family:{attack_families[0][1]}"
                            if attack_families else "")
                if dominant:
                    groups.append((dominant, "Dominant"))
                at_mode: dict[str, float] = {}
                for group, name in groups:
                    for item, label in (("rows", "Rows"),
                                        ("defined", "Defined")):
                        value = number(section, item, group)
                        if value is not None:
                            define(feature + label + name,
                                   thousands(int(value)))
                    modal = number(section, "modal_share", group)
                    with_value = number(section, "defined", group)
                    if modal is not None and with_value is not None:
                        define(feature + "ModalShare" + name, percent(modal))
                        # Rows of the group at its most frequent value.
                        at_mode[group] = round(modal * with_value)
                        define(feature + "ModalRows" + name,
                               thousands(int(at_mode[group])))
                    for item, label in (("min", "Min"), ("max", "Max")):
                        extreme = number(section, item, group)
                        if extreme is not None:
                            # Counts and sizes are whole numbers.
                            define(feature + label + name,
                                   thousands(int(extreme))
                                   if float(extreme).is_integer()
                                   else f"{extreme:.3f}")
                # Attack rows outside the dominant family at the most
                # frequent value of the attack class, when the dominant
                # family has the same most frequent value.
                all_attack = number(section, "rows", "attack")
                in_dominant = number(section, "rows", dominant)
                same_mode = (
                    number(section, "modal_value", "attack") is not None
                    and number(section, "modal_value", "attack")
                    == number(section, "modal_value", dominant))
                if (same_mode and all_attack is not None
                        and in_dominant is not None):
                    define(feature + "RowsOther",
                           thousands(int(all_attack - in_dominant)))
                    define(feature + "ModalRowsOther", thousands(int(
                        at_mode["attack"] - at_mode[dominant])))
                # A rule without a model: flag a flow whose value is the
                # most frequent value of the attack class, where that is
                # also the most frequent value of the benign class.  Its
                # rates and its Macro-F1 at the class ratio of the file.
                mode = number(section, "modal_value", "attack")
                attack_rows = number(section, "rows", "attack")
                benign_rows = number(section, "rows", "benign")
                if (mode is not None and attack_rows and benign_rows
                        and mode == number(section, "modal_value", "benign")
                        and {"attack", "benign"} <= set(at_mode)):
                    hit, alarm = at_mode["attack"], at_mode["benign"]
                    miss, quiet = attack_rows - hit, benign_rows - alarm
                    define(feature + "RuleTpr", f"{hit / attack_rows:.3f}")
                    define(feature + "RuleTnr", f"{quiet / benign_rows:.3f}")
                    macro = 0.5 * (
                        2 * hit / (2 * hit + alarm + miss)
                        + 2 * quiet / (2 * quiet + alarm + miss))
                    define(feature + "RuleMacroF", f"{macro:.3f}")
                r = number(section, "r")
                define(feature + "R", "--" if r is None else signed(r))
            if role == "Raw":
                count("ProxyFlagged",
                      number("proxy", "features", "adapter_sample"))
                same = number("proxy", "reproduces_adapter_report",
                              "adapter_sample")
                if same is not None:
                    # A verb, because the text uses it in a sentence.
                    define("RawReproduces", "reproduces" if same == 1
                           else "does not reproduce")
    return "\n".join(lines) + ("\n" if lines else "")


def one_per_benchmark(runs: Sequence[Run]) -> list[Run]:
    """The first run of every benchmark (for model-independent facts)."""
    seen: dict[str, Run] = {}
    for run in runs:
        seen.setdefault(run.name, run)
    return list(seen.values())


def datasets_table(runs: Sequence[Run]) -> str:
    """The benchmarks as the experiment read them."""
    rows = []
    for run in one_per_benchmark(runs):
        data = run.manifest["dataset"]
        external = run.manifest.get("external") or {}
        rows.append([
            benchmark_label(run.name), thousands(data["rows"]),
            thousands(data["sessions"]),
            thousands(data["attack_sessions"]),
            percent(run.manifest["reference_prevalence"]),
            str(len(data["behavior_features"])),
            str(len(data["identifier_features"])),
            thousands(external["rows"]) if external else "--",
            percent(external.get("attack_fraction"))])
    header = [
        " & \\multicolumn{6}{c}{Benchmark} & \\multicolumn{2}{c}"
        "{External set} \\\\",
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-9}",
        "Benchmark & Flows & Sessions & with attacks & $\\pi_0$ & "
        "Behav. & Shortc. & Flows & Attacks \\\\"]
    return tabular("lrrrrrrrr", header, rows)


def audit_all(runs: Sequence[Run]) -> str:
    """Measured contamination per benchmark (independent of the model)."""
    rows = []
    for run in one_per_benchmark(runs):
        audit = run.analysis["audit"]

        def share(pipeline: str, column: str) -> str:
            return percent(audit.get(pipeline, {}).get(column))

        rows.append([
            benchmark_label(run.name),
            share("B+ROWSPLIT", "test_rows_from_train_sessions"),
            share("A", "test_synth_frac"), share("A", "test_attack_frac"),
            share("A", "train_synth_eval_parent_frac"),
            share("A", "test_synth_train_parent_frac"),
            share("B+SMOTE", "train_synth_eval_parent_frac"),
            share("B+SMOTE", "test_synth_train_parent_frac")])
    header = [
        " & Row split & \\multicolumn{4}{c}{Pipeline \\textsc{a}} & "
        "\\multicolumn{2}{c}{\\textsc{b+smote}} \\\\",
        "\\cmidrule(lr){2-2}\\cmidrule(lr){3-6}\\cmidrule(lr){7-8}",
        "Benchmark & seen sess. & synth. test & test prev. & eval.\\ "
        "parent & train parent & eval.\\ parent & train parent \\\\"]
    return tabular("lrrrrrrr", header, rows)


def calibration_table(run: Run) -> str:
    """Calibration at pi0 and the prior-corrected rule, per pipeline."""
    rows = []
    for key in ordered(list(run.analysis["summary"])):
        cells = [name_of(key)]
        for scope in ("real", "ext"):
            cells += [rate(run, key, f"{scope}_ece"),
                      rate(run, key, f"{scope}_ece_pc"),
                      score(run, key, f"{scope}_macro_f1"),
                      score(run, key, f"{scope}_pc_macro_f1"),
                      rate(run, key, f"{scope}_pc_tnr")]
        rows.append(cells + [rate(run, key, "rep_ece")])
    header = [
        " & \\multicolumn{5}{c}{Real test rows at $\\pi_0$} & "
        "\\multicolumn{5}{c}{External at $\\pi_0$} & Rep. \\\\",
        "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}",
        "Pipeline & " + "ECE & ECE$_{pc}$ & F1 & F1$_{pc}$ & TNR$_{pc}$ & "
        * 2 + "ECE \\\\"]
    return tabular("lccccccccccc", header, rows)


def overview_figure(runs: Sequence[Run], path: Path) -> bool:
    """Small multiples: reported against external Macro-F1.

    One panel per classifier family, one row per benchmark.  Three
    series: what the leakage-prone pipeline reports, what the control
    reports and what the control achieves on the external set.  The
    grey segment runs from the score the leakage-prone pipeline reports
    to the external score of the control (not to the external score of
    the leakage-prone pipeline itself, which the tables give).  Three
    series keep the colours distinguishable
    under the common colour-vision deficiencies; marker shapes repeat
    the encoding.
    """
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "stix",
        "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6,
    })
    names = [run.name for run in one_per_benchmark(runs)]
    models = [model for model in MODELS
              if any(run.model == model for run in runs)]
    if not names or not models:
        return False
    series = (("A", "rep_macro_f1", "A, reported", "#257de0", "o"),
              ("B", "rep_macro_f1", "B, reported", "#f47230", "s"),
              ("B", "ext_macro_f1", r"B, external set at $\pi_0$",
               "#00b894", "^"))
    offsets = (-0.24, 0.0, 0.24)
    figure, axes = plt.subplots(
        1, len(models), sharey=True, squeeze=False,
        figsize=(1.05 + 1.25 * len(models), 0.34 * len(names) + 0.95))
    lookup = {(run.name, run.model): run for run in runs}
    for axis, model in zip(axes[0], models):
        for row, name in enumerate(names):
            run = lookup.get((name, model))
            if run is None:
                continue
            summary = run.analysis["summary"]
            values = []
            for pipeline, column, *_ in series:
                entry = summary.get(pipeline, {}).get(column)
                values.append(entry["mean"] if entry and is_number(
                    entry.get("mean")) else None)
            if values[0] is not None and values[2] is not None:
                axis.plot([values[0], values[2]], [row, row],
                          color="#b5b5b5", linewidth=2.0, zorder=1,
                          solid_capstyle="butt")
            for value, (_, _, _, colour, marker), offset in zip(
                    values, series, offsets):
                if value is not None:
                    axis.plot(value, row + offset, linestyle="none",
                              marker=marker, markersize=4.8, color=colour,
                              markeredgecolor="white", markeredgewidth=0.6,
                              zorder=3)
        axis.set_title(MODELS[model], fontsize=8, pad=3)
        axis.set_xlim(0.0, 1.04)
        axis.set_xticks([0.0, 0.5, 1.0], ["0", "0.5", "1"])
        axis.grid(axis="x", color="#e3e3e3", linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(length=2.5, width=0.6)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0][0].set_yticks(range(len(names)), [
        benchmark_label(name).replace("\\_", "_") for name in names])
    axes[0][0].set_ylim(len(names) - 0.45, -0.55)
    # Legend directly above the panels, axis title directly below them.
    height = figure.get_figheight()
    top, bottom = 1.0 - 0.42 / height, 0.42 / height
    figure.subplots_adjust(wspace=0.12, top=top, bottom=bottom)
    figure.supxlabel("Macro-F1 (mean over runs)", fontsize=8,
                     y=bottom - 0.36 / height)
    figure.legend(
        handles=[Line2D([], [], linestyle="none", marker=marker,
                        markersize=4.8, color=colour, label=label)
                 for _, _, label, colour, marker in series],
        loc="lower center", ncol=3, frameon=False, fontsize=7,
        handletextpad=0.1, columnspacing=1.0,
        bbox_to_anchor=(0.55, top + 0.20 / height))
    figure.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return True


def supplement_sections(runs: Sequence[Run],
                        records: PartitionRecords | None = None,
                        compositions: Sequence[str] = ()) -> str:
    """LaTeX that prints every per-run table (input by the supplement).

    An experiment with a partition record also gets the table of flagged
    shares per traffic family, whose title says how many runs were
    reconstructed (and which, if they are few).  A benchmark with a
    composition table gets it once, after the tables of its first
    classifier family.
    """
    lines = ["% Generated by make_paper_tables.py; do not edit by hand."]
    previous = None
    for run in runs:
        lines.append("\\clearpage")
        first_of_benchmark = run.name != previous
        if run.name != previous:
            lines.append(f"\\section{{{benchmark_label(run.name)}}}")
            previous = run.name
        label = MODELS.get(run.model, run.model)
        runs_n = run.manifest["config"]["n_runs"]
        lines.append(f"\\subsection{{{label} ($N = {runs_n}$ paired runs)}}")
        for kind, caption in (
                ("scores", "Macro-F1 and attack-class F1 by scope"),
                ("optimism", "optimism and its components"),
                ("audit", "measured contamination"),
                ("rates", "operating point and ranking quality"),
                ("calib", "calibration and prior-corrected rule"),
                ("tests_long", "paired tests against the control, "
                 "Macro-F1"),
                ("tests_attack", "paired tests against the control, "
                 "attack-class F1")):
            lines.append(f"\\runtable{{{kind}_{run.key}}}{{{caption}}}")
        rebuilt = (records or {}).get((run.name, run.model), [])
        if any(rule_of(row) == "prior_corrected" for row in rebuilt):
            seeds = sorted({row["seed"] for row in rebuilt}, key=int)
            which = f"the {len(seeds)} reconstructed runs"
            if len(seeds) <= len(ORDINALS):
                which += " (seeds " + (
                    " and ".join(seeds) if len(seeds) < 3
                    else ", ".join(seeds)) + ")"
            for name, pipeline in (("diag_rules", "control"),
                                   ("diag_rowsplit", "row-split ablation")):
                lines.append(
                    f"\\runtable{{{name}_{run.key}}}{{share of rows "
                    f"flagged as attack per traffic family, {pipeline}, at "
                    "the fixed threshold and under the prior-corrected "
                    f"rule: smallest and largest value over {which}}}")
        if first_of_benchmark and run.name in compositions:
            lines.append(
                f"\\runtable{{diag_composition_{run.name}}}{{what the test "
                "part holds in every run (the partitions do not depend on "
                "the classifier family): large attack sessions in the "
                "training, validation and test part of the control; flows "
                "of the dominant attack family and of the other attack "
                "families in the test part of the control and of the "
                "row-split ablation, with the share of the latter among "
                "its attack flows and, for the ablation, the share of them "
                "that comes from sessions with training rows; reported "
                "Macro-F1 of the control}")
    return "\n".join(lines) + "\n"


# ==========================================================================
# 6. Command line
# ==========================================================================


# Classifier families by kind, for summaries of a group of families.
FAMILY_GROUPS = (("Classic", ("logreg", "rf", "xgb")),
                 ("Neural", ("mlp", "cnn")))
# Pipelines that oversample before the split.
OVERSAMPLED_FIRST = ("A", "A+ID", "B+SMOTE")
# A control whose external Macro-F1 ranges over more than this between
# its runs is counted as varying widely.
WIDE_RANGE = 0.20
# Rows of a cross table above which it is also written in two parts.
CROSS_ROWS = 60


def split_by_dataset(runs: Sequence[Run]) -> tuple[list[Run], list[Run]]:
    """Split the runs in two at the boundary between datasets that is
    nearest to the middle of the benchmarks (the earlier one if two are
    equally near), so that a cross table can be printed on two pages."""
    names = [run.name for run in one_per_benchmark(runs)]
    boundaries = [index for index in range(1, len(names))
                  if dataset_of(names[index]) != dataset_of(names[index - 1])]
    if not boundaries:
        return list(runs), []
    cut = min(boundaries,
              key=lambda index: (abs(index - len(names) / 2), index))
    first = set(names[:cut])
    return ([run for run in runs if run.name in first],
            [run for run in runs if run.name not in first])


def grid_extra_macros(runs: Sequence[Run]) -> str:
    """Further ``\\Grid...`` macros, for a grid with several kinds of
    classifier family.

    Per group of families ``G`` (``Classic``, ``Neural``):
    ``Grid<G>Combos`` and ``Grid<G>Families``, and per pipeline ``P`` and
    quantity ``Q`` the extremes of the intervals of the corrected test and
    the number of them inside the margin
    (``Grid<G><P>Delta<Q>CorrCi{Min,Max,Inside}``).  Per family:
    ``Grid<Model><P>Delta<Q>Robust{Pos,Neg}``, the robust differences by
    direction.  Over all families: ``Grid<P>Delta<Q>RobustWithin``, the
    robust differences whose mean lies within the margin of zero, and
    ``Grid<P>Delta<Q>OutsideNotRobust``, the mean differences beyond the
    margin that are not robust.

    ``GridNeuralRuns``, ``GridNeuralAtCap``, ``GridNeuralAtCapOversampled``:
    fitted pipelines of the networks, those that used every allowed epoch,
    and of these the ones in pipelines that oversample before the split.

    ``GridBExtWide``, ``Grid<Model>BExtWide``: combinations in which the
    external Macro-F1 of the control ranges over more than ``WIDE_RANGE``
    between its runs; ``GridBExtWideRepSdMax`` is the largest standard
    deviation of the reported score among them.

    ``GridHours``, ``GridHours<G>``: computing time, from the line
    ``Elapsed`` of every ``report.txt`` (only if all experiments have one).

    ``GridInterimTests``, ``GridInterimHolmLost``,
    ``GridInterimRobustLost``: tests of the classical families, those that
    are significant when Holm's adjustment covers the classical families
    of a benchmark only and not when it covers all families, and of these
    the ones that the corrected test also supports.  They say what an
    analysis made before the networks had finished would have reported
    differently.
    """
    lines: list[str] = []

    def define(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\Grid{name}}}{{{value}}}")

    alpha = runs[0].manifest["config"]["alpha"]
    groups = [(tag, [run for run in runs if run.model in models])
              for tag, models in FAMILY_GROUPS]
    for tag, members in groups:
        define(f"{tag}Combos", str(len(members)))
        define(f"{tag}Families", str(len({run.model for run in members})))
    for pipeline in ORDER[1:]:
        for quantity, label, _ in QUANTITIES:
            name = f"{tag_of(pipeline)}Delta{label}"
            every = [item for run in runs
                     for item in [comparison(run, pipeline, quantity)]
                     if item is not None]
            if every:
                define(name + "RobustWithin", str(sum(
                    bool(item["robust"])
                    and abs(item["mean_diff"]) <= GRID_MARGIN
                    for item in every)))
                define(name + "OutsideNotRobust", str(sum(
                    not item["robust"]
                    and abs(item["mean_diff"]) > GRID_MARGIN
                    for item in every)))
            for tag, members in groups:
                bounds = [corrected_interval(item, run.manifest["config"])
                          for run in members
                          for item in [comparison(run, pipeline, quantity)]
                          if item is not None]
                if not bounds:
                    continue
                define(f"{tag}{name}CorrCiMin",
                       signed(min(low for low, _ in bounds)))
                define(f"{tag}{name}CorrCiMax",
                       signed(max(high for _, high in bounds)))
                define(f"{tag}{name}CorrCiInside", str(sum(
                    -GRID_MARGIN < low and high < GRID_MARGIN
                    for low, high in bounds)))
            for model in MODELS:
                own = [item for run in runs if run.model == model
                       for item in [comparison(run, pipeline, quantity)]
                       if item is not None]
                if not own:
                    continue
                base = tag_of(model) + name
                define(base + "RobustPos", str(sum(
                    bool(item["robust"]) and item["mean_diff"] > 0
                    for item in own)))
                define(base + "RobustNeg", str(sum(
                    bool(item["robust"]) and item["mean_diff"] < 0
                    for item in own)))
    # Networks: fitted pipelines that used every allowed epoch.
    total = capped = capped_first = 0
    limits: set[int] = set()
    for run in dict(groups)["Neural"]:
        limit = run.manifest["config"].get(
            ITERATION_LIMIT.get(run.model, ""))
        counts = runs_at_epoch_limit(run.folder / "runs.csv", limit)
        if limit is None or not counts:
            continue
        limits.add(int(limit))
        total += run.manifest["config"]["n_runs"] * len(
            run.analysis["summary"])
        capped += sum(counts.values())
        capped_first += sum(counts.get(pipeline, 0)
                            for pipeline in OVERSAMPLED_FIRST)
    if total:
        define("NeuralRuns", thousands(total))
        define("NeuralAtCap", str(capped))
        define("NeuralAtCapOversampled", str(capped_first))
        define("NeuralAtCapShare", percent(capped / total))
        if len(limits) == 1:
            define("NeuralMaxEpochs", str(limits.pop()))
    # The control on the external set: how far its score ranges between
    # the runs of one experiment.
    wide: dict[str, int] = {}
    spreads: list[float] = []
    for run in runs:
        rows = [row for (_, pipeline), row in recorded_runs(run).items()
                if pipeline == "B" and row.get("ext_macro_f1", "") != ""]
        outside = [float(row["ext_macro_f1"]) for row in rows]
        if len(outside) < 2:
            continue
        wide.setdefault(run.model, 0)
        if max(outside) - min(outside) > WIDE_RANGE:
            wide[run.model] += 1
            spreads.append(statistics.stdev(
                float(row["rep_macro_f1"]) for row in rows))
    if wide:
        define("BExtWide", str(sum(wide.values())))
        define("BExtWideMargin", f"{WIDE_RANGE:.2f}")
        for model, count in wide.items():
            define(tag_of(model) + "BExtWide", str(count))
        if spreads:
            define("BExtWideRepSdMax", f"{max(spreads):.3f}")
    # Computing time, if every experiment recorded it.
    seconds: dict[str, float] = {}
    for run in runs:
        report = run.folder / "report.txt"
        match = re.search(r"^Elapsed:\s*([0-9.]+)\s*s\b", report.read_text(
            encoding="utf-8"), re.MULTILINE) if report.exists() else None
        if match is None:
            seconds = {}
            break
        seconds[run.key] = float(match.group(1))
    if seconds:
        define("Hours", f"{sum(seconds.values()) / 3600:.0f}")
        for tag, members in groups:
            if members:
                spent = sum(seconds[run.key] for run in members)
                define(f"Hours{tag}", f"{spent / 3600:.0f}")
    # Holm's adjustment over the classical families alone, against the
    # adjustment over all families that the tables use.
    classic = dict(FAMILY_GROUPS)["Classic"]
    if any(run.model in classic for run in runs) and any(
            run.model not in classic for run in runs):
        tests = lost = lost_robust = 0
        for name in sorted({run.name for run in runs}):
            members = [run for run in runs
                       if run.name == name and run.model in classic]
            for families in (("comparisons", "interaction"), ("secondary",)):
                items = [item for run in members for family in families
                         for item in run.analysis.get(family, [])]
                interim = holm([item["p_value"] for item in items])
                for item, p_interim in zip(items, interim):
                    tests += 1
                    if p_interim < alpha <= item["p_holm"]:
                        lost += 1
                        lost_robust += bool(
                            is_number(item["corrected_p"])
                            and item["corrected_p"] < alpha)
        define("InterimTests", thousands(tests))
        define("InterimHolmLost", str(lost))
        define("InterimRobustLost", str(lost_robust))
    return "\n".join(lines) + ("\n" if lines else "")


def incomplete_external(rows: Sequence[dict[str, str]] | None
                        ) -> tuple[int, int] | None:
    """Attack and benign rows of the external file of a benchmark that
    have an undefined cell, from its missingness record (``None`` if the
    record does not give both)."""
    counts: dict[str, int] = {}
    for row in rows or ():
        if (row["file"].endswith("_external") and row["section"] == "count"
                and row["item"] == "rows_with_missing"
                and row["group"] in ("attack", "benign")
                and row["value"] != ""):
            counts[row["group"]] = int(float(row["value"]))
    if len(counts) != 2:
        return None
    return counts["attack"], counts["benign"]


def external_count_macros(runs: Sequence[Run],
                          missing: MissingRecords) -> str:
    """Macros ``\\<Prefix>BExt...`` with what the control flags on the
    external set, as counts.

    The run records hold rates; with the class sizes of the external set
    they give, for every run, the attack rows that the control flags and
    its false alarms.  ``BExtFlagged{Min,Max}``, ``BExtFalseAlarm{Min,Max}``
    and ``BExtNoFalseAlarmRuns`` describe them over the runs at the fixed
    threshold, the same names with ``Pc`` after ``BExt`` under the
    prior-corrected rule.  Where the missingness record of the benchmark
    shows that no benign row of the external file has an undefined cell,
    ``BExt[Pc]IncompleteCountRuns`` counts the runs in which the control
    flags as many attack rows as have an undefined cell and no benign
    row.  That is a count: which rows are flagged is known only for the
    experiments with a partition record.
    """
    lines: list[str] = []
    for run in runs:
        external = run.manifest.get("external")
        if not external:
            continue
        prefix = tag_of(run.name) + tag_of(run.model)

        def define(name: str, value: str) -> None:
            lines.append(f"\\expandafter\\newcommand\\csname {prefix}{name}"
                         f"\\endcsname{{{value}}}")

        attacks = int(external["attack_rows"])
        benign = int(external["rows"]) - attacks
        rows = [row for (_, pipeline), row in sorted(
            recorded_runs(run).items()) if pipeline == "B"]
        incomplete = incomplete_external(missing.get(run.name))
        for infix, hit, reject in (("", "ext_tpr", "ext_tnr"),
                                   ("Pc", "ext_pc_tpr", "ext_pc_tnr")):
            try:
                exact = [(float(row[hit]) * attacks,
                          (1.0 - float(row[reject])) * benign)
                         for row in rows]
            except (KeyError, ValueError):
                continue
            if not exact:
                continue
            if any(abs(value - round(value)) > 1e-6
                   for pair in exact for value in pair):
                raise SystemExit(
                    f"{run.key}: the external rates of runs.csv are not "
                    "counts over the class sizes of summary.json.")
            flagged = [round(first) for first, _ in exact]
            alarms = [round(second) for _, second in exact]
            define(f"BExt{infix}FlaggedMin", thousands(min(flagged)))
            define(f"BExt{infix}FlaggedMax", thousands(max(flagged)))
            define(f"BExt{infix}FalseAlarmMin", thousands(min(alarms)))
            define(f"BExt{infix}FalseAlarmMax", thousands(max(alarms)))
            define(f"BExt{infix}NoFalseAlarmRuns",
                   str(sum(count == 0 for count in alarms)))
            if incomplete is not None and incomplete[1] == 0:
                define(f"BExt{infix}IncompleteCountRuns", str(sum(
                    first == incomplete[0] and second == 0
                    for first, second in zip(flagged, alarms))))
    return "\n".join(lines) + ("\n" if lines else "")


def main(argv: Sequence[str] | None = None) -> None:
    """Write tables, macros and figures for every result folder."""
    parser = argparse.ArgumentParser(
        description="Write LaTeX tables, number macros and figures for "
        "every <results>/<benchmark>/<model>/summary.json.")
    parser.add_argument("--results", type=Path, default=Path("results"),
                        help="folder with one sub-folder per benchmark")
    parser.add_argument("--out", type=Path, default=Path("paper/tables"))
    parser.add_argument("--holm-scope", default="benchmark",
                        choices=["benchmark", "run"],
                        help="family of the Holm adjustment: all "
                        "classifier families of a benchmark together "
                        "(default, as in the paper) or each experiment "
                        "on its own (as in its report.txt)")
    parser.add_argument("--diagnostics", type=Path, default=None,
                        help="folder with the records of check_partitions.py "
                        "(<benchmark>_<model>.csv) and of "
                        "check_missingness.py (<benchmark>_missingness.csv); "
                        "their numbers become macros, a table of the "
                        "traffic families and a table per record")
    parser.add_argument("--allow-mixed-data", action="store_true",
                        help="write the tables even if the classifier "
                        "families of a benchmark were not run on the same "
                        "files (the default is to stop)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    runs = discover(args.results)
    if not runs:
        raise SystemExit(f"No summary.json under {args.results}.")
    mixed = same_data(runs)
    if mixed:
        text = ("The classifier families of a benchmark were not run on "
                "the same data:\n  " + "\n  ".join(mixed))
        if not args.allow_mixed_data:
            raise SystemExit(
                text + "\nRecompute the stale result folders (or move "
                "them out of the results folder), or pass "
                "--allow-mixed-data to write the tables anyway.")
        print("WARNING: " + text)
    # Size of the primary family of tests of every benchmark.
    sizes = {run.name: len(run.analysis["comparisons"])
             + len(run.analysis.get("interaction", [])) for run in runs}
    if args.holm_scope == "benchmark":
        sizes = readjust(runs)
        for name, size in sizes.items():
            print(f"{name}: Holm adjustment over {size} tests (all "
                  "classifier families of the benchmark)")
    for run in runs:
        analysis = run.analysis
        summary = analysis["summary"]
        prefix = tag_of(run.name) + tag_of(run.model)
        if not tag_of(run.name):
            raise SystemExit(f"Folder name {run.name!r} has no letters to "
                             "build a LaTeX macro prefix from.")
        config = run.manifest["config"]
        limit = config.get(ITERATION_LIMIT.get(run.model, ""))
        key = run.key
        outputs = {
            f"scores_{key}.tex": scores_table(summary),
            f"audit_{key}.tex": audit_table(summary, analysis["audit"]),
            f"tests_{key}.tex": tests_matrix(analysis["comparisons"]),
            f"tests_long_{key}.tex": tests_long(analysis["comparisons"]),
            f"tests_attack_{key}.tex": tests_long(analysis["comparisons"],
                                                  "attack_f1"),
            f"numbers_{key}.tex": number_macros(
                prefix, run.manifest, runs_at_epoch_limit(
                    run.folder / "runs.csv", limit),
                spread_over_runs(run.folder / "runs.csv")),
        }
        if run.manifest.get("external"):
            outputs[f"optimism_{key}.tex"] = optimism_table(summary)
        if analysis.get("diagnostics"):  # Absent in results of older runs.
            outputs[f"rates_{key}.tex"] = rates_table(
                summary, analysis["diagnostics"])
            if any("ece" in name for row in analysis["diagnostics"].values()
                   for name in row):
                outputs[f"calib_{key}.tex"] = calibration_table(run)
        for filename, text in outputs.items():
            (args.out / filename).write_text(text, encoding="utf-8")
        drawn = scopes_figure(summary, args.out / f"fig_scopes_{key}.pdf")
        print(f"{key}: {len(outputs)} files"
              + (" and one figure" if drawn else
                 " (figure skipped: matplotlib is not installed)")
              + f"; macro prefix \\{prefix}")
    shared = {
        "datasets.tex": datasets_table(runs),
        "audit_all.tex": audit_all(runs),
        "cross_protocol.tex": cross_protocol(runs),
        "cross_components.tex": cross_components(runs),
        "cross_shortcut.tex": cross_shortcut(runs),
        "cross_calibration.tex": cross_calibration(runs),
        "numbers_grid.tex": grid_macros(runs, sizes)
        + grid_extra_macros(runs),
        "grid_aggregation.tex": grid_aggregation(runs),
        "GENERATED_BY.txt": provenance(runs, args.diagnostics),
        "numbers_index.tex": "\\input{\\tablesdir numbers_grid.tex}\n"
        + "\\input{\\tablesdir numbers_diagnostics.tex}\n"
        + "".join(f"\\input{{\\tablesdir numbers_{run.key}.tex}}\n"
                  for run in runs),
    }
    # A cross table with more rows than fit a page is also written in two
    # parts, split between two datasets.
    first, second = split_by_dataset(runs)
    if second and len(runs) > CROSS_ROWS:
        for name, build in (("cross_protocol", cross_protocol),
                            ("cross_components", cross_components),
                            ("cross_shortcut", cross_shortcut),
                            ("cross_calibration", cross_calibration)):
            shared[f"{name}_a.tex"] = build(first)
            shared[f"{name}_b.tex"] = build(second)
    # Records of reconstructed partitions (optional): macros, the table of
    # traffic families and one table per record.  The macro file always
    # exists, so that the index can read it.
    records = partition_records(args.diagnostics)
    missing = missingness_records(args.diagnostics)
    for (benchmark, model), difference in check_partition_records(
            records, runs).items():
        print(f"diagnostics: {benchmark} {model}, "
              f"{len({row['seed'] for row in records[(benchmark, model)]})} "
              "reconstructed runs agree with runs.csv (largest difference "
              f"of the Macro-F1 {difference:.1e})")
    for benchmark, status in check_missingness_records(missing,
                                                       runs).items():
        print(f"diagnostics: undefined values of {benchmark} ({status})")
    compositions = composition_records(args.diagnostics)
    for benchmark, count in check_composition_records(
            compositions, records, runs).items():
        print(f"diagnostics: composition of {benchmark}, {count} "
              "partitions agree with runs.csv and with the partition "
              "records")
    shared["numbers_diagnostics.tex"] = (
        diagnostic_macros(records, runs, missing)
        + composition_macros(compositions, records, runs)
        + missingness_macros(missing)
        + external_count_macros(runs, missing))
    tables = {benchmark: composition_table(compositions, records, runs,
                                           benchmark)
              for benchmark in sorted(compositions)}
    for benchmark, table in tables.items():
        if table:
            shared[f"diag_composition_{benchmark}.tex"] = table
    shared["supplement_runs.tex"] = supplement_sections(
        runs, records, [name for name, table in tables.items() if table])
    table = diagnostic_family_table(
        records, [run.name for run in one_per_benchmark(runs)])
    if table:
        shared["diag_families.tex"] = table
    for benchmark, model in sorted(records):
        for name, pipeline in (("diag_rules", "B"),
                               ("diag_rowsplit", "B+ROWSPLIT")):
            table = diagnostic_rules_table(records, missing, benchmark,
                                           model, pipeline)
            if table:
                shared[f"{name}_{benchmark}_{model}.tex"] = table
    for filename, text in shared.items():
        (args.out / filename).write_text(text, encoding="utf-8")
    drawn = overview_figure(runs, args.out / "fig_overview.pdf")
    print(f"{len(runs)} runs of {len(one_per_benchmark(runs))} benchmarks: "
          f"{len(shared)} shared files"
          + (" and fig_overview.pdf" if drawn else "")
          + f" written to {args.out}")


if __name__ == "__main__":
    main()
