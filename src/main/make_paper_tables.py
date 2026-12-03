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
* ``numbers_<run>.tex``     ``\\newcommand`` macros for numbers in the text
* ``fig_scopes_<run>.pdf``  reported, real-row and external Macro-F1

and, across all benchmarks and families:

* ``datasets.tex``           the benchmarks as the experiment saw them
* ``audit_all.tex``          measured contamination per benchmark
* ``cross_protocol.tex``     protocol effect and optimism of Pipeline A
* ``cross_components.tex``   effect of each single protocol flaw
* ``cross_shortcut.tex``     shortcut candidates and the ID-ONLY baseline
* ``cross_calibration.tex``  operating point, calibration, prior correction
* ``fig_overview.pdf``       reported against external Macro-F1
* ``supplement_runs.tex``    one section per run for the supplement

Every number in the paper's result section comes from these files, so the
text cannot drift from the data.  Run it again after each experiment:

    python make_paper_tables.py --results results --out paper/tables
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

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
    (r"doh", "DoHBrw-2020, later flows"),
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


def number_macros(prefix: str, manifest: dict[str, Any],
                  at_limit: dict[str, int]) -> str:
    """Macros ``\\<Prefix><Pipeline><Quantity>`` for numbers in the text."""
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
    grey segment is the optimism of the leakage-prone pipeline's
    reported score.  Three series keep the colours distinguishable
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


def supplement_sections(runs: Sequence[Run]) -> str:
    """LaTeX that prints every per-run table (input by the supplement)."""
    lines = ["% Generated by make_paper_tables.py; do not edit by hand."]
    previous = None
    for run in runs:
        lines.append("\\clearpage")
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
    return "\n".join(lines) + "\n"


# ==========================================================================
# 6. Command line
# ==========================================================================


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
    if args.holm_scope == "benchmark":
        for name, size in readjust(runs).items():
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
                    run.folder / "runs.csv", limit)),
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
        "supplement_runs.tex": supplement_sections(runs),
        "numbers_index.tex": "".join(
            f"\\input{{\\tablesdir numbers_{run.key}.tex}}\n"
            for run in runs),
    }
    for filename, text in shared.items():
        (args.out / filename).write_text(text, encoding="utf-8")
    drawn = overview_figure(runs, args.out / "fig_overview.pdf")
    print(f"{len(runs)} runs of {len(one_per_benchmark(runs))} benchmarks: "
          f"{len(shared)} shared files"
          + (" and fig_overview.pdf" if drawn else "")
          + f" written to {args.out}")


if __name__ == "__main__":
    main()
