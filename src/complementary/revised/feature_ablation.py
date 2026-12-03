#!/usr/bin/env python3
"""Complementary campaign: which features carry the effects of the study.

The main campaign feeds the shortcut candidates of a benchmark to a model
as one block and the behavioural features as another.  It shows what each
block suffices for; it does not show which columns inside a block carry
the effect.  This script prepares, runs and summarises the experiments
that answer that question WITHOUT touching the frozen experiment: every
arm is the frozen script with another schema file, written here, in which
some columns are moved to ``drop_cols``.

Two blocks of arms
------------------
Block S (shortcut candidates, ``--design factorial``).  The candidates of
a release are divided into declared groups (time, addresses, ports, ...).
For every group ``g`` there are two arms:

* ``only_<g>``     the shortcut block holds ``g`` and nothing else;
* ``without_<g>``  the shortcut block holds every candidate except ``g``.

``ID-ONLY`` of ``only_<g>`` says whether ``g`` alone suffices for the
score, ``ID-ONLY`` of ``without_<g>`` whether the score survives without
it, and ``B+ID - B`` says what the group adds to the behavioural features.

Block M (behavioural features that carry missingness, ``--design ab``).
In two benchmarks an undefined measurement is informative about the class
and coincides with one named feature ``F`` (the number of packets in the
QUIC table of BCCC-UDP-QUIC-IDS-2025, the total size of a session in
CIC-PQC_OAV).  Four arms change the behavioural block of the control:

* ``only_<F>``                   a model fitted on the single feature;
* ``without_<F>``                every feature except ``F``;
* ``complete_only``              without every feature that is undefined
                                 in at least one row (benchmark or
                                 external file);
* ``complete_only_without_<F>``  both removed.

An arm is planned only if the experiment would keep the same rows as in
the campaign (it drops rows without a single finite behavioural value),
so that the partitions of every arm are those of the campaign and runs
with the same seed are paired across arms.

Commands
--------
    python feature_ablation.py plan --root CAMPAIGN --out ABLATION
    python feature_ablation.py run --root CAMPAIGN --out ABLATION \\
        --models logreg rf xgb --threads 24 --skip-existing
    python feature_ablation.py summarise --root CAMPAIGN --out ABLATION

``CAMPAIGN`` is the folder with ``prepared/``, ``results/`` and the frozen
experiment script.  Nothing is written inside it: schema files, results
and summaries go to ``ABLATION``.  ``plan`` and ``summarise`` only read;
``run`` starts the frozen experiment once per arm and classifier family.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Sequence

EXPERIMENT = "https_ids_leakage_experiment.py"
# The experiments of the paper were made with this file.  ``run`` refuses
# another one unless told otherwise, so that the arms and the campaign are
# results of the same code.
FROZEN_SHA256 = ("b199492f53872d26d1821f9f08a19f52"
                 "f659b03a9c3b02a4b3a4c55a4b8b8eed")
MODELS = ("logreg", "rf", "xgb", "mlp", "cnn")
CONTROL, WITH_IDS, ID_ONLY, FLAWED = "B", "B+ID", "ID-ONLY", "A"

# Groups of shortcut candidates per release (the preset is the part of a
# benchmark name before the first underscore).  A pattern is matched with
# fnmatch against the column names of ``shortcut_cols``; every candidate
# must belong to exactly one group, otherwise ``plan`` stops.
GROUPS: dict[str, dict[str, tuple[str, ...]]] = {
    "synthetic": {
        "time": ("timestamp",),
        "addresses": ("src_ip", "dst_ip"),
        "ports": ("src_port", "dst_port"),
    },
    "tqhc2": {
        "time": ("ts",),
        "addresses": ("orig_h", "resp_h"),
        "ports": ("orig_p", "resp_p"),
        "fingerprints": ("ja4", "ja4s", "ja4h"),
        "history": ("history",),
    },
    "doh": {
        "time": ("TimeStamp",),
        "source_address": ("SourceIP",),
        "destination_address": ("DestinationIP",),
        "ports": ("SourcePort", "DestinationPort"),
    },
    "hikari": {
        "addresses": ("originh", "responh"),
        "ports": ("originp", "responp"),
    },
    "bccc": {
        "time": ("timestamp", "FirstInitialTs", "FirstShortTs"),
        "addresses": ("src_ip", "dst_ip"),
        "ports": ("src_port", "dst_port", "ServerPortIs443"),
    },
    # One-hot context flags of CIC-PQC_OAV, grouped by the handshake
    # element that they describe.
    "pqc": {
        "key_exchange": ("e1_alg_suite_*",),
        "hello_fields": ("e1b_*", "e2b_*"),
        "certificate": ("e3_*",),
        "protocol_context": ("e8_*",),
        "outcome": ("e9_*",),
    },
}
# Benchmarks of each block when --benchmarks is not given.
DEFAULT_S = ("synthetic", "tqhc2_loto_A", "tqhc2_loto_C", "doh",
             "doh_loro_adguard", "hikari", "pqc_shift")
# Block M: benchmark -> the named feature F.
DEFAULT_M = {"bccc_quic": "PacketsCount", "pqc_shift": "e2c_total_bytes"}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_experiment(path: Path) -> ModuleType:
    """Import the frozen experiment script as a module (runs nothing).

    No bytecode cache is written, so that importing leaves the folder of
    the campaign exactly as it was.
    """
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("frozen_experiment", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot import the experiment script {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def campaign_summary(root: Path, benchmark: str) -> dict[str, Any] | None:
    """``summary.json`` of the campaign for a benchmark (any family)."""
    for model in MODELS:
        path = root / "results" / benchmark / model / "summary.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def preset_of(benchmark: str) -> str:
    """The release of a benchmark: the name before the first underscore."""
    return benchmark.split("_")[0]


def safe(name: str) -> str:
    """A feature name as part of an arm name (letters, digits, _)."""
    return "".join(c if c.isalnum() else "_" for c in name)


# --------------------------------------------------------------------------
# plan
# --------------------------------------------------------------------------

def group_columns(benchmark: str, candidates: Sequence[str]
                  ) -> dict[str, list[str]]:
    """Assign every shortcut candidate to its declared group.

    The order inside a group is the order of ``candidates``, so that the
    columns of an arm keep the relative order they have in the campaign.
    """
    declared = GROUPS.get(preset_of(benchmark))
    if declared is None:
        raise SystemExit(f"{benchmark}: no groups are declared for the "
                         f"release {preset_of(benchmark)!r}; add them to "
                         "GROUPS.")
    groups: dict[str, list[str]] = {name: [] for name in declared}
    for column in candidates:
        owners = [name for name, patterns in declared.items()
                  if any(fnmatch.fnmatchcase(column, p) for p in patterns)]
        if len(owners) != 1:
            raise SystemExit(
                f"{benchmark}: the shortcut candidate {column!r} belongs "
                f"to {len(owners)} declared groups ({owners}); every "
                "candidate must belong to exactly one.")
        groups[owners[0]].append(column)
    return {name: columns for name, columns in groups.items() if columns}


def shortcut_arms(benchmark: str, candidates: Sequence[str],
                  base_drop: Sequence[str]) -> list[dict[str, Any]]:
    """Arms of block S: each group alone, and all candidates but one group.

    A candidate left out of an arm goes to ``drop_cols``.  This is needed:
    the experiment turns every numeric column that is not reserved into a
    behavioural feature, and the context flags of CIC-PQC_OAV are numeric.
    """
    groups = group_columns(benchmark, candidates)
    arms: list[dict[str, Any]] = []
    seen: set[frozenset[str]] = {frozenset(candidates)}
    for role in ("only", "without"):
        for name, members in groups.items():
            kept = [c for c in candidates
                    if (c in members) == (role == "only")]
            if not kept or frozenset(kept) in seen:
                # With two groups "without one" is "only the other".
                continue
            seen.add(frozenset(kept))
            removed = [c for c in candidates if c not in kept]
            arms.append({
                "block": "S", "benchmark": benchmark,
                "arm": f"{role}_{name}", "design": "factorial",
                "group": name, "role": role,
                "shortcut_cols": kept,
                "drop_cols": [*base_drop, *removed],
                "removed": removed,
                "expects": {"shortcut_cols": len(kept)},
            })
    return arms


def undefined_cells(root: Path, benchmark: str, features: Sequence[str]
                    ) -> tuple[Any, list[str]]:
    """Which behavioural cells are undefined, over both prepared files.

    Returns a boolean table (rows of the benchmark file, then rows of the
    external file; one column per feature; True = finite value) and the
    features that are undefined in at least one row.  The rule is the
    experiment's own: a value that does not convert to a number, or an
    infinite one, is undefined.
    """
    import numpy as np
    import pandas as pd

    frames = []
    for part in ("benchmark", "external"):
        path = root / "prepared" / f"{benchmark}_{part}.csv"
        frame = pd.read_csv(path, usecols=list(features), low_memory=False)
        frames.append(frame[list(features)].apply(
            pd.to_numeric, errors="coerce"))
    values = pd.concat(frames, ignore_index=True)
    finite = pd.DataFrame(np.isfinite(values.to_numpy(dtype=float)),
                          columns=list(features))
    incomplete = [f for f in features if not bool(finite[f].all())]
    return finite, incomplete


def missingness_arms(root: Path, benchmark: str, focus: str,
                     summary: dict[str, Any], base_drop: Sequence[str],
                     candidates: Sequence[str]) -> list[dict[str, Any]]:
    """Arms of block M for one benchmark and its named feature."""
    features = list(summary["dataset"]["behavior_features"])
    if focus not in features:
        raise SystemExit(f"{benchmark}: {focus!r} is not a behavioural "
                         "feature of the campaign.")
    finite, incomplete = undefined_cells(root, benchmark, features)
    kept_by_campaign = finite.any(axis=1)
    complete = [f for f in features if f not in incomplete]
    wanted = {
        f"only_{safe(focus)}": [focus],
        f"without_{safe(focus)}": [f for f in features if f != focus],
        "complete_only": complete,
        f"complete_only_without_{safe(focus)}":
            [f for f in complete if f != focus],
    }
    arms: list[dict[str, Any]] = []
    seen: set[frozenset[str]] = {frozenset(features)}
    for name, kept in wanted.items():
        if not kept:
            print(f"  {benchmark}/{name}: not planned (no feature left).")
            continue
        if frozenset(kept) in seen:
            print(f"  {benchmark}/{name}: not planned (same features as "
                  "another arm or as the campaign).")
            continue
        # The experiment drops a row without a single finite behavioural
        # value.  An arm whose features would drop other rows than the
        # campaign did has other partitions and is not comparable.
        lost = int((kept_by_campaign & ~finite[kept].any(axis=1)).sum())
        if lost:
            print(f"  {benchmark}/{name}: not planned ({lost} rows have "
                  "no defined value among its features; the experiment "
                  "would drop them and the partitions would differ).")
            continue
        seen.add(frozenset(kept))
        removed = [f for f in features if f not in kept]
        arms.append({
            "block": "M", "benchmark": benchmark, "arm": name,
            "design": "ab", "group": focus, "role": name.split("_")[0],
            "shortcut_cols": list(candidates),
            "drop_cols": [*base_drop, *removed],
            "removed": removed,
            "expects": {"behaviour": len(kept)},
            "incomplete_features": incomplete,
        })
    return arms


def plan(args: argparse.Namespace) -> None:
    """Write the schema files of every arm and the plan that lists them."""
    root, out = args.root, args.out
    blocks = set(args.blocks)
    focus = dict(DEFAULT_M)
    for item in args.focus or []:
        name, _, feature = item.partition("=")
        focus[name] = feature
    names_s = list(args.benchmarks or DEFAULT_S) if "S" in blocks else []
    names_m = [n for n in (args.benchmarks or focus) if n in focus
               ] if "M" in blocks else []
    arms: list[dict[str, Any]] = []
    (out / "schemas").mkdir(parents=True, exist_ok=True)
    for benchmark in dict.fromkeys([*names_s, *names_m]):
        summary = campaign_summary(root, benchmark)
        if summary is None:
            raise SystemExit(f"{benchmark}: no results of the campaign "
                             f"under {root / 'results' / benchmark}.")
        recorded = list(summary["dataset"]["identifier_kinds"])
        schema: dict[str, Any] = {}
        if benchmark != "synthetic":
            schema_path = root / "prepared" / f"{benchmark}_schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            listed = list(schema.get("shortcut_cols") or recorded)
            if set(listed) != set(recorded):
                raise SystemExit(
                    f"{benchmark}: the schema file lists other shortcut "
                    "candidates than the campaign recorded.")
        base_drop = list(schema.get("drop_cols", []))
        new: list[dict[str, Any]] = []
        if benchmark in names_s:
            new += shortcut_arms(benchmark, recorded, base_drop)
        if benchmark in names_m:
            if benchmark == "synthetic":
                raise SystemExit("Block M needs prepared files.")
            new += missingness_arms(root, benchmark, focus[benchmark],
                                    summary, base_drop, recorded)
        for arm in new:
            arm["rows"] = summary["dataset"]["rows"]
            arm["schema"] = None
            if benchmark != "synthetic":
                # The schema of the campaign with two keys replaced.
                path = out / "schemas" / f"{benchmark}__{arm['arm']}.json"
                path.write_text(json.dumps(
                    {**schema, "shortcut_cols": arm["shortcut_cols"],
                     "drop_cols": arm["drop_cols"]}, indent=2) + "\n",
                    encoding="utf-8")
                arm["schema"] = str(path.relative_to(out))
        arms += new
    document = {
        "experiment_sha256": FROZEN_SHA256,
        "groups": {p: GROUPS[p] for p in sorted(
            {preset_of(a["benchmark"]) for a in arms if a["block"] == "S"})},
        "arms": arms,
    }
    (out / "plan.json").write_text(json.dumps(document, indent=2) + "\n",
                                   encoding="utf-8")
    print(f"\n{len(arms)} arms planned in {out / 'plan.json'}\n")
    print(f"{'block':<6}{'benchmark':<20}{'arm':<40}{'design':<10}"
          "columns kept / removed")
    for arm in arms:
        kept = (arm["expects"].get("shortcut_cols")
                or arm["expects"].get("behaviour"))
        unit = "candidates" if arm["block"] == "S" else "features"
        print(f"{arm['block']:<6}{arm['benchmark']:<20}{arm['arm']:<40}"
              f"{arm['design']:<10}{kept} {unit} kept, "
              f"{len(arm['removed'])} removed")
    per_block = {b: sum(a["block"] == b for a in arms) for b in ("S", "M")}
    print(f"\nBlock S: {per_block['S']} arms; block M: {per_block['M']} "
          "arms.  Each arm is one experiment per classifier family.")


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

def read_plan(out: Path) -> dict[str, Any]:
    """The plan written by ``plan``."""
    path = out / "plan.json"
    if not path.exists():
        raise SystemExit(f"{path} not found; run the 'plan' command first.")
    return json.loads(path.read_text(encoding="utf-8"))


def selected(arms: Sequence[dict[str, Any]], args: argparse.Namespace
             ) -> list[dict[str, Any]]:
    """The arms that the command line selects."""
    return [a for a in arms
            if (not args.benchmarks or a["benchmark"] in args.benchmarks)
            and (not args.arms or a["arm"] in args.arms)
            and a["block"] in args.blocks]


def command_of(arm: dict[str, Any], model: str, root: Path, out: Path,
               args: argparse.Namespace) -> list[str]:
    """The command line of the frozen experiment for one arm and family.

    The prepared files are named as in the campaign (relative to its
    folder, where the command is run), so that ``summary.json`` records
    the same paths and SHA-256 as the campaign did.
    """
    target = out / "results" / arm["benchmark"] / arm["arm"] / model
    # A parent started in isolated mode (python -I) starts its children
    # in the same mode.
    python = [sys.executable, *(["-I"] if sys.flags.isolated else [])]
    command = [*python, EXPERIMENT, "--design", arm["design"],
               "--runs", str(args.runs), "--device", args.device]
    if args.threads > 0:
        command += ["--threads", str(args.threads)]
    if arm["schema"] is None:
        # Synthetic control: no files; the columns go on the command line.
        command += ["--shortcut-cols", *arm["shortcut_cols"]]
        if arm["drop_cols"]:
            command += ["--drop-cols", *arm["drop_cols"]]
    else:
        prepared = Path("prepared")
        name = arm["benchmark"]
        command += ["--csv", str(prepared / f"{name}_benchmark.csv"),
                    "--external-csv", str(prepared / f"{name}_external.csv"),
                    "--schema", str((out / arm["schema"]).resolve())]
    command += shlex.split(args.experiment_args)
    return [*command, "--model", model, "--output-dir", str(target.resolve())]


def verify_arm(arm: dict[str, Any], folder: Path) -> list[str]:
    """Check that an experiment used the columns that its arm declares."""
    manifest = json.loads((folder / "summary.json").read_text("utf-8"))
    data, problems = manifest["dataset"], []
    used = list(data["identifier_kinds"])
    if used != list(arm["shortcut_cols"]):
        problems.append(f"shortcut candidates {used} instead of "
                        f"{arm['shortcut_cols']}")
    leaked = sorted(set(arm["removed"]) & set(data["behavior_features"]))
    if leaked:
        problems.append(f"removed columns among the behavioural features: "
                        f"{leaked}")
    expected = arm["expects"].get("behaviour")
    if expected is not None and len(data["behavior_features"]) != expected:
        problems.append(f"{len(data['behavior_features'])} behavioural "
                        f"features instead of {expected}")
    if data["rows"] != arm["rows"]:
        problems.append(f"{data['rows']} rows instead of the campaign's "
                        f"{arm['rows']}")
    return problems


def run(args: argparse.Namespace) -> None:
    """Start the frozen experiment for every selected arm and family."""
    root, out = args.root.resolve(), args.out.resolve()
    script = root / EXPERIMENT
    if not script.exists():
        raise SystemExit(f"{script} not found: --root must be the folder "
                         "of the campaign, with the experiment script.")
    digest = sha256_of(script)
    if digest != FROZEN_SHA256:
        message = (f"{script} is not the experiment script of the paper "
                   f"(SHA-256 {digest[:16]}..., expected "
                   f"{FROZEN_SHA256[:16]}...).")
        if not args.allow_other_experiment:
            raise SystemExit(message + "  Pass --allow-other-experiment "
                             "to run it anyway.")
        print("WARNING: " + message)
    arms = selected(read_plan(out)["arms"], args)
    failures: list[str] = []
    done = skipped = 0
    for arm in arms:
        for model in args.models:
            label = f"{arm['benchmark']}/{arm['arm']}/{model}"
            target = out / "results" / arm["benchmark"] / arm["arm"] / model
            if args.skip_existing and (target / "summary.json").exists():
                skipped += 1
                continue
            command = command_of(arm, model, root, out, args)
            print("\n$ " + " ".join(shlex.quote(part) for part in command),
                  flush=True)
            if args.dry_run:
                continue
            status = subprocess.run(command, cwd=root).returncode
            if status != 0:
                failures.append(f"{label}: exit status {status}")
                continue
            problems = verify_arm(arm, target)
            failures += [f"{label}: {problem}" for problem in problems]
            done += 1
    print(f"\n{done} experiments run, {skipped} skipped (results exist), "
          f"{len(failures)} problems.")
    for failure in failures:
        print("  PROBLEM  " + failure)
    if failures:
        raise SystemExit(1)


# --------------------------------------------------------------------------
# summarise
# --------------------------------------------------------------------------

def restore_config(module: ModuleType, stored: dict[str, Any]) -> Any:
    """Rebuild the ``ExperimentConfig`` that ``summary.json`` recorded."""
    values = {name: tuple(value) if isinstance(value, list) else value
              for name, value in stored.items()}
    return module.ExperimentConfig(**values)


def runs_of(folder: Path) -> Any:
    """``runs.csv`` as a table indexed by (pipeline, seed)."""
    import pandas as pd

    return pd.read_csv(folder / "runs.csv").set_index(["pipeline", "seed"])


def pairing(arm_runs: Any, reference: Any, seeds: Sequence[int]) -> str:
    """Compare the partitions of the control with those of the campaign.

    Same seed and same rows must give the same partition, whatever the
    columns: sizes and attack share of the three parts are compared.
    """
    columns = ["n_train", "n_val", "n_test", "test_attack_frac"]
    mine = arm_runs.loc[CONTROL].loc[list(seeds), columns]
    theirs = reference.loc[CONTROL].loc[list(seeds), columns]
    different = int(((mine - theirs).abs() > 1e-12).any(axis=1).sum())
    if different:
        return (f"NOT PAIRED: {different} of {len(seeds)} partitions "
                "differ from the campaign's")
    return "paired"


def contrast(module: ModuleType, cfg: Any, label: str, quantity: str,
             first: Any, second: Any) -> dict[str, Any]:
    """Paired comparison ``first - second`` with the experiment's own test."""
    result = module.paired_comparison(
        first.to_numpy(dtype=float), second.to_numpy(dtype=float), cfg)
    return {"contrast": label, "quantity": quantity,
            "n": result["n_pairs"],
            "mean_first": float(first.mean()),
            "mean_second": float(second.mean()),
            "mean_diff": result["mean_diff"],
            "median_diff": result["median_diff"],
            "ci95_low": result["ci95"][0], "ci95_high": result["ci95"][1],
            "runs_higher": result["pairs_flawed_higher"],
            "test": result["test"], "p_value": result["p_value"],
            "corrected_p": result["corrected_p"]}


def level(pipeline: str, quantity: str, values: Any) -> dict[str, Any]:
    """Descriptive record of one pipeline on one quantity."""
    return {"contrast": f"level {pipeline}", "quantity": quantity,
            "n": int(values.size), "mean_first": float(values.mean()),
            "median_first": float(values.median()),
            "min_first": float(values.min()),
            "max_first": float(values.max())}


def records_of(arm: dict[str, Any], model: str, module: ModuleType,
               arm_runs: Any, reference: Any, cfg: Any) -> list[dict]:
    """Every record of one arm and family: levels and paired contrasts."""
    seeds = sorted(set(arm_runs.loc[CONTROL].index)
                   & set(reference.loc[CONTROL].index))
    note = pairing(arm_runs, reference, seeds)

    def column(table: Any, pipeline: str, name: str) -> Any:
        return table.loc[pipeline].loc[seeds, name]

    records: list[dict[str, Any]] = []
    gap = float("nan")
    scopes = (("rep", "rep_macro_f1"), ("ext", "ext_macro_f1"))
    if arm["block"] == "S":
        for quantity, name in (*scopes, ("ext_auroc", "ext_auroc")):
            records.append(level(ID_ONLY, quantity,
                                 column(arm_runs, ID_ONLY, name)))
        for quantity, name in scopes:
            records += [
                # Does the identifier-only score change against the
                # campaign, in which all candidates were available?
                contrast(module, cfg, "ID-ONLY: arm - all candidates",
                         quantity, column(arm_runs, ID_ONLY, name),
                         column(reference, ID_ONLY, name)),
                # What the candidates of this arm add to the behaviour.
                contrast(module, cfg, "B+ID - B (within the arm)",
                         quantity, column(arm_runs, WITH_IDS, name),
                         column(arm_runs, CONTROL, name)),
                contrast(module, cfg, "B+ID: arm - all candidates",
                         quantity, column(arm_runs, WITH_IDS, name),
                         column(reference, WITH_IDS, name)),
            ]
        if model == "logreg":
            # A masked block of another width leaves the optimum of the
            # linear control where it was, so its score can differ from
            # the campaign's only by what the solver's tolerance allows.
            # A large gap means that the arm did not see the same data.
            gap = float((column(arm_runs, CONTROL, "rep_macro_f1")
                         - column(reference, CONTROL, "rep_macro_f1")
                         ).abs().max())
    else:
        for quantity, name in (*scopes, ("real", "real_macro_f1"),
                               ("ext_auroc", "ext_auroc"),
                               ("ext_tpr", "ext_tpr")):
            records.append(level(CONTROL, quantity,
                                 column(arm_runs, CONTROL, name)))
        for quantity, name in (*scopes, ("real", "real_macro_f1")):
            records.append(contrast(
                module, cfg, "B: arm - all features", quantity,
                column(arm_runs, CONTROL, name),
                column(reference, CONTROL, name)))
        records.append(contrast(
            module, cfg, "A - B (within the arm)", "rep",
            column(arm_runs, FLAWED, "rep_macro_f1"),
            column(arm_runs, CONTROL, "rep_macro_f1")))
    for record in records:
        record.update(block=arm["block"], benchmark=arm["benchmark"],
                      arm=arm["arm"], model=model, pairing=note,
                      control_gap=gap)
    return records


def reference_records(benchmark: str, block: str, model: str,
                      module: ModuleType, reference: Any, cfg: Any,
                      seeds: Sequence[int]) -> list[dict[str, Any]]:
    """The same quantities for the campaign itself (all columns).

    Only the runs with the seeds of the arms enter, so that the row of
    the campaign and the rows of the arms describe the same runs.  The
    campaign tested these differences itself; they are shown for
    comparison and are not part of the tests of this summary.
    """
    scopes = (("rep", "rep_macro_f1"), ("ext", "ext_macro_f1"))
    records: list[dict[str, Any]] = []

    def column(pipeline: str, name: str) -> Any:
        return reference.loc[pipeline].loc[list(seeds), name]

    if block == "S":
        for quantity, name in (*scopes, ("ext_auroc", "ext_auroc")):
            records.append(level(ID_ONLY, quantity, column(ID_ONLY, name)))
        for quantity, name in scopes:
            shown = contrast(
                module, cfg, "B+ID - B (within the arm)", quantity,
                column(WITH_IDS, name), column(CONTROL, name))
            # Not tested again: no p-value enters the Holm family.
            shown.update(p_value=float("nan"), corrected_p=float("nan"))
            records.append(shown)
    else:
        for quantity, name in (*scopes, ("real", "real_macro_f1"),
                               ("ext_auroc", "ext_auroc"),
                               ("ext_tpr", "ext_tpr")):
            records.append(level(CONTROL, quantity, column(CONTROL, name)))
    for record in records:
        record.update(block=block, benchmark=benchmark,
                      arm="all (campaign)", model=model, pairing="reference",
                      control_gap=float("nan"))
    return records


def print_tables(table: Any) -> list[str]:
    """Readable tables: one per block, benchmark and classifier family."""
    lines: list[str] = []

    def cell(rows: Any, contrast_name: str, quantity: str, column: str,
             signed: bool = False) -> str:
        hit = rows[(rows["contrast"] == contrast_name)
                   & (rows["quantity"] == quantity)]
        if hit.empty or hit.iloc[0][column] != hit.iloc[0][column]:
            return "      -"
        value = float(hit.iloc[0][column])
        text = f"{value:+.3f}" if signed else f"{value:.3f}"
        if signed and bool(hit.iloc[0].get("robust", False)):
            text += "*"
        return f"{text:>8}"

    for (block, benchmark, model), part in table.groupby(
            ["block", "benchmark", "model"], sort=False):
        runs = int(part["n"].max())
        lines.append(f"\n{benchmark} / {model}  (block {block}, "
                     f"{runs} paired runs)")
        if block == "S":
            lines.append(
                f"  {'arm':<26}{'ID-ONLY':>8}{'ID-ONLY':>9}{'median':>8}"
                f"{'AUROC':>8}{'vs all':>9}{'B+ID-B':>9}{'B+ID-B':>9}")
            lines.append(
                f"  {'':<26}{'rep':>8}{'ext':>9}{'ext':>8}{'ext':>8}"
                f"{'ext':>9}{'rep':>9}{'ext':>9}")
        else:
            lines.append(
                f"  {'arm':<40}{'B rep':>8}{'B ext':>9}{'median':>8}"
                f"{'AUROC':>8}{'TPR':>8}{'vs all':>9}{'vs all':>9}")
            lines.append(
                f"  {'':<40}{'':>8}{'':>9}{'ext':>8}{'ext':>8}{'ext':>8}"
                f"{'rep':>9}{'ext':>9}")
        for arm, rows in part.groupby("arm", sort=False):
            if block == "S":
                lines.append(
                    f"  {arm:<26}"
                    + cell(rows, f"level {ID_ONLY}", "rep", "mean_first")
                    + " " + cell(rows, f"level {ID_ONLY}", "ext",
                                 "mean_first")
                    + cell(rows, f"level {ID_ONLY}", "ext", "median_first")
                    + cell(rows, f"level {ID_ONLY}", "ext_auroc",
                           "mean_first")
                    + " " + cell(rows, "ID-ONLY: arm - all candidates",
                                 "ext", "mean_diff", True)
                    + " " + cell(rows, "B+ID - B (within the arm)", "rep",
                                 "mean_diff", True)
                    + " " + cell(rows, "B+ID - B (within the arm)", "ext",
                                 "mean_diff", True))
            else:
                lines.append(
                    f"  {arm:<40}"
                    + cell(rows, f"level {CONTROL}", "rep", "mean_first")
                    + " " + cell(rows, f"level {CONTROL}", "ext",
                                 "mean_first")
                    + cell(rows, f"level {CONTROL}", "ext", "median_first")
                    + cell(rows, f"level {CONTROL}", "ext_auroc",
                           "mean_first")
                    + cell(rows, f"level {CONTROL}", "ext_tpr", "mean_first")
                    + " " + cell(rows, "B: arm - all features", "rep",
                                 "mean_diff", True)
                    + " " + cell(rows, "B: arm - all features", "ext",
                                 "mean_diff", True))
        arms = part[part["pairing"] != "reference"]
        unpaired = arms[arms["pairing"] != "paired"]
        if unpaired.empty:
            lines.append(f"  check: every arm has the partitions of the "
                         f"campaign ({arms['arm'].nunique()} arms, "
                         f"{runs} runs each)")
        for arm, rows in unpaired.groupby("arm", sort=False):
            lines.append(f"  check: {arm}: {rows['pairing'].iloc[0]}")
        gaps = arms.dropna(subset=["control_gap"])
        if not gaps.empty:
            worst = gaps.loc[gaps["control_gap"].idxmax()]
            lines.append(
                "  check: largest gap between the control of an arm and "
                f"the control of the campaign: {worst['control_gap']:.1e} "
                f"({worst['arm']})")
    return lines


def summarise(args: argparse.Namespace) -> None:
    """Check the pairing of every finished arm and tabulate the results."""
    import pandas as pd

    root, out = args.root.resolve(), args.out.resolve()
    module = load_experiment(root / EXPERIMENT)
    arms = selected(read_plan(out)["arms"], args)
    records: list[dict[str, Any]] = []
    referenced: set[tuple[str, str, str]] = set()
    missing = 0
    for arm in arms:
        for model in args.models:
            folder = out / "results" / arm["benchmark"] / arm["arm"] / model
            if not (folder / "summary.json").exists():
                missing += 1
                continue
            base = root / "results" / arm["benchmark"] / model
            manifest = json.loads((folder / "summary.json").read_text(
                encoding="utf-8"))
            cfg = restore_config(module, manifest["config"])
            reference = runs_of(base)
            arm_runs = runs_of(folder)
            key = (arm["benchmark"], arm["block"], model)
            if key not in referenced:
                referenced.add(key)
                seeds = sorted(set(arm_runs.loc[CONTROL].index)
                               & set(reference.loc[CONTROL].index))
                records += reference_records(
                    arm["benchmark"], arm["block"], model, module,
                    reference, cfg, seeds)
            for problem in verify_arm(arm, folder):
                print(f"PROBLEM {arm['benchmark']}/{arm['arm']}/{model}: "
                      + problem)
            records += records_of(arm, model, module, arm_runs,
                                  reference, cfg)
    if not records:
        raise SystemExit("No finished arm was found under "
                         f"{out / 'results'}.")
    table = pd.DataFrame(records)
    # Holm adjustment over the declared family: every paired test of one
    # benchmark and block (all arms, all classifier families).  As in the
    # paper, a difference is called robust if the adjusted test and the
    # corrected resampled t-test both reject at the level of the campaign.
    table["p_holm"] = float("nan")
    tested = table["p_value"].notna()
    for _, rows in table[tested].groupby(["block", "benchmark"]):
        table.loc[rows.index, "p_holm"] = module.holm_adjust(
            rows["p_value"].to_numpy())
    alpha = module.ExperimentConfig().alpha
    table["robust"] = (tested & (table["p_holm"] < alpha)
                       & (table["corrected_p"] < alpha))
    first = ["block", "benchmark", "arm", "model", "contrast", "quantity"]
    table = table[first + [c for c in table.columns if c not in first]]
    target = out / "summary_ablation.csv"
    table.to_csv(target, index=False)
    lines = [
        "Macro-F1 (mean over the paired runs unless a column says median).",
        "rep: the test part of the pipeline; ext: the external set at the "
        "reference prevalence.",
        "'vs all': paired difference to the campaign, in which every "
        "candidate (block S) or feature (block M) was available.",
        "* robust: significant after the Holm adjustment over the paired "
        "tests of the benchmark and block, and in the corrected "
        "resampled t-test.",
        "The row of the campaign holds the same runs; its differences "
        "were tested by the campaign and are not tested again here.",
        *print_tables(table)]
    (out / "summary_ablation.txt").write_text("\n".join(lines) + "\n",
                                              encoding="utf-8")
    print("\n".join(lines))
    unpaired = sorted(set(table.loc[table["pairing"].str.startswith(
        "NOT PAIRED"), "arm"]))
    print(f"\n{len(referenced)} benchmark/family tables; {missing} planned "
          f"experiments without results; written to {target} and "
          f"{target.with_suffix('.txt')}")
    if unpaired:
        print("ARMS WITH OTHER PARTITIONS THAN THE CAMPAIGN (do not use): "
              + ", ".join(unpaired))


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Ablation of feature groups with the frozen "
        "experiment: plan the arms, run them, summarise them.")
    parser.add_argument("command", choices=["plan", "run", "summarise"])
    parser.add_argument("--root", type=Path, required=True,
                        help="campaign folder (prepared/, results/ and the "
                        "frozen experiment script); only read")
    parser.add_argument("--out", type=Path, required=True,
                        help="folder for schemas, plan, results, summary")
    parser.add_argument("--blocks", nargs="+", default=["S", "M"],
                        choices=["S", "M"],
                        help="S: shortcut candidates; M: behavioural "
                        "features that carry missingness (default: both)")
    parser.add_argument("--benchmarks", nargs="+", default=None,
                        help="restrict to these benchmarks (plan: default "
                        f"{' '.join(DEFAULT_S)} for block S and "
                        f"{' '.join(DEFAULT_M)} for block M)")
    parser.add_argument("--focus", nargs="+", default=None,
                        metavar="BENCHMARK=FEATURE",
                        help="plan: the named feature of block M for a "
                        "benchmark")
    parser.add_argument("--arms", nargs="+", default=None,
                        help="run/summarise: only these arms")
    parser.add_argument("--models", nargs="+", default=["logreg", "rf",
                                                        "xgb"],
                        choices=list(MODELS),
                        help="classifier families (default: the three "
                        "classical ones)")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=0,
                        help="CPU threads per experiment (0 = library "
                        "default)")
    parser.add_argument("--experiment-args", default="",
                        help="extra options for every experiment, quoted")
    parser.add_argument("--skip-existing", action="store_true",
                        help="run: do not repeat an experiment whose "
                        "summary.json exists")
    parser.add_argument("--dry-run", action="store_true",
                        help="run: print the commands only")
    parser.add_argument("--allow-other-experiment", action="store_true",
                        help="run: accept an experiment script with "
                        "another SHA-256 than the paper's")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch to the chosen command."""
    args = parse(argv)
    {"plan": plan, "run": run, "summarise": summarise}[args.command](args)


if __name__ == "__main__":
    main()
