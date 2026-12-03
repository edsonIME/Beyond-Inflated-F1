#!/usr/bin/env python3
"""Run block P of the complementary campaign from the start and accept it.

Block P measures, by permutation, what the fitted models of the campaign
rely on (``check_reliance.py``).  This runner launches the 30 experiments
of the guide one after the other, each in its own process:

* 24 experiments: eight benchmarks x three classical families, pipelines
  B+ID and B, the declared groups of columns;
* 6 experiments: ``pqc_shift`` and ``bccc_quic`` x three families, the
  control B with the named feature (and, for ``pqc_shift``, every
  behavioural feature on its own).

For every experiment it writes ``<name>.txt`` (what the script printed)
and ``<name>.csv`` (the records).  The two files get these names only
after ``validate_reliance.validate`` accepted the records: every refit
faithful to the record of the campaign, the expected pipelines present,
every seed of ``runs.csv`` refitted.  Otherwise they are kept as
``<name>.failed_<time>.csv`` and ``.txt``, the failure is listed at the
end, the runner goes on with the next experiment and ends with status 1.

No record and no log is deleted or overwritten.  An experiment whose
accepted records are already in the output folder is skipped, so an
interrupted run is resumed by repeating the command.  Records that this
runner did not accept, or that another version of ``check_reliance.py``
or other settings (``--seeds``, ``--repeats``) produced, stop it: use a new
output folder for a new version, and another one for a trial.  Two files are
rewritten at every call: ``block_P_manifest.json`` (for every experiment
the command, the duration, the SHA-256 of the records and the fidelity
counts, with the SHA-256 of the scripts) and ``fidelity.txt`` (the
account of the block that is also printed at the end).

Usage (CAMPAIGN holds prepared/, results/ and the frozen script; this
file sits next to check_reliance.py and validate_reliance.py):
    python run_block_p.py --root CAMPAIGN --out NEW_FOLDER --dry-run
    python run_block_p.py --root CAMPAIGN --out NEW_FOLDER
    python run_block_p.py --root CAMPAIGN --out NEW_FOLDER --only hikari_rf
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from validate_reliance import validate  # noqa: E402

# The experiments of step 6 of COMPLEMENTARY_CAMPAIGN.md, in its order.
BENCHMARKS = ("synthetic", "tqhc2_loto_A", "tqhc2_loto_C", "doh",
              "doh_loro_adguard", "doh_loro_cloudflare", "hikari", "pqc_shift")
MODELS = ("logreg", "rf", "xgb")
FEATURE_RUNS = (
    ("pqc_shift", ("--pipelines", "B", "--features", "e2c_total_bytes",
                   "--each-feature")),
    ("bccc_quic", ("--pipelines", "B", "--features", "PacketsCount")),
)
SCRIPTS = ("check_reliance.py", "validate_reliance.py", "feature_ablation.py",
           "run_block_p.py")
MANIFEST = "block_P_manifest.json"


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def plan(root: Path) -> list[dict[str, Any]]:
    """The experiments of block P: name, results folder, arguments."""
    runs: list[dict[str, Any]] = []
    for benchmark in BENCHMARKS:
        for model in MODELS:
            runs.append({"name": f"{benchmark}_{model}",
                         "benchmark": benchmark, "model": model,
                         "extra": [], "pipelines": ["B+ID", "B"]})
    for model in MODELS:
        for benchmark, extra in FEATURE_RUNS:
            runs.append({"name": f"{benchmark}_{model}_features",
                         "benchmark": benchmark, "model": model,
                         "extra": list(extra), "pipelines": ["B"]})
    for run in runs:
        run["results"] = root / "results" / run["benchmark"] / run["model"]
    return runs


def selected(run: dict[str, Any], patterns: Sequence[str] | None) -> bool:
    """Does ``--only`` keep this experiment?  Patterns match the name of
    the experiment or ``benchmark/model`` (shell wildcards allowed)."""
    if not patterns:
        return True
    keys = (run["name"], f"{run['benchmark']}/{run['model']}")
    return any(fnmatch.fnmatchcase(key, pattern)
               for key in keys for pattern in patterns)


def seeds_of(results: Path) -> int:
    """Number of seeds of the control B in ``runs.csv``."""
    with (results / "runs.csv").open(newline="", encoding="utf-8") as handle:
        return len({row["seed"] for row in csv.DictReader(handle)
                    if row["pipeline"] == "B"})


def stamp() -> str:
    """The local time, for the names of files that are set aside."""
    return time.strftime("%Y%m%d_%H%M%S")


def set_aside(path: Path, label: str) -> Path | None:
    """Rename a file to ``<stem>.<label>_<time><suffix>``; never overwrite."""
    if not path.exists():
        return None
    stem = path.name[:-len(".running" + path.suffix)]
    target = path.with_name(f"{stem}.{label}_{stamp()}{path.suffix}")
    while target.exists():       # Two files set aside in the same second.
        time.sleep(1)
        target = path.with_name(f"{stem}.{label}_{stamp()}{path.suffix}")
    os.replace(path, target)
    return target


def launch(command: list[str], log: Path, quiet: bool) -> tuple[int, str]:
    """Run one experiment; copy what it prints to ``log`` and the screen.

    Returns the exit status and the last line that was printed, which
    says why when the status is not zero.
    """
    shown = ("Fidelity", "Ranking", "Scores (", "Faithful", "NOT the",
             "same model", "--strict", "Error", "Traceback")
    last = ""
    with log.open("w", encoding="utf-8") as handle:
        handle.write("$ " + " ".join(command) + "\n")
        process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   bufsize=1)
        try:
            assert process.stdout is not None
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                if line.strip():
                    last = line.strip()
                if not quiet or any(word in line for word in shown):
                    print(line, end="", flush=True)
            return process.wait(), last
        except KeyboardInterrupt:
            # Stop the experiment with the runner.
            process.terminate()
            process.wait()
            raise


def summary_of(refits: Any) -> dict[str, Any]:
    """Fidelity counts of the accepted records of one experiment."""
    status = refits["refit_status"].value_counts()
    return {"refits": int(len(refits)),
            "exact": int(status.get("exact", 0)),
            "ties": int(status.get("ties", 0)),
            "refits_with_rows_on_the_threshold":
                int((refits["tie_rows"] > 0).sum()),
            "most_rows_on_the_threshold": int(refits["tie_rows"].max()),
            "auroc_ties": int((refits["auroc_status"] == "ties").sum()),
            "largest_raw_gap": float(refits["refit_gap"].max())}


def parse(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Run the 30 experiments of block P and accept their "
        "records only if every refit is faithful to the campaign.")
    parser.add_argument("--root", type=Path, required=True,
                        help="campaign folder (prepared/, results/ and the "
                        "frozen experiment script)")
    parser.add_argument("--out", type=Path, required=True,
                        help="output folder; a new one for a new version "
                        "of check_reliance.py")
    parser.add_argument("--only", nargs="+", default=None,
                        help="run only the experiments whose name "
                        "(hikari_rf, pqc_shift_xgb_features) or "
                        "benchmark/model (hikari/rf, '*/rf') matches")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="for a trial: refit these seeds instead of "
                        "every seed of runs.csv")
    parser.add_argument("--repeats", type=int, default=None,
                        help="permutations per group, scope and run "
                        "(default: that of check_reliance.py)")
    parser.add_argument("--stop-on-failure", action="store_true",
                        help="stop at the first experiment that is not "
                        "accepted, instead of going on and listing it")
    parser.add_argument("--quiet", action="store_true",
                        help="show only the fidelity lines of every "
                        "experiment (everything goes to its .txt)")
    parser.add_argument("--dry-run", action="store_true",
                        help="list the experiments and what is already "
                        "accepted, and run nothing")
    return parser.parse_args(argv)


def interrupt(signum: int, frame: Any) -> None:
    """Treat a request to end (kill, closed terminal) like Ctrl-C."""
    raise KeyboardInterrupt


def account(runs: list[dict[str, Any]], state: dict[str, str],
            manifest: dict[str, Any], check_hash: str, minutes: float
            ) -> str:
    """The state of every experiment of the block, as a table."""
    lines = [f"Block P, {time.strftime('%Y-%m-%d %H:%M:%S')}; "
             f"check_reliance.py {check_hash}",
             f"{'experiment':<34}{'status':<18}{'refits':>7}{'exact':>7}"
             f"{'ties':>6}{'rows on thr.':>14}{'min':>8}"]
    for run in runs:
        known = state[run["name"]] != "not run"
        entry = manifest["runs"].get(run["name"], {}) if known else {}
        lines.append(
            f"{run['name']:<34}{state[run['name']]:<18}"
            f"{entry.get('refits', ''):>7}{entry.get('exact', ''):>7}"
            f"{entry.get('ties', ''):>6}"
            f"{entry.get('most_rows_on_the_threshold', ''):>14}"
            f"{entry.get('minutes', ''):>8}")
    count = {label: sum(value.startswith(label) for value in state.values())
             for label in ("accepted", "FAILED", "not run")}
    lines.append(f"{count['accepted']} of {len(runs)} experiments accepted, "
                 f"{count['FAILED']} not accepted, {count['not run']} not "
                 f"run; {minutes:.1f} minutes in this call.")
    lines += [f"NOT ACCEPTED {run['name']}: "
              f"{manifest['runs'][run['name']].get('reason', '')}"
              for run in runs if state[run["name"]] == "FAILED"]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected experiments; return the exit status."""
    args = parse(argv)
    root, out = args.root.resolve(), args.out.resolve()
    hashes = {name: sha256_of(HERE / name) for name in SCRIPTS
              if (HERE / name).exists()}
    missing = [name for name in SCRIPTS if name not in hashes]
    if missing:
        raise SystemExit(f"Not found next to this file: {missing}.")
    runs = plan(root)
    chosen = [run for run in runs if selected(run, args.only)]
    if not chosen:
        raise SystemExit("--only matches no experiment of block P.")
    absent = [run["name"] for run in chosen
              if not (run["results"] / "summary.json").exists()
              or not (run["results"] / "runs.csv").exists()]
    if absent:
        raise SystemExit(f"No summary.json or runs.csv under {root}/results "
                         f"for: {absent}.  Nothing was run; check --root, or "
                         "leave these out with --only.")
    manifest_path = out / MANIFEST
    manifest: dict[str, Any] = {"runs": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(root=str(root), python=sys.version.split()[0],
                    scripts=hashes)
    # A trial with a few seeds must not pass for the block: one setting of
    # seeds and permutations per output folder.
    settings = {"seeds": sorted(args.seeds) if args.seeds else "all",
                "repeats": (args.repeats if args.repeats is not None
                            else "default of check_reliance.py")}

    # What is already there, for the whole block.  Records count as
    # accepted only if this runner accepted them, with the present
    # check_reliance.py, and they have not changed since.
    state: dict[str, str] = {}
    for run in runs:
        final = out / f"{run['name']}.csv"
        entry = manifest["runs"].get(run["name"], {})
        if final.exists():
            if entry.get("status") != "accepted":
                raise SystemExit(f"{final} was not accepted by this runner; "
                                 "choose another --out folder.")
            if (entry.get("check_reliance_sha256")
                    != hashes["check_reliance.py"]):
                raise SystemExit(
                    f"{final} was accepted with another version of "
                    "check_reliance.py; choose another --out folder.")
            if entry.get("sha256") != sha256_of(final):
                raise SystemExit(f"{final} changed since it was accepted; "
                                 "choose another --out folder.")
            if entry.get("settings") != settings:
                raise SystemExit(
                    f"{final} was accepted with other settings "
                    f"({entry.get('settings')}); this call asks for "
                    f"{settings}.  Choose another --out folder.")
            state[run["name"]] = "accepted earlier"
        else:
            state[run["name"]] = ("FAILED" if entry.get("status") == "failed"
                                  else "not run")
    todo = [run for run in chosen
            if state[run["name"]] != "accepted earlier"]
    print(f"Block P: {len(chosen)} of {len(runs)} experiments selected, "
          f"{len(chosen) - len(todo)} accepted earlier, {len(todo)} to run.\n"
          f"  campaign: {root}\n  output:   {out}\n  "
          f"check_reliance.py: {hashes['check_reliance.py'][:16]}...\n"
          f"  seeds: {settings['seeds']}; permutations: "
          f"{settings['repeats']}")
    for index, run in enumerate(chosen, 1):
        earlier = state[run["name"]]
        print(f"  {index:>2}. {run['name']:<32}"
              + ("accepted earlier" if earlier == "accepted earlier"
                 else "to run" + (" (failed earlier)"
                                  if earlier == "FAILED" else "")))
    if args.dry_run:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), interrupt)

    started = time.time()
    try:
        for index, run in enumerate(todo, 1):
            name = run["name"]
            running_csv = out / f"{name}.running.csv"
            running_log = out / f"{name}.running.txt"
            for leftover in (running_csv, running_log):
                # An earlier attempt was interrupted: keep what it left.
                set_aside(leftover, "interrupted")
            expected = (len(args.seeds) if args.seeds
                        else seeds_of(run["results"]))
            command = [sys.executable, "-u", str(HERE / "check_reliance.py"),
                       "--root", str(root), "--results", str(run["results"])]
            command += (["--seeds", *map(str, args.seeds)] if args.seeds
                        else ["--all-seeds"])
            if args.repeats is not None:
                command += ["--repeats", str(args.repeats)]
            command += [*run["extra"], "--out", str(running_csv)]
            print(f"\n=== [{index}/{len(todo)}] {name}: {expected} "
                  f"seed{'s' if expected != 1 else ''}, "
                  f"pipelines {' and '.join(run['pipelines'])} "
                  f"({time.strftime('%H:%M:%S')})", flush=True)
            begun = time.time()
            code, last = launch(command, running_log, args.quiet)
            entry: dict[str, Any] = {
                "command": command, "seeds": expected,
                "pipelines": run["pipelines"],
                "minutes": round((time.time() - begun) / 60.0, 2),
                "settings": settings,
                "check_reliance_sha256": hashes["check_reliance.py"]}
            reason = ""
            if code != 0:
                reason = (f"check_reliance.py ended with status {code}: "
                          f"{last[:300]}")
            elif not running_csv.exists():
                reason = "check_reliance.py wrote no records"
            else:
                try:
                    refits = validate(running_csv, run["pipelines"],
                                      seeds=expected)
                    entry.update(summary_of(refits))
                except RuntimeError as error:
                    reason = str(error)
            if reason:
                kept = [path.name for path in (
                    set_aside(running_csv, "failed"),
                    set_aside(running_log, "failed")) if path is not None]
                entry.update(status="failed", reason=reason, kept=kept)
                state[name] = "FAILED"
                print(f"--- {name}: NOT ACCEPTED: {reason}\n    kept as "
                      f"{', '.join(kept)}", flush=True)
            else:
                final = out / f"{name}.csv"
                os.replace(running_csv, final)
                os.replace(running_log, out / f"{name}.txt")
                entry.update(status="accepted", sha256=sha256_of(final))
                state[name] = "accepted"
                print(f"--- {name}: accepted; {entry['refits']} refits, "
                      f"{entry['exact']} exact, {entry['ties']} with rows "
                      "on the threshold decided otherwise "
                      f"({entry['minutes']} min)", flush=True)
            manifest["runs"][name] = entry
            manifest["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            # Written beside the manifest and moved over it, so that an
            # interruption cannot leave half a file.
            draft = manifest_path.with_name(MANIFEST + ".writing")
            draft.write_text(json.dumps(manifest, indent=2) + "\n",
                             encoding="utf-8")
            os.replace(draft, manifest_path)
            if reason and args.stop_on_failure:
                break
    except KeyboardInterrupt:
        print("\nInterrupted.  Repeat the command to resume: accepted "
              "experiments are skipped.", flush=True)
        return 130

    # The account of the whole block, on the screen and in fidelity.txt.
    text = account(runs, state, manifest, hashes["check_reliance.py"],
                   (time.time() - started) / 60.0)
    print("\n" + text, end="")
    (out / "fidelity.txt").write_text(text, encoding="utf-8")
    return 0 if all(state[run["name"]].startswith("accepted")
                    for run in chosen) else 1


if __name__ == "__main__":
    sys.exit(main())
