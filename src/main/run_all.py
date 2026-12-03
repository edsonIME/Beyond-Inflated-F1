#!/usr/bin/env python3
"""Run the whole study and rebuild the paper's tables, figures and PDF.

Steps (each one is an ordinary command that can also be run by hand):

1. synthetic control, once per classifier family
                              -> ``results/synthetic/<model>``
2. for every benchmark:
   ``prepare_datasets.py``    -> ``prepared/<name>_*``        (once)
   the experiment             -> ``results/<name>/<model>``   (per family)
3. ``make_paper_tables.py``   -> ``paper/tables``
4. with ``--compile``: pdflatex and bibtex -> ``paper/main.pdf``

A benchmark is a name plus the location of its files.  Its preset is the
part of the name before the first underscore, so one release can yield
several benchmarks: ``bccc_udp`` and ``bccc_quic`` (one table per
extractor), ``pqc`` and ``pqc_shift`` (two ways of holding data out).

``--shift-tests`` adds, for the releases that allow it, the hold-out of
whole capture scenarios: ``pqc_shift`` (scenario families the model
never saw), ``tqhc2_loto_A`` ... ``tqhc2_loto_D`` (leave one testbed
out), ``doh_loro_adguard`` ... ``doh_loro_quad9`` (leave one resolver
out) and ``hikari_loco_bruteforce``, ``hikari_loco_probing``,
``hikari_loco_miner`` (leave one attack type out).  They reuse the
location and the prepare options of ``pqc``, ``tqhc2``, ``doh`` and
``hikari`` and add the options that define the hold-out.

A benchmark or classifier family that fails does not stop the others;
the failures are listed at the end and the exit status is 1.

Results are never mixed across data.  The experiment stores the SHA-256
of the files it read; before anything is run for a benchmark, the
results that already exist for it are compared with the files in
``prepared/``.  If they differ (other prepare options, another version
of the adapter), nothing is run for that benchmark and the message says
what to do.  Prepared files are rebuilt when they are missing or were
made with other options, so this check also runs after an upgrade.

Examples
--------
    python run_all.py --dry-run
    python run_all.py --only synthetic --models logreg xgb --compile
    python run_all.py --device cuda --shift-tests --skip-existing \
        --input pqc=~/datasets/CIC-PQC_OAV \
                tqhc2=~/datasets/TQH-C2/features \
                bccc_udp=~/datasets/BCCC/CSVs/udp_multiclass.csv \
                bccc_quic=~/datasets/BCCC/CSVs/quic_multiclass.csv \
                doh=~/datasets/CIRA-CIC-DoHBrw-2020/CSVs/Total_CSVs \
                hikari=~/datasets/HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence

HERE = Path(__file__).resolve().parent
PRESETS = ("bccc", "tqhc2", "pqc", "doh", "hikari")
MODELS = ("logreg", "rf", "xgb", "mlp", "cnn")
# Options of prepare_datasets.py that a preset gets unless --prepare-args
# names the benchmark.  The attack class of BCCC is one flood of several
# hundred thousand near-identical flows and DoH tunnels outnumber benign
# DoH by more than ten to one: capping the large families keeps the
# experiments tractable (the adapter reports the new class ratio).  In
# HIKARI-2021 attacks are the small minority, so a cap would thin the
# benign traffic only and raise the attack share several times; the same
# share of every traffic category is kept instead, which preserves the
# class ratio of the release.
DEFAULT_PREPARE = {
    "bccc": "--cap-per-family 50000",
    "doh": "--cap-per-family 50000",
    "hikari": "--sample-fraction 0.25",
}
# Hold-outs of whole capture scenarios (--shift-tests): new name -> the
# benchmark whose files and options it reuses, and the options added.
SHIFT_TESTS = {
    "pqc_shift": ("pqc", "--holdout-strata 'net_*' threat_data_exfil "
                         "'raf_*' 'normal_mlkem1024_*'"),
    **{f"tqhc2_loto_{testbed}": ("tqhc2", f"--holdout-strata {testbed}")
       for testbed in "ABCD"},
    # Every flow of one public resolver.
    **{f"doh_loro_{resolver}": (
        "doh", f"--stratify-cols resolver --holdout-strata {resolver}")
       for resolver in ("adguard", "cloudflare", "google", "quad9")},
    # Every flow of one attack type; the benign rows of the external
    # file are the last blocks of the benign categories.
    **{f"hikari_loco_{name}": (
        "hikari", f"--holdout-strata {pattern} --holdout-complement")
       for name, pattern in (("bruteforce", "'bruteforce*'"),
                             ("probing", "probing"),
                             ("miner", "'xmrigcc*'"))},
}


class Failure(Exception):
    """A benchmark that cannot be run as asked; the others go on."""


def run(command: Sequence[str | Path], dry_run: bool,
        cwd: Path | None = None, check: bool = True) -> int:
    """Print a command and execute it unless this is a dry run."""
    print("\n$ " + " ".join(shlex.quote(str(part)) for part in command),
          flush=True)
    if dry_run:
        return 0
    return subprocess.run(list(map(str, command)), cwd=cwd,
                          check=check).returncode


def sha256_of_file(path: Path) -> str:
    """Hash a file in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepared_with(prepared: Path, name: str, tokens: Sequence[str]) -> bool:
    """True if the prepared files of a benchmark were made with ``tokens``.

    The adapter stores its command line (without the locations) in the
    report.  Files prepared by an adapter that did not do so yet count
    as not current and are rebuilt.
    """
    paths = [prepared / f"{name}_{part}" for part in (
        "benchmark.csv", "external.csv", "schema.json", "report.json")]
    if not all(path.exists() for path in paths):
        return False
    try:
        report = json.loads(paths[-1].read_text(encoding="utf-8"))
    except ValueError:
        return False
    return bool(report.get("options") == list(tokens))


def results_on_other_data(results: Path, prepared: Path, name: str,
                          recompute: Sequence[str]) -> list[str]:
    """Models whose stored results were computed from other files.

    The experiment records the SHA-256 of the benchmark and external
    files it read.  Results that are about to be recomputed are not
    checked.
    """
    kept = [path for path in sorted((results / name).glob("*/summary.json"))
            if path.parent.name not in recompute]
    if not kept:
        return []
    current = {sha256_of_file(prepared / f"{name}_{part}.csv")
               for part in ("benchmark", "external")}
    other = []
    for path in kept:
        recorded = {item.get("sha256") for item in json.loads(
            path.read_text(encoding="utf-8")).get("inputs", [])}
        if not current <= recorded:
            other.append(path.parent.name)
    return other


def adapter_warnings(prepared: Path, names: Sequence[str]) -> list[str]:
    """The WARNING notes the adapter stored for the given benchmarks.

    They state, for instance, that an attack class sits in a handful of
    sessions.  The grid repeats them at the end, where they are read.
    """
    lines = []
    for name in names:
        report = prepared / f"{name}_report.json"
        if not report.exists():
            continue
        try:
            notes = json.loads(report.read_text(encoding="utf-8"))["notes"]
        except (ValueError, KeyError):
            continue
        lines += [f"[{name}] {note}" for note in notes
                  if str(note).startswith("WARNING")]
    return lines


def parse_pairs(items: Sequence[str], option: str) -> dict[str, str]:
    """Turn ``NAME=VALUE`` items into a dictionary."""
    pairs: dict[str, str] = {}
    for item in items:
        name, separator, value = item.partition("=")
        if not separator or not name or not value:
            raise SystemExit(f"{option}: expected NAME=VALUE, got {item!r}")
        if name.split("_")[0] not in PRESETS:
            raise SystemExit(
                f"{option}: the name {name!r} must start with one of "
                f"{', '.join(PRESETS)} (e.g. bccc_udp, pqc_shift).")
        pairs[name] = value
    return pairs


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Define and parse the command-line options."""
    parser = argparse.ArgumentParser(
        description="Prepare the benchmarks, run the experiments and "
        "build the paper assets.")
    parser.add_argument("--input", nargs="+", default=[],
                        metavar="NAME=PATH",
                        help="benchmarks to run: a name that starts with "
                        f"its preset ({', '.join(PRESETS)}) and the file "
                        "or folder of the release")
    parser.add_argument("--prepare-args", nargs="+", default=[],
                        metavar="NAME=ARGS",
                        help="options of prepare_datasets.py for a "
                        "benchmark, quoted; they replace the defaults of "
                        "its preset (its shift tests inherit them) or, "
                        "for a shift test, all of its options")
    parser.add_argument("--shift-tests", action="store_true",
                        help="add the hold-outs of whole scenarios: "
                        + ", ".join(SHIFT_TESTS))
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=MODELS, help="classifier families to run")
    parser.add_argument("--only", nargs="+",
                        help="run only these names ('synthetic' is the "
                        "control without data)")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--design", default="full",
                        choices=["ab", "factorial", "full"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=0,
                        help="CPU threads per experiment (0 = library "
                        "default)")
    parser.add_argument("--experiment-args", default="",
                        help="extra options for every experiment, quoted")
    parser.add_argument("--skip-existing", action="store_true",
                        help="do not repeat an experiment whose "
                        "summary.json already exists")
    parser.add_argument("--compile", action="store_true",
                        help="build paper/main.pdf with pdflatex + bibtex")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running them")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the selected steps in order."""
    args = parse_args(argv)
    inputs = parse_pairs(args.input, "--input")
    extras = parse_pairs(args.prepare_args, "--prepare-args")
    options = {name: extras.get(name, DEFAULT_PREPARE.get(
        name.split("_")[0], "")) for name in inputs}
    if args.shift_tests:
        # A shift test is its origin with another hold-out: it inherits
        # the origin's options (thinning, sessions) and adds its own.
        for name, (origin, shift) in SHIFT_TESTS.items():
            if origin in inputs and name not in inputs:
                inputs[name] = inputs[origin]
                options[name] = extras.get(
                    name, f"{options[origin]} {shift}".strip())
    unknown = set(extras) - set(inputs)
    if unknown:
        raise SystemExit("--prepare-args names without --input: "
                         + ", ".join(sorted(unknown)))
    names = ["synthetic", *inputs]
    if args.only:
        missing = set(args.only) - set(names)
        if missing:
            raise SystemExit("--only: unknown names "
                             + ", ".join(sorted(missing)))
        names = [name for name in names if name in args.only]

    python = sys.executable
    experiment: list[str | Path] = [
        python, HERE / "https_ids_leakage_experiment.py",
        "--design", args.design, "--runs", str(args.runs),
        "--device", args.device, *shlex.split(args.experiment_args),
    ]
    if args.threads > 0:
        experiment += ["--threads", str(args.threads)]
    results, prepared = Path("results"), Path("prepared")

    failures: list[str] = []
    for name in names:
        todo = [model for model in args.models if not (
            args.skip_existing
            and (results / name / model / "summary.json").exists())]
        data: list[str | Path] = []
        try:
            if name != "synthetic":
                # The synthetic control needs no files: built-in
                # generator.  Several files or folders can be given,
                # separated by commas.
                sources = [Path(part).expanduser()
                           for part in inputs[name].split(",")]
                for source in sources:
                    if not source.exists() and not args.dry_run:
                        raise Failure(f"input not found: {source}")
                tokens = [name.split("_")[0], "--name", name,
                          *shlex.split(options.get(name, ""))]
                if todo or args.dry_run or not prepared_with(
                        prepared, name, tokens):
                    run([python, HERE / "prepare_datasets.py", *tokens[:3],
                         "--input", *sources, "--out-dir", prepared,
                         *tokens[3:]], args.dry_run)
                other = [] if args.dry_run else results_on_other_data(
                    results, prepared, name, todo)
                if other:
                    raise Failure(
                        f"{results / name} holds results ("
                        + ", ".join(other) + ") computed from other files "
                        f"than those now in {prepared}/ (other prepare "
                        "options or another version of the adapter). "
                        "Nothing was run and nothing was deleted. Move "
                        f"{results / name} to another folder to recompute "
                        "the benchmark, or give the options used before "
                        f"with --prepare-args {name}='...'.")
                data = ["--csv", prepared / f"{name}_benchmark.csv",
                        "--external-csv", prepared / f"{name}_external.csv",
                        "--schema", prepared / f"{name}_schema.json"]
        except (Failure, subprocess.CalledProcessError) as error:
            failures.append(f"[{name}] {error}")
            print(f"\n[{name}] FAILED and skipped: {error}", flush=True)
            continue
        if not todo:
            print(f"\n[{name}] results exist for every model; skipped.")
            continue
        for model in todo:
            try:
                run([*experiment, *data, "--model", model,
                     "--output-dir", results / name / model], args.dry_run)
            except subprocess.CalledProcessError as error:
                failures.append(f"[{name}/{model}] {error}")
                print(f"\n[{name}/{model}] FAILED: {error}", flush=True)

    tables = HERE / "paper" / "tables"
    if args.dry_run or any(results.glob("*/*/summary.json")):
        try:
            run([python, HERE / "make_paper_tables.py", "--results",
                 results, "--out", tables], args.dry_run)
        except subprocess.CalledProcessError as error:
            failures.append(f"[tables] {error}")
    warnings = [] if args.dry_run else adapter_warnings(prepared, names)
    if warnings:
        print("\nWarnings of the adapter (they qualify what the results "
              "of a benchmark can show):\n  " + "\n  ".join(warnings))
    if failures:
        raise SystemExit(
            f"\n{len(failures)} step(s) FAILED (the others were run):\n  "
            + "\n  ".join(failures) + "\nFix the cause and run the same "
            "command again with --skip-existing.")
    if args.compile:
        if not shutil.which("pdflatex") or not shutil.which("bibtex"):
            raise SystemExit("pdflatex/bibtex not found; install TeX Live "
                             "(with the elsarticle class) to build the "
                             "PDF, or upload paper/ to Overleaf.")
        paper = HERE / "paper"
        for document in ("main", "supplement"):
            latex: list[str | Path] = [
                "pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                f"{document}.tex"]
            run(latex, args.dry_run, cwd=paper)
            # BibTeX returns 1 on warnings (e.g. a field to complete).
            run(["bibtex", document], args.dry_run, cwd=paper, check=False)
            run(latex, args.dry_run, cwd=paper)
            run(latex, args.dry_run, cwd=paper)


if __name__ == "__main__":
    main()
