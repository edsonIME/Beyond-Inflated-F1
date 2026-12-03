#!/usr/bin/env python3
"""Prepare five encrypted-traffic datasets for the leakage experiment.

Supported releases (one sub-command each):

* ``pqc``    CIC-PQC_OAV v1: ``ml_features_and_labels.csv`` joined with
             ``scenario_manifest.csv`` (21 label-pure scenarios).
* ``tqhc2``  TQH-C2 v1.2.x: Parquet feature tables of the 48 testbed
             cells (4 testbeds x 4 beacon intervals x 3 jitter levels).
* ``bccc``   BCCC-UDP-QUIC-IDS-2025: one flow CSV per extractor, with
             different features.  Each CSV is its own benchmark: prepare
             them separately with ``--name``.
* ``doh``    CIRA-CIC-DoHBrw-2020, layer 2 (benign DoH against DoH
             tunnels): ``l2-benign.csv`` and ``l2-malicious.csv``.
* ``hikari`` HIKARI-2021 (``ALLFLOWMETER_HIKARI2021.csv``).

Each sub-command converts a release into what
``https_ids_leakage_experiment.py`` expects and makes its decisions
explicit, because they determine what the experiment can conclude:

capture unit
    The coarsest independent collection unit the release exposes (a
    capture day, a testbed cell, a block of consecutive runs or flows).
    Whole units go either to the benchmark file or to the external
    file, never to both.
session_id
    The leakage group used by the session-level split inside the
    benchmark (host pair in a time window, testbed cell, or a fingerprint
    of the feature vector that keeps exact duplicates together).
shortcut candidates
    Columns that identify the capture environment rather than behaviour
    (addresses, ports, timestamps, TLS fingerprints, context flags).
    They are given only to the ``+ID`` and ``ID-ONLY`` pipelines.
external file
    By default the last capture units of every stratum: an ordered
    hold-out of the same campaign.  ``--holdout-strata`` moves whole
    strata (a TQH-C2 testbed, CIC-PQC_OAV scenarios, a DoH resolver, an
    attack category) to the external file instead; ``*`` and ``?`` are
    wildcards.  This hold-out of a whole capture scenario is the
    strongest shift a single release allows.  Held-out strata of one
    class only (attack categories) are refused unless
    ``--holdout-complement`` adds the last units of the strata of the
    other class.

Outputs in ``--out-dir``: ``<name>_benchmark.csv``, ``<name>_external.csv``,
``<name>_schema.json`` (pass it to the experiment with ``--schema``) and
``<name>_report.json`` (input hashes, resolved roles, unit table, how
concentrated each class is in sessions, notes).

WHAT WAS CHECKED AGAINST THE DATA.  ``pqc`` and ``tqhc2``: the released
files.  ``bccc``: systematic 2% samples of both released tables.
``doh`` and ``hikari``: the column inventory that ``inspect`` printed
for the released files (names, types, missing values and examples of
every column; the first 50,000 rows of the large tables), not the
complete tables.  What depends on the complete tables is therefore
printed, not assumed: rows per traffic category or resolver, how many
sessions carry each class, the capture period of each class.  Every
role can be overridden on the command line.  Nothing is guessed
silently: an unresolved role is an error.  Read the lines that start
with ``NOTE:``; they state, among other things, when an attack class
is a single event.

An external file from the same release exposes shortcuts that change
between capture units (time windows, per-cell artefacts) but not those
shared by the whole testbed (a single victim address, the attacker
subnet); even a held-out testbed may share addresses with another one.

Memory: a table is loaded whole.  BCCC-UDP-QUIC-IDS-2025 has about 1.3
million rows and up to 339 columns; use ``--cap-per-family`` (and, if
needed, ``--filter COLUMN=VALUE``, applied while the CSV is read in
chunks) to work on a smaller benchmark.  ``--cap-per-family`` thins
the large families only and so changes the class ratio;
``--sample-fraction`` keeps the same share of every family and so
preserves it.  A byte-identical second copy of an input file is read
once.

Examples
--------
    python prepare_datasets.py inspect --input data/hikari --nrows 50000
    python prepare_datasets.py pqc --input data/pqc --out-dir prepared
    python prepare_datasets.py pqc --name pqc_shift --input data/pqc \
        --out-dir prepared --holdout-strata 'net_*' threat_data_exfil \
        'raf_*' 'normal_mlkem1024_*'
    python prepare_datasets.py tqhc2 --input data/tqhc2 --out-dir prepared
    python prepare_datasets.py tqhc2 --name tqhc2_loto_C --out-dir prepared \
        --input data/tqhc2 --holdout-strata C
    python prepare_datasets.py bccc --name bccc_udp --out-dir prepared \
        --input data/bccc/udp_multiclass.csv --cap-per-family 50000
    python prepare_datasets.py doh --input data/doh/Total_CSVs \
        --out-dir prepared --cap-per-family 50000
    python prepare_datasets.py doh --name doh_loro_google \
        --input data/doh/Total_CSVs --out-dir prepared \
        --cap-per-family 50000 --stratify-cols resolver \
        --holdout-strata google
    python prepare_datasets.py hikari --input data/hikari \
        --out-dir prepared --sample-fraction 0.25
    python prepare_datasets.py hikari --name hikari_loco_probing \
        --input data/hikari --out-dir prepared --sample-fraction 0.25 \
        --holdout-strata probing --holdout-complement
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import ipaddress
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

TABLE_SUFFIXES = (".csv", ".parquet", ".pq", ".jsonl")
CHUNK_ROWS = 200_000  # Rows per chunk when reading CSV or hashing rows.


# ==========================================================================
# 1. Generic helpers
# ==========================================================================


def normalise(name: object) -> str:
    """Lower-case a header or value and keep only letters and digits."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def sha256_of_file(path: Path) -> str:
    """Hash a file in chunks so that the exact input is traceable."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover(paths: Sequence[Path]) -> list[tuple[Path, Path]]:
    """Expand files and directories into sorted (file, root) pairs.

    The root is the folder against which ``source_file`` is expressed:
    the parent of an input directory (so that the directory name is kept)
    or the folder of an input file.
    """
    found: list[tuple[Path, Path]] = []
    for path in paths:
        if path.is_dir():
            found += [(p, path.parent) for p in sorted(path.rglob("*"))
                      if p.suffix.lower() in TABLE_SUFFIXES]
        elif path.is_file():
            found.append((path, path.parent))
        else:
            raise FileNotFoundError(f"Input not found: {path}")
    if not found:
        raise FileNotFoundError("No .csv/.parquet/.jsonl table was found.")
    return found


def read_table(path: Path, nrows: int | None = None,
               filters: Sequence[str] = ()) -> pd.DataFrame:
    """Read one CSV, Parquet or JSON-lines table.

    CSV files are read in chunks and the ``COLUMN=VALUE`` row filters are
    applied to every chunk, so a filtered subset of a multi-gigabyte file
    (for example only the QUIC flows) never has to fit in memory whole.
    """
    suffix = path.suffix.lower()
    if suffix == ".csv":
        chunks = []
        with pd.read_csv(path, low_memory=False, nrows=nrows,
                         chunksize=CHUNK_ROWS) as reader:
            for chunk in reader:
                chunk.columns = [str(c).strip() for c in chunk.columns]
                chunks.append(apply_filters(chunk, filters))
        return pd.concat(chunks, ignore_index=True, sort=False)
    if suffix in (".parquet", ".pq"):
        frame = pd.read_parquet(path)
        frame = frame if nrows is None else frame.head(nrows)
    else:
        frame = pd.read_json(path, lines=True, nrows=nrows)
    frame.columns = [str(column).strip() for column in frame.columns]
    return apply_filters(frame, filters)


def apply_filters(frame: pd.DataFrame,
                  filters: Sequence[str]) -> pd.DataFrame:
    """Keep the rows that satisfy every ``COLUMN=VALUE`` filter."""
    for item in filters:
        column, _, value = item.partition("=")
        if column not in frame.columns:
            raise ValueError(f"--filter: column {column!r} is not present.")
        frame = frame[frame[column].astype(str).map(normalise)
                      == normalise(value)]
    return frame.reset_index(drop=True)


def unique_files(
    files: Sequence[tuple[Path, Path]],
) -> list[tuple[Path, Path]]:
    """Drop byte-identical copies of a table (same size and SHA-256).

    Downloads often keep a second copy of a file in a sub-folder; read
    twice, every flow would be in the data twice.  Only files that share
    their size with another input file are hashed.
    """
    sizes: dict[int, int] = {}
    for path, _ in files:
        size = path.stat().st_size
        sizes[size] = sizes.get(size, 0) + 1
    seen: set[tuple[int, str]] = set()
    kept: list[tuple[Path, Path]] = []
    for path, root in files:
        size = path.stat().st_size
        if sizes[size] > 1:
            key = (size, sha256_of_file(path))
            if key in seen:
                print(f"NOTE: {path} is a byte-identical copy of another "
                      "input file and was skipped.")
                continue
            seen.add(key)
        kept.append((path, root))
    return kept


def role_options(tokens: Sequence[str]) -> list[str]:
    """The command line without the locations (--input, --out-dir).

    What is left names the preset and every option that defines the
    prepared files.  It is stored in the report, so that a later run can
    tell whether prepared files were made with the same options.
    """
    kept: list[str] = []
    location = False
    for token in map(str, tokens):
        if token.startswith("--"):
            location = token.split("=")[0] in ("--input", "--out-dir")
        if not location:
            kept.append(token)
    return kept


def load_tables(
    files: Sequence[tuple[Path, Path]], nrows: int | None = None,
    filters: Sequence[str] = (),
) -> tuple[pd.DataFrame, dict[str, frozenset[str]]]:
    """Concatenate tables and remember which file each row came from.

    Returns:
        The concatenated table and, per source file, its set of columns
        (files written by different extractors have different columns).
    """
    frames = []
    layouts: dict[str, frozenset[str]] = {}
    for path, root in files:
        frame = read_table(path, nrows, filters)
        source = path.relative_to(root).with_suffix("").as_posix()
        layouts[source] = frozenset(frame.columns)
        frame["source_file"] = source
        frames.append(frame)
    return pd.concat(frames, ignore_index=True, sort=False), layouts


def find_column(frame: pd.DataFrame, candidates: Sequence[str],
                override: str | None = None) -> str | None:
    """Return the override, else the first column matching a candidate.

    Matching ignores case and punctuation, so ``id.orig_h`` matches the
    candidate ``idorigh`` and ``Src IP`` matches ``srcip``.
    """
    if override is not None:
        if override not in frame.columns:
            raise ValueError(f"Column {override!r} is not in the data.")
        return override
    keys = {normalise(column): column for column in frame.columns}
    for candidate in candidates:
        if normalise(candidate) in keys:
            return keys[normalise(candidate)]
    return None


def find_columns(frame: pd.DataFrame, candidates: Sequence[str]) -> list[str]:
    """Return every column whose normalised name is among the candidates."""
    wanted = {normalise(candidate) for candidate in candidates}
    return [c for c in frame.columns if normalise(c) in wanted]


def to_epoch_seconds(series: pd.Series) -> np.ndarray | None:
    """Convert a numeric or textual timestamp column to epoch seconds."""
    present = max(int(series.notna().sum()), 1)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= 0.99 * present:
        return numeric.to_numpy(dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stamps = pd.to_datetime(series.astype(str), errors="coerce",
                                utc=True)
    if stamps.notna().sum() < 0.99 * present:
        return None
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    seconds = (stamps - epoch) / pd.Timedelta(seconds=1)
    return seconds.to_numpy(dtype=np.float64)


def is_numeric_column(series: pd.Series) -> bool:
    """True if (almost) all non-missing values convert to numbers."""
    present = int(series.notna().sum())
    if present == 0:
        return False
    if pd.api.types.is_numeric_dtype(series):
        return True
    converted = pd.to_numeric(series, errors="coerce")
    return bool(converted.notna().sum() >= 0.99 * present)


def fingerprint_rows(frame: pd.DataFrame, columns: Sequence[str],
                     decimals: int = 3) -> np.ndarray:
    """Hash the rounded feature vector of every row.

    Rows with the same fingerprint are exact (or, after rounding,
    near-exact) duplicates.  Using the fingerprint as ``session_id``
    keeps duplicates on one side of the session-level split.
    """
    prints: list[str] = []
    for start in range(0, len(frame), CHUNK_ROWS):  # Bounded memory.
        block = frame.iloc[start:start + CHUNK_ROWS][list(columns)]
        values = block.apply(pd.to_numeric, errors="coerce")
        rounded = np.round(values.to_numpy(dtype=np.float64), decimals)
        rounded[np.isnan(rounded)] = -9.99e99  # NaN hashes consistently.
        rounded += 0.0  # Turn -0.0 into +0.0.
        prints += ["fp_" + hashlib.sha1(row.tobytes()).hexdigest()[:16]
                   for row in np.ascontiguousarray(rounded)]
    return np.array(prints, dtype=object)


def label_proxies(frame: pd.DataFrame, columns: Sequence[str],
                  label: np.ndarray, threshold: float = 0.98,
                  sample: int = 200_000) -> list[str]:
    """List columns whose correlation with the label is suspiciously high.

    A measurement rarely reproduces the label on its own; a numeric
    attack-category code or a scenario flag does.  The check runs on a
    random sample of rows so that it stays cheap on large tables.
    """
    rows = np.arange(len(frame))
    if rows.size > sample:
        rows = np.sort(np.random.default_rng(0).choice(rows, sample,
                                                       replace=False))
    values = frame.iloc[rows][list(columns)].apply(pd.to_numeric,
                                                   errors="coerce")
    target = pd.Series(label[rows], index=values.index, dtype=float)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        strength = values.corrwith(target).abs()
    return [str(name) for name, value in strength.items()
            if np.isfinite(value) and value > threshold]


def describe_metadata(frame: pd.DataFrame, label: np.ndarray,
                      skip: set[str], most: int = 40) -> None:
    """Print the values of the low-cardinality metadata columns.

    These columns (taxonomy, operational class, the release's own
    evaluation groups, ...) are never model inputs, but any of them can
    define the strata of a shift test through ``--stratify-cols`` and
    ``--holdout-strata``.
    """
    target = pd.Series(label, index=frame.index)
    for column in frame.columns:
        if column in skip or column.startswith("_"):
            continue
        values = frame[column].astype(str)
        if not 1 < values.nunique() <= most:
            continue
        table = target.groupby(values).agg(rows="size", attack_rows="sum")
        print(f"\nMetadata column {column!r} ({len(table)} values):")
        print(table.to_string())


def join_columns(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Concatenate several columns into one string key per row."""
    parts = [frame[c].astype(str).str.strip() for c in columns]
    key = parts[0]
    for part in parts[1:]:
        key = key + "|" + part
    return key.astype(object)


def one_hot_small(
    frame: pd.DataFrame, columns: Sequence[str], max_levels: int
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """One-hot encode low-cardinality text columns.

    The vocabulary is label-free and the encoding is row-local, so it is
    a change of representation, not a fitted statistic.  Columns with
    more than ``max_levels`` distinct values are left untouched (and are
    later ignored by the experiment because they are not numeric).

    Returns:
        The frame (extended in place) and, per encoded column, the names
        of its dummy columns.
    """
    created: dict[str, list[str]] = {}
    for column in columns:
        text = frame[column].astype(str).str.strip()
        levels = sorted(text.unique())
        if not 1 < len(levels) <= max_levels:
            continue
        created[column] = [f"{column}={level}" for level in levels]
        for level, name in zip(levels, created[column]):
            # Columns are added in place: no copy of a large table.
            frame[name] = (text == level).to_numpy(dtype=np.int8)
    return frame, created


# ==========================================================================
# 2. The preparation plan shared by all sub-commands
# ==========================================================================


@dataclass
class Plan:
    """Resolved roles of one release.

    Attributes:
        name: Prefix of the output files.
        frame: The table with any derived columns added.
        label: 1 for attack/anomaly, 0 for benign/normal, per row.
        unit: Capture unit of each row.
        stratum: Stratum inside which units are held out (may be constant).
        order: Number used to order units (earliest time), or NaN.
        group: ``session_id`` of each row.
        family: Attack family or scenario of each row (metadata only).
        behaviour: Behavioural feature columns.
        shortcuts: Shortcut-candidate columns.
        notes: Assumptions and warnings to show and to store.
        scenario: Capture scenario of each row when the release has one
            that is not the stratum (the resolver of a DoH flow); only
            reported, as rows per scenario, class and output file.
        scenario_name: What a scenario is, for the report.
    """

    name: str
    frame: pd.DataFrame
    label: np.ndarray
    unit: pd.Series
    stratum: pd.Series
    order: np.ndarray
    group: pd.Series
    family: pd.Series
    behaviour: list[str]
    shortcuts: list[str]
    notes: list[str] = field(default_factory=list)
    scenario: pd.Series | None = None
    scenario_name: str = "scenario"


def binarise(series: pd.Series, benign: Sequence[str],
             drop: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Map a label column to 0/1 and flag rows whose label is dropped.

    Numeric labels follow the convention 0 = benign.  Text labels are
    benign when their normalised form is listed in ``benign``.
    """
    text = series.astype(str).map(normalise)
    dropped = text.isin({normalise(v) for v in drop}).to_numpy()
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return (numeric.to_numpy() != 0).astype(np.int64), dropped
    is_benign = text.isin({normalise(v) for v in benign}).to_numpy()
    return (~is_benign).astype(np.int64), dropped


def host_window_groups(frame: pd.DataFrame, src: str, dst: str,
                       seconds: np.ndarray | None,
                       window: float) -> pd.Series:
    """Session proxy: unordered host pair inside a fixed time window."""
    left = frame[src].astype(str).to_numpy(dtype=object)
    right = frame[dst].astype(str).to_numpy(dtype=object)
    swap = left > right
    key = pd.Series(np.where(swap, right, left) + "|"
                    + np.where(swap, left, right), index=frame.index,
                    dtype=object)
    if seconds is not None and window > 0:
        bucket = np.floor(np.nan_to_num(seconds) / window).astype(np.int64)
        key = key + "|" + pd.Series(bucket.astype(str), index=frame.index,
                                    dtype=object)
    return key


def choose_external_units(table: pd.DataFrame, fraction: float,
                          explicit: Sequence[str],
                          strata: Sequence[str]) -> set[str]:
    """Pick the capture units that form the external file.

    ``table`` has one row per unit with ``unit``, ``stratum`` and
    ``order``.  Three modes, in order of precedence:

    * explicit units (``--external-units``);
    * whole strata (``--holdout-strata``): every unit of the named
      strata, and only those, is external.  This is the strongest test
      the release allows, e.g. leave-one-testbed-out or an unseen
      scenario;
    * default: the last ``ceil(fraction * n)`` units of every stratum
      (by order, then name); a stratum with one unit stays in the
      benchmark.
    """
    if explicit:
        unknown = set(explicit) - set(table["unit"])
        if unknown:
            raise SystemExit(f"Unknown capture units: {sorted(unknown)}")
        return set(explicit)
    if strata:
        # Names are matched without case; * and ? work as in file names.
        names = table["stratum"].astype(str)
        held = pd.Series(False, index=table.index)
        for pattern in strata:
            match = names.map(lambda name: fnmatch.fnmatchcase(
                name.lower(), pattern.lower()))
            if not match.any():
                raise SystemExit(
                    f"--holdout-strata: {pattern!r} matches no stratum; "
                    "available: " + ", ".join(sorted(names.unique())))
            held |= match
        return set(table.loc[held, "unit"])
    chosen: set[str] = set()
    for _, part in table.groupby("stratum", sort=True):
        if len(part) < 2:
            continue
        part = part.sort_values(["order", "unit"], na_position="first")
        count = max(1, math.ceil(fraction * len(part)))
        chosen |= set(part["unit"].iloc[len(part) - count:])
    return chosen


def finalise(plan: Plan, args: argparse.Namespace,
             files: Sequence[tuple[Path, Path]]) -> None:
    """Hold out the external units, validate, write files and a report."""
    frame = plan.frame
    keep = np.ones(len(frame), dtype=bool)
    if args.sample_fraction < 1.0:
        # The same share of every family: a smaller benchmark with the
        # family mix and the class ratio of the release.
        rng = np.random.default_rng(args.seed)
        for _, rows in plan.family.groupby(plan.family).groups.items():
            rows = np.asarray(rows)
            surplus = rows.size - max(
                1, math.ceil(args.sample_fraction * rows.size))
            if surplus > 0:
                keep[frame.index.get_indexer(
                    rng.choice(rows, surplus, replace=False))] = False
        plan.notes.append(
            f"A random {args.sample_fraction:.0%} of every family was "
            f"kept (seed {args.seed}): {int((~keep).sum())} rows removed. "
            "The class ratio of the release is preserved.")
    if args.cap_per_family > 0:
        # Class-conditional thinning of very large families.  It defines
        # the benchmark's composition and is independent of any split.
        rng = np.random.default_rng(args.seed)
        before = int(keep.sum())
        for _, rows in plan.family.groupby(plan.family).groups.items():
            rows = np.asarray(rows)
            rows = rows[keep[frame.index.get_indexer(rows)]]
            if rows.size > args.cap_per_family:
                surplus = rng.choice(rows, rows.size - args.cap_per_family,
                                     replace=False)
                keep[frame.index.get_indexer(surplus)] = False
        plan.notes.append(
            f"Every family (benign included) capped at "
            f"{args.cap_per_family} rows drawn at random (seed "
            f"{args.seed}): {before - int(keep.sum())} rows removed. This "
            "changes the class ratio; report it.")

    units = pd.DataFrame({
        "unit": plan.unit.to_numpy(), "stratum": plan.stratum.to_numpy(),
        "order": plan.order, "label": plan.label,
    })[keep]
    table = units.groupby("unit", sort=True).agg(
        stratum=("stratum", "first"), order=("order", "min"),
        rows=("label", "size"), attack_rows=("label", "sum"),
    ).reset_index()
    external_units = choose_external_units(
        table, args.external_fraction, args.external_units,
        args.holdout_strata)
    if args.holdout_strata:
        plan.notes.append(
            "External file = whole strata " + ", ".join(args.holdout_strata)
            + ": a shift test (unseen testbed or scenario), stronger than "
            "held-out units of strata the model was trained on.")
        held_out = table[table["unit"].isin(external_units)]
        attacks = int(held_out["attack_rows"].sum())
        missing = ("benign" if attacks == int(held_out["rows"].sum())
                   else "attack" if attacks == 0 else None)
        if missing and args.holdout_complement:
            # The named strata hold one class only (unseen attack
            # families, say).  On request, the other class comes from
            # the strata that are pure in it, by the default rule:
            # their last units.
            rest = table[~table["unit"].isin(external_units)]
            wanted = rest["attack_rows"] == (
                rest["rows"] if missing == "attack" else 0)
            pure = rest.groupby("stratum")["unit"].transform(
                lambda units: bool(wanted[units.index].all()))
            donors = rest[pure.astype(bool)]
            extra = choose_external_units(
                donors, args.external_fraction, [], [])
            if extra:
                external_units |= extra
                plan.notes.append(
                    f"The held-out strata contain no {missing} rows, so "
                    f"the last units of every stratum that holds only "
                    f"{missing} rows were added to the external file "
                    f"({len(extra)} units of "
                    f"{donors['stratum'].nunique()} strata). Its "
                    f"{missing} rows are therefore later flows of "
                    "families the benchmark also contains; its other "
                    "class comes only from strata the benchmark never "
                    "saw.")
    table["role"] = np.where(table["unit"].isin(external_units),
                             "external", "benchmark")
    is_external = plan.unit.isin(external_units).to_numpy()
    held = table["role"] == "external"
    strata = table.assign(
        external_units=held.astype(int),
        external_rows=np.where(held, table["rows"], 0),
    ).groupby("stratum", sort=True).agg(
        units=("unit", "size"), rows=("rows", "sum"),
        attack_rows=("attack_rows", "sum"),
        external_units=("external_units", "sum"),
        external_rows=("external_rows", "sum"),
    ).reset_index()

    proxies = label_proxies(frame, plan.behaviour, plan.label)
    if proxies:
        plan.notes.append(
            "WARNING: behaviour columns that almost reproduce the label "
            "(|r| > 0.98): " + ", ".join(proxies) + ". Unless they are "
            "genuine measurements, pass them to --drop-cols or "
            "--shortcut-cols.")
    columns = [*plan.shortcuts, *plan.behaviour]
    out = frame[columns].copy()
    for column in columns:
        # Boolean flags are written as 0/1 so that they stay numeric.
        if pd.api.types.is_bool_dtype(out[column]):
            out[column] = out[column].astype(np.int8)
    out.insert(0, "label", plan.label)
    out.insert(1, "session_id", plan.group.to_numpy())
    out.insert(2, "capture_unit", plan.unit.to_numpy())
    out.insert(3, "attack_family", plan.family.to_numpy())
    benchmark, external = out[keep & ~is_external], out[keep & is_external]

    twins = 0
    if len(external):
        prints = fingerprint_rows(out, plan.behaviour)
        seen = set(prints[keep & ~is_external])
        twin_rows = np.array([p in seen for p in prints[keep & is_external]])
        twins = int(twin_rows.sum())
        # Identical behaviour in two capture units is, as a rule, a
        # behaviour that recurs: a detector meets it again, so it stays
        # in the external file.  The count is always reported, and
        # --external-twins drop gives the stricter variant in which the
        # external file holds only vectors the benchmark never showed.
        policy = args.external_twins or "keep"
        if twins and policy == "drop":
            external = external[~twin_rows]
            plan.notes.append(
                f"{twins} external rows whose behaviour vector also "
                "occurs in the benchmark were removed (--external-twins "
                "drop).")
        elif twins:
            plan.notes.append(
                f"{twins} of {len(external)} external rows have a "
                "behaviour vector that also occurs in the benchmark; "
                "they were kept (--external-twins drop removes them).")

    scenarios = None
    if plan.scenario is not None:
        # Which scenarios, and which class of each, ended up where.
        parts = []
        for title, part in (("benchmark", benchmark),
                            ("external", external)):
            counts = pd.crosstab(
                plan.scenario.loc[part.index].to_numpy(),
                np.where(part["label"].to_numpy() == 1, "attack", "benign"))
            parts.append(counts.reindex(
                columns=["benign", "attack"], fill_value=0
            ).add_prefix(title + "_"))
        scenarios = pd.concat(parts, axis=1).fillna(0).astype(int)
        scenarios = scenarios.rename_axis(plan.scenario_name).reset_index()

    problems = []
    for title, part in (("benchmark", benchmark), ("external", external)):
        if part["label"].nunique() != 2:
            problems.append(f"the {title} file lacks one of the classes")
    per_class = benchmark.groupby("label")["session_id"].nunique()
    if len(per_class) == 2 and per_class.min() < 3:
        problems.append(
            f"the benchmark has only {int(per_class.min())} sessions of "
            "one class; a 70/15/15 session split needs at least three")
    elif len(per_class) == 2 and per_class.min() < 20:
        plan.notes.append(
            f"WARNING: only {int(per_class.min())} benchmark sessions "
            "contain one of the classes; session-level splits will be "
            "noisy.")
    # How many sessions really carry each class?  A class whose rows sit
    # in a handful of sessions is a handful of events, whatever the row
    # count says, and no split of it estimates detection of a new event.
    concentration = session_concentration(benchmark)
    for name, entry in concentration.items():
        if entry["effective_sessions"] < 10:
            plan.notes.append(
                f"WARNING: the {name} rows of the benchmark are "
                f"concentrated in few sessions: the largest holds "
                f"{entry['largest_session_share']:.0%} of them and the "
                f"effective number of sessions is "
                f"{entry['effective_sessions']:.1f}. A session-level split "
                "is unstable and the class is close to a single event; "
                "use a finer session (--group-window, or --group-rows "
                "for tables without timestamps) only to make the split "
                "feasible, and report the benchmark as such.")
    prefix = args.name or plan.name
    if len(strata) > 1:
        # One line per stratum: what --holdout-strata can name.
        print(f"\nStrata ({len(strata)}): rows, attack rows and what goes "
              "to the external file")
        print(strata.to_string(index=False))
    if scenarios is not None:
        print(f"\nRows by {plan.scenario_name}, class and output file:")
        print(scenarios.to_string(index=False))
    if len(table) <= 60:
        print(f"\nCapture units ({len(table)}), by stratum and order:")
        print(table.to_string(index=False))
    else:
        print(f"\n{len(table)} capture units, {int(held.sum())} of them "
              f"external: listed in {prefix}_report.json")
    if problems:
        hint = (" When strata are label-pure (scenarios or traffic "
                "categories), hold out at least one benign and one attack "
                "stratum, or add --holdout-complement: the last units of "
                "every stratum that holds only the missing class then "
                "join the external file."
                if args.holdout_strata else "")
        raise SystemExit(
            "\nCannot prepare this release with the current roles: "
            + "; ".join(problems) + ". Adjust --unit-cols, --group-by, "
            "--external-units, --holdout-strata or --external-fraction "
            "(see the table above) and run again." + hint)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {kind: out_dir / f"{prefix}_{kind}"
             for kind in ("benchmark.csv", "external.csv", "schema.json",
                          "report.json")}
    benchmark.to_csv(paths["benchmark.csv"], index=False)
    external.to_csv(paths["external.csv"], index=False)
    schema = {
        "label_col": "label", "session_col": "session_id",
        "shortcut_cols": plan.shortcuts,
        "drop_cols": ["capture_unit", "attack_family"],
        "benign_labels": ["0"],
    }
    paths["schema.json"].write_text(json.dumps(schema, indent=2),
                                    encoding="utf-8")
    command = (
        "python https_ids_leakage_experiment.py"
        f" --csv {paths['benchmark.csv']}"
        f" --external-csv {paths['external.csv']}"
        f" --schema {paths['schema.json']} --design full"
        f" --output-dir results/{prefix}"
    )

    def describe(part: pd.DataFrame) -> dict[str, Any]:
        return {"rows": int(len(part)),
                "attack_fraction": float(part["label"].mean()),
                "sessions": int(part["session_id"].nunique()),
                "capture_units": int(part["capture_unit"].nunique())}

    report = {
        "name": prefix,
        "preset": plan.name,
        "options": args.options,
        "inputs": [{"path": str(p), "bytes": p.stat().st_size,
                    "sha256": sha256_of_file(p)} for p, _ in files],
        "benchmark": describe(benchmark), "external": describe(external),
        "behaviour_columns": plan.behaviour,
        "shortcut_columns": plan.shortcuts,
        "external_rows_with_benchmark_twin": twins,
        "session_concentration": concentration,
        "possible_label_proxies": proxies,
        "strata": strata.to_dict(orient="records"),
        "scenarios": (None if scenarios is None
                      else scenarios.to_dict(orient="records")),
        "capture_units": table.to_dict(orient="records"),
        "notes": plan.notes, "next_command": command,
    }
    paths["report.json"].write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    print(f"\nBehavioural features ({len(plan.behaviour)}): "
          + ", ".join(plan.behaviour[:12])
          + (" ..." if len(plan.behaviour) > 12 else ""))
    print(f"Shortcut candidates ({len(plan.shortcuts)}): "
          + (", ".join(plan.shortcuts) or "none"))
    for title, part in (("Benchmark", benchmark), ("External", external)):
        info = describe(part)
        print(f"{title}: {info['rows']} rows, attack fraction "
              f"{info['attack_fraction']:.3f}, {info['sessions']} sessions"
              f", {info['capture_units']} capture units")
    for note in plan.notes:
        print("NOTE: " + note)
    print("\nNext step:\n  " + command)


OUTPUT_COLUMNS = {"label", "session_id", "capture_unit", "attack_family"}


def session_concentration(table: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per class: sessions, share of the largest and effective number.

    The effective number of sessions is the inverse Herfindahl index of
    the row shares: it equals the number of sessions when all have the
    same size and approaches 1 when one session holds almost every row.
    """
    summary: dict[str, dict[str, float]] = {}
    for value, name in ((1, "attack"), (0, "benign")):
        sizes = table.loc[table["label"] == value,
                          "session_id"].value_counts().to_numpy(float)
        if sizes.size == 0:
            continue
        shares = sizes / sizes.sum()
        summary[name] = {
            "rows": float(sizes.sum()), "sessions": float(sizes.size),
            "largest_session_share": float(shares.max()),
            "effective_sessions": float(1.0 / np.square(shares).sum()),
        }
    return summary


def numeric_features(frame: pd.DataFrame, reserved: set[str]) -> list[str]:
    """Numeric columns that are neither reserved nor output metadata."""
    return [c for c in frame.columns
            if c not in reserved and c not in OUTPUT_COLUMNS
            and is_numeric_column(frame[c])]


# ==========================================================================
# 3. Presets for flow tables with addresses and times
# ==========================================================================

IP_SRC = ("src_ip", "source_ip", "id.orig_h", "orig_h", "originh",
          "srcaddr", "saddr")
IP_DST = ("dst_ip", "destination_ip", "id.resp_h", "resp_h", "responh",
          "dstaddr", "daddr")
PORT_SRC = ("src_port", "source_port", "id.orig_p", "orig_p", "originp",
            "sport")
PORT_DST = ("dst_port", "destination_port", "id.resp_p", "resp_p",
            "responp", "dport")
TIME = ("timestamp", "ts", "start_time", "flow_start_time", "time")
LABEL = ("label", "class", "target", "binary_label", "y")


def ordered_blocks(order: np.ndarray, strata: pd.Series,
                   n_blocks: int) -> pd.Series:
    """Cut the rows of every stratum into consecutive blocks.

    Rows are ranked by ``order`` inside their stratum (rows without an
    order value come first) and the ranks are cut into ``n_blocks``
    blocks of equal size.  Holding out the last blocks of every stratum
    gives an ordered hold-out: later rows of the same capture.
    """
    number = pd.Series(order, index=strata.index, dtype=float)
    rank = number.fillna(-np.inf).groupby(strata).rank(method="first") - 1.0
    size = strata.map(strata.value_counts())
    return np.minimum(np.floor(rank * n_blocks / size),
                      n_blocks - 1).astype(int)


def units_from_time(
    frame: pd.DataFrame, seconds: np.ndarray | None, label: np.ndarray,
    family: pd.Series, args: argparse.Namespace, notes: list[str],
    strata: pd.Series | None = None,
) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Capture units, strata and unit order of a flow table.

    Capture days are used when at least two days contain both classes.
    Many testbeds do not offer that (all attacks on one day, or one
    class per day); the units are then consecutive blocks of every
    traffic family, in time order (file order without timestamps), and
    the external file receives the last blocks of each family.

    With ``strata`` (a scenario per row, e.g. the resolver of a DoH
    flow) the blocks are cut inside every family of every stratum, so
    that whole strata can be held out with ``--holdout-strata``.
    """
    if args.unit_cols:
        unit = join_columns(frame, args.unit_cols)
        return unit, pd.Series("all", index=frame.index), np.full(
            len(frame), np.nan)
    if strata is not None:
        position = (seconds if seconds is not None
                    else np.arange(len(frame), dtype=float))
        key = family + "|" + strata.astype(str)
        block = ordered_blocks(position, key, args.blocks)
        notes.append(
            "Capture unit = block of consecutive flows of a traffic "
            f"family inside a stratum ({args.blocks} per family and "
            "stratum, in " + ("time" if seconds is not None else "file")
            + " order). Without --holdout-strata the external file holds "
            "the LAST blocks of every stratum.")
        return (key + "|block" + block.map("{:02d}".format),
                strata.astype(str), block.to_numpy(dtype=float))
    if seconds is not None:
        days = pd.to_datetime(seconds + 3600.0 * args.utc_offset_hours,
                              unit="s", errors="coerce")
        day = pd.Series(days.strftime("%Y-%m-%d"), index=frame.index,
                        dtype=object).fillna("unknown-day")
        mixed = pd.Series(label, index=frame.index).groupby(day).agg(
            lambda values: 0 < values.mean() < 1).sort_index()
        # Days can be held out only if the days that would form the
        # external file (the last ones) and at least one earlier day
        # contain both classes.
        held = max(1, math.ceil(args.external_fraction * len(mixed)))
        if (len(mixed) > held and bool(mixed.iloc[-held:].all())
                and bool(mixed.iloc[:-held].any())
                and not args.holdout_strata and not args.external_units):
            notes.append("Capture unit = calendar day of the flow "
                         f"timestamp shifted by {args.utc_offset_hours:+g} "
                         "h; the last days form the external file.")
            order = pd.Series(seconds, index=frame.index).groupby(
                day).transform("min").to_numpy()
            return day, pd.Series("all", index=frame.index), order
        notes.append(
            f"{int(mixed.sum())} of {len(mixed)} capture day(s) contain "
            "both classes and the last day(s) do not (or strata were "
            "named), so days cannot be held out. Capture unit = block of "
            f"consecutive flows of a traffic family ({args.blocks} per "
            "family, in time order); the external file holds the LAST "
            "blocks of every family: an ordered hold-out of the same "
            "capture, not an independent one.")
        position = seconds
    else:
        notes.append(
            "No parsable timestamp. Capture unit = block of consecutive "
            f"rows of a traffic family ({args.blocks} per family, in file "
            "order); the external file holds the LAST blocks of every "
            "family. This is an ordered hold-out only if the file keeps "
            "the capture order.")
        position = np.arange(len(frame), dtype=float)
    block = ordered_blocks(position, family, args.blocks)
    unit = family + "|block" + block.map("{:02d}".format)
    return unit, family, block.to_numpy(dtype=float)


def session_groups(frame: pd.DataFrame, behaviour: Sequence[str],
                   unit: pd.Series, seconds: np.ndarray | None,
                   args: argparse.Namespace, notes: list[str]) -> pd.Series:
    """The ``session_id`` of every row, as ``--group-by`` asks."""
    src, dst = find_column(frame, IP_SRC), find_column(frame, IP_DST)
    if args.group_by == "fingerprint":
        return pd.Series(fingerprint_rows(frame, behaviour),
                         index=frame.index)
    if args.group_by == "unit":
        return unit
    if args.group_by == "column":
        return join_columns(frame, args.group_cols)
    if not (src and dst):
        raise SystemExit("No address columns for host-pair sessions; use "
                         "--group-by fingerprint, unit or column.")
    if args.group_rows > 0 and seconds is not None:
        raise SystemExit("--group-rows is for tables without a timestamp; "
                         "this one has a timestamp: use --group-window.")
    if args.group_rows > 0:
        # No clock: runs of consecutive flows of a host pair, in file
        # order, stand in for time windows.
        pair = host_window_groups(frame, src, dst, None, 0.0)
        run = pair.groupby(pair).cumcount() // args.group_rows
        notes.append(
            "session_id = unordered host pair in runs of "
            f"{args.group_rows} consecutive flows, in file order (a "
            "proxy for a time window; runs of one pair are not "
            "independent).")
        return pair + "|" + run.astype(str)
    notes.append("session_id = unordered host pair"
                 + (f" in {args.group_window:g}-second windows"
                    if seconds is not None else "") + " (a proxy).")
    return host_window_groups(frame, src, dst, seconds, args.group_window)


def pairs_by_family(frame: pd.DataFrame, family: pd.Series,
                    notes: list[str]) -> None:
    """Note how many host pairs carry each traffic family.

    When sessions are host pairs, this is the number of sessions each
    family can contribute, before any thinning.
    """
    src, dst = find_column(frame, IP_SRC), find_column(frame, IP_DST)
    if not (src and dst):
        return
    pair = host_window_groups(frame, src, dst, None, 0.0)
    parts = []
    for name, rows in pair.groupby(family.to_numpy(), sort=True):
        counts = rows.value_counts()
        parts.append(f"{name} {len(rows)}; {len(counts)}; "
                     f"{counts.iloc[0] / len(rows):.0%}")
    notes.append("Host pairs by traffic family (flows; host pairs; share "
                 "of the largest pair): " + " | ".join(parts) + ".")


def attack_concentration(frame: pd.DataFrame, label: np.ndarray,
                         seconds: np.ndarray | None,
                         notes: list[str]) -> None:
    """Note how few endpoints and how little time hold the attack rows.

    Unlike the session count, this does not depend on how sessions are
    cut: an attack class that is one flood between two hosts stays one
    event however finely its flows are grouped.
    """
    attack = label == 1
    src, dst = find_column(frame, IP_SRC), find_column(frame, IP_DST)
    parts: list[str] = []
    top = 0.0
    if src and dst and attack.any():
        pairs = (frame.loc[attack, src].astype(str) + " -> "
                 + frame.loc[attack, dst].astype(str)).value_counts(
                     normalize=True)
        top = float(pairs.iloc[0])
        parts.append(f"{top:.1%} of the attack rows share one host pair "
                     f"({pairs.index[0]}), {len(pairs)} pairs in all")
    if seconds is not None and attack.any():
        times = seconds[attack]
        times = times[np.isfinite(times)]
        if times.size:
            low, high = np.quantile(times, [0.01, 0.99])
            parts.append("98% of the attack rows fall within "
                         f"{(high - low) / 60.0:.0f} minutes")
    if not parts:
        return
    note = "Attack concentration: " + "; ".join(parts) + "."
    if top >= 0.9:
        note = ("WARNING: " + note + " The attack class is essentially "
                "ONE EVENT: no split of this benchmark estimates the "
                "detection of a new attack, and every held-out part is "
                "a piece of the same event.")
    notes.append(note)


def identifier_columns(frame: pd.DataFrame) -> list[str]:
    """Time, address and port columns that are present, in that order."""
    found = [find_column(frame, names)
             for names in (TIME, IP_SRC, PORT_SRC, IP_DST, PORT_DST)]
    return [column for column in found if column]


def plan_bccc(frame: pd.DataFrame, args: argparse.Namespace) -> Plan:
    """Resolve the roles of one BCCC-UDP-QUIC-IDS-2025 table.

    Checked on samples of the released ``udp_multiclass.csv`` and
    ``quic_multiclass.csv``.  Both tables carry ``flow_id``, addresses,
    ports, ``timestamp`` (text in the UDP table, epoch seconds in the
    QUIC table), ``label`` (attack, benign, suspicious) and ``label_mc``
    (the attack family); the QUIC table adds connection ids, absolute
    handshake times and ``ServerPortIs443``.  Facts that shape the
    preset: attacks are the majority class, almost all of them one flood
    from one source to one destination; every attack lies on a single
    day, each family in its own time window, so times, addresses and
    ports are label proxies and no capture day can be held out.
    ``suspicious`` flows (uncertain ground truth) are dropped.

    The flood lasts about a quarter of an hour between one pair of
    hosts, so with five-minute windows three sessions would hold nearly
    all attack rows.  The preset therefore cuts host pairs into
    30-second windows.  This only makes a session-level split feasible:
    windows of one flood are not independent, and the benchmark remains
    a single attack event (see the session-concentration warning).
    """
    notes: list[str] = []
    label_col = find_column(frame, LABEL, args.label_col)
    if label_col is None:
        raise SystemExit("bccc: no label column found; pass --label-col.")
    family_col = find_column(
        frame, ("label_mc", "attack_type", "attack_name", "category"),
        args.family_col) or label_col
    drop_values = args.drop_label_values
    if drop_values is None:
        drop_values = ["suspicious"]
    label, dropped = binarise(frame[label_col], args.benign_values
                              or ["benign", "normal"], drop_values)
    if dropped.any():
        notes.append(f"{int(dropped.sum())} rows with label in "
                     f"{drop_values} were dropped (uncertain ground truth).")
    frame = frame[~dropped].reset_index(drop=True)
    label = label[~dropped]
    family = frame[family_col].astype(str)

    time_col = find_column(frame, TIME)
    seconds = to_epoch_seconds(frame[time_col]) if time_col else None
    if seconds is not None and np.isnan(seconds).any():
        notes.append(f"{int(np.isnan(seconds).sum())} rows have an "
                     "unreadable timestamp; they are placed first.")
    attack_concentration(frame, label, seconds, notes)
    shortcuts = args.shortcut_cols or (
        identifier_columns(frame) + find_columns(
            frame, ("FirstInitialTs", "FirstShortTs", "ServerPortIs443")))
    reserved = {label_col, family_col, "source_file", *shortcuts,
                *find_columns(frame, (
                    "flow_id", "initial_dcid_hex", "initial_scid_hex",
                    "attack_type", "label_mc", "label", "Unnamed: 0",
                    "index")),
                *(args.drop_cols or [])}
    for column in find_columns(frame, ("protocol", "proto")):
        levels = frame[column].astype(str)
        if 1 < levels.nunique() <= args.one_hot_max:
            share = pd.Series(label, index=frame.index).groupby(
                levels).mean()
            notes.append(
                f"Attack fraction by {column}: " + ", ".join(
                    f"{level} {value:.3f}" for level, value in share.items())
                + ". If these differ strongly, the protocol alone "
                "predicts the label: prepare one benchmark per protocol "
                "(--filter).")
    frame, _ = one_hot_small(
        frame, [c for c in find_columns(frame, ("protocol",))
                if not is_numeric_column(frame[c])], args.one_hot_max)
    behaviour = numeric_features(frame, reserved)
    unit, stratum, order = units_from_time(frame, seconds, label, family,
                                           args, notes)
    group = session_groups(frame, behaviour, unit, seconds, args, notes)
    return Plan("bccc", frame, label, unit, stratum, order, group, family,
                behaviour, shortcuts, notes)


# Well-known addresses of the four resolver operators of the release
# (their DNS and DNS-over-HTTPS endpoints).  A public address that is not
# listed is reported, and can be held out, under the address itself.
DOH_RESOLVERS = {
    "AdGuard": ("176.103.130.130", "176.103.130.131", "176.103.130.132",
                "176.103.130.134", "94.140.14.14", "94.140.15.15"),
    "Cloudflare": ("1.1.1.1", "1.0.0.1", "104.16.248.249",
                   "104.16.249.249"),
    "Google": ("8.8.8.8", "8.8.4.4"),
    "Quad9": ("9.9.9.9", "9.9.9.10", "9.9.9.11", "149.112.112.112",
              "149.112.112.10", "149.112.112.11"),
}


def doh_endpoints(source: pd.Series,
                  destination: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Resolver and client of every flow, whatever its direction.

    The tables record a flow from either endpoint.  The resolver is the
    public address of the pair and the client the private one; a
    well-known resolver address is replaced by the name of its operator,
    any other public address is kept as it is, and a pair without
    exactly one private address gets the resolver ``other``.
    """
    names = {address: name for name, addresses in DOH_RESOLVERS.items()
             for address in addresses}

    def is_private(address: object) -> bool:
        try:
            return ipaddress.ip_address(str(address).strip()).is_private
        except ValueError:
            return False

    values = pd.unique(pd.concat([source, destination]).astype(str))
    private = {value: is_private(value) for value in values}
    left, right = source.astype(str), destination.astype(str)
    left_private = left.map(private).to_numpy(dtype=bool)
    right_private = right.map(private).to_numpy(dtype=bool)
    one = left_private != right_private
    public = pd.Series(np.where(left_private, right, left),
                       index=source.index)
    resolver = public.map(lambda address: names.get(address, address))
    client = pd.Series(np.where(left_private, left, right),
                       index=source.index)
    return resolver.where(one, "other"), client.where(one, "other")


def plan_doh(frame: pd.DataFrame, args: argparse.Namespace) -> Plan:
    """Resolve the roles of CIRA-CIC-DoHBrw-2020 (layer 2).

    Checked against the column inventory of the released CSV folder (not
    against the complete tables).  The flow tables written by DoHLyzer
    have 35 columns: ``SourceIP``, ``DestinationIP``, ``SourcePort``,
    ``DestinationPort``, ``TimeStamp``, 29 statistics of sizes, packet
    lengths, packet times and response times, and ``Label``.  Layer 2
    separates benign DoH (``l2-benign.csv``, ``Label`` = Benign) from
    DoH tunnels (``l2-malicious.csv``, ``Label`` = Malicious); layer 1
    (DoH against other HTTPS) is not an intrusion-detection task and is
    left out, as are the per-capture browser tables, which have a
    boolean ``DoH`` column instead of ``Label``.

    Facts that shape the preset: the two classes were captured in
    different months and from different client hosts, so the timestamp
    and the client address reproduce the label and no capture day holds
    both classes; a flow is recorded from either endpoint, so source and
    destination are not client and resolver; the tunnels are the
    majority class.  All address, port and time columns are shortcut
    candidates.

    The capture scenario that layer 2 exposes is the public resolver.
    ``--stratify-cols resolver`` cuts the blocks inside every resolver,
    and ``--holdout-strata Google`` (for example) then keeps every flow
    of that resolver out of the benchmark.
    """
    notes: list[str] = []
    label_col = find_column(frame, LABEL, args.label_col)
    if label_col is None:
        raise SystemExit(
            "doh: no 'Label' column found. The per-capture browser tables "
            "have a boolean 'DoH' column and no malicious flows; pass the "
            "layer-2 tables (l2-benign.csv and l2-malicious.csv) or "
            "--label-col.")
    label, dropped = binarise(
        frame[label_col], args.benign_values or ["benign", "nondoh"],
        args.drop_label_values or [])
    frame = frame[~dropped].reset_index(drop=True)
    label = label[~dropped]
    family_col = find_column(frame, ("tool", "attack_type", "category"),
                             args.family_col) or label_col
    family = frame[family_col].astype(str)
    time_col = find_column(frame, TIME)
    seconds = to_epoch_seconds(frame[time_col]) if time_col else None
    attack_concentration(frame, label, seconds, notes)
    shortcuts = args.shortcut_cols or identifier_columns(frame)
    reserved = {label_col, family_col, "source_file", *shortcuts,
                *(args.drop_cols or [])}
    behaviour = numeric_features(frame, reserved)

    src, dst = find_column(frame, IP_SRC), find_column(frame, IP_DST)
    resolver = None
    if src and dst:
        resolver, client = doh_endpoints(frame[src], frame[dst])
        classes = pd.Series(np.where(label == 1, "attack", "benign"),
                            index=frame.index)
        counts = pd.crosstab(resolver, classes).reindex(
            columns=["benign", "attack"], fill_value=0)
        notes.append("Flows by resolver (benign / attack): " + "; ".join(
            f"{name} {row['benign']} / {row['attack']}"
            for name, row in counts.iterrows()) + ".")
        clients = {name: set(client[classes == name]) - {"other"}
                   for name in ("benign", "attack")}
        shared = clients["benign"] & clients["attack"]
        # Disjoint, non-empty sets of clients: a lookup of the private
        # endpoint is then a perfect classifier of this release.
        disjoint = bool(clients["benign"] and clients["attack"]
                        and not shared)
        notes.append(
            f"Client addresses: {len(clients['benign'])} benign, "
            f"{len(clients['attack'])} attack, {len(shared)} in both"
            + (": the client address alone reproduces the label."
               if disjoint else "."))
    if seconds is not None:
        spans = {}
        for name, value in (("benign", 0), ("attack", 1)):
            times = seconds[(label == value) & np.isfinite(seconds)]
            if times.size:
                spans[name] = (float(times.min()), float(times.max()))
        if len(spans) == 2:
            text = "; ".join(
                f"{name} {pd.to_datetime(low, unit='s'):%Y-%m-%d} to "
                f"{pd.to_datetime(high, unit='s'):%Y-%m-%d}"
                for name, (low, high) in spans.items())
            apart = (spans["benign"][1] < spans["attack"][0]
                     or spans["attack"][1] < spans["benign"][0])
            notes.append("Capture period: " + text + (
                ". The periods do not overlap: the timestamp alone "
                "reproduces the label." if apart else "."))

    strata = None
    if args.stratify_cols:
        if [normalise(c) for c in args.stratify_cols] == ["resolver"]:
            if resolver is None:
                raise SystemExit("doh: no address columns to derive the "
                                 "resolver from.")
            strata = resolver
        else:
            strata = join_columns(frame, args.stratify_cols)
    unit, stratum, order = units_from_time(frame, seconds, label, family,
                                           args, notes, strata)
    group = session_groups(frame, behaviour, unit, seconds, args, notes)
    return Plan("doh", frame, label, unit, stratum, order, group, family,
                behaviour, shortcuts, notes, scenario=resolver,
                scenario_name="resolver")


def plan_hikari(frame: pd.DataFrame, args: argparse.Namespace) -> Plan:
    """Resolve the roles of HIKARI-2021.

    Checked against the column inventory of the released
    ``ALLFLOWMETER_HIKARI2021.csv`` (not against the complete table): 88
    columns, namely a running index (``Unnamed: 0.1``), an index that
    restarts inside the file (``Unnamed: 0``), the connection ``uid``,
    ``originh``, ``originp``, ``responh``, ``responp``, 79 flow
    statistics, ``traffic_category`` (Benign, Background and the attack
    categories) and ``Label`` (0/1; Background is benign).

    Facts that shape the preset: there is no timestamp and the file is
    a sequence of blocks, one per traffic category, so capture units
    are blocks of consecutive rows of a category (an ordered hold-out
    only as far as the file keeps the capture order); attacks run
    between a few attacker and victim hosts, so a session defined as a
    host pair is a whole campaign and there may be few of them (read
    the session-concentration warning; ``--group-rows`` cuts the flows
    of a pair into shorter runs); attacks are a small minority, so
    ``--sample-fraction`` is the way to a smaller benchmark, because
    ``--cap-per-family`` would thin the benign families only.

    The capture scenario the release exposes is the attack category:
    ``--holdout-strata probing`` (for example) keeps every flow of that
    category out of the benchmark and adds the last benign blocks to
    the external file.
    """
    notes: list[str] = []
    label_col = find_column(frame, LABEL, args.label_col)
    if label_col is None:
        raise SystemExit("hikari: no label column found; pass --label-col.")
    label, dropped = binarise(
        frame[label_col], args.benign_values
        or ["benign", "background", "normal"], args.drop_label_values or [])
    frame = frame[~dropped].reset_index(drop=True)
    label = label[~dropped]
    family_col = find_column(frame, ("traffic_category", "category"),
                             args.family_col) or label_col
    family = frame[family_col].astype(str)
    time_col = find_column(frame, TIME)
    seconds = to_epoch_seconds(frame[time_col]) if time_col else None
    attack_concentration(frame, label, seconds, notes)
    pairs_by_family(frame, family, notes)
    shortcuts = args.shortcut_cols or identifier_columns(frame)
    reserved = {label_col, family_col, "source_file", *shortcuts,
                *find_columns(frame, ("uid", "Unnamed: 0", "Unnamed: 0.1",
                                      "index", "traffic_category")),
                *(args.drop_cols or [])}
    behaviour = numeric_features(frame, reserved)
    unit, stratum, order = units_from_time(frame, seconds, label, family,
                                           args, notes)
    group = session_groups(frame, behaviour, unit, seconds, args, notes)
    return Plan("hikari", frame, label, unit, stratum, order, group,
                family, behaviour, shortcuts, notes)


# ==========================================================================
# 4. TQH-C2
# ==========================================================================


def plan_tqhc2(frame: pd.DataFrame, args: argparse.Namespace) -> Plan:
    """Resolve the roles of the TQH-C2 feature tables.

    Checked on the released tables (27 columns, one Parquet file per
    cell).  ``label_raw`` holds the topology label and ``y`` marks
    ``malicious_c2``.  The release's own README lists the shortcuts:
    labels are derived from IP addresses (the C2 host is one internal
    address, benign destinations are external), and the destination
    port and the connection-history flags separate the classes too.
    Inside a testbed the classes are also nearly separable by duration
    and size alone, with testbed-specific constants; the informative
    test is therefore a testbed the model has not seen
    (``--holdout-strata``).

    Roles: label = ``malicious_c2`` against ``benign`` and
    ``benign_external`` (``malicious_recon`` is malicious but not C2 and
    is dropped); capture unit = session = cell (``capture_id``); strata
    = testbed (``profile``); shortcut candidates = time, addresses,
    ports, JA4 fingerprints and the history string.
    """
    notes: list[str] = []
    raw = find_column(frame, ("label_raw",))
    label_col = find_column(frame, ("label_raw", *LABEL), args.label_col)
    if label_col is None:
        raise SystemExit("tqhc2: no label column found; run 'inspect' and "
                         "pass --label-col.")
    drop_values = args.drop_label_values
    if drop_values is None:
        drop_values = ["malicious_recon"] if label_col == raw else []
    label, dropped = binarise(
        frame[label_col], args.benign_values
        or ["benign", "benign_external", "background", "normal", "false"],
        drop_values)
    if dropped.any():
        notes.append(f"{int(dropped.sum())} rows with label in "
                     f"{drop_values} were dropped (malicious, but not the "
                     "C2 class).")
    frame = frame[~dropped].reset_index(drop=True)
    label = label[~dropped]

    testbed = find_column(frame, ("profile", "testbed", "framework"))
    cell = find_column(frame, ("capture_id", "cell", "cell_id", "run_id"))
    unit_cols = list(args.unit_cols or ([cell] if cell else ["source_file"]))
    if not args.unit_cols and not cell:
        notes.append("WARNING: no cell column found; capture unit = "
                     "source file. Confirm that one file is one cell.")
    unit = join_columns(frame, unit_cols)
    if args.stratify_cols:
        stratum = join_columns(frame, args.stratify_cols)
    elif testbed:
        stratum = frame[testbed].astype(str)
    else:
        stratum = frame["source_file"].astype(str).str.split("/").str[0]
        notes.append("WARNING: no testbed column found; units are "
                     "stratified by the top-level folder of each file.")

    time_col = find_column(frame, TIME)
    seconds = to_epoch_seconds(frame[time_col]) if time_col else None
    attack_concentration(frame, label, seconds, notes)
    shortcuts = args.shortcut_cols or (
        identifier_columns(frame) + find_columns(
            frame, ("ja4", "ja4s", "ja4h", "history", "service")))
    family_col = find_column(frame, ("label_raw", "technique"),
                             args.family_col) or label_col
    metadata = find_columns(frame, (
        "uid", "community_id", "profile", "testbed", "encryption_profile",
        "interval_s", "beacon_interval", "jitter_pct", "jitter",
        "capture_id", "cell", "label_raw", "y", "label", "technique",
        "tactic"))
    reserved = {label_col, family_col, "source_file", *unit_cols,
                *shortcuts, *metadata, *(args.drop_cols or [])}
    text_columns = [c for c in frame.columns
                    if c not in reserved and not is_numeric_column(frame[c])]
    frame, encoded = one_hot_small(frame, text_columns, args.one_hot_max)
    if encoded:
        notes.append("One-hot encoded behavioural text columns: "
                     + ", ".join(encoded))
    behaviour = numeric_features(frame, reserved)
    if args.group_by in ("auto", "unit"):
        group = unit
        notes.append("session_id = cell: the session split keeps every "
                     "cell on one side.")
    else:
        group = session_groups(frame, behaviour, unit, seconds, args, notes)
        if args.group_by == "host-window":
            group = unit + "|" + group
    order = (pd.Series(seconds, index=frame.index).groupby(unit).transform(
        "min").to_numpy() if seconds is not None
        else np.full(len(frame), np.nan))
    return Plan("tqhc2", frame, label, unit, stratum, order, group,
                frame[family_col].astype(str), behaviour, shortcuts, notes)


# ==========================================================================
# 5. CIC-PQC_OAV v1
# ==========================================================================

PQC_BEHAVIOUR = (
    "e2c_total_bytes", "e4_entropy_h", "e5_entropy_c", "e6_time_char",
    "e6b_flow_duration_ms", "e2_client_size", "e2_client_record_len",
    "e2_server_record_len",
)


def strip_capture_suffix(series: pd.Series) -> pd.Series:
    """Normalise a session id: trim it and drop a .pcap/.pcapng suffix."""
    return (series.astype(str).str.strip()
            .str.replace(r"\.(pcapng|pcap)$", "", regex=True))


def load_pqc(
    files: Sequence[tuple[Path, Path]], args: argparse.Namespace
) -> tuple[pd.DataFrame, list[str], list[tuple[Path, Path]]]:
    """Find the feature table and the manifest by content and join them.

    Returns:
        The joined table, notes, and the files that were actually used
        (other files of the release, such as the raw sessions, are not
        read and therefore not listed as inputs).
    """
    notes: list[str] = []
    features = manifest = None
    used: list[tuple[Path, Path]] = []
    for path, root in files:
        if path.suffix.lower() != ".csv":
            continue
        table = read_table(path, args.nrows)
        names = {normalise(c) for c in table.columns}
        measured = sum(bool(re.match(r"e\d", c)) for c in table.columns)
        if measured >= 3 and "label" in names:
            features = table
            used.append((path, root))
        elif any("scenario" in name for name in names):
            manifest = table
            used.append((path, root))
    if features is None:
        raise SystemExit("pqc: no table with e<N>_* columns and a 'label' "
                         "column was found (expected "
                         "ml_features_and_labels.csv).")
    if manifest is None:
        notes.append("WARNING: no scenario manifest found; scenario "
                     "columns of the feature table are used if present.")
        return features, notes, used
    keys = ("ID", "id", "session_id", "session", "sid", "pcap", "file")
    left = find_column(features, keys, args.join_on)
    right = find_column(manifest, keys, args.join_on)
    if left is None or right is None:
        raise SystemExit("pqc: no common session key between the feature "
                         "table and the manifest; pass --join-on.")
    features["_key"] = strip_capture_suffix(features[left])
    manifest["_key"] = strip_capture_suffix(manifest[right])
    if features["_key"].duplicated().any() or (
            manifest["_key"].duplicated().any()):
        raise SystemExit("pqc: the session key is not unique; the join "
                         "would not be one-to-one.")
    added = [c for c in manifest.columns if c not in features.columns]
    merged = features.merge(manifest[["_key", *added]], on="_key",
                            how="left", validate="one_to_one")
    unmatched = int(merged[added[0]].isna().sum()) if added else 0
    notes.append(f"Joined {len(features)} feature rows with the manifest "
                 f"on {left!r}/{right!r} (capture suffix removed); "
                 f"{unmatched} rows without a manifest entry.")
    return merged, notes, used


def plan_pqc(frame: pd.DataFrame, args: argparse.Namespace,
             notes: list[str]) -> Plan:
    """Resolve the roles of CIC-PQC_OAV v1.

    Documented facts this preset relies on: ``label`` is 1 for anomalous
    sessions; the 21 scenarios are label-pure (10 normal crypto
    configurations, 11 anomaly scenarios); eight columns are handshake
    measurements (sizes, entropies, timings) and the other ``e*``
    columns are outcome, protocol and algorithm-suite flags, some of
    which restate the label or the crypto configuration; the release
    contains exact duplicate feature vectors, some of which straddle its
    own ``split`` column.  The manifest numbers the sessions of a
    scenario (``run_idx``; the session id is ``<scenario>_run<N>``).
    Hence: behaviour = the eight measurements, shortcut candidates = the
    flags, session = fingerprint of the behaviour vector, capture unit =
    block of consecutive runs of a scenario, external file = the last
    blocks.  That is an ordered hold-out of the same campaign, not an
    independent capture; ``--holdout-strata`` gives the shift test.
    """
    label_col = find_column(frame, LABEL, args.label_col)
    if label_col is None:
        raise SystemExit("pqc: no label column found; pass --label-col.")
    label, dropped = binarise(frame[label_col],
                              args.benign_values or ["normal", "benign"],
                              args.drop_label_values or [])
    frame = frame[~dropped].reset_index(drop=True)
    label = label[~dropped]

    scenario_col = find_column(frame, ("scenario_id", "scenario",
                                       "scenario_name"), args.family_col)
    run_col = find_column(frame, ("run_idx", "run_index", "run", "run_id",
                                  "run_no", "run_number"))
    if scenario_col is None:
        raise SystemExit("pqc: no scenario column found; pass --family-col "
                         "or provide scenario_manifest.csv.")
    scenario = frame[scenario_col].astype(str).str.strip()
    run = None
    if run_col:
        run = frame[run_col].astype(str)
    elif scenario.str.contains(r"_run\d+$", regex=True).any():
        run = scenario.str.extract(r"_run(\d+)$")[0].fillna("0")
        scenario = scenario.str.replace(r"_run\d+$", "", regex=True)
        notes.append("Run index parsed from the '_run<N>' suffix of the "
                     "scenario name.")

    if args.behaviour_regex:
        pattern = re.compile(args.behaviour_regex)
        behaviour = [c for c in frame.columns if pattern.search(c)
                     and is_numeric_column(frame[c])]
    else:
        behaviour = find_columns(frame, PQC_BEHAVIOUR)
    if not behaviour:
        raise SystemExit("pqc: none of the documented behaviour columns "
                         "was found; pass --behaviour-regex.")
    flags = [c for c in frame.columns
             if re.match(r"e\d", c) and c not in behaviour]
    frame, encoded = one_hot_small(
        frame, [c for c in flags if not is_numeric_column(frame[c])],
        args.one_hot_max)
    shortcuts = args.shortcut_cols or [
        d for c in flags
        for d in encoded.get(c, [c] if is_numeric_column(frame[c]) else [])
    ]
    notes.append("Shortcut candidates = outcome/protocol/algorithm flags "
                 "(not network identifiers, which this release lacks).")

    order = np.full(len(frame), np.nan)
    if run is not None:
        order = pd.to_numeric(run, errors="coerce").to_numpy(dtype=float)
    describe_metadata(frame, label,
                      {*behaviour, *flags, *shortcuts, label_col})
    if args.unit_cols:
        unit = join_columns(frame, args.unit_cols)
    elif run is not None:
        number = pd.Series(order, index=frame.index)
        runs_per_scenario = number.groupby(scenario).nunique()
        if runs_per_scenario.max() > 2 * args.blocks:
            # One run is one session (the released layout).  Runs are cut
            # into consecutive blocks, in run order, inside every scenario.
            block = ordered_blocks(number.to_numpy(), scenario, args.blocks)
            unit = scenario + "|block" + block.map("{:02d}".format)
            order = block.to_numpy(dtype=float)
            notes.append(
                f"Capture unit = block of consecutive runs "
                f"({args.blocks} per scenario, ordered by "
                f"'{run_col or 'run suffix'}'); the external file holds "
                "the LAST runs of every scenario. This is an ordered "
                "hold-out of the same capture campaign: it follows time "
                "only if the run order is the capture order, and it is "
                "not an independent capture.")
        else:
            unit = scenario + "|run" + run
    else:
        # No run identifier: hold out duplicate groups inside a scenario.
        prints = pd.Series(fingerprint_rows(frame, behaviour))
        bucket = prints.map(lambda p: int(p[3:11], 16) % 50).astype(str)
        unit = scenario + "|part" + bucket
        notes.append("WARNING: no run identifier; capture unit = "
                     "duplicate-safe random part of a scenario. The "
                     "external file is NOT an independent capture.")
    if args.group_by == "unit":
        group = unit
    elif args.group_by == "column":
        group = join_columns(frame, args.group_cols)
    else:
        group = pd.Series(fingerprint_rows(frame, behaviour))
        notes.append("session_id = fingerprint of the behaviour vector "
                     "(rounded to 3 decimals): duplicates stay together.")
    stratum = (join_columns(frame, args.stratify_cols)
               if args.stratify_cols else scenario)
    return Plan("pqc", frame, label, unit, stratum, order, group,
                scenario, behaviour, shortcuts, notes)


# ==========================================================================
# 6. Inspection and command line
# ==========================================================================


def inspect(files: Sequence[tuple[Path, Path]],
            nrows: int | None) -> None:
    """Print what is needed to check a preset against the real files."""
    for path, _ in files:
        frame = read_table(path, nrows)
        # Nested cells (lists, dicts) are compared through their text.
        for column in frame.columns:
            if frame[column].map(
                    lambda v: isinstance(v, (list, dict, np.ndarray))).any():
                frame[column] = frame[column].astype(str)
        print(f"\n=== {path} | {len(frame)} rows x {frame.shape[1]} "
              f"columns | {path.stat().st_size / 1e6:.1f} MB ===")
        rows = []
        for column in frame.columns:
            series = frame[column]
            distinct = series.nunique(dropna=True)
            sample = ", ".join(map(str, series.dropna().unique()[:3]))
            rows.append({
                "column": column, "dtype": str(series.dtype),
                "numeric": is_numeric_column(series),
                "missing": f"{series.isna().mean():.1%}",
                "distinct": distinct, "examples": sample[:48],
            })
        print(pd.DataFrame(rows).to_string(index=False, max_rows=500))
        for column in frame.columns:
            few = frame[column].nunique(dropna=True) <= 25
            named = re.search(
                r"label|class|attack|scenario|testbed|jitter|interval|"
                r"split|protocol|profile|taxonomy|subtype|run", column,
                re.IGNORECASE)
            if few and named:
                counts = frame[column].astype(str).value_counts()
                print(f"\nvalues of {column!r}:")
                print(counts.to_string())
        numeric = [c for c in frame.columns if is_numeric_column(frame[c])]
        if numeric:
            duplicates = pd.Series(fingerprint_rows(frame, numeric))
            repeated = duplicates.duplicated(keep=False).sum()
            print(f"\nrows whose numeric vector occurs more than once: "
                  f"{int(repeated)} ({repeated / len(frame):.1%})")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Define and parse the command-line options."""
    parser = argparse.ArgumentParser(
        description="Prepare CIC-PQC_OAV v1, TQH-C2, "
        "BCCC-UDP-QUIC-IDS-2025, CIRA-CIC-DoHBrw-2020 (layer 2) or "
        "HIKARI-2021 for https_ids_leakage_experiment.py.")
    parser.add_argument("preset", choices=["inspect", "bccc", "tqhc2",
                                           "pqc", "doh", "hikari"])
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="files or directories of the release")
    parser.add_argument("--out-dir", type=Path, default=Path("prepared"))
    parser.add_argument("--name",
                        help="prefix of the output files and of the "
                        "results folder (default: the preset name); it "
                        "lets one release yield several benchmarks, e.g. "
                        "bccc_udp and bccc_quic, or pqc and pqc_shift")
    parser.add_argument("--nrows", type=int,
                        help="read only the first rows of each table")
    roles = parser.add_argument_group("roles (override the preset)")
    roles.add_argument("--label-col")
    roles.add_argument("--benign-values", nargs="+")
    roles.add_argument("--drop-label-values", nargs="*",
                       help="labels whose rows are removed "
                       "(bccc default: suspicious)")
    roles.add_argument("--family-col",
                       help="attack family / scenario column (metadata)")
    roles.add_argument("--unit-cols", nargs="+",
                       help="columns that define the capture unit")
    roles.add_argument("--stratify-cols", nargs="+",
                       help="units are held out inside each stratum")
    roles.add_argument("--group-by", default="auto",
                       choices=["auto", "unit", "host-window",
                                "fingerprint", "column"],
                       help="definition of session_id")
    roles.add_argument("--group-cols", nargs="+", default=[],
                       help="columns for --group-by column")
    roles.add_argument("--group-window", type=float, default=None,
                       help="seconds, for --group-by host-window "
                       "(default 300; 30 for bccc, whose attacks are one "
                       "short flood between two hosts)")
    roles.add_argument("--group-rows", type=int, default=0,
                       help="for tables without timestamps: cut the flows "
                       "of a host pair into sessions of this many "
                       "consecutive rows (0 = one session per host pair)")
    roles.add_argument("--blocks", "--run-blocks", type=int, default=10,
                       help="number of consecutive blocks into which the "
                       "rows of a scenario or traffic family are cut when "
                       "no capture unit can be held out; the last blocks "
                       "form the external file")
    roles.add_argument("--utc-offset-hours", type=float, default=0.0,
                       help="bccc: hours added to the timestamps before "
                       "cutting calendar days, so that a capture session "
                       "that crosses midnight is not split in two units")
    roles.add_argument("--shortcut-cols", nargs="+",
                       help="replace the preset's shortcut candidates")
    roles.add_argument("--drop-cols", nargs="+",
                       help="extra columns to leave out of the output")
    roles.add_argument("--behaviour-regex",
                       help="pqc: regular expression selecting the "
                       "behavioural columns")
    roles.add_argument("--join-on", help="pqc: session key of both tables")
    rows = parser.add_argument_group("rows")
    rows.add_argument("--filter", nargs="+", default=[],
                      metavar="COLUMN=VALUE",
                      help="keep only matching rows (e.g. protocol=QUIC)")
    rows.add_argument("--allow-mixed", action="store_true",
                      help="bccc: merge input files that have different "
                      "columns instead of refusing")
    rows.add_argument("--cap-per-family", type=int, default=0,
                      help="randomly thin every family to this many rows "
                      "(changes the class ratio)")
    rows.add_argument("--sample-fraction", type=float, default=1.0,
                      help="keep this random share of every family "
                      "(preserves the family mix and the class ratio)")
    rows.add_argument("--one-hot-max", type=int, default=12,
                      help="largest vocabulary that is one-hot encoded")
    rows.add_argument("--seed", type=int, default=2026)
    held = parser.add_argument_group("external file")
    held.add_argument("--external-fraction", type=float, default=0.2,
                      help="share of capture units held out per stratum")
    held.add_argument("--external-units", nargs="+", default=[],
                      help="capture units to hold out (overrides the "
                      "fraction)")
    held.add_argument("--holdout-strata", nargs="+", default=[],
                      help="strata whose units are all external, e.g. a "
                      "TQH-C2 testbed or CIC-PQC_OAV scenarios; * and ? "
                      "are wildcards, as in 'net_*' (replaces the "
                      "fraction)")
    held.add_argument("--holdout-complement", action="store_true",
                      help="with --holdout-strata, when the held-out "
                      "strata contain one class only (unseen attack "
                      "categories): add the last units of every stratum "
                      "that holds only the other class")
    held.add_argument("--external-twins", choices=["keep", "drop"],
                      help="external rows whose behaviour vector also "
                      "occurs in the benchmark: keep them (default; the "
                      "count is reported) or drop them")
    args = parser.parse_args(argv)
    args.options = role_options(sys.argv[1:] if argv is None else argv)
    if not 0.0 < args.external_fraction < 1.0:
        parser.error("--external-fraction must be in (0, 1).")
    if not 0.0 < args.sample_fraction <= 1.0:
        parser.error("--sample-fraction must be in (0, 1].")
    if args.group_rows < 0:
        parser.error("--group-rows must not be negative.")
    if args.group_rows and (args.preset in ("tqhc2", "pqc")
                            or args.group_by not in ("auto", "host-window")):
        parser.error("--group-rows cuts host-pair sessions; it does not "
                     "apply to this preset or --group-by.")
    if args.holdout_complement and not args.holdout_strata:
        parser.error("--holdout-complement needs --holdout-strata.")
    if args.stratify_cols and args.preset in ("bccc", "hikari"):
        parser.error("--stratify-cols is not used by this preset: its "
                     "strata are the traffic families.")
    if args.group_by == "column" and not args.group_cols:
        parser.error("--group-by column needs --group-cols.")
    if args.name and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.name):
        parser.error("--name must start with a letter and contain only "
                     "letters, digits and underscores.")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Run one sub-command."""
    args = parse_args(argv)
    try:
        run(args)
    except (ValueError, FileNotFoundError) as error:
        # Unresolved roles and missing inputs are user-facing messages.
        raise SystemExit(f"{args.preset}: {error}") from error


def run(args: argparse.Namespace) -> None:
    """Load the release, resolve its roles and write the prepared files."""
    if args.group_window is None:
        args.group_window = 30.0 if args.preset == "bccc" else 300.0
    files = discover(args.input)
    if args.preset == "inspect":
        inspect(files, args.nrows)
        return
    if args.preset == "doh":
        # Layer 2 (benign DoH against DoH tunnels) is the detection task.
        layer2 = [pair for pair in files
                  if pair[0].name.lower().startswith("l2")]
        files = layer2 or files
    if args.preset == "tqhc2":
        # The release also ships label and capture tables; the flows to
        # classify are the Parquet tables of its feature folders.
        tables = [pair for pair in files
                  if "feature" in str(pair[0]).lower()
                  and pair[0].suffix.lower() in (".parquet", ".pq")]
        if tables and len(tables) < len(files):
            print(f"NOTE: {len(files) - len(tables)} file(s) outside the "
                  "feature folders were ignored.")
            files = tables
    # Among the files the preset reads, a second copy counts once.
    files = unique_files(files)
    print(f"Reading {len(files)} file(s) ...", file=sys.stderr)
    if args.preset == "pqc":
        frame, notes, files = load_pqc(files, args)
        plan = plan_pqc(apply_filters(frame, args.filter), args, notes)
    else:
        frame, layouts = load_tables(files, args.nrows, args.filter)
        if frame.empty:
            raise SystemExit("No rows left after --filter.")
        shared = frozenset.intersection(*layouts.values())
        mixed = [f"  {source}: {len(columns)} columns, "
                 f"{len(columns - shared)} not in every file"
                 for source, columns in layouts.items()]
        differ = len(set(layouts.values())) > 1
        if args.preset == "bccc" and differ and not args.allow_mixed:
            raise SystemExit(
                "bccc: the input files have different columns:\n"
                + "\n".join(mixed) + "\nThe release has one table per "
                "extractor (UDP and QUIC) with different features. "
                "Prepare each one as its own benchmark, for example\n"
                "  prepare_datasets.py bccc --name bccc_udp --input "
                "<udp csv> ...\n  prepare_datasets.py bccc --name "
                "bccc_quic --input <quic csv> ...\nor pass --allow-mixed "
                "to merge them (the features of the other extractor "
                "become missing values, which reveals the protocol).")
        if args.preset == "tqhc2" and "uid" in frame.columns:
            # The release repeats every cell in one table per testbed.
            before = len(frame)
            frame = frame.drop_duplicates(
                [c for c in ("capture_id", "uid") if c in frame.columns]
            ).reset_index(drop=True)
            repeated = before - len(frame)
        else:
            repeated = 0
        plan = {"bccc": plan_bccc, "tqhc2": plan_tqhc2, "doh": plan_doh,
                "hikari": plan_hikari}[args.preset](frame, args)
        if repeated:
            plan.notes.append(f"{repeated} repeated flows (same capture "
                              "and uid in more than one file) were read "
                              "once.")
        if differ:
            plan.notes.append("The input files do not all have the same "
                              "columns; a column missing from a file is "
                              "empty for its rows:\n" + "\n".join(mixed))
    finalise(plan, args, files)


if __name__ == "__main__":
    main()
