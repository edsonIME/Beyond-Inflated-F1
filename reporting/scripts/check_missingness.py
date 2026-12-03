#!/usr/bin/env python3
"""Check whether missing feature values, by themselves, reveal the label.

In the QUIC table of BCCC-UDP-QUIC-IDS-2025 about 41% of the behavioural
cells are undefined, and the adapter warns that three features almost
reproduce the label.  Both observations raise the same question: does a
model that reads the behavioural block see traffic behaviour, or does it
see which measurements exist for a flow?  Median imputation does not remove
that information: a feature that is undefined for one class becomes a
constant for that class.

This script answers the question from the prepared file alone (no model is
trained).  It prints:

1. the share of missing behavioural cells per class and per traffic family;
2. how well the NUMBER of missing cells of a row ranks the classes (AUROC;
   0.5 means that it carries no information, 0 or 1 that it separates them),
   and how many rows of each class have a missing cell at all;
3. how well the PATTERN of missing cells predicts the label (accuracy of
   "predict the majority class of the pattern", against the base rate), and
   how many rows of each class have a pattern that the other class lacks;
4. the features that are missing for one class and present for the other;
5. the features whose defined values almost reproduce the label (the
   adapter's label-proxy warning), with their missing share per class;
6. with ``--features``: for each named feature, on how many rows of each
   class and family it is defined, its values there and its correlation
   with the label, whether or not it exceeds the threshold.  The rows of
   each class are also split into those with and without a missing cell,
   which shows whether rows that lack measurements differ in the
   measurements they have.

With several files and ``--features``, the named features are also reported
for all files together.  With ``--raw-csv`` the adapter's own label-proxy
check is repeated on the table from which the files were prepared: the
adapter runs that check BEFORE it caps the traffic families, on a random
sample of 200,000 rows, so its warning describes other rows than the
prepared files hold.

``--out`` writes everything that is printed as one long table (file,
section, item, group, value, text), which the table generator of the paper
reads.  ``--from-text`` turns the printed report of an earlier run, made
before ``--out`` existed, into the same table (sections 1 to 5, with the
precision of the print); the record says that it was transcribed.

A cell is missing if it is empty, not a number or not finite, which is the
rule of the experiment's loader.

Example:
    python post_v302/check_missingness.py \\
        --csv prepared/bccc_quic_benchmark.csv prepared/bccc_quic_external.csv \\
        --schema prepared/bccc_quic_schema.json \\
        --summary results/bccc_quic/logreg/summary.json \\
        --features PacketsCount IdleEpisodeStd IdleEpisodeCoV \\
                   IdleEpisodeVariance \\
        --raw-csv datasets/BCCC-UDP-QUIC-IDS-2025/CSVs/quic_multiclass.csv \\
        --out post_v302/out/bccc_quic_missingness.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

# The adapter's label-proxy check (prepare_datasets.py, label_proxies): a
# random sample of this many rows, drawn with this seed.
ADAPTER_SAMPLE_ROWS = 200_000
ADAPTER_SAMPLE_SEED = 0
RECORD_COLUMNS = ("file", "section", "item", "group", "value", "text")
Record = list[dict[str, object]]


def note(record: Record, file: str, section: str, item: str, group: str,
         value: float | None = None, text: str = "") -> None:
    """Append one line to the machine-readable record."""
    record.append({"file": file, "section": section, "item": item,
                   "group": group, "text": text,
                   "value": "" if value is None else repr(float(value))})


def sha256_of_file(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def behavioural_columns(frame: pd.DataFrame, schema: dict,
                        summary: dict | None) -> list[str]:
    """Names of the behavioural features, as the experiment used them.

    With ``--summary`` the list recorded by the experiment is taken; without
    it, every column that the schema does not assign another role.
    """
    if summary is not None:
        return list(summary["dataset"]["behavior_features"])
    other = {schema.get("label_col"), schema.get("session_col"),
             *schema.get("shortcut_cols", []), *schema.get("drop_cols", [])}
    return [name for name in frame.columns if name not in other]


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Area under the ROC curve of ``score`` for the positive class.

    Computed from average ranks (ties share their rank), which is the
    Mann-Whitney statistic divided by the number of pairs.
    """
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def pattern_accuracy(missing: np.ndarray, labels: np.ndarray
                     ) -> tuple[int, float, float, int, int]:
    """Number of missingness patterns and how well they predict the label.

    Returns the number of distinct patterns, the accuracy of predicting
    the majority class of each pattern (measured on the same rows, hence
    an upper bound), the share of rows whose pattern occurs in one class
    only, and the number of attack rows and of benign rows with such a
    pattern.
    """
    keys = pd.Series([row.tobytes() for row in np.packbits(missing, axis=1)])
    table = pd.DataFrame({"pattern": keys, "label": labels})
    counts = table.groupby("pattern")["label"].agg(["sum", "count"])
    majority = np.maximum(counts["sum"], counts["count"] - counts["sum"])
    only_attack = counts["sum"] == counts["count"]
    only_benign = counts["sum"] == 0
    return (int(len(counts)), float(majority.sum() / len(table)),
            float(counts.loc[only_attack | only_benign, "count"].sum()
                  / len(table)),
            int(counts.loc[only_attack, "count"].sum()),
            int(counts.loc[only_benign, "count"].sum()))


def by_size(families: np.ndarray) -> list[str]:
    """Traffic families, the largest first; equal sizes in name order."""
    names, counts = np.unique(families, return_counts=True)
    return [str(name) for _, name in sorted(zip(-counts, names))]


def normalise(value: object) -> str:
    """Lower-case a value and keep only letters and digits (the adapter's
    rule for comparing labels)."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def is_attack(frame: pd.DataFrame, label_col: str,
              benign: set[str]) -> np.ndarray:
    """Boolean attack label of every row of a prepared file."""
    return (~frame[label_col].astype(str).str.strip().str.lower()
            .isin(benign)).to_numpy()


def correlation(column: np.ndarray, labels: np.ndarray) -> tuple[float, str]:
    """Pearson correlation of defined values with the label.

    Returns the coefficient and, when it cannot be computed, the reason.
    """
    if column.size < 2:
        return float("nan"), "fewer than two rows with a value"
    if np.unique(labels).size < 2:
        return float("nan"), "values exist in one class only"
    if np.std(column) == 0:
        return float("nan"), "the value is the same on every row"
    return float(np.corrcoef(column, labels.astype(float))[0, 1]), ""


def report(frame: pd.DataFrame, features: Sequence[str], label_col: str,
           benign: set[str], family_col: str | None, proxy: float,
           gap: float, record: Record, file: str) -> None:
    """Print the five diagnostics for one prepared file."""
    values = frame[list(features)].apply(
        pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    missing = ~np.isfinite(values)
    labels = is_attack(frame, label_col, benign)
    n_rows, n_features = missing.shape
    print(f"{n_rows:,} rows, {n_features} behavioural features, attack "
          f"share {100 * labels.mean():.2f}%")
    note(record, file, "rows", "rows", "all", n_rows)
    note(record, file, "rows", "features", "all", n_features)
    note(record, file, "rows", "attack_share", "all", labels.mean())

    # 1. Share of missing cells per class and per family.
    print("\n1. Missing behavioural cells")
    print(f"   all rows {100 * missing.mean():6.2f}%   benign "
          f"{100 * missing[~labels].mean():6.2f}%   attack "
          f"{100 * missing[labels].mean():6.2f}%")
    note(record, file, "cells", "missing_share", "all", missing.mean())
    note(record, file, "cells", "missing_share", "benign",
         missing[~labels].mean())
    note(record, file, "cells", "missing_share", "attack",
         missing[labels].mean())
    if family_col and family_col in frame.columns:
        families = frame[family_col].astype(str).to_numpy()
        for family in by_size(families):
            rows = families == family
            print(f"   {family:<18s}{int(rows.sum()):>9,d} rows   "
                  f"{100 * missing[rows].mean():6.2f}% missing")
            note(record, file, "cells", "rows", f"family:{family}",
                 rows.sum())
            note(record, file, "cells", "missing_share", f"family:{family}",
                 missing[rows].mean())
            note(record, file, "cells", "attack_share", f"family:{family}",
                 labels[rows].mean())

    # 2. Does the number of missing cells of a row rank the classes?
    per_row = missing.sum(axis=1)
    area = auroc(per_row.astype(float), labels)
    print("\n2. Number of missing cells per row")
    print(f"   median benign {np.median(per_row[~labels]):.0f}, attack "
          f"{np.median(per_row[labels]):.0f} (of {n_features}); AUROC of "
          f"the count as a score for 'attack': {area:.3f}")
    print(f"   separation by the count alone: {max(area, 1 - area):.3f} "
          "(0.5 = none, 1 = complete)")
    n_attack, n_benign = int(labels.sum()), int((~labels).sum())
    any_attack = int((per_row[labels] > 0).sum())
    any_benign = int((per_row[~labels] > 0).sum())
    print(f"   rows with at least one missing cell: benign {any_benign:,} "
          f"of {n_benign:,}, attack {any_attack:,} of {n_attack:,}")
    note(record, file, "count", "median", "benign",
         float(np.median(per_row[~labels])))
    note(record, file, "count", "median", "attack",
         float(np.median(per_row[labels])))
    note(record, file, "count", "auroc", "all", area)
    note(record, file, "count", "rows", "benign", n_benign)
    note(record, file, "count", "rows", "attack", n_attack)
    note(record, file, "count", "rows_with_missing", "benign", any_benign)
    note(record, file, "count", "rows_with_missing", "attack", any_attack)

    # 3. Does the pattern of missing cells predict the label?
    patterns, accuracy, pure, pure_attack, pure_benign = pattern_accuracy(
        missing, labels)
    base = max(labels.mean(), 1 - labels.mean())
    print("\n3. Pattern of missing cells")
    print(f"   {patterns:,} distinct patterns; predicting the majority "
          f"class of a pattern is right for {100 * accuracy:.2f}% of the "
          f"rows (base rate {100 * base:.2f}%)")
    print(f"   {100 * pure:.2f}% of the rows have a pattern that occurs in "
          "one class only")
    print(f"   rows whose pattern occurs in their own class only: benign "
          f"{pure_benign:,} of {n_benign:,}, attack {pure_attack:,} of "
          f"{n_attack:,}")
    note(record, file, "pattern", "one_class_rows", "benign", pure_benign)
    note(record, file, "pattern", "one_class_rows", "attack", pure_attack)
    note(record, file, "pattern", "distinct", "all", patterns)
    note(record, file, "pattern", "accuracy", "all", accuracy)
    note(record, file, "pattern", "base_rate", "all", base)
    note(record, file, "pattern", "one_class_share", "all", pure)

    # 4. Features missing for one class and present for the other.
    share_benign = missing[~labels].mean(axis=0)
    share_attack = missing[labels].mean(axis=0)
    difference = share_attack - share_benign
    order = np.argsort(-np.abs(difference))
    flagged = [i for i in order if abs(difference[i]) > gap]
    print(f"\n4. Features whose missing share differs by more than "
          f"{100 * gap:.0f} points between the classes: {len(flagged)} of "
          f"{n_features}")
    note(record, file, "gap", "threshold", "all", gap)
    note(record, file, "gap", "features", "all", len(flagged))
    for i in flagged[:25]:
        print(f"   {features[i]:<34s} benign {100 * share_benign[i]:6.2f}%"
              f"   attack {100 * share_attack[i]:6.2f}%")
    if len(flagged) > 25:
        print(f"   ... and {len(flagged) - 25} more")
    for i in flagged:
        note(record, file, "gap_feature", features[i], "benign",
             share_benign[i])
        note(record, file, "gap_feature", features[i], "attack",
             share_attack[i])

    # 5. Features whose defined values almost reproduce the label.
    print(f"\n5. Features with |r| > {proxy:.2f} between the defined values "
          "and the label")
    note(record, file, "proxy", "threshold", "all", proxy)
    found = 0
    for i, name in enumerate(features):
        defined = ~missing[:, i]
        if defined.sum() < 3 or np.unique(labels[defined]).size < 2:
            continue
        column = values[defined, i]
        if np.std(column) == 0:
            continue
        r = float(np.corrcoef(column, labels[defined].astype(float))[0, 1])
        if abs(r) > proxy:
            found += 1
            print(f"   {name:<34s} r = {r:+.3f} on {int(defined.sum()):,} "
                  f"rows; missing: benign {100 * share_benign[i]:.2f}%, "
                  f"attack {100 * share_attack[i]:.2f}%")
            note(record, file, "proxy_feature", name, "all", r)
    if not found:
        print("   none")
    note(record, file, "proxy", "features", "all", found)


def named_features(frame: pd.DataFrame, names: Sequence[str], label_col: str,
                   benign: set[str], family_col: str | None, proxy: float,
                   record: Record, file: str,
                   behaviour: Sequence[str]) -> None:
    """Print, for each named feature, where it is defined and what it holds.

    The label-proxy list (section 5) only shows features above the
    threshold.  This section shows the named ones in any case, so that a
    warning of the adapter can be traced to the rows that produce it.
    """
    print("\n6. Named features: rows with a value, the values and their "
          "correlation with the label")
    labels = is_attack(frame, label_col, benign)
    lacking = (~np.isfinite(frame[list(behaviour)].apply(
        pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64))
    ).any(axis=1)
    groups: list[tuple[str, np.ndarray]] = [
        ("all", np.ones(len(frame), dtype=bool)), ("benign", ~labels),
        ("attack", labels),
        ("benign_complete", ~labels & ~lacking),
        ("benign_missing", ~labels & lacking),
        ("attack_complete", labels & ~lacking),
        ("attack_missing", labels & lacking)]
    if family_col and family_col in frame.columns:
        families = frame[family_col].astype(str).to_numpy()
        groups += [(f"family:{family}", families == family)
                   for family in by_size(families)]
    for name in names:
        if name not in frame.columns:
            print(f"\n   {name}: not a column of this file")
            note(record, file, f"feature:{name}", "present", "all", 0)
            continue
        column = pd.to_numeric(frame[name], errors="coerce").to_numpy(
            dtype=np.float64)
        defined = np.isfinite(column)
        r, reason = correlation(column[defined], labels[defined])
        print(f"\n   {name}")
        print(f"   {'group':<26s}{'rows':>9s}{'with value':>12s}"
              f"{'distinct':>10s}{'most frequent':>16s}{'its share':>11s}"
              f"{'min':>12s}{'median':>12s}{'max':>12s}")
        titles = {"benign_complete": "benign, no cell missing",
                  "benign_missing": "benign, a cell missing",
                  "attack_complete": "attack, no cell missing",
                  "attack_missing": "attack, a cell missing"}
        for group, rows in groups:
            present = column[rows & defined]
            line = (f"   {titles.get(group, group):<26s}"
                    f"{int(rows.sum()):>9,d}{present.size:>12,d}")
            section = f"feature:{name}"
            note(record, file, section, "rows", group, rows.sum())
            note(record, file, section, "defined", group, present.size)
            if present.size:
                levels, counts = np.unique(present, return_counts=True)
                top = int(np.argmax(counts))
                line += (f"{levels.size:>10,d}{levels[top]:>16.6g}"
                         f"{100 * counts[top] / present.size:>10.2f}%"
                         f"{present.min():>12.6g}{np.median(present):>12.6g}"
                         f"{present.max():>12.6g}")
                note(record, file, section, "distinct", group, levels.size)
                note(record, file, section, "modal_value", group, levels[top])
                note(record, file, section, "modal_share", group,
                     counts[top] / present.size)
                note(record, file, section, "min", group, present.min())
                note(record, file, section, "median", group,
                     float(np.median(present)))
                note(record, file, section, "max", group, present.max())
            print(line)
        if reason:
            print(f"   correlation with the label: not defined ({reason})")
            note(record, file, f"feature:{name}", "r", "all", None, reason)
        else:
            verdict = "above" if abs(r) > proxy else "not above"
            print(f"   correlation with the label among the "
                  f"{int(defined.sum()):,} rows with a value: r = {r:+.4f} "
                  f"({verdict} the threshold of {proxy:.2f})")
            note(record, file, f"feature:{name}", "r", "all", r)


def adapter_check(raw: Path, names: Sequence[str], label_col: str,
                  benign: Sequence[str], drop: Sequence[str], proxy: float,
                  recorded: Sequence[str] | None, record: Record) -> None:
    """Repeat the adapter's label-proxy check on the table before the cap.

    The adapter computes the correlation of every behavioural column with
    the label on the table as read (rows with a dropped label removed), and
    on a random sample of 200,000 rows if the table is larger; the cap per
    traffic family comes afterwards.  Only the named columns and the label
    are read here, so the table need not fit in memory whole.
    """
    file = "raw_table"
    print(f"\n=== {raw} (table before the cap; the adapter's label-proxy "
          "check, repeated) " + "=" * 10)
    header = [str(c).strip() for c in pd.read_csv(raw, nrows=0).columns]
    absent = [name for name in (label_col, *names) if name not in header]
    if absent:
        raise SystemExit(f"{raw}: no column named " + ", ".join(absent))
    frame = pd.read_csv(raw, low_memory=False, usecols=lambda column: str(
        column).strip() in {label_col, *names})
    frame.columns = [str(c).strip() for c in frame.columns]
    text = frame[label_col].astype(str).map(normalise)
    dropped = text.isin({normalise(value) for value in drop})
    frame, text = (frame[~dropped].reset_index(drop=True),
                   text[~dropped].reset_index(drop=True))
    labels = (~text.isin({normalise(value) for value in benign})).to_numpy()
    print(f"{len(frame):,} rows after dropping {int(dropped.sum()):,} with "
          f"label in {list(drop)}; attack share {100 * labels.mean():.2f}%")
    note(record, file, "rows", "rows", "all", len(frame))
    note(record, file, "rows", "attack_share", "all", labels.mean())
    rows = np.arange(len(frame))
    if rows.size > ADAPTER_SAMPLE_ROWS:
        # The same draw as the adapter's: generator, seed and call.
        rows = np.sort(np.random.default_rng(ADAPTER_SAMPLE_SEED).choice(
            rows, ADAPTER_SAMPLE_ROWS, replace=False))
        print(f"The adapter's check uses a random sample of {rows.size:,} "
              f"of these rows (seed {ADAPTER_SAMPLE_SEED}); attack share "
              f"of the sample {100 * labels[rows].mean():.2f}%")
    else:
        print("The table has no more rows than the adapter's sample, so "
              "its check uses all of them.")
    scopes = (("all rows", np.arange(len(frame)), "all_rows"),
              ("adapter's sample", rows, "adapter_sample"))
    flagged = []
    print(f"\n   {'feature':<28s}{'rows':<18s}{'with value':>11s}"
          f"{'benign':>8s}{'attack':>8s}{'r':>10s}")
    for name in names:
        column = pd.to_numeric(frame[name], errors="coerce")
        for title, chosen, key in scopes:
            values = column.iloc[chosen]
            target = pd.Series(labels[chosen].astype(float),
                               index=values.index)
            finite = np.isfinite(values.to_numpy(dtype=np.float64))
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                # As the adapter: Pearson's r over the rows on which the
                # column has a value, with no minimum number of rows.
                r = float(values.corr(target))
            n_benign = int((finite & ~labels[chosen]).sum())
            n_attack = int((finite & labels[chosen]).sum())
            shown = f"{r:+.4f}" if np.isfinite(r) else "undefined"
            print(f"   {name:<28s}{title:<18s}{int(finite.sum()):>11,d}"
                  f"{n_benign:>8,d}{n_attack:>8,d}{shown:>10s}")
            section = f"feature:{name}"
            note(record, file, section, "defined", key, finite.sum())
            note(record, file, section, "defined_benign", key, n_benign)
            note(record, file, section, "defined_attack", key, n_attack)
            note(record, file, section, "r", key,
                 r if np.isfinite(r) else None)
            if key == "adapter_sample" and np.isfinite(r) and abs(r) > proxy:
                flagged.append(name)
    print(f"\n   above {proxy:.2f} on the adapter's sample: "
          + (", ".join(flagged) or "none"))
    note(record, file, "proxy", "features", "adapter_sample", len(flagged),
         ", ".join(flagged))
    if recorded is not None:
        wanted = [name for name in recorded if name in names]
        same = set(wanted) == set(flagged)
        print("   the adapter's report lists: "
              + (", ".join(recorded) or "none") + " -> "
              + ("reproduced for the named features" if same else
                 "NOT reproduced for the named features (other input file, "
                 "other dropped labels or another version of the adapter?)"))
        note(record, file, "proxy", "reproduces_adapter_report",
             "adapter_sample", float(same), ", ".join(recorded))


def fraction(percent: str) -> float:
    """A printed percentage as a fraction, without binary noise."""
    return round(float(percent.replace(",", "")) / 100, 6)


def parse_report(text: str, record: Record) -> None:
    """Transcribe sections 1 to 5 of a printed report into the record.

    The print is the format of ``report`` above.  A line that belongs to
    one of the five sections and does not have its format stops the
    transcription, so that nothing is transcribed in part.
    """
    number = r"([0-9][0-9,]*(?:\.[0-9]+)?)"
    file, section = "", ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("=== "):
            # Blocks over several files or over the raw table (later
            # versions of the print) are not part of sections 1 to 5.
            skip = (line.startswith("=== all files together")
                    or "(table before the cap" in line)
            name = line[4:].split(" ")[0]
            file, section = ("" if skip else Path(name).stem), "head"
            continue
        if not file or line.startswith(("SHA-256", "Record written")):
            continue
        heading = re.match(r"([1-6])\. ", line)
        if heading:
            section = heading.group(1)
        if section == "head":
            found = re.fullmatch(
                number + " rows, " + number + " behavioural features, "
                "attack share " + number + "%", line)
            if not found:
                raise SystemExit(f"Unexpected line: {line!r}")
            note(record, file, "rows", "rows", "all",
                 float(found.group(1).replace(",", "")))
            note(record, file, "rows", "features", "all",
                 float(found.group(2)))
            note(record, file, "rows", "attack_share", "all",
                 fraction(found.group(3)))
        elif section == "1" and not heading:
            found = re.fullmatch("all rows +" + number + "% +benign +"
                                 + number + "% +attack +" + number + "%",
                                 line)
            if found:
                for group, value in zip(("all", "benign", "attack"),
                                        found.groups()):
                    note(record, file, "cells", "missing_share", group,
                         fraction(value))
                continue
            found = re.fullmatch(r"(\S+) +" + number + " rows +" + number
                                 + "% missing", line)
            if not found:
                raise SystemExit(f"Unexpected line: {line!r}")
            group = "family:" + found.group(1)
            note(record, file, "cells", "rows", group,
                 float(found.group(2).replace(",", "")))
            note(record, file, "cells", "missing_share", group,
                 fraction(found.group(3)))
        elif section == "2" and not heading:
            found = re.fullmatch(
                "median benign " + number + ", attack " + number + r" \(of "
                + number + r"\); AUROC of the count as a score for "
                "'attack': " + number, line)
            if found:
                note(record, file, "count", "median", "benign",
                     float(found.group(1)))
                note(record, file, "count", "median", "attack",
                     float(found.group(2)))
                note(record, file, "count", "auroc", "all",
                     float(found.group(4)))
                continue
            found = re.fullmatch(
                "rows with at least one missing cell: benign " + number
                + " of " + number + ", attack " + number + " of " + number,
                line)
            if found:
                benign_any, benign_all, attack_any, attack_all = (
                    float(value.replace(",", "")) for value in found.groups())
                note(record, file, "count", "rows", "benign", benign_all)
                note(record, file, "count", "rows", "attack", attack_all)
                note(record, file, "count", "rows_with_missing", "benign",
                     benign_any)
                note(record, file, "count", "rows_with_missing", "attack",
                     attack_any)
            elif not line.startswith("separation by the count alone"):
                raise SystemExit(f"Unexpected line: {line!r}")
        elif section == "3" and not heading:
            found = re.fullmatch(
                number + " distinct patterns; predicting the majority class "
                "of a pattern is right for " + number + r"% of the rows "
                r"\(base rate " + number + r"%\)", line)
            if found:
                note(record, file, "pattern", "distinct", "all",
                     float(found.group(1).replace(",", "")))
                note(record, file, "pattern", "accuracy", "all",
                     fraction(found.group(2)))
                note(record, file, "pattern", "base_rate", "all",
                     fraction(found.group(3)))
                continue
            found = re.fullmatch(number + "% of the rows have a pattern "
                                 "that occurs in one class only", line)
            if found:
                note(record, file, "pattern", "one_class_share", "all",
                     fraction(found.group(1)))
                continue
            found = re.fullmatch(
                "rows whose pattern occurs in their own class only: benign "
                + number + " of " + number + ", attack " + number + " of "
                + number, line)
            if not found:
                raise SystemExit(f"Unexpected line: {line!r}")
            note(record, file, "pattern", "one_class_rows", "benign",
                 float(found.group(1).replace(",", "")))
            note(record, file, "pattern", "one_class_rows", "attack",
                 float(found.group(3).replace(",", "")))
        elif section == "4":
            if heading:
                found = re.fullmatch(
                    "4. Features whose missing share differs by more than "
                    + number + " points between the classes: " + number
                    + " of " + number, line)
                if not found:
                    raise SystemExit(f"Unexpected line: {line!r}")
                note(record, file, "gap", "threshold", "all",
                     fraction(found.group(1)))
                note(record, file, "gap", "features", "all",
                     float(found.group(2)))
                continue
            found = re.fullmatch(r"(\S+) +benign +" + number + "% +attack +"
                                 + number + "%", line)
            if found:
                note(record, file, "gap_feature", found.group(1), "benign",
                     fraction(found.group(2)))
                note(record, file, "gap_feature", found.group(1), "attack",
                     fraction(found.group(3)))
            elif not re.fullmatch(r"\.\.\. and [0-9,]+ more", line):
                raise SystemExit(f"Unexpected line: {line!r}")
        elif section == "5":
            if heading:
                found = re.fullmatch(
                    r"5. Features with \|r\| > " + number + " between the "
                    "defined values and the label", line)
                if not found:
                    raise SystemExit(f"Unexpected line: {line!r}")
                note(record, file, "proxy", "threshold", "all",
                     float(found.group(1)))
                # The count follows from the lines of the section.
                note(record, file, "proxy", "features", "all", 0.0)
                continue
            if line == "none":
                continue
            found = re.match(r"(\S+) +r = ([+-][0-9.]+) on ", line)
            if not found:
                raise SystemExit(f"Unexpected line: {line!r}")
            note(record, file, "proxy_feature", found.group(1), "all",
                 float(found.group(2)))
            for entry in reversed(record):
                if (entry["file"], entry["section"], entry["item"]) == (
                        file, "proxy", "features"):
                    entry["value"] = repr(float(str(entry["value"])) + 1)
                    break


def write_record(record: Record, path: Path) -> None:
    """Write the record as a long table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RECORD_COLUMNS)
        writer.writeheader()
        writer.writerows(record)
    print(f"\nRecord written to {path} ({len(record)} lines)")


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and report on the given prepared files."""
    parser = argparse.ArgumentParser(
        description="Missing behavioural values by class: do they reveal "
        "the label?")
    parser.add_argument("--csv", type=Path, nargs="+", default=[],
                        help="prepared file(s), e.g. the benchmark and the "
                        "external file of a benchmark")
    parser.add_argument("--schema", type=Path, default=None,
                        help="schema written by the adapter")
    parser.add_argument("--from-text", type=Path, default=None,
                        help="instead of reading prepared files: the "
                        "printed report of an earlier run, to be written "
                        "as a record with --out")
    parser.add_argument("--summary", type=Path, default=None,
                        help="summary.json of an experiment on these files; "
                        "its list of behavioural features is used and the "
                        "hashes of the files are compared with its record")
    parser.add_argument("--family-col", default="attack_family")
    parser.add_argument("--proxy", type=float, default=0.98,
                        help="correlation above which a feature is listed "
                        "as a label proxy (default 0.98, as the adapter)")
    parser.add_argument("--gap", type=float, default=0.5,
                        help="difference of missing shares above which a "
                        "feature is listed (default 0.5)")
    parser.add_argument("--features", nargs="+", default=[],
                        help="features to report in detail (section 6), "
                        "for example those of an adapter warning")
    parser.add_argument("--raw-csv", type=Path, default=None,
                        help="the release's table from which the files "
                        "were prepared; the adapter's label-proxy check is "
                        "repeated on it for the --features")
    parser.add_argument("--raw-label-col", default="label")
    parser.add_argument("--raw-benign", nargs="+",
                        default=["benign", "normal"])
    parser.add_argument("--raw-drop", nargs="*", default=["suspicious"],
                        help="labels whose rows the adapter dropped "
                        "(default: suspicious, as its BCCC preset)")
    parser.add_argument("--report", type=Path, default=None,
                        help="report written by the adapter "
                        "(<name>_report.json); its list of label proxies "
                        "is compared with the repeated check")
    parser.add_argument("--out", type=Path, default=None,
                        help="write the numbers as a long table (CSV)")
    args = parser.parse_args(argv)
    record: Record = []
    if args.from_text is not None:
        if args.csv or args.out is None:
            raise SystemExit("--from-text takes no --csv and needs --out.")
        data = args.from_text.read_bytes()
        parse_report(data.decode("utf-8"), record)
        for file in dict.fromkeys(str(entry["file"]) for entry in record):
            note(record, file, "file", "transcribed_from_text", "all", 1.0,
                 f"{args.from_text.name} sha256 "
                 f"{hashlib.sha256(data).hexdigest()}")
        write_record(record, args.out)
        return
    if not args.csv or args.schema is None:
        raise SystemExit("Give --csv and --schema (or --from-text).")
    if args.raw_csv is not None and not args.features:
        raise SystemExit("--raw-csv repeats the adapter's check for the "
                         "features named with --features; name them.")
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    summary = (json.loads(args.summary.read_text(encoding="utf-8"))
               if args.summary else None)
    benign = {str(value).strip().lower()
              for value in schema.get("benign_labels", ["0"])}
    recorded_hashes = {
        Path(entry["path"]).name: entry["sha256"]
        for entry in (summary or {}).get("inputs", [])}
    frames = []
    for path in args.csv:
        frame = pd.read_csv(path, low_memory=False)
        features = behavioural_columns(frame, schema, summary)
        print(f"\n=== {path} " + "=" * 50)
        if path.name in recorded_hashes:
            digest = sha256_of_file(path)
            same = digest == recorded_hashes[path.name]
            print("SHA-256 " + ("as recorded by the experiment" if same else
                                "DIFFERS from the experiment's record"))
            note(record, path.stem, "file", "sha256_as_recorded", "all",
                 float(same), digest)
        report(frame, features, schema["label_col"], benign,
               args.family_col, args.proxy, args.gap, record, path.stem)
        if args.features:
            named_features(frame, args.features, schema["label_col"], benign,
                           args.family_col, args.proxy, record, path.stem,
                           features)
            frames.append(frame)
    if len(frames) > 1:
        print("\n=== all files together " + "=" * 50)
        pooled = pd.concat(frames, ignore_index=True, sort=False)
        print(f"{len(pooled):,} rows")
        named_features(pooled, args.features, schema["label_col"], benign,
                       args.family_col, args.proxy, record, "pooled",
                       behavioural_columns(pooled, schema, summary))
    if args.raw_csv is not None:
        recorded = None
        if args.report is not None:
            recorded = list(json.loads(args.report.read_text(
                encoding="utf-8")).get("possible_label_proxies", []))
        adapter_check(args.raw_csv, args.features, args.raw_label_col,
                      args.raw_benign, args.raw_drop, args.proxy, recorded,
                      record)
    if args.out is not None:
        write_record(record, args.out)


if __name__ == "__main__":
    main()
