#!/usr/bin/env python3
"""Accept the records of check_reliance.py only if every refit is faithful.

The revised ``check_reliance.py`` writes, for every refit (pipeline, seed
and scope), the column ``faithful``.  It is true when

* the refitted Macro-F1 is the recorded one (difference up to 1e-6), or
  becomes the recorded one once as many rows ON the decision threshold
  are decided as benign as the recorded TPR and TNR say (``refit_status``
  ``exact`` or ``ties``), and
* the refitted AUROC is the recorded one up to the order of equal scores
  (``auroc_status`` ``exact`` or ``ties``).

Both ``ties`` verdicts also require the Brier score of the refit, which
does not depend on the threshold, to be the recorded one up to 1e-9
(``refit_brier_gap``): the scores themselves are the record's.

The tolerance of 1e-6 is not relaxed: ``refit_gap`` stays the raw
difference, and ``refit_gap_reconciled`` (the difference after the rows
on the threshold were decided as the record says) must be within it.

As a module (same call as a check on ``refit_gap``):
    from validate_reliance import validate
    validate("reliance_hikari_rf.csv", ["B+ID", "B"])
As a command:
    python validate_reliance.py reliance_hikari_rf.csv --pipelines B+ID B --seeds 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

KEYS = ["pipeline", "seed", "scope"]


def validate(temporary: "str | Path | pd.DataFrame",
             pipelines: "Optional[Iterable[str] | str]" = None,
             seeds: Optional[int] = None) -> pd.DataFrame:
    """Raise ``RuntimeError`` unless every refit in the file is faithful.

    ``temporary``: the CSV file written by ``check_reliance.py --out``, or
    its content as a table.
    ``pipelines``: pipelines that must be present (optional), as a list or
    as one string of names separated by blanks.
    ``seeds``: number of seeds that every pipeline must have (optional).
    Returns one row per refit, with its fidelity columns.
    """
    table = (temporary if isinstance(temporary, pd.DataFrame)
             else pd.read_csv(temporary))
    if isinstance(pipelines, str):
        pipelines = pipelines.split()
    if "faithful" not in table.columns:
        raise RuntimeError("No column 'faithful': the file was written by "
                           "the earlier check_reliance.py.")
    # Every row of a refit repeats its fidelity columns: keep one of them.
    refits = table.drop_duplicates(KEYS).reset_index(drop=True)
    if pipelines is not None:
        missing = sorted(set(pipelines) - set(refits["pipeline"]))
        if missing:
            raise RuntimeError(f"No records for the pipelines {missing}.")
    if seeds is not None:
        counts = refits.groupby("pipeline")["seed"].nunique()
        short = counts[counts != seeds]
        if not short.empty:
            raise RuntimeError(f"Expected {seeds} seeds per pipeline, found "
                               f"{short.to_dict()}.")
    # Anything that is not literally True fails (an empty cell included).
    bad = refits[refits["faithful"].astype(str) != "True"]
    if not bad.empty:
        row = bad.iloc[0]
        raise RuntimeError(
            f"Refit mismatch: seed={row['seed']}, pipeline={row['pipeline']}, "
            f"scope={row['scope']}, status={row['refit_status']}/"
            f"{row['auroc_status']}, gap={row['refit_gap']}, "
            f"reconciled={row['refit_gap_reconciled']}, "
            f"brier_gap={row.get('refit_brier_gap', 'not recorded')} "
            f"({len(bad)} of {len(refits)} refits are not faithful)")
    return refits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("records", type=Path, nargs="+",
                        help="CSV files written by check_reliance.py --out")
    parser.add_argument("--pipelines", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, default=None)
    args = parser.parse_args()
    failed = 0
    for path in args.records:
        try:
            refits = validate(path, args.pipelines, args.seeds)
        except RuntimeError as error:
            failed += 1
            print(f"FAIL  {path}: {error}")
            continue
        ties = refits[refits["refit_status"] == "ties"]
        on_threshold = int((refits["tie_rows"] > 0).sum())
        print(f"PASS  {path}: {len(refits)} refits faithful; "
              f"{len(refits) - len(ties)} exact, {len(ties)} with rows on the "
              f"threshold decided otherwise (largest raw gap "
              f"{ties['refit_gap'].max() if len(ties) else 0.0:.2e}); "
              f"{on_threshold} refits have rows on the threshold "
              f"(at most {int(refits['tie_rows'].max())} rows)")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
