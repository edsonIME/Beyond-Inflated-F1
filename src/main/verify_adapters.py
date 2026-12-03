#!/usr/bin/env python3
"""Checks of ``prepare_datasets.py`` on MOCK copies of the five releases.

The mock files follow the layouts described in the releases'
documentation and contain synthetic traffic.  These checks therefore
test the adapters' logic (roles, hold-out of capture units, session
definition, hand-over to the experiment); they say nothing about the
real files, which must be checked with ``prepare_datasets.py inspect``.

Usage: python verify_adapters.py
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import https_ids_leakage_experiment as ex
import make_mock_datasets as mock
import prepare_datasets as prep
import run_all

INPUTS = {"bccc": ["bccc/CSVs/udp_multiclass.csv"], "pqc": ["pqc"],
          "tqhc2": ["tqhc2/feat_v110/features", "tqhc2/feat_D/features_D"],
          "doh": ["doh"], "hikari": ["hikari"]}


class Prepared:
    """Output of one adapter call, loaded back from disk."""

    def __init__(self, root: Path, preset: str, *extra: str,
                 inputs: list[str] | None = None,
                 name: str | None = None) -> None:
        self.name = name or preset
        self.out = Path(tempfile.mkdtemp(dir=root, prefix=preset + "_"))
        sources = [str(root / "mock" / part)
                   for part in (inputs or INPUTS[preset])]
        if name:
            extra = (*extra, "--name", name)
        self.log = io.StringIO()
        with contextlib.redirect_stdout(self.log), (
                contextlib.redirect_stderr(io.StringIO())):
            prep.main([preset, "--input", *sources, "--out-dir",
                       str(self.out), *extra])
        name = self.name
        self.benchmark = pd.read_csv(self.out / f"{name}_benchmark.csv")
        self.external = pd.read_csv(self.out / f"{name}_external.csv")
        self.schema: dict[str, Any] = json.loads(
            (self.out / f"{name}_schema.json").read_text())
        self.report: dict[str, Any] = json.loads(
            (self.out / f"{name}_report.json").read_text())


def check_common(data: Prepared) -> None:
    """Invariants that every prepared dataset must satisfy."""
    bench, ext = data.benchmark, data.external
    shortcuts = data.schema["shortcut_cols"]
    behaviour = data.report["behaviour_columns"]
    # Whole capture units go to one file only.
    assert not set(bench["capture_unit"]) & set(ext["capture_unit"])
    for part in (bench, ext):
        assert set(part["label"].unique()) == {0, 1}
        assert list(part.columns) == list(bench.columns)
    assert shortcuts and behaviour
    assert not set(shortcuts) & set(behaviour)
    assert set(shortcuts) | set(behaviour) <= set(bench.columns)
    assert len(data.report["inputs"]) >= 1
    assert all(len(item["sha256"]) == 64 for item in data.report["inputs"])

    # Hand-over: the experiment must resolve exactly the same roles.
    options = ex.SchemaOptions(
        label_col=data.schema["label_col"],
        session_col=data.schema["session_col"],
        identifier_cols=tuple(shortcuts),
        drop_cols=tuple(data.schema["drop_cols"]),
        benign_labels=frozenset(
            map(ex.normalize_name, data.schema["benign_labels"])),
    )
    frame = ex.read_flow_csvs([data.out / f"{data.name}_benchmark.csv"])
    schema = ex.resolve_schema(frame, options)
    dataset = ex.build_dataset(frame, schema, options,
                               ex.ExperimentConfig(), "mock")
    assert set(dataset.info["behavior_features"]) == set(behaviour)
    assert dataset.info["sessions"] == bench["session_id"].nunique()
    assert dataset.info["attack_rows"] == int(bench["label"].sum())
    assert dataset.identifiers.shape[1] >= len(shortcuts)


def main() -> None:
    """Run all checks and print one line per group."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        with contextlib.redirect_stdout(io.StringIO()):
            mock.mock_bccc(root / "mock")
            mock.mock_tqhc2(root / "mock")
            mock.mock_pqc(root / "mock")
            mock.mock_doh(root / "mock")
            mock.mock_hikari(root / "mock")

        # ---- 1. BCCC-UDP-QUIC-IDS-2025 ----------------------------------
        csv_dir = root / "mock/bccc/CSVs"
        for protocol in ("udp", "quic"):
            name = f"bccc_{protocol}"
            bccc = Prepared(root, "bccc", name=name,
                            inputs=[f"bccc/CSVs/{protocol}_multiclass.csv"])
            check_common(bccc)
            log = bccc.log.getvalue()
            assert f"results/{name}" in log
            raw = pd.read_csv(csv_dir / f"{protocol}_multiclass.csv")
            suspicious = int((raw["label"] == "suspicious").sum())
            assert suspicious > 0
            everything = pd.concat([bccc.benchmark, bccc.external])
            assert len(everything) == len(raw) - suspicious
            # The attack families are metadata, never model inputs.
            assert set(everything["attack_family"]) == {
                "benign", "UDP-RAW", "UDP-HULK", "UDP-VSE"}
            assert {"timestamp", "src_ip", "dst_ip", "src_port",
                    "dst_port"} <= set(bccc.schema["shortcut_cols"])
            assert not {"flow_id", "initial_dcid_hex", "initial_scid_hex",
                        "attack_type", "label_mc"} & set(everything.columns)
            # Attacks are the majority class and one event: the adapter
            # says so, and holds out the last blocks of every family.
            assert everything["label"].mean() > 0.5
            assert "ONE EVENT" in log and "cannot be held out" in log
            for part, block_ids in ((bccc.benchmark, range(8)),
                                    (bccc.external, (8, 9))):
                flood = part[part["attack_family"] == "UDP-RAW"]
                assert set(flood["capture_unit"]) == {
                    f"UDP-RAW|block{i:02d}" for i in block_ids}
            # Sessions are short windows, so the flood is many sessions.
            flood = bccc.benchmark[bccc.benchmark["attack_family"]
                                   == "UDP-RAW"]
            assert flood["session_id"].nunique() >= 10
            assert bccc.report["session_concentration"]["attack"][
                "effective_sessions"] >= 10
        assert {"FirstInitialTs", "FirstShortTs", "ServerPortIs443"} <= set(
            bccc.schema["shortcut_cols"])
        # The UDP table has text timestamps, a few of them truncated; the
        # hold-out is ordered in time.
        udp = Prepared(root, "bccc", name="bccc_udp",
                       inputs=["bccc/CSVs/udp_multiclass.csv"])
        assert "unreadable timestamp" in udp.log.getvalue()

        def flood_times(part: pd.DataFrame) -> pd.Series:
            rows = part[part["attack_family"] == "UDP-RAW"]
            return pd.to_datetime(rows["timestamp"], errors="coerce")

        assert flood_times(udp.benchmark).max() <= flood_times(
            udp.external).min()
        fewer = Prepared(root, "bccc", "--filter", "protocol=17",
                         inputs=["bccc/CSVs/udp_multiclass.csv"])
        assert len(fewer.benchmark) + len(fewer.external) < len(
            udp.benchmark) + len(udp.external)
        try:  # Two extractors, two feature sets: merging must be asked for.
            Prepared(root, "bccc", inputs=["bccc/CSVs"])
        except SystemExit as refusal:
            assert "--name bccc_udp" in str(refusal)
        else:
            raise AssertionError("tables of two extractors were merged")
        Prepared(root, "bccc", "--allow-mixed", inputs=["bccc/CSVs"])
        print("1. bccc: one benchmark per extractor (--name); uncertain "
              "labels dropped; identifiers and time columns are shortcut "
              "candidates; single-event attack class reported; last time "
              "blocks of every family held out; merging two extractors is "
              "refused unless requested")

        # ---- 2. TQH-C2 --------------------------------------------------
        def testbeds(part: pd.DataFrame) -> set[str]:
            return {unit.split("-")[2] for unit in part["capture_unit"]}

        tqhc2 = Prepared(root, "tqhc2")
        check_common(tqhc2)
        for part in (tqhc2.benchmark, tqhc2.external):
            # Cells are held out inside every testbed (A, B, C and D).
            assert testbeds(part) == set("ABCD")
            # The cell is the session.
            assert (part["session_id"] == part["capture_unit"]).all()
            assert set(part["attack_family"]) == {
                "benign", "benign_external", "malicious_c2"}
        assert tqhc2.benchmark["capture_unit"].nunique() == 36
        assert tqhc2.external["capture_unit"].nunique() == 12
        assert {"ts", "orig_h", "resp_h", "orig_p", "resp_p", "ja4", "ja4s",
                "ja4h", "history"} <= set(tqhc2.schema["shortcut_cols"])
        assert not {"interval_s", "jitter_pct", "y", "profile", "uid",
                    "capture_id"} & set(tqhc2.report["behaviour_columns"])
        # Every cell is also stored in its testbed's table: read once.
        cells = [pd.read_parquet(path) for path in sorted(
            (root / "mock/tqhc2").rglob("*_i*_j*.parquet"))]
        kept = sum(int((cell["label_raw"] != "malicious_recon").sum())
                   for cell in cells)
        assert len(cells) == 48
        assert len(tqhc2.benchmark) + len(tqhc2.external) == kept
        assert "repeated flows" in tqhc2.log.getvalue()
        unseen = Prepared(root, "tqhc2", "--holdout-strata", "D",
                          name="tqhc2_loto_D")
        check_common(unseen)
        assert testbeds(unseen.external) == {"D"}
        assert testbeds(unseen.benchmark) == set("ABC")
        both = Prepared(root, "tqhc2", "--holdout-strata", "[cd]")
        assert testbeds(both.external) == {"C", "D"}
        print("2. tqhc2: 48 cells read once, cell = capture unit = "
              "session, recon flows dropped, hold-out inside each testbed "
              "or of whole testbeds (wildcards allowed)")

        # ---- 3. CIC-PQC_OAV ---------------------------------------------
        pqc = Prepared(root, "pqc")
        check_common(pqc)
        behaviour = pqc.report["behaviour_columns"]
        assert len(behaviour) == 8
        assert len(pqc.report["inputs"]) == 2, "raw sessions are not read"
        everything = pd.concat([pqc.benchmark, pqc.external])
        # The join with the manifest neither loses nor repeats a session.
        assert len(everything) == len(pd.read_csv(
            root / "mock/pqc/ml_features_and_labels.csv"))
        # Identical behaviour vectors always share one session.
        per_vector = everything.groupby(behaviour, dropna=False)[
            "session_id"].nunique()
        assert (per_vector == 1).all()
        assert (everything.groupby(behaviour, dropna=False).size() > 1).any()
        assert "split" not in everything.columns
        assert all(column.startswith("e")
                   for column in pqc.schema["shortcut_cols"])
        flags = everything[pqc.schema["shortcut_cols"]]
        assert set(np.unique(flags.to_numpy())) <= {0, 1}
        # Runs are cut into ten ordered blocks; the last two are external.
        blocks = {name: {unit.split("|")[1] for unit in part["capture_unit"]}
                  for name, part in (("benchmark", pqc.benchmark),
                                     ("external", pqc.external))}
        assert blocks["external"] == {"block08", "block09"}
        assert blocks["benchmark"] == {f"block{i:02d}" for i in range(8)}
        # Vectors that recur in later runs stay in the external file...
        twins = pqc.report["external_rows_with_benchmark_twin"]
        assert twins > 0
        strict = Prepared(root, "pqc", "--external-twins", "drop")
        assert len(strict.external) == len(pqc.external) - twins
        # ...and a shift test holds out whole strata.  Scenarios are
        # label-pure, so one anomalous and one normal scenario are needed.
        held = {"raf_downgrade_overt", "normal_mlkem1024_rsa_cert"}
        scenario = Prepared(root, "pqc", "--holdout-strata", *sorted(held),
                            name="pqc_shift")
        check_common(scenario)
        assert not held & set(scenario.benchmark["attack_family"])
        assert set(scenario.external["attack_family"]) == held
        try:
            Prepared(root, "pqc", "--holdout-strata", "raf_downgrade_overt")
        except SystemExit:
            pass  # A single label-pure scenario has one class: refused.
        else:
            raise AssertionError("a one-class external file was accepted")
        # Any metadata column can define the strata.
        family = Prepared(root, "pqc", "--stratify-cols", "eval_group",
                          "--holdout-strata", "eval_test_network",
                          "--external-units", *sorted(
                              unit for unit in set(pqc.external[
                                  "capture_unit"])))
        assert len(family.external) == len(pqc.external)
        assert "Metadata column 'operational_class'" in pqc.log.getvalue()
        print("3. pqc: tables joined one-to-one, eight behaviour columns, "
              "context flags are shortcut candidates, duplicates share a "
              "session, runs are held out in order, recurring vectors are "
              "counted, the shipped split is ignored")

        # ---- 4. CIRA-CIC-DoHBrw-2020 (layout of the released folder) ----
        doh = Prepared(root, "doh")
        check_common(doh)
        log = doh.log.getvalue()
        # Of the whole CSV tree only the two layer-2 tables are read.
        assert sorted(Path(item["path"]).name
                      for item in doh.report["inputs"]) == [
            "l2-benign.csv", "l2-malicious.csv"], "layer 2 only"
        assert {"TimeStamp", "SourceIP", "DestinationIP", "SourcePort",
                "DestinationPort"} == set(doh.schema["shortcut_cols"])
        assert len(doh.report["behaviour_columns"]) == 29
        # The adapter reports why time and client address are shortcuts.
        assert "The periods do not overlap" in log
        assert "client address alone reproduces the label" in log
        assert "Flows by resolver" in log and "cannot be held out" in log
        # Where the flows of every resolver went, by class.
        scenarios = pd.DataFrame(doh.report["scenarios"])
        assert set(prep.DOH_RESOLVERS) <= set(scenarios["resolver"])
        assert int(scenarios.drop(columns="resolver").to_numpy().sum()) == (
            len(doh.benchmark) + len(doh.external))
        # No capture day holds both classes: the last time blocks of each
        # class are held out, and sessions are host pairs in windows.
        for part, block_ids in ((doh.benchmark, range(8)),
                                (doh.external, (8, 9))):
            assert set(part["capture_unit"]) == {
                f"{family}|block{i:02d}" for i in block_ids
                for family in ("Benign", "Malicious")}
        assert doh.benchmark["session_id"].str.count(r"\|").eq(2).all()
        # The resolver is the public endpoint, whatever the direction.
        resolver, client = prep.doh_endpoints(
            pd.Series(["192.168.20.191", "8.8.4.4", "10.0.0.1", "1.1.1.1"]),
            pd.Series(["8.8.8.8", "192.168.20.205", "10.0.0.2",
                       "9.9.9.9"]))
        assert list(resolver) == ["Google", "Google", "other", "other"]
        assert list(client) == ["192.168.20.191", "192.168.20.205",
                                "other", "other"]
        # Hold-out of a whole resolver: none of its flows is in the
        # benchmark, and the external file has nothing else.
        unseen = Prepared(root, "doh", "--stratify-cols", "resolver",
                          "--holdout-strata", "google",
                          name="doh_loro_google")
        check_common(unseen)
        google = set(prep.DOH_RESOLVERS["Google"])

        def touches(part: pd.DataFrame) -> pd.Series:
            return (part["SourceIP"].isin(google)
                    | part["DestinationIP"].isin(google))

        assert touches(unseen.external).all()
        assert not touches(unseen.benchmark).any()
        assert len(unseen.benchmark) + len(unseen.external) == len(
            doh.benchmark) + len(doh.external)
        print("4. doh: layer 2 only; time and client address reported as "
              "label proxies; last time blocks of each class held out; a "
              "whole resolver can be held out (layout of the released "
              "folder, as inventoried by 'inspect')")

        # ---- 5. HIKARI-2021 (layout of the released file) ---------------
        hikari = Prepared(root, "hikari")
        check_common(hikari)
        log = hikari.log.getvalue()
        everything = pd.concat([hikari.benchmark, hikari.external])
        raw = pd.read_csv(root / "mock/hikari/ALLFLOWMETER_HIKARI2021.csv")
        # The folder holds a second, identical copy: read once.
        assert "byte-identical copy" in log
        assert len(everything) == len(raw)
        assert {"originh", "originp", "responh", "responp"} == set(
            hikari.schema["shortcut_cols"])
        assert not [column for column in hikari.report["behaviour_columns"]
                    if column.startswith("Unnamed") or column in (
                        "uid", "traffic_category", "Label")]
        benign = everything[everything["label"] == 0]
        assert set(benign["attack_family"]) == {"Benign", "Background"}
        # No timestamp: file-order blocks per category, host-pair sessions.
        assert all("|block" in unit for unit in everything["capture_unit"])
        assert "No parsable timestamp" in log
        assert everything["session_id"].str.count(r"\|").eq(1).all()
        # A few attacker-victim pairs carry every attack: reported, and
        # removable by cutting the flows of a pair into runs.
        assert "concentrated in few sessions" in log
        assert "Host pairs by traffic family" in log
        runs = Prepared(root, "hikari", "--group-rows", "50",
                        inputs=["hikari/ALLFLOWMETER_HIKARI2021.csv"])
        assert "concentrated in few sessions" not in runs.log.getvalue()
        assert runs.benchmark["session_id"].str.count(r"\|").eq(2).all()
        assert runs.benchmark["session_id"].value_counts().max() <= 50
        # Uniform sampling keeps the family mix and the class ratio.
        sampled = Prepared(root, "hikari", "--sample-fraction", "0.25",
                           inputs=["hikari/ALLFLOWMETER_HIKARI2021.csv"])
        check_common(sampled)
        small = pd.concat([sampled.benchmark, sampled.external])
        expected = np.ceil(0.25 * raw["traffic_category"].value_counts())
        assert small["attack_family"].value_counts().to_dict() == {
            name: int(count) for name, count in expected.items()}
        assert abs(small["label"].mean() - raw["Label"].mean()) < 0.01
        # Unseen attack categories: none of their flows is in the
        # benchmark; the benign rows of the external file are the last
        # blocks of the benign categories.
        try:
            Prepared(root, "hikari", "--holdout-strata", "probing",
                     inputs=["hikari/ALLFLOWMETER_HIKARI2021.csv"])
        except SystemExit as error:
            # Attack categories alone are a one-class file: refused,
            # unless the benign rows are asked for.
            assert "--holdout-complement" in str(error)
        else:
            raise AssertionError("a one-class external file was accepted")
        unseen = Prepared(root, "hikari", "--holdout-strata", "probing",
                          "xmrigcc*", "--holdout-complement",
                          name="hikari_loco",
                          inputs=["hikari/ALLFLOWMETER_HIKARI2021.csv"])
        check_common(unseen)
        held = {"Probing", "XMRIGCC CryptoMiner"}
        assert not held & set(unseen.benchmark["attack_family"])
        attacks = unseen.external[unseen.external["label"] == 1]
        assert set(attacks["attack_family"]) == held
        assert len(attacks) == int(raw["traffic_category"].isin(held).sum())
        benign = unseen.external[unseen.external["label"] == 0]
        assert set(benign["capture_unit"]) == {
            f"{family}|block{i:02d}" for i in (8, 9)
            for family in ("Benign", "Background")}
        assert "contain no benign rows" in unseen.log.getvalue()
        print("5. hikari: duplicate copy read once; index and uid columns "
              "dropped; background is benign; file-order blocks held out; "
              "few host pairs reported; uniform sampling keeps the class "
              "ratio; unseen attack categories with benign blocks added "
              "(layout of the released file, as inventoried by 'inspect')")

        # ---- 5b. Capture days are units when the last days are mixed ----
        rng = np.random.default_rng(0)
        seconds = 1_600_000_000.0 + rng.random(400) * 5 * 86_400
        label = (rng.random(400) < 0.3).astype(np.int64)
        days = prep.units_from_time(
            pd.DataFrame(index=range(400)), seconds, label,
            pd.Series(np.where(label == 1, "attack", "benign")),
            prep.parse_args(["doh", "--input", "unused"]), [])
        assert days[0].nunique() == 6 and set(days[1]) == {"all"}
        assert days[0].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()

        # ---- 6. Unresolved roles are errors, never guesses --------------
        for arguments in (["--holdout-strata", "no-such-stratum"],
                          ["--label-col", "no-such-column"]):
            try:
                Prepared(root, "tqhc2", *arguments)
            except SystemExit:
                continue
            raise AssertionError(f"{arguments} should have been refused")
        for preset, arguments in (
                ("tqhc2", ["--group-rows", "50"]),      # sessions: cells
                ("tqhc2", ["--holdout-complement"]),    # nothing held out
                ("tqhc2", ["--sample-fraction", "0"]),
                ("hikari", ["--stratify-cols", "originh"])):  # not used
            try:
                Prepared(root, preset, *arguments)
            except SystemExit:
                continue
            raise AssertionError(f"{arguments} should have been refused")
        print("6. errors: an unknown stratum or column, or an option "
              "that would be ignored, stops the run")

        # ---- 7. The grid never mixes results across data ----------------
        # The adapter stores its options; run_all rebuilds prepared files
        # made with other options (or by an adapter that stored none).
        tokens = ["hikari", "--sample-fraction", "0.25"]
        assert sampled.report["options"] == tokens
        assert run_all.prepared_with(sampled.out, "hikari", tokens)
        assert not run_all.prepared_with(sampled.out, "hikari", ["hikari"])
        report = sampled.out / "hikari_report.json"
        old = {key: value for key, value in sampled.report.items()
               if key != "options"}
        report.write_text(json.dumps(old), encoding="utf-8")
        assert not run_all.prepared_with(sampled.out, "hikari", tokens)
        # The experiment stores the hashes of the files it read; results
        # computed from other files are reported, unless they are about
        # to be recomputed anyway.
        results = root / "results"
        for model, source in (("logreg", sampled), ("xgb", hikari)):
            target = results / "hikari" / model
            target.mkdir(parents=True)
            (target / "summary.json").write_text(json.dumps({"inputs": [
                {"path": str(path), "sha256": run_all.sha256_of_file(path)}
                for path in (source.out / "hikari_benchmark.csv",
                             source.out / "hikari_external.csv")]}))
        assert run_all.results_on_other_data(
            results, sampled.out, "hikari", []) == ["xgb"]
        assert run_all.results_on_other_data(
            results, sampled.out, "hikari", ["xgb"]) == []
        assert run_all.results_on_other_data(
            results, hikari.out, "hikari", []) == ["logreg"]
        # A shift test inherits the options of its origin.
        assert all(origin in run_all.DEFAULT_PREPARE or origin in (
            "pqc", "tqhc2") for origin, _ in run_all.SHIFT_TESTS.values())
        print("7. run_all: prepared files made with other options are "
              "rebuilt; results computed from other files are reported "
              "and never mixed")
    print("ALL ADAPTER CHECKS PASSED (on mock data, not on the releases)")


if __name__ == "__main__":
    main()
