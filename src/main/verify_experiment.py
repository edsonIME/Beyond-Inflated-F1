#!/usr/bin/env python3
"""Verification checks for ``https_ids_leakage_experiment.py``.

Run with ``python verify_experiment.py``.  Every check is an assertion on
a property the experiment relies on (leak-freeness of the control, the
contamination of the flawed pipelines, identical real test rows across
pipelines, the SMOTE lineage, the score definitions and the statistics).
The script prints one line per group of checks and exits with an error
if any of them fails.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import f1_score
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

import https_ids_leakage_experiment as ex

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
CFG = ex.ExperimentConfig(max_epochs=12, patience=4)
OPTIONS = ex.SchemaOptions()
DEVICE = torch.device("cpu")
SPECS = {spec.key: spec for spec in ex.DESIGNS["full"]}


def build(seed: int = 7) -> tuple[ex.FlowDataset, ex.FlowDataset]:
    """Small synthetic benchmark and external capture."""
    synthetic = ex.SyntheticConfig(n_sessions=900, external_sessions=300)
    frame = ex.generate_synthetic_https_flows(synthetic, seed)
    other = ex.generate_synthetic_https_flows(synthetic, seed + 1,
                                              external=True)
    schema = ex.resolve_schema(frame, OPTIONS)
    return (ex.build_dataset(frame, schema, OPTIONS, CFG, "SYNTHETIC"),
            ex.build_dataset(other, schema, OPTIONS, CFG, "external"))


def check_generator() -> None:
    synthetic = ex.SyntheticConfig(n_sessions=900, external_sessions=300)
    frame = ex.generate_synthetic_https_flows(synthetic, 7)
    other = ex.generate_synthetic_https_flows(synthetic, 8, external=True)
    assert frame.notna().all().all()
    assert (frame.groupby("session_id")["label"].nunique() == 1).all()
    assert set(frame["src_ip"]).isdisjoint(other["src_ip"])
    assert frame["timestamp"].max() < other["timestamp"].min()
    pd.testing.assert_frame_equal(
        frame, ex.generate_synthetic_https_flows(synthetic, 7))
    schema = ex.resolve_schema(frame, OPTIONS)
    assert not set(schema.identifiers) & set(schema.features)
    assert "attack_family" not in schema.features
    print("1. generator: reproducible, session-pure labels, external "
          "hosts and period disjoint from the benchmark")


def check_control(ds: ex.FlowDataset) -> None:
    raw = ds.design_matrix(False)
    assert not raw[:, len(ds.behavior_names):].any(), "ids must be masked"
    split = ex.make_split(ds.labels, ds.groups, 42, CFG, by_group=True)
    groups = [set(ds.groups[part]) for part in split]
    assert not (groups[0] & groups[1] or groups[0] & groups[2]
                or groups[1] & groups[2])
    b = ex.prepare_data(ds, SPECS["B"], 42, CFG)
    scaler = b.preprocessor.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, raw[split.train].mean(axis=0))
    assert not np.allclose(scaler.mean_, raw.mean(axis=0))
    assert (b.test_origin == 0).all() and b.x_test.shape[0] == split.test.size
    np.testing.assert_array_equal(b.y_test, ds.labels[split.test])
    np.testing.assert_allclose(
        b.x_test, b.preprocessor.transform(raw[split.test]).astype("f4"))
    assert abs(b.y_train.mean() - 0.5) < 1e-9, "SMOTE must balance train"
    assert b.audit["sessions_shared_train_test"] == 0
    assert b.audit["test_synth_frac"] == 0.0
    print("2. pipeline B: disjoint sessions, train-only statistics, "
          "real test rows at the natural prior, balanced training set")


def check_fixed_partitions(ds: ex.FlowDataset) -> None:
    prepared = {key: ex.prepare_data(ds, spec, 42, CFG)
                for key, spec in SPECS.items()}
    n_group = ex.make_split(ds.labels, ds.groups, 42, CFG, True).test.size
    n_row = ex.make_split(ds.labels, ds.groups, 42, CFG, False).test.size
    for key in ("B+ID", "B+PREP", "B+SMOTE"):
        real = prepared[key].test_origin == 0
        assert real.sum() == n_group
        np.testing.assert_array_equal(prepared[key].y_test[real],
                                      prepared["B"].y_test)
    # B+SMOTE changes neither the preprocessing nor the real test rows.
    real = prepared["B+SMOTE"].test_origin == 0
    np.testing.assert_array_equal(prepared["B+SMOTE"].x_test[real],
                                  prepared["B"].x_test)
    for key in ("A", "A+ID"):
        real = prepared[key].test_origin == 0
        assert real.sum() == n_row
        np.testing.assert_array_equal(prepared[key].y_test[real],
                                      prepared["B+ROWSPLIT"].y_test)
    widths = {p.x_train.shape[1] for p in prepared.values()}
    assert len(widths) == 1, "all pipelines must share the input width"
    # A and B receive the same information: identifiers masked in both.
    n_behavior = len(ds.behavior_names)
    for key in ("A", "B", "B+PREP", "B+SMOTE", "B+ROWSPLIT"):
        assert not prepared[key].x_train[:, n_behavior:].any(), key
    for key in ("A+ID", "B+ID"):
        assert prepared[key].x_train[:, n_behavior:].any(), key

    a = prepared["A"]
    scaler = a.preprocessor.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_,
                               ds.design_matrix(False).mean(axis=0))
    assert abs(a.y_test.mean() - 0.5) < 0.04
    assert a.audit["test_rows_from_train_sessions"] > 0.9
    # Lineage frequencies expected from independent 70/15/15 assignment.
    assert abs(a.audit["train_synth_eval_parent_frac"] - 0.51) < 0.05
    assert abs(a.audit["test_synth_train_parent_frac"] - 0.91) < 0.05
    s = prepared["B+SMOTE"]
    assert s.audit["sessions_shared_train_test"] == 0
    assert 0.0 < s.audit["train_synth_eval_parent_frac"] < 0.51
    print("3. fixed partitions: pipelines with the same split unit score "
          "the same real rows; A and B get the same inputs; lineage "
          "frequencies match their expectations")


def check_smote(ds: ex.FlowDataset) -> None:
    features = StandardScaler().fit_transform(ds.design_matrix(False))
    labels = ds.labels
    out = ex.smote_with_lineage(features, labels, 3, CFG)
    counts = np.bincount(labels)
    assert out.features.shape[0] == counts.max() - counts.min()
    assert out.label == int(np.argmin(counts))
    assert (labels[out.seed_parent] == out.label).all()
    assert (labels[out.mate_parent] == out.label).all()
    seed, mate = features[out.seed_parent], features[out.mate_parent]
    direction = mate - seed
    norm2 = np.maximum((direction ** 2).sum(axis=1), 1e-12)
    u = ((out.features - seed) * direction).sum(axis=1) / norm2
    np.testing.assert_allclose(out.features, seed + u[:, None] * direction,
                               atol=1e-8)
    assert (u > -1e-9).all() and (u < 1 + 1e-9).all()
    # The mate must be one of the k nearest minority neighbours.
    minority = np.flatnonzero(labels == out.label)
    sample = np.random.default_rng(0).choice(out.seed_parent.size, 200)
    for i in sample:
        dist = np.linalg.norm(features[minority]
                              - features[out.seed_parent[i]], axis=1)
        nearest = minority[np.argsort(dist)[: CFG.smote_k_neighbors + 1]]
        assert out.mate_parent[i] in nearest
    message = "4. SMOTE: synthetic rows lie between two minority parents"
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError:
        print(message + " (imbalanced-learn not installed: reference "
              "comparison skipped)")
        return
    reference, _ = SMOTE(random_state=3, k_neighbors=5).fit_resample(
        features, labels)
    reference = reference[labels.size:]
    assert reference.shape == out.features.shape
    scale = features[labels == out.label].std(axis=0) + 1e-9
    gap_mean = np.abs(reference.mean(axis=0)
                      - out.features.mean(axis=0)) / scale
    gap_std = np.abs(reference.std(axis=0) - out.features.std(axis=0))
    assert gap_mean.max() < 0.08 and (gap_std / scale).max() < 0.08
    print(message + "; distribution matches imbalanced-learn's SMOTE")


def check_literal_order(ds: ex.FlowDataset, ext: ex.FlowDataset) -> None:
    """Pipeline A against the literal 'scale, SMOTE, shuffle, split'."""
    prevalence = float(ds.labels.mean())
    seeds = range(42, 48)
    scoped = [ex.run_single(ds, ext, SPECS["A"], s, CFG, prevalence, DEVICE)
              for s in seeds]
    literal = []
    for seed in seeds:
        scaled = StandardScaler().fit_transform(ds.design_matrix(False))
        out = ex.smote_with_lineage(scaled, ds.labels, seed, CFG)
        x = np.vstack([scaled, out.features]).astype(np.float32)
        y = np.concatenate([ds.labels, np.full(out.features.shape[0],
                                               out.label)])
        outer = ShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        train, rest = next(outer.split(x))
        inner = ShuffleSplit(n_splits=1, test_size=0.5,
                             random_state=seed + 1)
        val, test = (rest[i] for i in next(inner.split(rest)))
        data = ex.PreparedData(x[train], y[train], x[val], y[val], x[test],
                               y[test], np.zeros(test.size, dtype=np.int64),
                               None, {})  # type: ignore[arg-type]
        model, _ = ex.train_model(data, seed, CFG, DEVICE)
        literal.append(ex.f1_pair(y[test], ex.predict_labels(
            model, x[test], DEVICE))[0])
    mine = np.array([r["rep_macro_f1"] for r in scoped])
    theirs = np.array(literal)
    gap = abs(mine.mean() - theirs.mean())
    spread = max(mine.std(ddof=1), theirs.std(ddof=1))
    assert gap < max(0.01, 2 * spread), (mine, theirs)
    print(f"5. pipeline A reproduces the literal order: reported Macro-F1 "
          f"{mine.mean():.4f} vs {theirs.mean():.4f} over {len(mine)} seeds")


def check_guard(ds: ex.FlowDataset) -> None:
    original = ex.make_split
    ex.make_split = (lambda labels, groups, seed, cfg, by_group:
                     original(labels, groups, seed, cfg, False))
    try:
        ex.prepare_data(ds, SPECS["B"], 42, CFG)
    except RuntimeError as error:
        print(f"6. guard: a leaking control is refused ({error})")
    else:
        raise AssertionError("the guard did not fire")
    finally:
        ex.make_split = original


def check_scores(ds: ex.FlowDataset, ext: ex.FlowDataset) -> None:
    # Worked example: TPR 0.90, TNR 0.95.
    y = np.r_[np.ones(1000), np.zeros(9000)].astype(int)
    pred = np.r_[np.ones(900), np.zeros(100), np.ones(450),
                 np.zeros(8550)].astype(int)
    macro, attack = ex.standardised_f1(y, pred, 0.10)
    assert math.isclose(attack, 0.7660, abs_tol=5e-5)
    assert math.isclose(macro, 0.8674, abs_tol=5e-5)
    assert math.isclose(attack, f1_score(y, pred))
    assert math.isclose(macro, f1_score(y, pred, average="macro"))
    macro50, attack50 = ex.standardised_f1(y, pred, 0.50)
    assert math.isclose(attack50, 0.9231, abs_tol=5e-5)
    assert math.isclose(macro50, 0.92495, abs_tol=5e-5)
    prevalence = float(ds.labels.mean())
    first = ex.run_single(ds, ext, SPECS["B"], 42, CFG, prevalence, DEVICE)
    again = ex.run_single(ds, ext, SPECS["B"], 42, CFG, prevalence, DEVICE)
    assert all(first[k] == again[k] or (first[k] != first[k])
               for k in first), "same seed must reproduce the same record"
    other = ex.run_single(ds, ext, SPECS["B"], 43, CFG, prevalence, DEVICE)
    assert other["rep_macro_f1"] != first["rep_macro_f1"]
    # B has no synthetic test rows: internal and real scopes coincide.
    assert first["int_macro_f1"] == first["real_macro_f1"]
    # The reported rates are the ones behind the standardised F1, and the
    # AUROC is a valid, better-than-chance ranking score.
    for scope in ("real", "ext"):
        tpr, tnr = first[f"{scope}_tpr"], first[f"{scope}_tnr"]
        tp, fn = prevalence * tpr, prevalence * (1 - tpr)
        tn, fp = (1 - prevalence) * tnr, (1 - prevalence) * (1 - tnr)
        macro = (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fn + fp)) / 2
        assert math.isclose(macro, first[f"{scope}_macro_f1"], abs_tol=1e-12)
        assert 0.5 < first[f"{scope}_auroc"] <= 1.0
    assert first["rep_auroc"] == first["real_auroc"], "B: no synthetic rows"
    logits = np.array([-2.0, -0.5, 0.0, 0.3, 1.5, -1.0])
    truth = np.array([0, 0, 1, 1, 1, 1])
    tpr, tnr, auroc = ex.operating_point(truth, logits)
    assert (tpr, tnr) == (0.75, 1.0) and math.isclose(auroc, 0.875)
    smote = ex.run_single(ds, ext, SPECS["B+SMOTE"], 42, CFG, prevalence,
                          DEVICE)
    table = ex.add_optimism_columns(pd.DataFrame([first, smote]))
    for metric in ex.METRICS:
        parts = (table[f"opt_prior_{metric}"] + table[f"opt_synth_{metric}"]
                 + table[f"opt_real_{metric}"])
        np.testing.assert_allclose(parts, table[f"opt_{metric}"])
    assert table["opt_prior_macro_f1"][1] > 0.02, "balanced test inflates F1"
    ex.seed_everything(5)
    one = ex.TabularMLP(31, CFG.hidden_dims, CFG.dropout)
    ex.seed_everything(5)
    two = ex.TabularMLP(31, CFG.hidden_dims, CFG.dropout)
    assert all(torch.equal(a, b) for a, b in zip(
        one.state_dict().values(), two.state_dict().values()))
    print("7. scores: standardised F1 matches the worked example and the "
          "raw F1 at the actual prior; TPR/TNR reproduce it and AUROC is "
          "correct; optimism components add up; runs are deterministic "
          "and start from identical weights")


def check_statistics() -> None:
    rng = np.random.default_rng(0)
    b = rng.normal(0.80, 0.03, 30)
    a = b + rng.normal(0.10, 0.02, 30)
    cfg = ex.ExperimentConfig()
    out = ex.paired_comparison(a, b, cfg)
    ref = stats.ttest_rel(a, b)
    assert out["test"] == "paired t-test"
    assert math.isclose(out["statistic"], ref.statistic)
    assert math.isclose(out["p_value"], ref.pvalue)
    d = a - b
    low, high = stats.t.interval(0.95, 29, loc=d.mean(), scale=stats.sem(d))
    assert math.isclose(out["ci95"][0], low)
    assert math.isclose(out["ci95"][1], high)
    corrected = d.mean() / math.sqrt((1 / 30 + 0.15 / 0.70) * d.var(ddof=1))
    assert math.isclose(out["corrected_t"], corrected)
    assert out["corrected_p"] > out["p_value"]
    skewed = np.r_[rng.exponential(0.02, 29), 0.9]
    out = ex.paired_comparison(b + skewed, b, cfg)
    assert out["test"].startswith("Wilcoxon")
    assert math.isclose(out["p_value"], stats.wilcoxon(skewed).pvalue)
    assert ex.paired_comparison(b, b, cfg)["p_value"] == 1.0
    np.testing.assert_allclose(ex.holm_adjust([0.01, 0.04, 0.03]),
                               [0.03, 0.06, 0.06])
    print("8. statistics: paired t-test, Wilcoxon, confidence interval, "
          "corrected resampled t-test and Holm match reference values")


def check_missing_values(ds: ex.FlowDataset) -> None:
    rng = np.random.default_rng(1)
    behavior = ds.behavior.copy()
    holes = rng.random(behavior.shape) < 0.05
    behavior[holes] = np.nan
    dirty = replace(ds, behavior=behavior)
    split = ex.make_split(dirty.labels, dirty.groups, 42, CFG, True)
    raw = dirty.design_matrix(False)
    for key, rows in (("B", split.train), ("B+PREP", slice(None))):
        prepared = ex.prepare_data(dirty, SPECS[key], 42, CFG)
        imputer = prepared.preprocessor.named_steps["simpleimputer"]
        np.testing.assert_allclose(
            imputer.statistics_[: behavior.shape[1]],
            np.nanmedian(raw[rows][:, : behavior.shape[1]], axis=0))
        assert np.isfinite(prepared.x_train).all()
        assert np.isfinite(prepared.x_test).all()
    values, names = ex.encode_identifier(
        pd.Series(["10.0.0.1"] * 199 + ["bad"]), "ip")
    assert values.shape == (200, 4) and np.isnan(values[-1]).all()
    values, names = ex.encode_identifier(
        pd.Series(["2020-01-14 15:49:11", "2020-01-14 15:49:12"]), "ts")
    assert values[1, 0] - values[0, 0] == 1.0
    sparse = pd.DataFrame({"label": [0, 1] * 50, "a": np.arange(100.0),
                           "sparse": [np.nan] * 60 + list(range(40)),
                           "text": ["x"] * 100})
    schema = ex.resolve_schema(sparse, ex.SchemaOptions(session_col="a"))
    assert schema.features == ("sparse",) and schema.excluded == ("text",)
    print("9. missing values: medians come from training rows in B and "
          "from all rows under global preprocessing; sparse numeric "
          "columns are kept, malformed identifiers become missing")


def check_identifier_only(ds: ex.FlowDataset) -> None:
    """ID-ONLY: control protocol, no behavioural information at all."""
    spec, control = SPECS["ID-ONLY"], SPECS["B"]
    assert (spec.use_identifiers and not spec.use_behaviour
            and spec.group_split and not spec.global_smote
            and not spec.global_preprocessing)
    n_behaviour = len(ds.behavior_names)
    matrix = ds.design_matrix(True, False)
    assert matrix.shape == ds.design_matrix(False).shape
    assert not matrix[:, :n_behaviour].any()
    np.testing.assert_array_equal(matrix[:, n_behaviour:], ds.identifiers)
    data = ex.prepare_data(ds, spec, 3, CFG)
    reference = ex.prepare_data(ds, control, 3, CFG)
    # Same partition of the real rows as the control, different inputs.
    np.testing.assert_array_equal(data.y_test, reference.y_test)
    assert not data.x_test[:, :n_behaviour].any()
    assert not reference.x_test[:, n_behaviour:].any()
    assert all(pipeline.use_behaviour or pipeline.key == "ID-ONLY"
               for pipeline in ex.DESIGNS["full"])
    assert "ID-ONLY" in {pipeline.key for pipeline in ex.DESIGNS["factorial"]}
    print("10. ID-ONLY: the control's partition and protocol, behavioural "
          "inputs constant zero, shortcut candidates intact")


def check_model_families(ds: ex.FlowDataset, ext: ex.FlowDataset) -> None:
    """Every family: finite logits, one decision rule, replayable."""
    data = ex.prepare_data(ds, SPECS["B"], 5, CFG)
    scores = {}
    for family in ex.MODEL_FAMILIES:
        cfg = replace(CFG, model=family, rf_trees=40, xgb_rounds=60,
                      max_epochs=4, n_jobs=1)
        score, training = ex.fit_model(data, 5, cfg, DEVICE)
        logits = score(data.x_test)
        again, _ = ex.fit_model(data, 5, cfg, DEVICE)
        np.testing.assert_array_equal(logits, again(data.x_test))
        assert logits.shape == data.y_test.shape and logits.dtype == float
        assert np.isfinite(logits).all()
        assert {"best_epoch", "epochs_run", "best_val_loss"} <= set(training)
        assert math.isfinite(training["best_val_loss"])
        scores[family] = ex.f1_pair(data.y_test, ex.to_labels(logits))[0]
        assert scores[family] > 0.6, (family, scores[family])
        record = ex.run_single(ds, ext, SPECS["A"], 5, cfg, 0.15, DEVICE)
        assert record["rep_macro_f1"] > record["ext_macro_f1"], family
    # The shared rule "logit >= 0" is each library's own p >= 0.5.
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    forest = RandomForestClassifier(n_estimators=40, random_state=5,
                                    n_jobs=1).fit(data.x_train, data.y_train)
    cfg = replace(CFG, model="rf", rf_trees=40, n_jobs=1)
    score, _ = ex.fit_model(data, 5, cfg, DEVICE)
    probability = forest.predict_proba(data.x_test)[:, 1]
    np.testing.assert_array_equal(ex.to_labels(score(data.x_test)),
                                  (probability >= 0.5).astype(int))
    linear = LogisticRegression(C=CFG.logreg_c, max_iter=CFG.logreg_max_iter,
                                random_state=5).fit(
        data.x_train.astype(np.float64), data.y_train)
    score, _ = ex.fit_model(data, 5, replace(CFG, model="logreg"), DEVICE)
    np.testing.assert_array_equal(
        ex.to_labels(score(data.x_test)),
        linear.predict(data.x_test.astype(np.float64)))
    np.testing.assert_allclose(
        ex.log_loss_of(np.array([1, 0]), np.array([0.0, 0.0])), math.log(2))
    # The CNN accepts any input width, including a single feature.
    for width in (1, 2, 5, 33):
        network = ex.TabularCNN(width, (4, 8), 3, 6, 0.1).eval()
        assert network(torch.zeros(3, width)).shape == (3,)
    print("11. classifier families: " + ", ".join(
        f"{family} {value:.3f}" for family, value in scores.items())
        + " (Macro-F1, pipeline B); replayable, one decision rule, A "
        "reports more than it achieves externally in every family")


def check_calibration() -> None:
    """Prior correction and calibration error on a case with known truth."""
    assert math.isclose(ex.prior_shift_offset(0.5, 0.2), math.log(0.25))
    assert ex.prior_shift_offset(0.3, 0.3) == 0.0
    # Worked example: two bins, weights that move the prior from 0.5 to 0.2.
    y_true = np.array([1, 1, 0, 0])
    logits = np.log(np.array([0.9, 0.6, 0.4, 0.1])
                    / (1 - np.array([0.9, 0.6, 0.4, 0.1])))
    ece, brier = ex.calibration_at(y_true, logits, 0.5, 2)
    assert math.isclose(ece, 0.5 * abs(1 - 0.75) + 0.5 * abs(0 - 0.25))
    assert math.isclose(brier, (0.01 + 0.16 + 0.16 + 0.01) / 4)
    ece, brier = ex.calibration_at(y_true, logits, 0.2, 2)
    # weights: positives 0.2/0.5 = 0.4 each, negatives 0.8/0.5 = 1.6 each
    assert math.isclose(ece, (0.8 * abs(1 - 0.75) + 3.2 * abs(0 - 0.25)) / 4)
    assert math.isclose(brier, (0.4 * (0.01 + 0.16) + 1.6 * (0.16 + 0.01))
                        / 4)
    assert all(map(math.isnan, ex.calibration_at(
        np.zeros(3, dtype=int), np.zeros(3), 0.2, 5)))
    # Exact posterior of two unit Gaussians under a balanced prior, scored
    # on data with 10% positives: miscalibrated before the correction,
    # calibrated after it.
    rng = np.random.default_rng(0)
    y_true = (rng.random(200_000) < 0.10).astype(int)
    x = rng.normal(np.where(y_true == 1, 1.0, -1.0), 1.0)
    balanced_logit = 2.0 * x
    share = float(y_true.mean())
    raw, _ = ex.calibration_at(y_true, balanced_logit, share, 15)
    offset = ex.prior_shift_offset(0.5, share)
    corrected, _ = ex.calibration_at(y_true, balanced_logit + offset,
                                     share, 15)
    assert raw > 0.10 and corrected < 0.01, (raw, corrected)
    # Re-weighting a balanced sample to the same prior gives the same
    # answer as scoring a sample that has that prior.
    y_bal = np.repeat([0, 1], 100_000)
    x_bal = rng.normal(np.where(y_bal == 1, 1.0, -1.0), 1.0)
    weighted, _ = ex.calibration_at(y_bal, 2.0 * x_bal, share, 15)
    assert abs(weighted - raw) < 0.01, (weighted, raw)
    print(f"12. calibration: worked examples exact; ECE of a balanced-"
          f"prior posterior at 10% prevalence {raw:.3f} -> "
          f"{corrected:.3f} after the analytic prior correction")


def main() -> None:
    dataset, external = build()
    check_generator()
    check_control(dataset)
    check_fixed_partitions(dataset)
    check_smote(dataset)
    check_literal_order(dataset, external)
    check_guard(dataset)
    check_scores(dataset, external)
    check_statistics()
    check_missing_values(dataset)
    check_identifier_only(dataset)
    check_model_families(dataset, external)
    check_calibration()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
