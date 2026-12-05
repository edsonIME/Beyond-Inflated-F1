#!/usr/bin/env python3
"""Post-campaign M4/M6 diagnostics using the frozen IDS experiment.

Run outside the original campaign directory. No original files are written.
M6 fingerprints use the original adapter implementation on reloaded raw
prepared rows, not on the log-transformed or imputed model inputs.
M4 changes only the feature-subsampling setting on the full original schema.
All refits retain historical seeds, splits, preprocessing and operating points.
"""
from __future__ import annotations

import argparse
import dataclasses
import functools
import hashlib
import importlib.util
import json
import math
import platform
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

ENGINE_HASH = "b199492f53872d26d1821f9f08a19f52f659b03a9c3b02a4b3a4c55a4b8b8eed"
ADAPTER_HASH = "985261d598316c39884c462d71aa2d31414764af84d0d199244dacd820299e61"
MODELS = ("logreg", "rf", "xgb", "mlp", "cnn")
M6_BENCHMARKS = ("tqhc2", "hikari")
M4_BENCHMARKS = ("pqc_shift", "doh_loro_cloudflare", "tqhc2_loto_C")
TOLERANCE = 1e-6
BRIER_TOLERANCE = 1e-9


def sha256(path: Path) -> str:
    """Hash a file without loading its complete contents into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    """Read a historical manifest or a diagnostic checkpoint."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(path: Path, name: str, expected: str) -> ModuleType:
    """Load only the exact frozen source; do not write bytecode caches."""
    if sha256(path) != expected:
        raise ValueError(f"Frozen source hash mismatch: {path}")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def atomic_json(path: Path, data: dict[str, Any]) -> None:
    """Write a checkpoint atomically; encode undefined metrics as null."""
    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, np.generic):
            return clean(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def config_from(engine: ModuleType, record: dict[str, Any]) -> Any:
    """Restore every archived configuration field, including model settings."""
    cfg = record["config"]
    expected = {field.name for field in dataclasses.fields(engine.ExperimentConfig)}
    if set(cfg) != expected:
        raise ValueError("Recorded configuration fields differ from the engine")
    return engine.ExperimentConfig(**{
        key: tuple(value) if isinstance(value, list) else value
        for key, value in cfg.items()
    })


def runtime_versions() -> dict[str, str]:
    """Record versions affecting replay, including accelerator libraries."""
    import torch
    import sklearn
    import xgboost
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "torch": torch.__version__,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}


def load_data(root: Path, engine: ModuleType, adapter: ModuleType,
              benchmark: str, manifest: dict[str, Any], cfg: Any
              ) -> tuple[Any, Any, np.ndarray, dict[str, Any]]:
    """Rebuild the original model inputs and row-aligned recurrence mask."""
    inputs = manifest["inputs"]
    historic_twins = None
    if not inputs:
        if benchmark != "synthetic":
            raise ValueError("Missing input records for a real benchmark")
        synthetic = engine.SyntheticConfig(**manifest["synthetic_config"])
        frame = engine.generate_synthetic_https_flows(synthetic, cfg.data_seed)
        held = engine.generate_synthetic_https_flows(
            synthetic, cfg.data_seed + 1, external=True)
        options = engine.build_schema_options(engine.parse_args(["--model", cfg.model]))
        columns = manifest["dataset"]["behavior_features"]
        input_hashes = {}
        report_hash = schema_hash = None
    else:
        if len(inputs) != 2:
            raise ValueError("Expected one benchmark CSV and one held-out CSV")
        files = [root / item["path"] for item in inputs]
        input_hashes = {}
        for path, item in zip(files, inputs):
            observed = sha256(path)
            if observed != item["sha256"]:
                raise ValueError(f"Prepared file hash mismatch: {path}")
            input_hashes[str(path)] = observed
        schema_path = files[0].with_name(benchmark + "_schema.json")
        report_path = files[0].with_name(benchmark + "_report.json")
        schema_hash, report_hash = sha256(schema_path), sha256(report_path)
        report = read_json(report_path)
        columns = report["behaviour_columns"]
        historic_twins = int(report["external_rows_with_benchmark_twin"])
        options = engine.build_schema_options(engine.parse_args([
            "--csv", str(files[0]), "--schema", str(schema_path),
            "--model", cfg.model]))
        frame = engine.read_flow_csvs([files[0]])
        held = engine.read_flow_csvs([files[1]])
        if len(frame) != report["benchmark"]["rows"] or len(held) != report["external"]["rows"]:
            raise ValueError(f"Adapter report row counts differ: {benchmark}")
    schema = engine.resolve_schema(frame, options)
    if list(schema.features) != manifest["dataset"]["behavior_features"]:
        raise ValueError(f"Recorded behavioural schema differs: {benchmark}")
    data = engine.build_dataset(frame, schema, options, cfg, "benchmark")
    external = engine.build_dataset(held, schema, options, cfg, "held-out",
                                    data.info["identifier_kinds"])
    # The original 20 configurations drop no all-missing rows. Refuse to
    # guess row alignment if any row is removed or reordered during loading.
    for built, raw, key in ((data, frame, "dataset"), (external, held, "external")):
        expected = manifest[key]
        for field in ("rows", "attack_rows", "sessions", "behavior_features",
                      "identifier_features", "identifier_kinds"):
            if built.info[field] != expected[field]:
                raise ValueError(f"Manifest mismatch {benchmark}/{key}/{field}")
        labels = engine.binarise_labels(raw[schema.label], options.benign_labels)
        if len(raw) != len(built.labels) or not np.array_equal(labels, built.labels):
            raise ValueError(f"Cannot establish raw-row alignment: {benchmark}/{key}")
    # The archived adapter hashes raw behaviour rounded to three decimals.
    # The historical report was computed before CSV serialization; reloading
    # can in principle change boundary-rounding results. Keep both counts.
    prints = adapter.fingerprint_rows(frame, columns, decimals=3)
    other = adapter.fingerprint_rows(held, columns, decimals=3)
    mask = np.isin(other, np.unique(prints))
    count = int(mask.sum())
    metadata = {"benchmark": benchmark, "benchmark_rows": len(frame),
                "heldout_rows": len(held), "fingerprint_columns": len(columns),
                "model_behaviour_columns": len(schema.features),
                "fingerprint_schema_matches_model": list(columns) == list(schema.features),
                "adapter_report_recurrent": historic_twins,
                "reloaded_recurrent": count,
                "adapter_count_matches": None if historic_twins is None else count == historic_twins,
                "schema_sha256": schema_hash, "report_sha256": report_hash,
                "input_hashes": input_hashes}
    return data, external, mask, metadata


def count_rows(benchmark: str, labels: np.ndarray, mask: np.ndarray,
               metadata: dict[str, Any]) -> list[dict[str, Any]]:
    """Count recurrent and non-recurrent held-out rows within each class."""
    rows = []
    for label, select in (("all", np.ones(len(labels), dtype=bool)),
                          ("benign", labels == 0), ("attack", labels == 1)):
        total = int(select.sum())
        recurrent = int((select & mask).sum())
        rows.append({"benchmark": benchmark, "class": label,
                     "heldout_rows": total, "recurrent_rows": recurrent,
                     "nonrecurrent_rows": total - recurrent,
                     "recurrent_fraction": recurrent / total if total else None,
                     "adapter_report_recurrent_all": metadata["adapter_report_recurrent"],
                     "adapter_count_matches": metadata["adapter_count_matches"],
                     "fingerprint_schema_matches_model": metadata["fingerprint_schema_matches_model"]})
    return rows


def metrics(engine: ModuleType, labels: np.ndarray, logits: np.ndarray,
            prevalence: float, bins: int) -> dict[str, Any]:
    """Return fixed-threshold scores; mark two-class metrics as undefined if needed."""
    decisions = engine.to_labels(logits)
    pos, neg = labels == 1, labels == 0
    both = bool(pos.any() and neg.any())
    macro, attack = engine.standardised_f1(labels, decisions, prevalence) if both else (None, None)
    auc = engine.operating_point(labels, logits)[2] if both else None
    brier = engine.calibration_at(labels, logits, prevalence, bins)[1] if both else None
    return {"rows": len(labels), "attack_rows": int(pos.sum()),
            "benign_rows": int(neg.sum()), "macro_f1": macro, "attack_f1": attack,
            "tpr": float(decisions[pos].mean()) if pos.any() else None,
            "tnr": float(1 - decisions[neg].mean()) if neg.any() else None,
            "auroc": auc, "brier": brier, "both_classes": both,
            "near_threshold_rows": int((np.abs(logits) <= 1e-9).sum())}


def check_fidelity(observed: dict[str, Any], historical: pd.Series,
                   prefix: str) -> dict[str, Any]:
    """Compare aggregate scores with archived values; never silently accept ties."""
    gaps = {metric: abs(float(observed[metric]) - float(historical[f"{prefix}_{metric}"]))
            for metric in ("macro_f1", "attack_f1", "tpr", "tnr", "auroc", "brier")}
    passed = all(math.isfinite(value) and value <= (
        BRIER_TOLERANCE if name == "brier" else TOLERANCE)
        for name, value in gaps.items())
    return {"pass": passed, "gaps": gaps}


def fit_score(engine: ModuleType, prepared: Any, cfg: Any, spec: Any,
              seed: int, outside: Any, device: Any, prevalence: float,
              alternate: bool = False) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Refit the frozen learner; change only column subsampling for M4."""
    original_rf = engine.RandomForestClassifier
    if alternate and cfg.model == "rf":
        # The frozen engine constructs RF internally. Patch the constructor
        # in memory only and restore it immediately after the single fit.
        engine.RandomForestClassifier = functools.partial(original_rf, max_features=None)
    fit_cfg = dataclasses.replace(cfg, xgb_colsample=1.0) if alternate and cfg.model == "xgb" else cfg
    try:
        scorer, _ = engine.fit_model(prepared, seed, fit_cfg, device)
    finally:
        engine.RandomForestClassifier = original_rf
    matrix = prepared.preprocessor.transform(outside.design_matrix(
        spec.use_identifiers, spec.use_behaviour)).astype(np.float32)
    held_logits = np.asarray(scorer(matrix), dtype=np.float64)
    real = prepared.test_origin == 0
    test_logits = np.asarray(scorer(prepared.x_test), dtype=np.float64)
    return (held_logits, metrics(engine, outside.labels, held_logits, prevalence, cfg.calibration_bins),
            metrics(engine, prepared.y_test[real], test_logits[real], prevalence, cfg.calibration_bins))


def run(args: argparse.Namespace) -> int:
    """Execute one isolated diagnostic phase and write auditable checkpoints."""
    root, out = args.root.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Output must be outside the frozen campaign directory")
    engine = load_module(root / "https_ids_leakage_experiment.py", "frozen_ids", ENGINE_HASH)
    adapter = load_module(root / "prepare_datasets.py", "frozen_adapter", ADAPTER_HASH)
    import torch
    benchmarks = args.benchmarks or (sorted(p.parent.parent.name for p in (root / "results").glob("*/logreg/summary.json"))
                    if args.mode == "counts" else list(M6_BENCHMARKS if args.mode == "m6" else M4_BENCHMARKS))
    models = args.models or list(MODELS if args.mode == "m6" else ("rf", "xgb") if args.mode == "m4" else ("logreg",))
    if args.mode == "counts" and models != ["logreg"]:
        raise ValueError("Counts uses the LogReg manifest only")
    if args.mode == "m4" and not set(models) <= {"rf", "xgb"}:
        raise ValueError("M4 is defined for tree ensembles only")
    if len(set(benchmarks)) != len(benchmarks) or len(set(models)) != len(models):
        raise ValueError("Duplicate benchmark or model")
    if not benchmarks or (args.mode == "counts" and args.benchmarks is None and len(benchmarks) != 20):
        raise ValueError("Expected 20 archived benchmarks for the full counts phase")
    versions = runtime_versions()
    # Bind output checkpoints to script, original manifests, versions and plan.
    sources = {}
    for benchmark in benchmarks:
        for model in models:
            folder = root / "results" / benchmark / model
            for filename in ("summary.json", "runs.csv"):
                path = folder / filename
                sources[str(path.relative_to(root))] = sha256(path)
            for entry in read_json(folder / "summary.json")["inputs"]:
                path = root / entry["path"]
                if entry["path"] not in sources:
                    digest = sha256(path)
                    if digest != entry["sha256"]:
                        raise ValueError(f"Prepared file hash mismatch: {path}")
                    sources[entry["path"]] = digest
                elif sources[entry["path"]] != entry["sha256"]:
                    raise ValueError(f"Input hash differs between manifests: {path}")
                if path.name.endswith("_benchmark.csv"):
                    for suffix in ("_schema.json", "_report.json"):
                        companion = path.with_name(benchmark + suffix)
                        sources[str(companion.relative_to(root))] = sha256(companion)
    plan = {"mode": args.mode, "root": str(root), "benchmarks": benchmarks,
            "models": models, "seed_limit": args.seed_limit, "versions": versions,
            "engine_sha256": ENGINE_HASH, "adapter_sha256": ADAPTER_HASH,
            "script_sha256": sha256(Path(__file__)), "sources": sources,
            "scope": "post-campaign exploratory diagnostics"}
    out.mkdir(parents=True, exist_ok=True)
    plan_file = out / "plan.json"
    if plan_file.exists():
        if read_json(plan_file) != plan:
            raise ValueError("Existing output plan differs; choose a new --out")
    elif any(out.iterdir()):
        raise ValueError("Output directory is non-empty without a matching plan")
    else:
        atomic_json(plan_file, plan)
    checks = out / "checkpoints"
    checks.mkdir(exist_ok=True)
    counts, detailed, provenance = [], [], []
    failures = 0
    for benchmark in benchmarks:
        for model in models:
            folder = root / "results" / benchmark / model
            manifest = read_json(folder / "summary.json")
            cfg = config_from(engine, manifest)
            if args.mode != "counts":
                # Do not equate a different library stack with a faithful refit.
                mismatches = {k: (manifest["environment"].get(k), v) for k, v in versions.items()
                              if manifest["environment"].get(k) != v}
                if mismatches:
                    raise ValueError(f"Historical environment differs: {mismatches}")
            data, outside, mask, meta = load_data(root, engine, adapter, benchmark, manifest, cfg)
            provenance.append({**meta, "model": model})
            if args.mode == "counts":
                counts.extend(count_rows(benchmark, outside.labels, mask, meta))
                print(f"[COUNT] {benchmark}: {mask.sum()}/{len(mask)}; archived={meta['adapter_report_recurrent']}", flush=True)
                continue
            if args.mode == "m6" and meta["adapter_count_matches"] is False:
                raise ValueError(f"Recurrence differs from adapter report for {benchmark}; review counts before refitting")
            if args.mode == "m6" and not meta["fingerprint_schema_matches_model"]:
                raise ValueError(f"Fingerprint/model schema differs for {benchmark}; review before refitting")
            torch.set_num_threads(cfg.n_jobs if cfg.n_jobs > 0 else torch.get_num_threads())
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            device = torch.device(manifest["environment"]["device"])
            if device.type == "cuda" and not torch.cuda.is_available():
                raise ValueError("Original CUDA device is required")
            prevalence = float(manifest["reference_prevalence"])
            historical = pd.read_csv(folder / "runs.csv")
            seeds = manifest["seeds"]
            if seeds != list(range(42, 72)):
                raise ValueError("Unexpected seed sequence")
            if args.seed_limit:
                seeds = seeds[:args.seed_limit]
            keys = ("B",) if args.mode == "m6" else ("B", "B+ID")
            specs = {item["key"]: engine.PipelineSpec(**item) for item in manifest["pipelines"]}
            for seed in seeds:
                for key in keys:
                    checkpoint = checks / f"{benchmark}__{model}__{key}__{seed}.json"
                    if checkpoint.exists():
                        record = read_json(checkpoint)
                    else:
                        selected = historical[(historical.seed == seed) & (historical.pipeline == key)]
                        if len(selected) != 1:
                            raise ValueError("Historical seed/pipeline not unique")
                        old = selected.iloc[0]
                        spec = specs[key]
                        prepared = engine.prepare_data(data, spec, seed, cfg)
                        for size in ("n_train", "n_val", "n_test"):
                            if int(prepared.audit[size]) != int(old[size]):
                                raise ValueError(f"Historical partition size mismatch: {size}")
                        logits, full, real = fit_score(engine, prepared, cfg, spec, seed,
                                                       outside, device, prevalence)
                        ext_check = check_fidelity(full, old, "ext")
                        real_check = check_fidelity(real, old, "real")
                        faithful = ext_check["pass"] and real_check["pass"]
                        record = {"benchmark": benchmark, "model": model, "seed": seed,
                                  "pipeline": key, "reference_prevalence": prevalence,
                                  "fidelity_pass": faithful, "heldout_fidelity": ext_check,
                                  "real_fidelity": real_check, "historical_heldout_macro_f1": float(old.ext_macro_f1),
                                  "original_full": full, "original_real": real}
                        if args.mode == "m6":
                            record["subsets"] = {name: metrics(engine, outside.labels[subset], logits[subset], prevalence, cfg.calibration_bins)
                                for name, subset in (("recurrent", mask), ("nonrecurrent", ~mask))}
                        else:
                            _, alt_full, alt_real = fit_score(engine, prepared, cfg, spec, seed,
                                                              outside, device, prevalence, alternate=True)
                            record["alternate_full"], record["alternate_real"] = alt_full, alt_real
                        atomic_json(checkpoint, record)
                    detailed.append(record)
                    failures += int(not record["fidelity_pass"])
                    print(f"[{ 'PASS' if record['fidelity_pass'] else 'REVIEW'}] {benchmark}/{model}/{key}/{seed}", flush=True)
    atomic_json(out / "data_provenance.json", {"records": provenance})
    if args.mode == "counts":
        table = pd.DataFrame(counts)
        table.to_csv(out / "recurrence_counts.csv", index=False)
        mismatch = [item["benchmark"] for item in provenance if item["adapter_count_matches"] is False]
        schema_diff = [item["benchmark"] for item in provenance if not item["fingerprint_schema_matches_model"]]
        atomic_json(out / "audit.json", {"status": "REVIEW" if mismatch or schema_diff else "PASS",
                    "benchmarks": len(benchmarks), "records": len(table),
                    "adapter_count_mismatches": mismatch, "fingerprint_schema_differences": schema_diff})
        return int(bool(mismatch or schema_diff))
    flat = []
    for record in detailed:
        ids = {k: record[k] for k in ("benchmark", "model", "seed", "pipeline", "fidelity_pass", "reference_prevalence")}
        groups = {"original_full": record["original_full"], "original_real": record["original_real"]}
        groups.update(record.get("subsets", {}))
        if args.mode == "m4":
            groups.update({"alternate_full": record["alternate_full"], "alternate_real": record["alternate_real"]})
        for group, values in groups.items():
            flat.append({**ids, "scope": group, **values})
    table = pd.DataFrame(flat)
    for metric in ("macro_f1", "attack_f1", "tpr", "tnr", "auroc", "brier"):
        table[metric] = pd.to_numeric(table[metric], errors="raise")
    table.to_csv(out / "seed_metrics.csv", index=False)
    # Retain every seed, including failed fidelity checks. No selective removal.
    # Summaries are labelled provisional unless all original refits agree.
    summary = table.groupby(["benchmark", "model", "pipeline", "scope"]).agg(
        seeds=("seed", "size"), faithful_seeds=("fidelity_pass", "sum"),
        rows=("rows", "first"), attack_rows=("attack_rows", "first"),
        macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
        macro_f1_defined=("macro_f1", "count"), tpr_mean=("tpr", "mean"),
        tnr_mean=("tnr", "mean"), auroc_mean=("auroc", "mean")).reset_index()
    summary.to_csv(out / "summary_provisional.csv", index=False)
    if args.mode == "m4":
        levels = table[table.scope.isin(["original_full", "alternate_full"])].pivot(
            index=["benchmark", "model", "seed"], columns=["scope", "pipeline"], values="macro_f1")
        contrasts = pd.DataFrame(index=levels.index)
        contrasts["original_BID_minus_B"] = levels[("original_full", "B+ID")] - levels[("original_full", "B")]
        contrasts["alternate_BID_minus_B"] = levels[("alternate_full", "B+ID")] - levels[("alternate_full", "B")]
        contrasts["difference_of_contrasts"] = contrasts.alternate_BID_minus_B - contrasts.original_BID_minus_B
        contrasts.reset_index().to_csv(out / "m4_paired_contrasts.csv", index=False)
    status = "REVIEW" if failures else "PASS"
    atomic_json(out / "audit.json", {"status": status, "records": len(detailed),
                "failed_original_refits": failures, "seed_limit": args.seed_limit,
                "diagnostic_fits": len(detailed) * (2 if args.mode == "m4" else 1),
                "full_default_scope": args.seed_limit is None and args.models is None and args.benchmarks is None,
                "note": "Aggregate fidelity only; no saved-model or individual-prediction identity established."})
    print(f"[{status}] {len(detailed)} seed/pipeline records; {failures} fidelity flags", flush=True)
    return int(bool(failures))


def main() -> None:
    """Parse the diagnostic phase and optional explicitly bounded smoke test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("counts", "m6", "m4"), required=True)
    parser.add_argument("--benchmarks", nargs="+")
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--seed-limit", type=int, choices=range(1, 31))
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
