# Evaluation Validity in Encrypted-Traffic Intrusion Detection

Research artifact supporting a systematic investigation of data leakage, shortcut reliance, evaluation optimism, and distribution shift in encrypted-traffic intrusion detection. This research audits evaluation validity rather than proposing a new detector.

The research artifact is maintained independently of the title, publication venue, and editorial status of the associated manuscript. Artifact releases identify specific archived versions of the experimental software, results, and reproducibility materials.

**Authors:** Edson Barbosa de Souza, Paulo César Pellanda and Ronaldo Moreira Salles.

**Scope:** Recorded experimental campaigns, post-campaign validity diagnostics, reporting materials and supplementary PDF. An independent end-to-end reproduction has not yet been established. The historical experimental engine is version 3.0.1 and the reporting generator is version 3.0.2-dev; the artifact release identifier is separate.

## 1. Experimental scope

The main campaign crosses 20 scenarios (including the synthetic control), five classifier families (logistic regression, random forest, XGBoost, MLP and CNN), eight pipelines and 30 repetitions (seeds 42–71). The complementary campaigns use the three classical families.

| Campaign | Design | Model fits |
|---|---|---:|
| Main | 20 × 5 × 8 × 30 | 24,000 |
| S: shortcut-feature ablation | 62 arms × 3 × 5 pipelines × 30 | 27,900 |
| M: behavioral-feature ablation | 8 arms × 3 × 2 pipelines × 30 | 1,440 |
| P: grouped permutation reliance | 24 configurations × 2 pipelines × 30, plus 6 × 30 | 1,620 |
| Recurrence-stratified evaluation | 2 benchmarks × 5 families × 30 seeds | 300 |
| Tree feature-subsampling sensitivity | 3 benchmarks × 2 families × 2 pipelines × 2 learner configurations × 30 seeds | 720 |
| **Total** | Definitive campaigns, including reference refits and excluding pilot runs | **55,980** |

The P campaign uses five permutations per group, scope and seed; these evaluations do not represent additional model fits. The statistical reanalysis covers 7,200 contrasts and adds no model fits. The tree sensitivity campaign includes 360 reference refits and 360 alternative fits. Repetitions and refits are not independent datasets.

Main pipelines: `B`, `B+PREP`, `B+SMOTE`, `B+ROWSPLIT`, `A`, `B+ID`, `A+ID` and `ID-ONLY`. See the historical [main README](reproducibility/main/README_original.md) for their definitions and the frozen experiment source for implementation details. That README describes an earlier project state and should not be mistaken for the final campaign invocation.

## 2. Repository layout

- `src/main/`: seven historically verified Python scripts.
- `src/complementary/original/`: original complementary scripts.
- `src/complementary/revised/`: revised scripts, including the expanded block-P executor.
- `results/main/`: curated main campaign archive (historical archive with `paper/` excluded; all other member contents preserved).
- `results/complementary/`: frozen complementary archive, including pilot and definitive runs; use `block_S`, `block_M` and `block_P_v2` for the definitive results.
- `reporting/`: curated reporting archive without generated LaTeX, figure reproduction inputs and separately accessible reporting scripts. The revised `reporting/scripts/make_paper_tables.py` differs from `src/main/make_paper_tables.py`; preserve both.
- `results/validity_diagnostics/`: statistical reanalysis, recurrence and tree-subsampling records, and follow-up numerical summaries.
- `src/validity_diagnostics/`: preserved diagnostic and reanalysis scripts.
- `supplementary/`: supplementary document in PDF format.
- `reproducibility/`: historical environment, invocation, audit and checksum records.
- `reproduce_main.py`: a new convenience launcher that replays the recorded argument vectors with a user-defined data root. It is not part of the original experiment code.
- `requirements-research.txt`: candidate direct research dependencies, not a tested lockfile.

The curated main archive excludes the historical `paper/` directory (1,014 entries) and retains all 358 other entries byte for byte, including all 100 run tables (24,000 records) and the original audit. The original archive `FINAL_RESULTS_20261202_124936.zip` is retained outside the repository on the campaign VM (SHA-256: `7ea8d21d34bc9f301a48ea6fb0b225c2c04c9334f2482986461e28d8937b4267`). The curated archive has its own checksum and is not the original ZIP. The historical audit describes the original campaign; it is not a new independent reproduction. The distributed reporting derivative retains all 143 non-LaTeX members of the historical reporting archive, including 101 figure PDFs. Its 940 generated LaTeX members are excluded. See [reporting provenance](reporting/REPORTING_ARCHIVE_PROVENANCE.md) for both checksums and the scope of the transformation. The main manuscript and both LaTeX projects are excluded from the distributed artifact. Review reachable history and release assets before public distribution.

## Supplementary material

[Download the archived supplementary material (PDF)](supplementary/supplementary_material.pdf). It contains the detailed methodological specifications, numerical tables, validity diagnostics and limitations.

The archived supplementary document retains the manuscript title used at the time of the artifact release. Subsequent changes to the manuscript title or publication venue do not invalidate the archived experimental records.

The current manuscript-specific supplementary material accompanies the corresponding journal submission. The main manuscript PDF and LaTeX sources are not distributed.

## 3. Verify the distributed archives

Run from the repository root with Python 3.10 or later. The following check is read-only and does not train models.

```python
import hashlib
from pathlib import Path
import zipfile

# Check the distributed archive bytes and ZIP member integrity.
archives = {
    'results/main/FINAL_RESULTS_20261202_124936_NO_PAPER.zip':
        'c1898d2a458619a67363e7eaa0c2bf7e4563e1ef35d6af2201340d35c0fbcc1c',
    'reporting/FINAL_REPORTING_20261202_141548_NO_LATEX.zip':
        '1c12183b9ecc493f9e05bef83baf857a7195753556b6ba558a840ad94908f5f2',
    'results/complementary/COMPLEMENTARY_FINAL_20261203_180348.zip':
        '0607ca738a3c3dac309674a917f4ad8a5719a2dc2e4f99e2137ed643a31d76ac',
}
for name, expected in archives.items():
    path = Path(name)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f'SHA-256 mismatch: {path}')
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f'ZIP integrity failure: {path}')
    print(f'PASS: {path}')
```

The additional diagnostic archives, scripts, figure inputs and supplementary PDF are covered by [SHA256SUMS_VALIDITY.txt](reproducibility/SHA256SUMS_VALIDITY.txt). From the repository root, run:

```bash
sha256sum -c reproducibility/SHA256SUMS_VALIDITY.txt
```

These integrity checks do not establish an independent reproduction.

## 4. Environment and data acquisition

The historical interpreter is Python 3.10.16. The complete historical environment is retained in `reproducibility/main/environment.yml` and `requirements_frozen.txt` in that directory. The latter describes the shared research environment, including packages not used by these experiments. `requirements-research.txt` records candidate direct dependencies from the code and that environment; verify them in an isolated environment before training. The neural invocation used `--device cuda`; PyTorch 2.7.1 and CUDA 12.6 runtime packages are recorded. A compatible GPU driver and PyTorch build are required. Do not interpret an arbitrary CPU-only installation as a reproduction of the historical GPU execution.

Acquire the original datasets from their respective distributors under their applicable terms. Raw/prepared datasets are not distributed by this repository. The following layout follows the recorded invocation, with a configurable parent data directory:

| Dataset | Required relative input paths |
|---|---|
| CIC-PQC_OAV | `CIC-PQC_OAV/ml_features_and_labels.csv`, `CIC-PQC_OAV/scenario_manifest.csv` |
| TQH-C2 v1.2.0 | `TQH-C2 v1.2.0/features/features/` (A, B, C cells), `TQH-C2 v1.2.0/features/features_D/` (D cells); 48 Parquet files explicitly listed in the historical invocation |
| BCCC-UDP-QUIC-IDS-2025 | `BCCC-UDP-QUIC-IDS-2025/CSVs/udp_multiclass.csv`, `BCCC-UDP-QUIC-IDS-2025/CSVs/quic_multiclass.csv` |
| CIRA-CIC-DoHBrw-2020 | `CIRA-CIC-DoHBrw-2020/CSVs/Total_CSVs/l2-benign.csv`, `.../l2-malicious.csv` |
| HIKARI-2021 | `HIKARI-2021/ALLFLOWMETER_HIKARI2021.csv` |
| Synthetic control | Generated by the frozen experiment; no external dataset needed |

The TQH-C2 directory name above is the recorded local path, not independent verification of the release metadata. Check the actual release and file identity. The historical commands use HIKARI preparation `--sample-fraction 0.25 --group-rows 100` and `doh_strat=--cap-per-family 50000 --stratify-cols resolver`. The exact source paths and options are preserved in `reproducibility/main/invocation_02/experiment_argv.txt` and `invocation_03/experiment_argv.txt`. Prepared data hashes in result summaries are the comparison target; file names alone are insufficient to establish input identity.

## 5. Main campaign: portable replay

The launcher verifies the seven source hashes, copies the frozen scripts into an independent workspace and maps the recorded input paths to a user-specified dataset root. It preserves all other historical options, including 30 runs, full design, shift tests, 24 threads, and the original device options. It uses the current Python interpreter. Run in a clean workspace that is not the repository, the original campaign or the dataset directory.

For example (replace the paths with your own):

```bash
python reproduce_main.py --datasets /path/to/datasets --workspace /path/to/new-work --phase classical
python reproduce_main.py --datasets /path/to/datasets --workspace /path/to/new-work --phase neural
```

These are dry runs by default: no experiment is started. They copy verified source files into the workspace and print the campaign commands. For actual reproduction, use `--execute` on the classical invocation, then on the neural invocation in the same workspace. The historical `--skip-existing` is preserved; use a fresh workspace for a new independent reproduction and do not mix unverified results. Generated `prepared/`, `results/` and historical reporting outputs are outside the repository. Check the prepared hashes against the historical summaries before interpreting score differences. The launcher has not been tested with the full datasets or GPU in an independent environment.

The frozen `verify_experiment.py` and `verify_adapters.py` provide original verification routines; run them in an isolated workspace with the dependencies installed. They are not substitutes for comparing a complete rerun against the archived records.

## 6. Complementary campaigns

Use the completed main workspace (frozen experiment, prepared data and results). Keep complementary output in a separate directory. From the repository root, define `C` as the path to the main replay workspace, `X` as a fresh complementary workspace and `P` as the absolute path to `src/complementary/revised`. The following commands use the expanded definitive scope rather than the defaults of the historical complementary guide.

```bash
python "$P/feature_ablation.py" plan --root "$C" --out "$X/block_S" --blocks S --benchmarks synthetic tqhc2_loto_A tqhc2_loto_C doh doh_loro_adguard doh_loro_cloudflare hikari pqc_shift
python "$P/feature_ablation.py" run --root "$C" --out "$X/block_S" --blocks S --models logreg rf xgb --runs 30 --threads 24 --dry-run
python "$P/feature_ablation.py" plan --root "$C" --out "$X/block_M" --blocks M --benchmarks bccc_quic pqc_shift
python "$P/feature_ablation.py" run --root "$C" --out "$X/block_M" --blocks M --models logreg rf xgb --runs 30 --threads 24 --dry-run
```

Verify 62 and 8 arms, respectively, against the archived `block_S/plan.json` and `block_M/plan.json`. After checking the plans, remove `--dry-run` to execute and use `summarise --root "$C" --out "$X/block_S" --blocks S` (and the corresponding M command) with `feature_ablation.py` to generate the paired contrasts. The historical complementary README omits Cloudflare in the default S list; it is explicitly included here.

For block P, use the expanded executor, which includes Cloudflare and 30 configurations:

```bash
python "$P/run_block_p_extended.py" --root "$C" --out "$X/block_P_v2" --repeats 5 --dry-run
```

After checking the plan, remove `--dry-run` to execute all recorded seeds. Do not use the original 27-configuration executor as the definitive campaign. Preserve the original manifest: its historical script-hash field includes `run_block_p.py` rather than the expanded executor; the latter is preserved and byte-verified against the definitive archive.

Block P measures fitted-model reliance, not the effect of training a new model after removing a feature. The reconciled threshold/rank ties are numerical fidelity checks and do not prove structural identity of refitted models. Grouped permutation may break dependencies and is not a causal intervention. See the definitive manifest and audits for the accepted exceptions.

## 7. Reporting without retraining

The archived results and reporting diagnostics allow inspection without executing the training campaigns. Extract the archives into separate scratch directories, not over the repository or existing campaign. The revised table generator accepts `--results`, `--out`, `--diagnostics` and `--holm-scope`. For the main cross-grid reporting, point `--results` to the extracted main archive's `results/` and `--diagnostics` to the reporting archive's `diagnostics/`; use `--holm-scope benchmark` and a new output directory. Keep the historical and revised reporting implementations distinct. The reporting generator can recreate generated tables locally; those LaTeX outputs should remain outside the distributed repository. The historical `--holm-scope benchmark` reporting invocation is retained for provenance, not as a substitute for the corrected-Holm inference reported in the study.

## 8. Post-campaign validity diagnostics

See [diagnostic records and reproduction instructions](results/validity_diagnostics/README.md), [scripts](src/validity_diagnostics/) and [figure reproduction](reporting/figure_reproduction/). The 7,200 archived contrasts support the corrected statistical inference and prevalence sensitivity analyses; the follow-up records include dependence sensitivity. The recurrence-stratified evaluation covers two benchmarks; the tree-subsampling diagnostic covers three. These are exploratory post-campaign diagnostics. The original and alternative refits are identified in their archived plans and records. No comparison with training without SMOTE or independently collected deployment traffic is claimed.

Regenerate the two final overview figures from the archived CSVs without fitting models:

```bash
python reporting/figure_reproduction/regenerate_figures.py \
  --data-dir reporting/figure_reproduction \
  --out /path/to/new/figures
```

## 9. Provenance and limitations

The original three definitive archive SHA-256 hashes were checked on the campaign VM. The curated main archive has a new SHA-256; its retained members were compared byte for byte with the original archive. Seven main scripts matched the recorded historical hashes and committed Git bytes. Ten complementary scripts matched the definitive archive and committed bytes; four recorded block-P script hashes also matched. These checks establish byte-level provenance for the inspected artifacts, not independent reproducibility or absence of all sensitive information. The historical README is preserved separately, unchanged. A public release requires review of archive contents, historical logs, paths, data redistribution rights, institutional approval and Git history. The software license is stated below. Identify the exact artifact version by its release tag and commit when citing a finalized release. No artifact DOI is asserted.

## License

The original research software and associated software documentation
are licensed under the MIT License. See [LICENSE](LICENSE).

Copyright (c) 2026 Edson Barbosa de Souza, Paulo César Pellanda,
and Ronaldo Moreira Salles.

Third-party datasets and materials remain subject to their respective
licenses and terms of use. The MIT License does not supersede those
terms or grant rights over third-party content. The associated
scientific manuscript and supplementary PDF are not covered by this software license.
