# Post-campaign validity diagnostics

The research artifact accompanies *Beyond Reported F1-Scores: Auditing Data Leakage, Shortcut Reliance, and Evaluation Optimism in Encrypted-Traffic Intrusion Detection*.

| Campaign | Fits |
|---|---:|
| Primary | 24,000 |
| Block S | 27,900 |
| Block M | 1,440 |
| Block P | 1,620 |
| Recurrence-stratified evaluation | 300 |
| Tree feature-subsampling sensitivity | 720 |
| Total | 55,980 |

The statistical reanalysis uses 7,200 contrasts from archived records and adds no fits. The total includes reference refits and excludes preliminary pilots; fits are not independent observations.

- `statistical_reanalysis.zip`: 7,200 contrasts, corrected inference, prevalence sensitivity, lineage and controls.
- `recurrence_diagnostics.zip`: recurrence counts for 20 benchmarks and 300 refits (five families, two benchmarks, 30 seeds).
- `tree_sensitivity.zip`: 360 original refits and 360 alternative fits (180 paired sensitivity contrasts).
- `followup/`: dependence sensitivity and full-precision diagnostic summaries.
- [Supplementary material](../../supplementary/supplementary_material.pdf).
- [Checksums for this update](../../reproducibility/SHA256SUMS_VALIDITY.txt).
- [Historical reporting archive provenance](../../reporting/REPORTING_ARCHIVE_PROVENANCE.md).

The additional diagnostics are exploratory, selected after the primary campaign. Aggregate refit fidelity does not establish identity of individual predictions or fitted model parameters. Internal subset sizes in summary_provisional.csv refer to the first seed; use seed_metrics.csv for seed-specific quantities. No independent deployment validity or complete independent end-to-end reproduction is claimed.

The public aliases `src/validity_diagnostics/statistical_reanalysis.py` and `src/validity_diagnostics/validity_diagnostics.py` are byte-identical to the historical `analyze_advisor_comments.py` and `run_advisor_diagnostics.py`, respectively. The historical record checksum manifest retains the historical names; match them to these aliases and to the members of the three result archives. `statistical_checks_historical.py` is the archived follow-up check routine and requires the original directory layout or a local path adaptation. No historical code was silently modified. The main engine is v3.0.1; the historical reporting generator is v3.0.2-dev. The artifact release version is separate.

Recompute the statistical outputs from the frozen main and complementary ZIPs using:

```bash
python src/validity_diagnostics/statistical_reanalysis.py \
  --main results/main/FINAL_RESULTS_20261202_124936_NO_PAPER.zip \
  --complement results/complementary/COMPLEMENTARY_FINAL_20261203_180348.zip \
  --out /path/to/new/statistical_results
```

This script generates local LaTeX tables as well as numerical CSVs; do not commit those generated outputs. For recurrence counts and refits, use `validity_diagnostics.py --root /path/to/reconstructed/campaign --out /path/to/new/diagnostic --mode counts`, `--mode m6`, or `--mode m4`, with the recorded environment, original prepared inputs and historical results. Review the archived plans and provenance first. The raw and prepared datasets must be acquired/reconstructed separately under their original terms.

The final figures can be regenerated without training:

```bash
python reporting/figure_reproduction/regenerate_figures.py \
  --data-dir reporting/figure_reproduction \
  --out /path/to/new/figures
```

The supplementary PDF is distributed separately from the research code. The main manuscript and both LaTeX projects are intentionally excluded.
