# Complementary campaign: which features carry the effects

> **Note of 2026-12-02: how to read blocks S and M.** `feature_ablation.py
> run` removes the columns of an arm through the schema, which changes the
> width of the model input. The control of an arm is therefore a new
> realisation of the control and not the control that the campaign
> recorded, although the control never receives the removed columns.
> Measured on a TQH-C2 testbed hold-out: with three seeds and three arms,
> the external Macro-F1 of the XGBoost control differs from the campaign's
> record by up to 0.22 for the same seed and by up to 0.11 between arms; with
> 30 seeds of one arm its mean differs by 0.005 (standard deviation of the
> difference 0.045, more than 0.05 in 8 seeds). The external AUROC of the
> logistic control varies by up to 0.28 between arms, its Macro-F1 by at most
> 0.001. Within an arm the design holds: B and B+ID have the same width and
> the same random draws, and the runs are paired by seed. Read every
> contrast against the control of the same arm, not against the tables of
> the paper, and expect contrasts between arms to carry this noise. The
> section "Pairing with the campaign" below names the effect for the tree
> ensembles without measuring it, and its statement on the logistic
> regression holds for Macro-F1 only. The minimal campaign, version 1.1
> (`COMPLEMENTARY_MINIMAL_V1_1.zip`), masks the columns instead of removing
> them, so that the control of every arm is the campaign's, and checks every
> refit against the campaign before any arm runs. See Section 16 of the
> changelog. The code of blocks S and M is unchanged.

> **Note of 2026-12-03: block P and random forests.** A forest whose leaves
> hold both classes does not score the same rows identically from call to
> call: scikit-learn adds the outputs of the trees with `n_jobs` threads, in
> the order in which the threads finish, and the sum of a row differs in its
> last bits (by up to 1.8e-14 in the logit on the campaign machine: `hikari`,
> B+ID, seed 55, where 34,598 of 1,616,763 leaves hold both classes). A row
> whose score lies on the decision threshold then falls on either side. Of
> the 43 such rows among the 27,500 of the external set, one changed sides
> in 8 calls of the same model, which moves the external Macro-F1 by 1.3e-4;
> the fidelity check of the earlier `check_reliance.py` (1e-6 on the
> Macro-F1) therefore reported the model of the campaign as another model.
> `check_reliance.py` was revised: a score within 1e-9 of the threshold
> counts as lying on it, and the comparison with the record has three
> outcomes (`exact`, `ties`, `mismatch`; column `faithful`). A difference is
> put down to rows on the threshold (`ties`) only if the recorded TPR and
> TNR account for it by a whole number of such rows and the Brier score,
> which does not depend on the threshold, is the recorded one up to 1e-9.
> `validate_reliance.py` accepts or refuses the files of block P by the
> column `faithful`, and `refit_diagnosis.py` shows, for a refit that does
> not give the recorded score, whether the training, the scoring or the rows
> on the threshold explain it. Blocks S and M compare runs within an arm and
> are not affected. See Section 17 of the changelog.

The main campaign shows what a block of features suffices for: the
identifier-only baseline scores with the shortcut candidates of a release
and nothing else, and the model-free rules of the diagnostics show what a
property of the data suffices for. It does not show which columns inside a
block carry an effect, nor what a model that was given every feature
actually uses. The paper says so in its threats to validity ("Nor was it
tested which features the fitted models rely on ... no model was fitted on
a single feature or without one"). The three blocks below close that gap.

Nothing here changes the frozen experiment. Blocks S and M run
`https_ids_leakage_experiment.py` (SHA-256 `b199492f53872d26...`) with
other schema files; block P refits runs of the campaign with the
experiment's own functions and scores the unchanged models on permuted
inputs. Nothing is written inside the campaign folder.

| File | Purpose |
|---|---|
| `feature_ablation.py` | blocks S and M: plan the arms, run them, summarise them |
| `check_reliance.py` | block P: reliance of the fitted models on groups of columns |
| `validate_reliance.py` | block P: accept the records only if every refit is the model of the campaign |
| `run_block_p.py` | block P: run its 27 experiments, accept each of them, resume after an interruption |
| `refit_diagnosis.py` | block P: why a refit does not give the recorded score |

## The three blocks

**Block S: retrained ablation of the shortcut candidates**
(`--design factorial`: A, B, B+ID, A+ID, ID-ONLY). The candidates of a
release are divided into declared groups (`GROUPS` in
`feature_ablation.py`):

| Release | Groups |
|---|---|
| synthetic control | time; addresses; ports |
| TQH-C2 | time (`ts`); addresses (`orig_h`, `resp_h`); ports (`orig_p`, `resp_p`); fingerprints (`ja4`, `ja4s`, `ja4h`); history |
| CIRA-CIC-DoHBrw-2020 | time; source address; destination address; ports |
| HIKARI-2021 | addresses; ports |
| CIC-PQC_OAV | key exchange (`e1_alg_suite_*`); hello fields (`e1b_*`, `e2b_*`); certificate (`e3_*`); protocol context (`e8_*`); outcome (`e9_*`) |
| BCCC-UDP-QUIC-IDS-2025 | time; addresses; ports (not in the default plan) |

For every group `g` there are two arms: `only_<g>` (the shortcut block
holds `g` alone) and `without_<g>` (every candidate except `g`). A
candidate that an arm leaves out is moved to `drop_cols`, so that it
cannot become a behavioural feature. The behavioural block is unchanged.

What is read from an arm:

* `ID-ONLY` of `only_<g>`: is the group sufficient for the score, on the
  test part and on the external set?
* `ID-ONLY` of `without_<g>`: does the score survive without the group?
  If every `only_<g>` is high and every `without_<g>` is high as well, the
  shortcut is redundant: several groups carry it, and removing one of
  them (for example the addresses) does not remove it.
* `B+ID - B` within the arm: what the group adds to the behavioural
  features, internally and externally.

**Block M: retrained ablation of the behavioural features that carry
missingness** (`--design ab`: A and B). In two benchmarks an undefined
measurement is informative about the class and coincides with one named
feature `F`: the number of packets (`PacketsCount`) in the QUIC table of
BCCC-UDP-QUIC-IDS-2025 and the total size of a session
(`e2c_total_bytes`) in the scenario hold-out of CIC-PQC_OAV. Four arms
change the behavioural block of the control:

| Arm | Behavioural features |
|---|---|
| `only_<F>` | the single feature `F` |
| `without_<F>` | every feature except `F` |
| `complete_only` | without every feature that is undefined in at least one row of the benchmark or external file |
| `complete_only_without_<F>` | both removed |

The experiment drops a row that has no finite behavioural value. An arm is
planned only if it keeps the rows that the campaign kept; otherwise its
partitions would differ and `plan` says why it was left out.

**Block P: reliance of the fitted models of the campaign** (no retraining
on other inputs). `check_reliance.py` rebuilds a run (dataset, partition,
fitted model) and compares the refitted score with the recorded one. The
comparison has three outcomes: the recorded score (`exact`, difference up
to 1e-6); the recorded score once as many rows on the decision threshold
are decided as benign as the recorded TPR and TNR say, with the recorded
Brier score (`ties`: the same model, see the note of 2026-12-03 above); or
neither (`mismatch`: not the model of the campaign). It
then permutes the rows of one group of columns at a time, jointly for the
columns of the group, in the test part and in the external set, and scores
the unchanged model again. The drop of the Macro-F1 and of the AUROC is the
reliance of that model on the group. Groups: the candidate groups of
block S, each block as a whole, named behavioural features, the
behavioural features with an undefined value, and optionally every
behavioural feature on its own. Classical families only (the refit runs on
the processor).

The two kinds of evidence answer different questions and are meant to be
read together. A large drop under permutation shows that the model uses a
group; a small drop does not show that the group is irrelevant, because a
model may use either of two groups that carry the same information.
Retraining without a group (blocks S and M) answers that side.

## Pairing with the campaign

The partition of a run depends on the seed, the rows and the sessions, not
on the columns. Every arm therefore has, for a given seed, the partition of
the campaign, and its runs are paired with the campaign's runs.
`summarise` checks this for every arm (sizes and attack share of the three
parts of the control, seed by seed) and names an arm whose partitions
differ. For the logistic regression in block S it also reports the largest
gap between the control of an arm and the control of the campaign: a
masked block of another width leaves the optimum of the linear model
where it was, so the gap should be zero or of the order of the solver's
tolerance (about 0.0001 in Macro-F1); a large gap means that the arm did
not see the data of the campaign. For the tree ensembles the control of an
arm is not the campaign's (feature subsampling depends on the input
width); the control of the same arm is the paired reference there.

## Analysis fixed in advance

* Quantities: Macro-F1 on the test part of the pipeline (`rep`) and on the
  external set at the reference prevalence (`ext`); AUROC and TPR on the
  external set as descriptive diagnostics.
* Contrasts, block S: `ID-ONLY(arm) - ID-ONLY(all candidates)`,
  `B+ID(arm) - B(arm)`, `B+ID(arm) - B+ID(all candidates)`.
  Block M: `B(arm) - B(all features)` on `rep`, `real` and `ext`;
  `A(arm) - B(arm)` on `rep`.
* Tests: the paired test of the experiment (`paired_comparison`: paired
  t-test or Wilcoxon signed-rank test after a Shapiro-Wilk test, with the
  corrected resampled t-test of Nadeau and Bengio), called from the frozen
  script.
* Multiplicity: Holm over every paired test of one benchmark and block
  (all arms, all classifier families that were run). A difference is
  called robust if the adjusted test and the corrected test both reject at
  the level of the campaign, as in the paper.
* 30 runs, seeds 42 to 71, as in the campaign.

## Step by step (campaign machine)

`C` is the campaign folder (with `prepared/`, `results/` and the frozen
script), `P` the folder of the reporting code, `X` a new folder for this
campaign. Use the environment of the campaign.

```bash
C=~/Doutorado/beyond_inflated_f1_v3.0
P=~/Doutorado/post_v302
X=~/Doutorado/complementary_20261202
mkdir -p $X && cd $P && unzip -o complementary_campaign.zip

# 1. Plan: writes $X/schemas/*.json and $X/plan.json; reads only.
python $P/feature_ablation.py plan --root $C --out $X | tee $X/plan.txt

# 2. Dry run: prints every command without starting an experiment.
python $P/feature_ablation.py run --root $C --out $X --threads 24 --dry-run

# 3. Trial of one arm with 3 runs, in a folder of its own (minutes).
python $P/feature_ablation.py plan --root $C --out $X/trial \
    --benchmarks pqc_shift
python $P/feature_ablation.py run --root $C --out $X/trial \
    --benchmarks pqc_shift --arms only_outcome only_e2c_total_bytes \
    --models logreg --runs 3 --threads 24
python $P/feature_ablation.py summarise --root $C --out $X/trial \
    --models logreg

# 4. Blocks S and M, three classical families, 30 runs (about 16 hours).
#    Can be interrupted and resumed: finished experiments are skipped.
nohup python $P/feature_ablation.py run --root $C --out $X \
    --models logreg rf xgb --runs 30 --threads 24 --skip-existing \
    > $X/run_classical.log 2>&1 &

# 5. Pairing checks and tables.
python $P/feature_ablation.py summarise --root $C --out $X \
    | tee $X/summarise.txt

# 6. Block P: reliance of the fitted models (classical families).
# One command runs the 27 experiments of the loops below, gives a file its
# name only after validate_reliance.py accepted it, goes on after a failure
# and lists it, and is repeated to resume (accepted experiments are skipped):
#     python $P/run_block_p.py --root $C --out $X/reliance
# The loops are the same experiments by hand.
mkdir -p $X/reliance
for B in synthetic tqhc2_loto_A tqhc2_loto_C doh doh_loro_adguard hikari \
         pqc_shift; do
  for M in logreg rf xgb; do
    python $P/check_reliance.py --root $C --results $C/results/$B/$M \
        --all-seeds --out $X/reliance/${B}_${M}.csv \
        | tee $X/reliance/${B}_${M}.txt
  done
done
# The two benchmarks of block M: the control, with the named feature and,
# where the features are few, every feature on its own.
for M in logreg rf xgb; do
  python $P/check_reliance.py --root $C --results $C/results/pqc_shift/$M \
      --pipelines B --features e2c_total_bytes --each-feature --all-seeds \
      --out $X/reliance/pqc_shift_${M}_features.csv \
      | tee $X/reliance/pqc_shift_${M}_features.txt
  python $P/check_reliance.py --root $C --results $C/results/bccc_quic/$M \
      --pipelines B --features PacketsCount --all-seeds \
      --out $X/reliance/bccc_quic_${M}_features.csv \
      | tee $X/reliance/bccc_quic_${M}_features.txt
done
# Accept the records of block P only if every refit is the model of the
# campaign (the recorded score, or the recorded score once the rows on the
# decision threshold are decided as the record says).
python $P/validate_reliance.py $X/reliance/*.csv --seeds 30 \
    | tee $X/reliance/fidelity.txt

# 7. What to send back (no prepared data, no models; a few megabytes).
cd $X && zip -r complementary_results.zip plan.json plan.txt schemas \
    summary_ablation.csv summary_ablation.txt summarise.txt reliance \
    run_classical.log $(find results -name runs.csv -o -name summary.json \
    -o -name report.txt)
```

Optional, on the graphics processor: the same arms for a network, for
example the perceptron on the benchmark where the identifier-only networks
depend on the run.

```bash
python $P/feature_ablation.py run --root $C --out $X --blocks S \
    --benchmarks doh_loro_adguard --models mlp --device cuda \
    --threads 24 --skip-existing
```

## Cost

Estimated from the times of the campaign (an arm of block S runs 5 of the
8 pipelines, an arm of block M 2 of the 8), three classical families,
24 threads:

| Benchmark | Arms S | Hours S | Arms M | Hours M |
|---|---|---|---|---|
| synthetic | 6 | 1.7 | | |
| tqhc2_loto_A | 10 | 1.9 | | |
| tqhc2_loto_C | 10 | 2.6 | | |
| doh | 8 | 2.0 | | |
| doh_loro_adguard | 8 | 2.1 | | |
| hikari | 2 | 2.7 | | |
| pqc_shift | 10 | 1.3 | 4 | 0.2 |
| bccc_quic | | | 4 | 1.3 |
| **Total** | **54** | **14.1** | **8** | **1.5** |

Block P refits two of the eight pipelines once (about 1.3 hours for the
same benchmarks) and adds five scorings per group, scope and run, which
weigh most for the forest on the large external sets: 2 to 5 hours in
all; `--repeats` and `--seeds` shorten it. The whole complementary
campaign is of the order of 18 to 20 hours of the campaign machine,
against 90 for the campaign. The estimate is not a measurement: arms with
few columns are faster than the campaign's pipelines.

A smaller version, about 11 hours for blocks S and M, leaves out the
synthetic control and HIKARI-2021 (`--benchmarks tqhc2_loto_A tqhc2_loto_C
doh doh_loro_adguard pqc_shift bccc_quic` in steps 1 and 4). The totals
are sums of unrounded hours.

## What was tested before delivery

On another machine than the campaign's (2 processors, other library
versions), with the prepared files whose SHA-256 the campaign recorded
(scenario hold-out of CIC-PQC_OAV, testbed D of TQH-C2) and the synthetic
control, logistic regression, 3 to 5 seeds:

* `plan` for all 54 arms of block S (column names as recorded by the
  campaign) and the 4 arms of block M of `pqc_shift`; `run --dry-run`
  prints 162 commands for three families;
* `run` for 18 arms: the experiment used the columns that each arm
  declares (checked after every experiment), and every arm has the
  partitions of the campaign;
* `summarise` writes the same file under pandas 2.3.1 and pandas 3.0;
* both scripts compile under Python 3.10, and `plan` gives the same arms
  under Python 3.10 with pandas 2.3.1 and numpy 2.1.3, the versions of
  the campaign (the other trials ran under Python 3.13);
* `check_reliance.py`: the refitted logistic regressions give the scores
  recorded by the campaign with a difference of 0.00e+00 on the test part
  and on the external set (three benchmarks); the forest and XGBoost run
  through the same code. On the test machine the three families reproduce
  the records of the synthetic control (30 seeds) and the forest those of
  `pqc_shift` (3 seeds), whose leaves are pure. On the campaign machine a
  forest with leaves of both classes reproduces the record up to the rows
  on the decision threshold (note of 2026-12-03); the revised script, its
  validator and their tests are described in Section 17 of the changelog;
* `run_block_p.py`: the plan of 27 experiments, the acceptance, the resume
  after an interruption and the failures were tried with one and two seeds
  on the benchmarks whose campaign files are on the test machine (the
  synthetic control and `pqc_shift`; Section 18 of the changelog). The
  block with 30 seeds runs on the campaign machine only.

One thing depends on the version of pandas. With a single behavioural
feature (`only_<F>`) the frozen experiment stops under pandas 3
("assignment destination is read-only"); under pandas 2.3.1, the version
of the campaign, it runs. Step 3 above includes such an arm for that
reason. An arm that fails is listed at the end of `run` and does not stop
the others.

## Limits of what this measures

* An arm changes the inputs of a model, not the data: what a group
  suffices for is still measured on the partitions and external sets of
  the campaign, with their shifts and their shared artefacts.
* The groups are declared by kind of field, not discovered. A single
  column inside a group (one address octet, one fingerprint) is not
  isolated; `GROUPS` can be refined and the plan rewritten.
* Permutation breaks the dependence between a group and the other
  columns, so the model is scored on combinations of values that do not
  occur in the data. The drop measures the use of the group by this model
  on such inputs, not the information that the group holds.
* Block M removes features; it does not change how undefined values are
  imputed. The effect of an indicator of missingness, or of another
  imputation, would need a derived prepared file and is not part of this
  campaign.
* The networks are refitted by none of the tools; arms of blocks S and M
  can be run for them on the graphics processor.
