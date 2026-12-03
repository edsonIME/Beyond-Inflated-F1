#!/usr/bin/env python3
"""Evaluation leakage versus shortcut learning in encrypted-traffic IDS.

A controlled, paired experiment that separates two reasons why a learned
intrusion detector can report an F1-score it does not deserve:

* evaluation leakage -- the protocol lets information cross the
  train/test boundary (statistics fitted on all rows, oversampling before
  the split, related flows on both sides of the split);
* shortcut learning -- the model receives features that identify the
  capture environment (addresses, ports, timestamps, context flags)
  instead of describing traffic behaviour.

The two are manipulated independently, so that neither can be mistaken
for the other.

Experimental design
-------------------
Every pipeline uses the same classifier (``--model``), training budget
and seeds, and every pipeline starts from the same partition of the
original rows for a given seed and split unit.  A pipeline is defined by
five switches:

    use_behaviour         behavioural features are model inputs
    use_identifiers       shortcut-candidate features are model inputs
    global_preprocessing  imputation medians and scaling moments are
                          fitted on all rows instead of training rows
    global_smote          SMOTE sees all rows and its synthetic rows are
                          scattered over train/validation/test
    group_split           whole sessions (not rows) are split

Pipeline B (leakage-aware)   no identifiers, train-only preprocessing,
                             train-only SMOTE, session split 70/15/15.
Pipeline A (leakage-prone)   the same inputs as B, but preprocessing and
                             SMOTE on the whole dataset and a row split
                             that ignores ``session_id``.

A and B receive exactly the same behavioural information, so their
difference is attributable to the evaluation protocol alone
(``--design ab``, the default).  ``--design factorial`` adds B+ID and
A+ID, which feed the shortcut candidates to both protocols and yield the
shortcut effect and its interaction with leakage, and ID-ONLY, which
gives the control protocol the shortcut candidates and nothing else: its
score is what a benchmark awards to a detector that never looks at the
traffic.  ``--design full`` further adds B+PREP, B+SMOTE and B+ROWSPLIT,
each of which introduces a single flaw into B.

In every pipeline the validation partition is used at most to monitor
the loss for early stopping, the decision threshold is fixed at 0.5 and
the test partition is scored once.

Classifier families
-------------------
``--model`` selects one of five families; nothing is tuned for any of
them, so that the protocol is the only thing that varies within a run:

    logreg  logistic regression             linear baseline
    rf      random forest                   bagged trees
    xgb     XGBoost                         gradient-boosted trees
    mlp     multilayer perceptron           tabular deep learning
    cnn     1-D convolutional network       learned feature extraction

``mlp``, ``cnn`` and ``xgb`` stop early on the validation loss;
``logreg`` and ``rf`` do not use the validation partition at all.

Scores and scopes
-----------------
F1 depends on class prevalence, and pre-split SMOTE changes the
prevalence of the test partition, so one number is not enough.  Each run
records four scopes:

    rep   reported: raw F1 on the pipeline's own test partition
    int   internal: the same rows, F1 standardised to the reference
          prevalence pi0 (the benchmark's natural attack prevalence)
    real  internal, real (non-synthetic) rows only, standardised
    ext   external capture shared by all pipelines, standardised

The optimism of a pipeline, rep - ext, splits exactly into

    (rep - int)   prior-shift artefact
  + (int - real)  synthetic-row artefact
  + (real - ext)  residual optimism on real rows.

Each pipeline is compared with Pipeline B on rep, real, ext and on the
optimism difference.  Runs are paired by seed; Shapiro-Wilk on the paired
differences selects the paired t-test or the Wilcoxon signed-rank test.

Operating point and calibration
-------------------------------
Every pipeline trains on class-balanced data but is deployed at the
natural prevalence pi0, so its probabilities are calibrated for the
wrong prior.  Next to the F1 scores each run therefore records, without
testing them in the primary family: TPR, TNR and AUROC; the expected
calibration error and the Brier score at pi0; and the same quantities
and the F1 after the analytic prior correction, which adds
``logit(pi0) - logit(training prior)`` to every logit.  The correction
uses the training prior and pi0 only: nothing is fitted on validation or
test rows.

Data
----
Pass flow-level CSV files with ``--csv`` and, ideally, an independent
capture with ``--external-csv``.  Column roles are detected from the
header and can be set with options or with a ``--schema`` JSON file such
as the ones written by ``prepare_datasets.py``.  The resolved roles are
printed at start-up and should always be checked.  Without ``--csv`` the
script generates synthetic HTTPS traffic so that it runs out of the box.
Synthetic results demonstrate the *mechanism* only: their magnitude is
set by the generator's parameters and must never be reported as evidence
about real traffic.

Outputs (written to ``--output-dir``)
------------------------------------
* ``runs.csv``: one row per run and pipeline with every score and with
  the measured contamination (shared sessions, synthetic rows, lineage).
* ``summary.json``: configuration, seeds, input hashes, dataset
  description, descriptive statistics and all test results.
* ``report.txt``: the console report.

Requirements
------------
numpy, pandas, scipy, scikit-learn and torch; xgboost for ``--model xgb``.

Examples
--------
    python https_ids_leakage_experiment.py
    python https_ids_leakage_experiment.py --design full
    python https_ids_leakage_experiment.py --csv bench.csv \
        --external-csv other_capture.csv --schema bench_schema.json \
        --design full --model rf
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import ipaddress
import json
import math
import os
import platform
import random
import re
import time
import warnings
import zlib
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, NamedTuple, Sequence

# cuBLAS needs this variable for deterministic GPU kernels.  It has to be
# set before PyTorch creates a CUDA context, hence before the import.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    GroupShuffleSplit,
    ShuffleSplit,
)
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.pipeline import Pipeline, make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from torch import nn  # noqa: E402

# ==========================================================================
# 1. Configuration
# ==========================================================================


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings shared by every pipeline; fixed before any run starts.

    Nothing in this class is tuned on validation or test data.  All
    pipelines read the same instance, which is what makes the comparison
    a controlled one.

    Attributes:
        n_runs: Number of paired repetitions (N).
        base_seed: Seed of run 0; run ``i`` uses ``base_seed + i``.
        data_seed: Seed of the synthetic data and of row sub-sampling.
        train_frac, val_frac, test_frac: Partition sizes (70/15/15).
        smote_k_neighbors: Neighbours used by SMOTE.
        max_split_attempts: Bound on re-draws of a split that lacks a
            class in some partition.
        log_transform: Apply the row-local signed log to the features.
        model: Classifier family, a key of ``MODEL_FAMILIES``.
        hidden_dims, dropout: Architecture of the MLP; the last width is
            also the dense layer of the CNN.
        cnn_channels, cnn_kernel: Convolution blocks of the CNN.
        learning_rate, weight_decay, batch_size: AdamW settings.
        max_epochs, patience, min_delta: Early-stopping budget of the
            networks.
        logreg_c, logreg_max_iter: Inverse L2 penalty and iteration
            limit of the logistic regression.
        rf_trees: Trees of the random forest (grown to purity).
        xgb_rounds, xgb_learning_rate, xgb_max_depth, xgb_subsample,
            xgb_colsample, xgb_patience: XGBoost settings; boosting
            stops after ``xgb_patience`` rounds without a better
            validation loss.
        n_jobs: Threads of the tree models (-1 = all cores).
        calibration_bins: Equal-width probability bins of the expected
            calibration error.
        alpha: Significance level of every test.
        alternative: ``"two-sided"`` (default, conservative) or
            ``"greater"`` for a directional hypothesis.
        bootstrap_resamples: Resamples of the bootstrap interval that is
            reported when the differences are not normal.
    """

    n_runs: int = 30
    base_seed: int = 42
    data_seed: int = 2026
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15
    smote_k_neighbors: int = 5
    max_split_attempts: int = 50
    log_transform: bool = True
    model: str = "mlp"
    hidden_dims: tuple[int, ...] = (128, 64)
    dropout: float = 0.30
    cnn_channels: tuple[int, ...] = (32, 64)
    cnn_kernel: int = 3
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 100
    patience: int = 10
    min_delta: float = 1e-4
    logreg_c: float = 1.0
    logreg_max_iter: int = 2000
    rf_trees: int = 300
    xgb_rounds: int = 1000
    xgb_learning_rate: float = 0.1
    xgb_max_depth: int = 6
    xgb_subsample: float = 0.8
    xgb_colsample: float = 0.8
    xgb_patience: int = 20
    n_jobs: int = -1
    calibration_bins: int = 15
    alpha: float = 0.05
    alternative: str = "two-sided"
    bootstrap_resamples: int = 10_000


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters of the synthetic HTTPS traffic generator.

    The generator is hierarchical (host -> session -> flow).  The four
    standard deviations are expressed on the natural-log scale of the
    latent traffic variables and control how strongly flows of the same
    host, server and session resemble each other.

    ``session_sd`` much larger than ``flow_sd`` makes the flows of a
    session near-duplicates, which is what a row-level split exploits.
    ``host_sd`` and ``server_sd`` are kept small on purpose: if they are
    raised, flows of different sessions of the same host also resemble
    each other and even a session-level split becomes optimistic, because
    the session is then no longer the coarsest unit of dependence.
    """

    n_sessions: int = 3000
    external_sessions: int = 1500
    attack_session_fraction: float = 0.15
    mean_flows_per_session: float = 8.0
    n_benign_hosts: int = 120
    n_attack_hosts: int = 4
    n_servers: int = 30
    n_victim_servers: int = 3
    attacker_background_fraction: float = 0.01
    host_sd: float = 0.10
    server_sd: float = 0.10
    session_sd: float = 0.55
    flow_sd: float = 0.18
    capture_days: int = 5
    capture_start_epoch: float = 1_772_409_600.0  # Mon 2026-03-02 00:00 UTC
    external_offset_days: int = 60


@dataclass(frozen=True)
class SchemaOptions:
    """User overrides for interpreting the columns of a flow CSV.

    Attributes:
        label_col: Label column; auto-detected when ``None``.
        session_col: Column that defines the leakage group.
        identifier_cols: Shortcut-candidate columns fed to the ``+ID``
            pipelines; ``None`` selects every detected IP, port and time
            column.  Context flags of a dataset can be listed here too.
        drop_cols: Extra columns withheld from every model.
        benign_labels: Normalised text labels that mean "benign".
        session_window_s: Width of the time windows that cut a host pair
            into sessions when there is no session column (0 = off).
        max_rows: Row budget for session-preserving sub-sampling (0 = off).
    """

    label_col: str | None = None
    session_col: str | None = None
    identifier_cols: tuple[str, ...] | None = None
    drop_cols: tuple[str, ...] = ()
    benign_labels: frozenset[str] = frozenset(
        {"benign", "normal", "background", "benigndoh", "legitimate"}
    )
    session_window_s: float = 0.0
    max_rows: int = 0


@dataclass(frozen=True)
class PipelineSpec:
    """One data-handling protocol, described by independent switches.

    Every pipeline is executed by the same function (``prepare_data``); the
    switches are the only thing that changes.

    Attributes:
        key: Short identifier used in tables and files.
        title: One-line description.
        use_identifiers: Feed shortcut-candidate features (identifiers,
            context flags) to the model.  This is a shortcut-learning
            factor, not an evaluation-leakage factor.
        global_preprocessing: Fit imputation and scaling statistics on
            all rows instead of training rows (leakage).
        global_smote: Let SMOTE see all rows and scatter its synthetic
            rows over the three partitions (leakage).
        group_split: Split whole sessions (rigorous) instead of rows.
        use_behaviour: Feed the behavioural features to the model.  Only
            the identifier-only baseline switches them off.
    """

    key: str
    title: str
    use_identifiers: bool
    global_preprocessing: bool
    global_smote: bool
    group_split: bool
    use_behaviour: bool = True


# The primary contrast.  A and B see the same behavioural features and
# differ only in the evaluation protocol.
PIPELINE_B = PipelineSpec(
    "B", "leakage-aware protocol (control)",
    use_identifiers=False, global_preprocessing=False, global_smote=False,
    group_split=True,
)
PIPELINE_A = PipelineSpec(
    "A", "leakage-prone protocol: global preprocessing/SMOTE, row split",
    use_identifiers=False, global_preprocessing=True, global_smote=True,
    group_split=False,
)
# Shortcut-learning factor, crossed with the protocol factor (2 x 2).
SHORTCUT_PIPELINES = (
    replace(PIPELINE_B, key="B+ID", use_identifiers=True,
            title="B + shortcut-candidate features"),
    replace(PIPELINE_A, key="A+ID", use_identifiers=True,
            title="A + shortcut-candidate features"),
)
# Identifier-only baseline: the control protocol, but the model sees the
# shortcut candidates and no behavioural feature at all.  Whatever it
# scores is awarded by the benchmark for recognising the capture, not
# the traffic.
PIPELINE_ID_ONLY = replace(
    PIPELINE_B, key="ID-ONLY", use_identifiers=True, use_behaviour=False,
    title="shortcut candidates only (no behavioural feature), protocol B",
)
# One-factor-at-a-time decomposition of the leakage-prone protocol.
COMPONENT_PIPELINES = (
    replace(PIPELINE_B, key="B+PREP", global_preprocessing=True,
            title="B + imputation/scaling fitted on all rows"),
    replace(PIPELINE_B, key="B+SMOTE", global_smote=True,
            title="B + SMOTE on all rows (synthetic rows in every part)"),
    replace(PIPELINE_B, key="B+ROWSPLIT", group_split=False,
            title="B + row split that ignores sessions"),
)
DESIGNS: dict[str, tuple[PipelineSpec, ...]] = {
    "ab": (PIPELINE_A, PIPELINE_B),
    "factorial": (PIPELINE_A, PIPELINE_B, *SHORTCUT_PIPELINES,
                  PIPELINE_ID_ONLY),
    "full": (PIPELINE_A, PIPELINE_B, *SHORTCUT_PIPELINES,
             PIPELINE_ID_ONLY, *COMPONENT_PIPELINES),
}
# Classifier families.  None of them is tuned: the settings are fixed in
# ``ExperimentConfig`` before any run, so that within one invocation the
# protocol is the only thing that varies.
MODEL_FAMILIES: dict[str, str] = {
    "logreg": "logistic regression (linear baseline)",
    "rf": "random forest (bagged trees)",
    "xgb": "XGBoost (gradient-boosted trees)",
    "mlp": "multilayer perceptron (tabular deep learning)",
    "cnn": "1-D convolutional network (learned feature extraction)",
}
NETWORK_FAMILIES = frozenset({"mlp", "cnn"})

# ==========================================================================
# 2. Synthetic HTTPS traffic generator (executable fallback)
# ==========================================================================


@dataclass(frozen=True)
class TrafficProfile:
    """Behavioural template of one benign application or attack family.

    ``latent_mean`` holds natural-log means of, in this order: duration
    [s], forward packets, backward packets, forward payload per packet
    [B], backward payload per packet [B], inter-arrival-time coefficient
    of variation, packet-length coefficient of variation, TLS record
    length [B], TLS handshake duration [s] and TLS record-length
    coefficient of variation.
    """

    name: str
    is_attack: bool
    weight: float  # mixture weight inside its own class
    noise_scale: float  # multiplier of the flow-level noise
    flow_gap_s: float  # mean gap between consecutive flows of a session
    library_client_prob: float  # P(session uses a non-browser TLS stack)
    latent_mean: tuple[float, ...]


# Benign API/telemetry traffic deliberately overlaps with the flood and
# brute-force families: short, small, regular flows from HTTP libraries.
# That overlap is what keeps the honest task from being trivial.
_PROFILES = (
    TrafficProfile("web_browsing", False, 0.50, 1.0, 3.0, 0.05,
                   (1.0, 2.6, 3.0, 5.3, 6.7, 0.5, -0.2, 6.9, -2.8, -0.5)),
    TrafficProfile("media_streaming", False, 0.20, 1.0, 20.0, 0.05,
                   (3.5, 4.5, 5.5, 4.4, 7.1, -0.3, -0.8, 8.5, -2.8, -1.2)),
    TrafficProfile("api_telemetry", False, 0.30, 1.0, 10.0, 0.60,
                   (-0.5, 1.9, 1.8, 5.6, 5.4, -0.2, -0.6, 5.8, -2.9, -0.9)),
    TrafficProfile("https_flood", True, 0.40, 0.4, 0.05, 0.85,
                   (-1.2, 1.6, 1.4, 5.2, 5.0, -0.7, -0.9, 5.4, -2.5, -1.3)),
    TrafficProfile("credential_brute_force", True, 0.35, 0.5, 0.6, 0.85,
                   (-0.3, 2.1, 2.0, 5.9, 5.7, -0.6, -0.8, 6.0, -2.7, -1.2)),
    TrafficProfile("c2_exfiltration", True, 0.25, 0.7, 30.0, 0.85,
                   (2.5, 3.6, 3.0, 6.6, 5.0, -1.0, -0.9, 6.8, -2.7, -1.0)),
)

# Illustrative TLS client stacks: (ClientHello bytes, offered cipher suites,
# extensions, offers HTTP/2 via ALPN).  The first four rows mimic browsers,
# the last three mimic HTTP libraries and command-line tools.  The values
# are plausible orders of magnitude, not measurements.
_TLS_STACKS = np.array(
    [
        (1790, 16, 18, 1),
        (1720, 17, 17, 1),
        (520, 20, 14, 1),
        (640, 15, 13, 1),
        (320, 30, 12, 1),
        (290, 43, 11, 0),
        (265, 17, 12, 1),
    ]
)
_N_BROWSER_STACKS = 4


def _address_plan(
    cfg: SyntheticConfig, external: bool, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return the IPv4 address of every client host and of every server.

    The benchmark capture imitates a typical testbed: benign clients live
    in an office LAN, the few attacker machines sit in one dedicated
    subnet and the victims are servers in a DMZ, so addresses reveal the
    class.  In the external capture nothing sets attackers or victims
    apart by address: all clients share one address pool and all servers
    another, which is what makes the address a spurious feature.
    """
    n_clients = cfg.n_benign_hosts + cfg.n_attack_hosts
    if external:
        clients = [f"10.20.{k // 200}.{10 + k % 200}"
                   for k in rng.permutation(n_clients)]
        server_ips = [f"198.51.{100 + k // 200}.{10 + k % 200}"
                      for k in rng.permutation(cfg.n_servers)]
        return np.array(clients), np.array(server_ips)
    clients = [f"192.168.{10 + i // 200}.{10 + i % 200}"
               for i in range(cfg.n_benign_hosts)]
    clients += [f"172.16.0.{10 + j}" for j in range(cfg.n_attack_hosts)]
    server_ips = [
        f"192.168.50.{10 + v}" if v < cfg.n_victim_servers
        else f"203.0.{113 + v // 200}.{10 + v % 200}"
        for v in range(cfg.n_servers)
    ]
    return np.array(clients), np.array(server_ips)


def generate_synthetic_https_flows(
    cfg: SyntheticConfig, seed: int, external: bool = False
) -> pd.DataFrame:
    """Generate labelled HTTPS flow records with a realistic structure.

    The data-generating process reproduces the properties of public
    intrusion datasets that make hygiene flaws harmful:

    * flows are nested in sessions and sessions in hosts, so flows of one
      session are near-duplicates of each other (random effects);
    * classes overlap at the behavioural level, so honest detection of an
      unseen session is imperfect;
    * attacks come from a handful of machines and are launched inside
      scheduled time windows, so IP addresses, ports and timestamps
      predict the label without describing any attack behaviour.

    With ``external=True`` the same behavioural process is observed in a
    different network at a later date: new hosts, addresses that do not
    reveal the class and no attack schedule.  Only the artefacts change,
    not the behaviour.

    Args:
        cfg: Generator parameters.
        seed: Seed of the random generator; fixes the whole dataset.
        external: Generate the independent external capture instead
            of the benchmark capture.

    Returns:
        One row per flow with identifiers, ``session_id``, 20 behavioural
        and TLS features, ``attack_family`` (metadata) and ``label``.
    """
    rng = np.random.default_rng(seed)
    n_sessions = cfg.external_sessions if external else cfg.n_sessions
    n_latent = len(_PROFILES[0].latent_mean)
    n_clients = cfg.n_benign_hosts + cfg.n_attack_hosts

    # --- Hosts and servers: effects shared by all of their sessions -------
    host_effect = rng.normal(0.0, cfg.host_sd, (n_clients, n_latent))
    server_effect = rng.normal(0.0, cfg.server_sd, (cfg.n_servers, n_latent))
    browser_stack = rng.integers(0, _N_BROWSER_STACKS, n_clients)
    library_stack = rng.integers(
        _N_BROWSER_STACKS, len(_TLS_STACKS), n_clients
    )
    server_tls13 = rng.random(cfg.n_servers) < 0.85
    server_h2 = rng.random(cfg.n_servers) < 0.80
    server_sni_len = rng.integers(9, 31, cfg.n_servers)
    server_port = np.where(rng.random(cfg.n_servers) < 0.90, 443, 8443)
    server_port[: cfg.n_victim_servers] = 443
    popularity = 1.0 / np.arange(1, cfg.n_servers + 1)
    popularity = rng.permutation(popularity / popularity.sum())

    # --- Sessions: label, profile, endpoints and latent behaviour ---------
    is_attack = rng.random(n_sessions) < cfg.attack_session_fraction
    profile = np.empty(n_sessions, dtype=np.int64)
    for attack_class in (False, True):
        ids = [i for i, p in enumerate(_PROFILES)
               if p.is_attack == attack_class]
        weights = np.array([_PROFILES[i].weight for i in ids])
        members = is_attack == attack_class
        profile[members] = rng.choice(
            ids, int(members.sum()), p=weights / weights.sum()
        )
    client = np.where(
        is_attack,
        cfg.n_benign_hosts + rng.integers(0, cfg.n_attack_hosts, n_sessions),
        rng.integers(0, cfg.n_benign_hosts, n_sessions),
    )
    # Attacker machines also emit a little benign background traffic, so
    # the source address is a strong but not a perfect label proxy.
    background = ~is_attack & (
        rng.random(n_sessions) < cfg.attacker_background_fraction
    )
    client[background] = cfg.n_benign_hosts + rng.integers(
        0, cfg.n_attack_hosts, int(background.sum())
    )
    server = np.where(
        is_attack,
        rng.integers(0, cfg.n_victim_servers, n_sessions),
        rng.choice(cfg.n_servers, n_sessions, p=popularity),
    )
    profile_mean = np.array([p.latent_mean for p in _PROFILES])
    session_mean = (
        profile_mean[profile]
        + host_effect[client]
        + server_effect[server]
        + rng.normal(0.0, cfg.session_sd, (n_sessions, n_latent))
    )
    library_prob = np.array([p.library_client_prob for p in _PROFILES])
    uses_library = rng.random(n_sessions) < library_prob[profile]
    session_stack = np.where(
        uses_library, library_stack[client], browser_stack[client]
    )

    # --- Session start times ----------------------------------------------
    day, hour = 86_400.0, 3_600.0
    capture_start = cfg.capture_start_epoch
    if external:
        capture_start += cfg.external_offset_days * day
    session_start = (
        capture_start
        + rng.integers(0, cfg.capture_days, n_sessions) * day
        + rng.uniform(8 * hour, 18 * hour, n_sessions)
    )
    if not external:
        # Testbed artefact: every attack family is launched only inside
        # its own scheduled one-hour windows; day 0 is attack-free.
        n_windows = 2
        shape = (len(_PROFILES), n_windows)
        window_start = (
            capture_start
            + rng.integers(1, cfg.capture_days, shape) * day
            + rng.uniform(8 * hour, 17 * hour, shape)
        )
        chosen = window_start[profile, rng.integers(0, n_windows, n_sessions)]
        scheduled = chosen + rng.uniform(0.0, hour, n_sessions)
        session_start = np.where(is_attack, scheduled, session_start)

    # --- Flows: noisy repetitions of their session's behaviour ------------
    dispersion = 2.0
    success_prob = dispersion / (
        dispersion + cfg.mean_flows_per_session - 1.0
    )
    n_flows = 1 + rng.negative_binomial(dispersion, success_prob, n_sessions)
    sess = np.repeat(np.arange(n_sessions), n_flows)
    n_rows = sess.size
    first_row = np.cumsum(n_flows) - n_flows
    position = np.arange(n_rows) - first_row[sess]
    prof = profile[sess]
    noise_scale = np.array([p.noise_scale for p in _PROFILES])[prof]
    latent = session_mean[sess] + rng.normal(
        0.0, 1.0, (n_rows, n_latent)
    ) * (cfg.flow_sd * noise_scale)[:, None]

    # --- Flow statistics (derived quantities stay mutually consistent) ----
    duration = np.exp(latent[:, 0])
    fwd_packets = np.maximum(3.0, np.rint(np.exp(latent[:, 1])))
    bwd_packets = np.maximum(2.0, np.rint(np.exp(latent[:, 2])))
    fwd_bytes = np.rint(fwd_packets * np.clip(np.exp(latent[:, 3]), 40, 1460))
    bwd_bytes = np.rint(bwd_packets * np.clip(np.exp(latent[:, 4]), 40, 1460))
    packets = fwd_packets + bwd_packets
    total_bytes = fwd_bytes + bwd_bytes
    pkt_len_mean = total_bytes / packets
    iat_mean = duration / (packets - 1.0)
    record_len_mean = np.clip(np.exp(latent[:, 7]), 64, 16_384)

    # --- TLS metadata visible without decryption --------------------------
    stack = session_stack[sess]
    resumed = (position > 0) & (rng.random(n_rows) < 0.5)
    client_hello_len = (
        _TLS_STACKS[stack, 0] + server_sni_len[server[sess]] + 180 * resumed
    )
    offers_h2 = _TLS_STACKS[stack, 3].astype(bool)

    # --- Identifiers -------------------------------------------------------
    gap_mean = np.array([p.flow_gap_s for p in _PROFILES])[prof]
    gap = rng.exponential(gap_mean)
    gap[first_row] = 0.0
    elapsed = np.cumsum(gap)
    elapsed -= elapsed[first_row][sess]
    client_ip, server_ip = _address_plan(cfg, external, rng)
    # Ephemeral ports are allocated sequentially inside a session, which
    # makes the source port a session fingerprint.
    port_base = rng.integers(0, 28_232, n_sessions)
    src_port = 32_768 + (port_base[sess] + 2 * position) % 28_232
    prefix = "X" if external else "S"
    names = np.array([p.name for p in _PROFILES])

    return pd.DataFrame(
        {
            "timestamp": np.round(session_start[sess] + elapsed, 3),
            "src_ip": client_ip[client[sess]],
            "src_port": src_port,
            "dst_ip": server_ip[server[sess]],
            "dst_port": server_port[server[sess]],
            "session_id": np.char.add(prefix, np.char.zfill(
                sess.astype(str), 6)),
            "flow_duration": duration,
            "fwd_packets": fwd_packets.astype(np.int64),
            "bwd_packets": bwd_packets.astype(np.int64),
            "fwd_bytes": fwd_bytes.astype(np.int64),
            "bwd_bytes": bwd_bytes.astype(np.int64),
            "pkt_len_mean": pkt_len_mean,
            "pkt_len_std": pkt_len_mean * np.exp(latent[:, 6]),
            "iat_mean": iat_mean,
            "iat_std": iat_mean * np.exp(latent[:, 5]),
            "flow_bytes_per_s": total_bytes / duration,
            "flow_pkts_per_s": packets / duration,
            "bwd_fwd_bytes_ratio": bwd_bytes / fwd_bytes,
            "tls_is_v13": server_tls13[server[sess]].astype(np.int64),
            "tls_alpn_h2": (offers_h2 & server_h2[server[sess]]).astype(
                np.int64),
            "tls_client_hello_len": client_hello_len,
            "tls_n_cipher_suites": _TLS_STACKS[stack, 1],
            "tls_n_extensions": _TLS_STACKS[stack, 2] + resumed,
            "tls_handshake_duration": np.exp(latent[:, 8]),
            "tls_record_len_mean": record_len_mean,
            "tls_record_len_std": record_len_mean * np.exp(latent[:, 9]),
            "attack_family": names[prof],
            "label": np.where(is_attack[sess], "ATTACK", "BENIGN"),
        }
    )


# ==========================================================================
# 3. Dataset loading (real CSV or synthetic frame -> numeric arrays)
# ==========================================================================

# Column roles are detected by normalised name (lower case, alphanumeric
# only), so "Src IP", "SourceIP" and "src_ip" are all recognised.  The
# aliases cover CICFlowMeter, DoHMeter, NTLFlowLyzer and Zeek-style headers.
LABEL_ALIASES = frozenset({"label", "class", "target"})
SESSION_ALIASES = frozenset({"sessionid", "session", "sessionuid"})
SRC_IP_ALIASES = frozenset(
    {"srcip", "sourceip", "originh", "idorigh", "saddr", "srcaddr", "ipsrc"}
)
DST_IP_ALIASES = frozenset(
    {"dstip", "destinationip", "responh", "idresph", "daddr", "dstaddr",
     "ipdst", "destip"}
)
SRC_PORT_ALIASES = frozenset(
    {"srcport", "sourceport", "originp", "idorigp", "sport"}
)
DST_PORT_ALIASES = frozenset(
    {"dstport", "destinationport", "responp", "idrespp", "dport", "destport"}
)
TIME_ALIASES = frozenset(
    {"timestamp", "ts", "starttime", "flowstarttime", "stime"}
)
# Bookkeeping columns that must never reach the model in ANY pipeline.
# Fine-grained attack categories are label leaks; flow ids are row keys.
METADATA_ALIASES = frozenset(
    {"flowid", "uid", "id", "index", "unnamed0", "unnamed01",
     "trafficcategory", "attackfamily", "attackcat", "attacktype",
     "attackname", "category", "subcategory", "subtype", "scenario",
     "scenarioid", "sublabel", "detailedlabel", "taxonomy",
     "operationalclass", "runindex", "split", "captureunit", "sourcefile",
     "testbed", "cell"}
)


class Schema(NamedTuple):
    """Resolved roles of the CSV columns."""

    label: str
    session: str | None
    src_ip: str | None
    dst_ip: str | None
    timestamp: str | None
    identifiers: tuple[str, ...]
    features: tuple[str, ...]
    excluded: tuple[str, ...]


@dataclass
class FlowDataset:
    """Model-ready arrays of one capture.

    Behavioural features and identifier features are stored separately so
    that a pipeline can mask the identifiers without changing the input
    width of the network.

    Attributes:
        behavior: Flow/TLS statistics, shape ``(n_rows, n_behavior)``.
        identifiers: Numeric encoding of the identifier columns.
        labels: 1 for attack, 0 for benign.
        groups: Integer session code of each row (the leakage unit).
        behavior_names: Column names of ``behavior``.
        identifier_names: Column names of ``identifiers``.
        info: Provenance and descriptive statistics for the report.
    """

    behavior: np.ndarray
    identifiers: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    behavior_names: list[str]
    identifier_names: list[str]
    info: dict[str, Any] = field(default_factory=dict)

    def design_matrix(self, use_identifiers: bool,
                      use_behaviour: bool = True) -> np.ndarray:
        """Return the model input, with each feature block kept or masked.

        Masking instead of dropping keeps the architecture, the parameter
        count and the seed-matched initial weights identical across
        pipelines.  A constant-zero input carries no information.
        """
        behaviour, identifiers = self.behavior, self.identifiers
        if not use_behaviour:
            behaviour = np.zeros_like(behaviour)
        if not use_identifiers:
            identifiers = np.zeros_like(identifiers)
        return np.hstack([behaviour, identifiers])


def normalize_name(name: object) -> str:
    """Lower-case a header or label and keep only letters and digits."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def sha256_of_file(path: Path) -> str:
    """Hash an input file in chunks so that the data source is traceable."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_flow_csvs(paths: Sequence[Path]) -> pd.DataFrame:
    """Read and concatenate flow CSV files, failing loudly if one is absent.

    A missing file is an error, never a reason to fall back silently to
    synthetic data: results must not be mislabelled as real.
    """
    frames = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"CSV file not found: {path}")
        frame = pd.read_csv(path, low_memory=False)
        frame.columns = [str(column).strip() for column in frame.columns]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def resolve_schema(frame: pd.DataFrame, options: SchemaOptions) -> Schema:
    """Decide which columns are label, session, identifiers and features.

    Every numeric column that is not a label, a session key, an identifier
    or bookkeeping metadata becomes a behavioural feature.  The resolved
    schema is printed by the caller and should always be inspected: a
    label proxy left among the features invalidates both pipelines.
    """
    keys = {column: normalize_name(column) for column in frame.columns}

    def find(
        aliases: frozenset[str], override: str | None = None
    ) -> str | None:
        """Return ``override`` if given, else the first aliased column."""
        if override is not None:
            if override not in frame.columns:
                raise ValueError(f"Column {override!r} is not in the data.")
            return override
        return next((c for c, k in keys.items() if k in aliases), None)

    label = find(LABEL_ALIASES, options.label_col)
    if label is None:
        raise ValueError("No label column found; pass --label-col.")
    session = find(SESSION_ALIASES, options.session_col)
    src_ip, dst_ip = find(SRC_IP_ALIASES), find(DST_IP_ALIASES)
    timestamp = find(TIME_ALIASES)
    detected = tuple(
        c for c in (src_ip, dst_ip, find(SRC_PORT_ALIASES),
                    find(DST_PORT_ALIASES), timestamp) if c is not None
    )
    identifiers = detected
    if options.identifier_cols is not None:
        identifiers = tuple(
            str(find(frozenset(), c)) for c in options.identifier_cols
        )
    # Detected identifiers stay reserved even when the user selects a
    # subset for Pipeline A: an identifier must never slip into the
    # behavioural features that Pipeline B is allowed to see.
    reserved = {label, session, *detected, *identifiers,
                *options.drop_cols}
    reserved |= {c for c, k in keys.items() if k in METADATA_ALIASES}

    features, excluded = [], []
    for column in frame.columns:
        if column in reserved:
            continue
        # Numeric = (almost) every non-missing value converts to a
        # number.  Missing values are imputed later, so a sparse column
        # (e.g. a protocol-specific statistic) still counts as numeric.
        present = int(frame[column].notna().sum())
        numeric = pd.to_numeric(frame[column], errors="coerce")
        if present and numeric.notna().sum() >= 0.99 * present:
            features.append(column)
        else:
            excluded.append(column)
    if not features:
        raise ValueError("No numeric behavioural feature column was found.")
    return Schema(label, session, src_ip, dst_ip, timestamp, identifiers,
                  tuple(features), tuple(excluded))


def binarise_labels(
    series: pd.Series, benign_labels: frozenset[str]
) -> np.ndarray:
    """Map a label column to 0 (benign) / 1 (attack).

    Numeric labels follow the usual convention (0 is benign).  Text labels
    are benign when their normalised form is in ``benign_labels``; every
    other value is treated as an attack.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().all():
        return (numeric.to_numpy() != 0).astype(np.int64)
    text = series.astype(str).map(normalize_name)
    return (~text.isin(benign_labels)).to_numpy().astype(np.int64)


def to_epoch_seconds(series: pd.Series) -> np.ndarray | None:
    """Convert a numeric or textual timestamp column to epoch seconds."""
    present = max(int(series.notna().sum()), 1)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= 0.99 * present:
        return numeric.to_numpy(dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stamps = pd.to_datetime(
            series.astype(str), errors="coerce", utc=True
        )
    if stamps.notna().sum() < 0.99 * present:
        return None
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    seconds = (stamps - epoch) / pd.Timedelta(seconds=1)
    return seconds.to_numpy(dtype=np.float64)


def _ipv4_octets(values: Sequence[object]) -> np.ndarray:
    """Four octets per value; NaN for anything that is not IPv4."""
    packed = np.full((len(values), 4), np.nan)
    for row, value in enumerate(values):
        try:
            address = ipaddress.IPv4Address(str(value).strip())
        except ValueError:
            continue
        packed[row] = list(address.packed)
    return packed


def identifier_kind(series: pd.Series) -> str:
    """Decide how an identifier column is encoded.

    Returns ``"numeric"`` (ports, epoch times, flags), ``"ipv4"``,
    ``"time"`` (textual timestamps) or ``"hash"`` (any other text).  The
    decision is taken once, on the benchmark, and reused for the external
    capture so that both are encoded in the same way even if a column is
    empty in one of them.
    """
    present = int(series.notna().sum())
    if present == 0:
        return "numeric"
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() >= 0.99 * present:
        return "numeric"
    unique = pd.unique(series.dropna())
    is_ipv4 = pd.Series(np.isfinite(_ipv4_octets(unique)[:, 0]), index=unique)
    if is_ipv4.reindex(series.dropna()).sum() >= 0.99 * present:
        return "ipv4"
    return "time" if to_epoch_seconds(series) is not None else "hash"


def encode_identifier(
    series: pd.Series, name: str, kind: str | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Turn one identifier column into numeric model inputs.

    The encoding is stateless (each value is encoded on its own), so the
    encoding step itself cannot leak information between partitions.  It
    mirrors what flawed pipelines commonly do: ports and numeric times
    are used as they are, IPv4 addresses become four octets, textual
    times become epoch seconds and any other string becomes a stable
    hash.  Missing or malformed values stay NaN and are imputed like any
    other missing value.
    """
    kind = kind or identifier_kind(series)
    if kind == "numeric":
        numeric = pd.to_numeric(series, errors="coerce")
        return numeric.to_numpy(dtype=np.float64)[:, None], [name]
    if kind == "time":
        seconds = to_epoch_seconds(series)
        if seconds is None:
            seconds = np.full(len(series), np.nan)
        return seconds[:, None], [name]
    # Encode each distinct value once; code -1 (missing) maps to NaN.
    codes, unique = pd.factorize(series)
    if kind == "ipv4":
        table = np.vstack([_ipv4_octets(unique), np.full((1, 4), np.nan)])
        return table[codes], [f"{name}_octet{i}" for i in range(1, 5)]
    hashed = np.array(
        [zlib.crc32(str(value).strip().encode("utf-8")) / 2**32
         for value in unique] + [np.nan]
    )
    return hashed[codes][:, None], [f"{name}_hash"]


def derive_groups(
    frame: pd.DataFrame, schema: Schema, options: SchemaOptions
) -> tuple[np.ndarray, str]:
    """Build the session code of every row and describe how it was built.

    A session column is used when available.  Otherwise the unordered
    host pair is used as a proxy, optionally cut into fixed time windows.
    Such proxies remove flow-level leakage between partitions but do not
    prove independence between hosts or captures.
    """
    if schema.session is not None:
        keys = frame[schema.session].astype(str).astype(object)
        method = f"column {schema.session!r}"
    elif schema.src_ip is not None and schema.dst_ip is not None:
        left = frame[schema.src_ip].astype(str).to_numpy(dtype=object)
        right = frame[schema.dst_ip].astype(str).to_numpy(dtype=object)
        swap = left > right
        low, high = np.where(swap, right, left), np.where(swap, left, right)
        keys = pd.Series(low + "|" + high, dtype=object)
        method = "unordered host pair (proxy for a session)"
        if options.session_window_s > 0:
            seconds = None
            if schema.timestamp is not None:
                seconds = to_epoch_seconds(frame[schema.timestamp])
            if seconds is None:
                raise ValueError(
                    "--session-window needs a parsable timestamp column."
                )
            bucket = np.floor(
                np.nan_to_num(seconds) / options.session_window_s
            ).astype(np.int64)
            keys = keys + "|" + pd.Series(bucket.astype(str), dtype=object)
            method += f" in {options.session_window_s:g}-second windows"
    else:
        raise ValueError(
            "Cannot build session groups: the data has neither a session "
            "column nor source/destination IP columns. Pass --session-col."
        )
    codes, _ = pd.factorize(keys)
    return codes.astype(np.int64), method


def find_label_proxies(
    behavior: np.ndarray, labels: np.ndarray, names: Sequence[str],
    threshold: float = 0.98,
) -> list[str]:
    """List features whose correlation with the label is suspiciously high.

    A single column that almost reproduces the label is usually a leaked
    label (for example an attack-category code), not a detection signal.
    """
    table = pd.DataFrame(behavior, columns=list(names))
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        corr = table.corrwith(pd.Series(labels, dtype=float)).abs()
    return [str(name) for name, value in corr.items()
            if np.isfinite(value) and value > threshold]


def build_dataset(
    frame: pd.DataFrame, schema: Schema, options: SchemaOptions,
    cfg: ExperimentConfig, source: str,
    identifier_kinds: dict[str, str] | None = None,
) -> FlowDataset:
    """Convert a flow table into the arrays used by every pipeline.

    ``identifier_kinds`` fixes the encoding of every identifier column;
    pass the benchmark's ``info["identifier_kinds"]`` when building the
    external capture.

    Only stateless, row-local operations happen here (type conversion,
    removal of rows without a single usable feature, signed log
    transform), so this step is identical for all pipelines and cannot
    leak information.  Everything that is *fitted* (imputation, scaling,
    SMOTE) lives in ``prepare_data``.
    """
    missing = [c for c in (*schema.features, *schema.identifiers,
                           schema.label) if c not in frame.columns]
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")
    labels = binarise_labels(frame[schema.label], options.benign_labels)
    behavior = frame[list(schema.features)].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    kinds = identifier_kinds or {
        c: identifier_kind(frame[c]) for c in schema.identifiers}
    encoded = [encode_identifier(frame[c], c, kinds[c])
               for c in schema.identifiers]
    identifier_names = [name for _, names in encoded for name in names]
    identifiers = np.zeros((len(frame), 0))
    if encoded:
        identifiers = np.hstack([values for values, _ in encoded])
    groups, group_method = derive_groups(frame, schema, options)

    # Infinite values (e.g. rates of zero-duration flows) are treated as
    # missing.  Missing values are NOT filled here: imputation is a fitted
    # step and belongs to ``prepare_data``.  The only row-local cleaning
    # rule is to drop rows that have no usable behavioural feature.
    behavior[~np.isfinite(behavior)] = np.nan
    identifiers[~np.isfinite(identifiers)] = np.nan
    keep = np.isfinite(behavior).any(axis=1)
    n_all_missing = int((~keep).sum())
    if options.max_rows and int(keep.sum()) > options.max_rows:
        # Sub-sample whole sessions so that the grouping stays intact.
        rng = np.random.default_rng(cfg.data_seed)
        ids, counts = np.unique(groups[keep], return_counts=True)
        order = rng.permutation(ids.size)
        chosen = ids[order][np.cumsum(counts[order]) <= options.max_rows]
        keep &= np.isin(groups, chosen)
    behavior, identifiers = behavior[keep], identifiers[keep]
    labels, groups = labels[keep], groups[keep]
    if np.unique(labels).size != 2:
        raise ValueError(
            f"{source}: both classes are required after cleaning; check "
            "--label-col and --benign-labels."
        )
    if cfg.log_transform:
        # Flow volumes and rates are heavy-tailed.  sign(x) * log(1 + |x|)
        # is monotone and row-local, hence safe before the split.
        behavior = np.sign(behavior) * np.log1p(np.abs(behavior))

    per_group = pd.DataFrame({"g": groups, "y": labels}).groupby("g")["y"]
    info = {
        "source": source,
        "rows": int(labels.size),
        "rows_dropped_all_missing": n_all_missing,
        "missing_cell_fraction": float(np.isnan(behavior).mean()),
        "attack_rows": int(labels.sum()),
        "attack_fraction": float(labels.mean()),
        "sessions": int(per_group.ngroups),
        "attack_sessions": int((per_group.max() == 1).sum()),
        "mixed_label_sessions": int((per_group.nunique() > 1).sum()),
        "median_rows_per_session": float(per_group.size().median()),
        "session_definition": group_method,
        "behavior_features": list(schema.features),
        "identifier_features": identifier_names,
        "identifier_kinds": kinds,
        "excluded_columns": list(schema.excluded),
        "possible_label_proxies": find_label_proxies(
            behavior, labels, schema.features
        ),
    }
    return FlowDataset(behavior, identifiers, labels, groups,
                       list(schema.features), identifier_names, info)


# ==========================================================================
# 4. Splitting and preprocessing (the only place where pipelines differ)
# ==========================================================================


class Split(NamedTuple):
    """Row indices of the three disjoint partitions."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


class SmoteResult(NamedTuple):
    """Synthetic rows together with the rows they were built from.

    Attributes:
        features: Synthetic rows, shape ``(n_synthetic, n_features)``.
        label: Class of every synthetic row (the minority class).
        seed_parent: Index of the row each synthetic row started from.
        mate_parent: Index of the neighbour it was interpolated towards.
    """

    features: np.ndarray
    label: int
    seed_parent: np.ndarray
    mate_parent: np.ndarray


@dataclass
class PreparedData:
    """Arrays ready for training plus an audit trail of the preparation.

    Attributes:
        x_train, y_train, x_val, y_val, x_test, y_test: Model inputs and
            labels of the three partitions.
        test_origin: Provenance of each test row: 0 real, 1 synthetic
            with both parents outside training, 2 synthetic with at
            least one parent in training.
        preprocessor: Fitted imputer and scaler, reused unchanged for the
            external capture.
        audit: Measured contamination of this preparation.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    test_origin: np.ndarray
    preprocessor: Pipeline
    audit: dict[str, Any]


def make_split(
    labels: np.ndarray, groups: np.ndarray, seed: int,
    cfg: ExperimentConfig, by_group: bool,
) -> Split:
    """Create a 70/15/15 split, either of rows or of whole sessions.

    ``ShuffleSplit`` and ``GroupShuffleSplit`` are the same algorithm
    applied to different units (rows vs. sessions), so the unit is the
    only thing that distinguishes the flawed split from the rigorous one.
    With ``by_group=True`` the fractions refer to sessions; row fractions
    then vary slightly with session sizes.

    The function is always called on the ORIGINAL rows, before anything
    is fitted or synthesised.  Its result therefore depends only on the
    seed and on the split unit, and pipelines that share a split unit
    are evaluated on exactly the same real rows.

    A candidate split is rejected only if a partition lacks one of the
    classes (F1 would be undefined) or if training has fewer than two
    rows of a class (SMOTE would be undefined).  The check uses labels
    alone, never model performance, and the number of attempts is bounded.
    """
    index = np.arange(labels.size)
    holdout = cfg.val_frac + cfg.test_frac
    splitter = GroupShuffleSplit if by_group else ShuffleSplit
    for attempt in range(cfg.max_split_attempts):
        state = seed + 7919 * attempt
        outer = splitter(n_splits=1, test_size=holdout, random_state=state)
        inner = splitter(n_splits=1, test_size=cfg.test_frac / holdout,
                         random_state=state + 1)
        # Row splits must not even receive the session codes.
        train, rest = next(
            outer.split(index, groups=groups if by_group else None)
        )
        val_pos, test_pos = next(
            inner.split(rest, groups=groups[rest] if by_group else None)
        )
        split = Split(train, rest[val_pos], rest[test_pos])
        has_both = all(np.unique(labels[part]).size == 2 for part in split)
        if has_both and np.bincount(labels[train]).min() >= 2:
            return split
    raise ValueError(
        "No split with both classes in every partition was found. The "
        "data has too few sessions per class for a session-level split; "
        "use a finer session definition (--session-col/--session-window) "
        "or independent captures. Do not fall back to a row split."
    )


def smote_with_lineage(
    features: np.ndarray, labels: np.ndarray, seed: int,
    cfg: ExperimentConfig,
) -> SmoteResult:
    """Run SMOTE on the given rows and keep track of every parent.

    This is the standard algorithm of Chawla et al. (2002): each synthetic
    row is ``seed + u * (mate - seed)`` with ``u ~ U(0, 1)``, where the
    seed is a random minority row and the mate is one of its ``k``
    nearest minority neighbours.  Enough rows are created to balance the
    two classes.  It is implemented here, rather than taken from a
    library, because the experiment needs the parent indices: they tell
    whether a synthetic row carries information across the train/test
    boundary.

    Which rows are passed in (all rows or training rows only) is decided
    by the caller and is exactly what separates the flawed from the
    rigorous use of SMOTE.  ``features`` must already be on comparable
    scales, because the neighbour search uses Euclidean distance.

    Returns:
        The synthetic rows, their class and, for each of them, the index
        (into ``features``) of its two parents.  The result is empty if
        the classes are already balanced.
    """
    counts = np.bincount(labels, minlength=2)
    minority = int(np.argmin(counts))
    n_new = int(counts.max() - counts.min())
    members = np.flatnonzero(labels == minority)
    empty = np.zeros(0, dtype=np.int64)
    if n_new == 0:
        return SmoteResult(features[:0], minority, empty, empty)
    k = min(cfg.smote_k_neighbors, members.size - 1)
    if k < 1:
        raise ValueError("SMOTE needs at least two minority-class rows.")
    search = NearestNeighbors(n_neighbors=k + 1).fit(features[members])
    # Column 0 is the row itself; the remaining k are its neighbours.
    neighbours = search.kneighbors(
        features[members], return_distance=False
    )[:, 1:]
    rng = np.random.default_rng([seed, 7])
    seeds = rng.integers(0, members.size, n_new)
    mates = neighbours[seeds, rng.integers(0, k, n_new)]
    gap = rng.random((n_new, 1))
    origin = features[members[seeds]]
    synthetic = origin + gap * (features[members[mates]] - origin)
    return SmoteResult(synthetic, minority, members[seeds], members[mates])


def prepare_data(
    dataset: FlowDataset, spec: PipelineSpec, seed: int,
    cfg: ExperimentConfig,
) -> PreparedData:
    """Split, preprocess and balance one dataset as dictated by ``spec``.

    The steps are the same for every pipeline; a switch only changes
    which rows a step is allowed to see.

    1. The ORIGINAL rows are partitioned (rows or sessions).  Nothing has
       been fitted yet, so pipelines with the same split unit share the
       same real train/validation/test rows for a given seed.
    2. Imputation medians and scaling moments are fitted on training rows
       (rigorous) or on all rows (flaw) and applied to every row.
    3. SMOTE runs in that model-input space on training rows (rigorous)
       or on all rows (flaw).  In the flawed case every synthetic row is
       sent to train, validation or test with probabilities 70/15/15,
       which is what shuffling the oversampled dataset before splitting
       does to it.

    For Pipeline A this is the textbook flawed order "scale everything,
    oversample everything, then shuffle and split": the scaler and SMOTE
    see the whole dataset, and real and synthetic rows are distributed
    over the partitions independently and uniformly at random.  Fixing
    the partition of the real rows first changes nothing statistically
    and makes every comparison refer to the same real rows.

    Raises:
        RuntimeError: If a pipeline that claims a session-level split
            shares a session between partitions, or if synthetic rows
            reach validation/test without global SMOTE.  These guards
            turn a silent leak into a hard failure.
    """
    raw = dataset.design_matrix(spec.use_identifiers, spec.use_behaviour)
    labels, groups = dataset.labels, dataset.groups
    everything = np.arange(labels.size)

    # ---- Step 1: partition the original rows ----------------------------
    split = make_split(labels, groups, seed, cfg, by_group=spec.group_split)
    part_of = np.empty(labels.size, dtype=np.int64)
    for code, rows in enumerate(split):
        part_of[rows] = code  # 0 train, 1 validation, 2 test

    # ---- Step 2: preprocessing statistics -------------------------------
    # FLAW when global: medians, means and variances of rows that are
    # later used for validation and testing shape the training inputs.
    fit_rows = everything if spec.global_preprocessing else split.train
    preprocessor = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
    ).fit(raw[fit_rows])
    features = preprocessor.transform(raw)

    # ---- Step 3: class balancing ----------------------------------------
    # FLAW when global: synthetic rows are interpolated between rows of
    # different partitions, and validation and test receive synthetic
    # rows and a balanced class prior.
    scope = everything if spec.global_smote else split.train
    smote = smote_with_lineage(features[scope], labels[scope], seed, cfg)
    seed_part = part_of[scope[smote.seed_parent]]
    mate_part = part_of[scope[smote.mate_parent]]
    destination = np.zeros(smote.seed_parent.size, dtype=np.int64)
    if spec.global_smote:
        rng = np.random.default_rng([seed, 11])
        destination = rng.choice(
            3, destination.size,
            p=[cfg.train_frac, cfg.val_frac, cfg.test_frac],
        )

    def assemble(code: int) -> tuple[np.ndarray, np.ndarray]:
        """Stack the real and the synthetic rows of one partition."""
        extra = destination == code
        inputs = np.vstack([features[split[code]], smote.features[extra]])
        targets = np.concatenate([
            labels[split[code]],
            np.full(int(extra.sum()), smote.label, dtype=np.int64),
        ])
        return inputs.astype(np.float32), targets

    x_train, y_train = assemble(0)
    x_val, y_val = assemble(1)
    x_test, y_test = assemble(2)

    # ---- Lineage: which synthetic rows cross the train/test boundary ----
    has_train_parent = (seed_part == 0) | (mate_part == 0)
    has_eval_parent = (seed_part != 0) | (mate_part != 0)
    in_train, in_test = destination == 0, destination == 2
    test_origin = np.concatenate([
        np.zeros(split.test.size, dtype=np.int64),
        np.where(has_train_parent[in_test], 2, 1),
    ])

    # ---- Audit: measure the leakage instead of assuming its absence -----
    sessions = [np.unique(groups[rows]) for rows in split]
    shared = {
        "train_val": np.intersect1d(sessions[0], sessions[1]).size,
        "train_test": np.intersect1d(sessions[0], sessions[2]).size,
        "val_test": np.intersect1d(sessions[1], sessions[2]).size,
    }

    def share(mask: np.ndarray, among: np.ndarray) -> float:
        """Fraction of the ``among`` rows that satisfy ``mask``."""
        return float(mask[among].mean()) if among.any() else math.nan

    audit = {
        "n_train": int(y_train.size),
        "n_val": int(y_val.size),
        "n_test": int(y_test.size),
        "train_attack_frac": float(y_train.mean()),
        "val_attack_frac": float(y_val.mean()),
        "test_attack_frac": float(y_test.mean()),
        "minority_class": smote.label,
        "val_synth_frac": float((destination == 1).sum() / y_val.size),
        "test_synth_frac": float(in_test.sum() / y_test.size),
        "sessions_shared_train_test": int(shared["train_test"]),
        "test_rows_from_train_sessions": float(
            np.isin(groups[split.test], sessions[0]).mean()
        ),
        # Synthetic training rows built from validation or test rows:
        # evaluation data flowing INTO training.
        "train_synth_eval_parent_frac": share(has_eval_parent, in_train),
        # Synthetic test rows built from training rows: training data
        # flowing INTO the test partition.
        "test_synth_train_parent_frac": share(has_train_parent, in_test),
    }
    if spec.group_split and any(shared.values()):
        raise RuntimeError(f"{spec.key}: a session is shared by partitions.")
    if not spec.global_smote and (destination != 0).any():
        raise RuntimeError(f"{spec.key}: synthetic rows outside training.")

    return PreparedData(x_train, y_train, x_val, y_val, x_test, y_test,
                        test_origin, preprocessor, audit)


# ==========================================================================
# 5. Classifiers and training (identical for every pipeline)
# ==========================================================================


class TabularMLP(nn.Module):
    """Multilayer perceptron for tabular flow features.

    Each hidden block is Linear -> BatchNorm -> ReLU -> Dropout; the
    output is one logit for the attack class.
    """

    def __init__(self, in_features: int, hidden_dims: Sequence[int],
                 dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        width = in_features
        for hidden in hidden_dims:
            layers += [nn.Linear(width, hidden), nn.BatchNorm1d(hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one unnormalised attack logit per flow."""
        return self.network(inputs).squeeze(-1)


class TabularCNN(nn.Module):
    """One-dimensional CNN that reads the feature vector as a sequence.

    The flow features, in the column order of the dataset, form a
    one-channel sequence.  Each block is Conv1d -> BatchNorm -> ReLU ->
    MaxPool(2); the pooled maps are flattened into a dense layer with
    dropout and one output logit.  This is the usual way a CNN is put on
    tabular flow records in the IDS literature; the convolution assumes
    that neighbouring columns are related, which holds for flow meters
    that write the statistics of one quantity next to each other.
    """

    def __init__(self, in_features: int, channels: Sequence[int],
                 kernel: int, hidden: int, dropout: float) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        width, length = 1, in_features
        for out in channels:
            blocks += [nn.Conv1d(width, out, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(out), nn.ReLU(),
                       nn.MaxPool1d(2, ceil_mode=True)]
            width, length = out, math.ceil(length / 2)
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(width * length, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return one unnormalised attack logit per flow."""
        return self.head(self.features(inputs.unsqueeze(1))).squeeze(-1)


def build_network(in_features: int, cfg: ExperimentConfig) -> nn.Module:
    """Create the untrained network that ``cfg.model`` names."""
    if cfg.model == "cnn":
        return TabularCNN(in_features, cfg.cnn_channels, cfg.cnn_kernel,
                          cfg.hidden_dims[-1], cfg.dropout)
    return TabularMLP(in_features, cfg.hidden_dims, cfg.dropout)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so that a run can be replayed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def mean_loss(
    model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor,
    loss_fn: nn.Module, chunk: int = 8192,
) -> float:
    """Compute the sample-weighted mean loss in evaluation mode."""
    model.eval()
    total = 0.0
    for start in range(0, inputs.shape[0], chunk):
        logits = model(inputs[start:start + chunk])
        loss = loss_fn(logits, targets[start:start + chunk])
        total += float(loss.item()) * logits.shape[0]
    return total / inputs.shape[0]


def train_model(
    data: PreparedData, seed: int, cfg: ExperimentConfig,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train the network with early stopping on the validation loss.

    The validation partition is used for one purpose only: after every
    epoch its loss decides whether training continues and which weights
    are kept.  No threshold, hyper-parameter or architecture choice is
    made on it, and the test partition is not touched here at all.

    Returns:
        The model restored to its best validation-loss weights, and a
        dictionary with the best epoch, the epochs run and the best loss.
    """
    seed_everything(seed)
    model = build_network(data.x_train.shape[1], cfg).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    loss_fn = nn.BCEWithLogitsLoss()
    x_train = torch.from_numpy(data.x_train).to(device)
    y_train = torch.from_numpy(data.y_train).float().to(device)
    x_val = torch.from_numpy(data.x_val).to(device)
    y_val = torch.from_numpy(data.y_val).float().to(device)
    shuffler = torch.Generator().manual_seed(seed)
    n_train = x_train.shape[0]

    best_loss, best_epoch, stale_epochs, epochs_run = math.inf, 0, 0, 0
    best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, cfg.max_epochs + 1):
        epochs_run = epoch
        model.train()
        order = torch.randperm(n_train, generator=shuffler).to(device)
        for start in range(0, n_train, cfg.batch_size):
            batch = order[start:start + cfg.batch_size]
            if batch.numel() < 2:
                continue  # BatchNorm cannot normalise a single sample.
            optimiser.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimiser.step()

        val_loss = mean_loss(model, x_val, y_val, loss_fn)
        if not math.isfinite(val_loss):
            raise RuntimeError("Validation loss is not finite.")
        if val_loss < best_loss - cfg.min_delta:
            best_loss, best_epoch, stale_epochs = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stale_epochs += 1
            if stale_epochs >= cfg.patience:
                break
    model.load_state_dict(best_state)
    return model, {"best_epoch": best_epoch, "epochs_run": epochs_run,
                   "best_val_loss": best_loss}


@torch.no_grad()
def predict_logits(
    model: nn.Module, features: np.ndarray, device: torch.device,
    chunk: int = 8192,
) -> np.ndarray:
    """Return the model's logit of every row (higher = more attack-like)."""
    model.eval()
    inputs = torch.from_numpy(np.ascontiguousarray(features)).to(device)
    logits = [
        model(inputs[start:start + chunk]).cpu().numpy()
        for start in range(0, inputs.shape[0], chunk)
    ]
    return np.concatenate(logits).astype(np.float64)


def to_labels(logits: np.ndarray) -> np.ndarray:
    """Apply the fixed decision threshold p = 0.5 (logit >= 0).

    The threshold is pre-declared and never tuned, so that neither
    validation nor test data can influence the decision rule.
    """
    return (logits >= 0).astype(np.int64)


def predict_labels(
    model: nn.Module, features: np.ndarray, device: torch.device,
) -> np.ndarray:
    """Predict 0/1 labels with the fixed decision threshold p = 0.5."""
    return to_labels(predict_logits(model, features, device))


# A fitted classifier, reduced to what the experiment needs: a function
# from model inputs to attack logits (logit >= 0 means p >= 0.5).
Scorer = Callable[[np.ndarray], np.ndarray]


def to_logit(probability: np.ndarray) -> np.ndarray:
    """Log-odds of probabilities, clipped away from 0 and 1."""
    clipped = np.clip(probability.astype(np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(clipped) - np.log1p(-clipped)


def log_loss_of(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Mean binary cross-entropy of logits (the loss of the networks)."""
    signed = np.where(y_true == 1, -logits, logits)
    return float(np.logaddexp(0.0, signed).mean())


def fit_logreg(data: PreparedData, seed: int, cfg: ExperimentConfig,
               ) -> tuple[Scorer, dict[str, Any]]:
    """L2-regularised logistic regression; validation rows are unused."""
    model = LogisticRegression(C=cfg.logreg_c, max_iter=cfg.logreg_max_iter,
                               random_state=seed)
    with warnings.catch_warnings():
        # Reaching the iteration limit is recorded, not printed per run.
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(data.x_train.astype(np.float64), data.y_train)
    iterations = int(np.max(model.n_iter_))

    def score(features: np.ndarray) -> np.ndarray:
        return model.decision_function(
            features.astype(np.float64)).astype(np.float64)

    return score, {"best_epoch": iterations, "epochs_run": iterations}


def fit_forest(data: PreparedData, seed: int, cfg: ExperimentConfig,
               ) -> tuple[Scorer, dict[str, Any]]:
    """Random forest with fully grown trees; validation rows are unused.

    The attack probability is the mean of the trees' leaf frequencies;
    it is turned into log-odds so that every family shares one decision
    rule (logit >= 0) and one prior correction.
    """
    model = RandomForestClassifier(n_estimators=cfg.rf_trees,
                                   random_state=seed, n_jobs=cfg.n_jobs)
    model.fit(data.x_train, data.y_train)

    def score(features: np.ndarray) -> np.ndarray:
        return to_logit(model.predict_proba(features)[:, 1])

    return score, {"best_epoch": cfg.rf_trees, "epochs_run": cfg.rf_trees}


def fit_xgboost(data: PreparedData, seed: int, cfg: ExperimentConfig,
                ) -> tuple[Scorer, dict[str, Any]]:
    """Gradient-boosted trees, stopped early on the validation loss.

    The validation partition plays the role it has for the networks: it
    decides how many boosting rounds are kept and nothing else.  The
    histogram method runs on the CPU for every ``--device``, so that the
    result does not depend on the accelerator.
    """
    try:
        from xgboost import XGBClassifier
    except ImportError as error:  # pragma: no cover - optional package
        raise SystemExit("--model xgb needs the xgboost package "
                         "(pip install xgboost).") from error
    model = XGBClassifier(
        n_estimators=cfg.xgb_rounds, learning_rate=cfg.xgb_learning_rate,
        max_depth=cfg.xgb_max_depth, subsample=cfg.xgb_subsample,
        colsample_bytree=cfg.xgb_colsample, tree_method="hist",
        eval_metric="logloss", early_stopping_rounds=cfg.xgb_patience,
        random_state=seed, n_jobs=cfg.n_jobs if cfg.n_jobs > 0 else None,
        verbosity=0,
    )
    model.fit(data.x_train, data.y_train,
              eval_set=[(data.x_val, data.y_val)], verbose=False)
    best = int(model.best_iteration) + 1
    rounds = int(model.get_booster().num_boosted_rounds())

    def score(features: np.ndarray) -> np.ndarray:
        # With early stopping the prediction uses the best iteration.
        return model.predict(features, output_margin=True).astype(np.float64)

    return score, {"best_epoch": best, "epochs_run": rounds}


def fit_model(
    data: PreparedData, seed: int, cfg: ExperimentConfig,
    device: torch.device,
) -> tuple[Scorer, dict[str, Any]]:
    """Fit the classifier family named by ``cfg.model``.

    Returns:
        A function that maps model inputs to attack logits, and a
        dictionary with ``best_epoch``, ``epochs_run`` and
        ``best_val_loss``.  "Epoch" means training epoch for the
        networks, boosting round for XGBoost, solver iteration for the
        logistic regression and tree for the random forest.  The
        validation loss is recorded for every family, also for those
        that do not use it.
    """
    if cfg.model in NETWORK_FAMILIES:
        network, training = train_model(data, seed, cfg, device)

        def score(features: np.ndarray) -> np.ndarray:
            return predict_logits(network, features, device)

        return score, training
    fit = {"logreg": fit_logreg, "rf": fit_forest,
           "xgb": fit_xgboost}[cfg.model]
    scorer, training = fit(data, seed, cfg)
    training["best_val_loss"] = log_loss_of(data.y_val, scorer(data.x_val))
    return scorer, training


def f1_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return (Macro-F1, attack-class F1); NaN if a class is absent."""
    if np.unique(y_true).size < 2:
        return math.nan, math.nan
    macro = f1_score(y_true, y_pred, labels=[0, 1], average="macro",
                     zero_division=0)
    attack = f1_score(y_true, y_pred, pos_label=1, average="binary",
                      zero_division=0)
    return float(macro), float(attack)


# ==========================================================================
# 6. Scoring scopes and experiment loop
# ==========================================================================

METRICS = ("macro_f1", "attack_f1")
SCOPES = ("rep", "int", "real", "ext")
# Descriptive diagnostics, reported next to the F1 scores but not tested:
# the operating point at the fixed threshold (TPR, TNR) and a threshold-
# free, prevalence-free measure of ranking quality (AUROC).
DIAGNOSTICS = ("tpr", "tnr", "auroc")
DIAGNOSTIC_SCOPES = ("rep", "real", "ext")
# Calibration of the attack probability (expected calibration error and
# Brier score) and the scopes that are also scored with the prior-
# corrected decision rule.  Descriptive, like the diagnostics above.
CALIBRATION = ("ece", "brier")
CORRECTED_SCOPES = ("real", "ext")


def standardised_f1(
    y_true: np.ndarray, y_pred: np.ndarray, prevalence: float
) -> tuple[float, float]:
    """Return (Macro-F1, attack F1) at a reference attack prevalence.

    F1 is not a property of a classifier alone: with the same true
    positive rate and true negative rate it changes with the share of
    attacks among the scored rows.  Test partitions that differ in
    prevalence (for instance because one was oversampled) are therefore
    not comparable through raw F1.  This function removes that effect by
    recomputing the confusion matrix that the observed error rates would
    produce if a fraction ``prevalence`` of the rows were attacks.  It
    equals the raw F1 when ``prevalence`` is the actual attack share.

    Returns NaN for both values if one of the classes is absent.
    """
    positive = y_true == 1
    if positive.all() or not positive.any():
        return math.nan, math.nan
    tpr = float(y_pred[positive].mean())
    tnr = float(1.0 - y_pred[~positive].mean())
    tp, fn = prevalence * tpr, prevalence * (1.0 - tpr)
    tn, fp = (1.0 - prevalence) * tnr, (1.0 - prevalence) * (1.0 - tnr)
    attack = 2.0 * tp / (2.0 * tp + fp + fn) if tp > 0 else 0.0
    benign = 2.0 * tn / (2.0 * tn + fn + fp) if tn > 0 else 0.0
    return (attack + benign) / 2.0, attack


def operating_point(
    y_true: np.ndarray, logits: np.ndarray
) -> tuple[float, float, float]:
    """Return (TPR, TNR, AUROC) of a set of scored rows.

    F1 at a fixed threshold mixes two things: how well the model ranks
    attacks above benign rows, and where the threshold falls on that
    ranking.  TPR and TNR describe the second (they are the two rates
    from which the standardised F1 is computed); AUROC describes the
    first and depends neither on the threshold nor on the prevalence.
    Two pipelines with equal AUROC and different F1 differ in their
    operating point, not in what they learned to separate.

    Returns NaN for all three values if one of the classes is absent.
    """
    positive = y_true == 1
    if positive.all() or not positive.any():
        return math.nan, math.nan, math.nan
    labels = to_labels(logits)
    return (float(labels[positive].mean()),
            float(1.0 - labels[~positive].mean()),
            float(roc_auc_score(y_true, logits)))


def prior_shift_offset(train_prior: float, prevalence: float) -> float:
    """Logit offset that moves a classifier from one class prior to another.

    A posterior that is calibrated where a fraction ``train_prior`` of
    the rows are attacks becomes, by Bayes' rule, the posterior for a
    population with attack share ``prevalence`` and the same class-
    conditional distributions when ``logit(prevalence) -
    logit(train_prior)`` is added to its log-odds (Elkan, 2001; Saerens
    et al., 2002).  Every pipeline trains on class-balanced data, so
    without this offset the threshold 0.5 is placed for a prior of about
    0.5, not for the natural prevalence.

    The offset is computed from two known numbers.  Nothing is fitted on
    validation or test rows, so the corrected rule is as leakage-free as
    the fixed threshold.  It is exact only if balancing changed nothing
    but the prior; SMOTE interpolates rows, so the calibration error
    after correction measures how far that assumption is off.
    """
    return float(math.log(prevalence / (1.0 - prevalence))
                 - math.log(train_prior / (1.0 - train_prior)))


def calibration_at(
    y_true: np.ndarray, logits: np.ndarray, prevalence: float, n_bins: int,
) -> tuple[float, float]:
    """Return (ECE, Brier score) of the attack probability at a prior.

    The rows are re-weighted so that a fraction ``prevalence`` of the
    total weight is on attacks; scopes with different class shares are
    then comparable, exactly as for the standardised F1.  The expected
    calibration error uses ``n_bins`` equal-width bins of the predicted
    attack probability and compares, per bin, the weighted mean
    prediction with the weighted attack share.

    Returns NaN for both values if one of the classes is absent.
    """
    positive = y_true == 1
    if positive.all() or not positive.any():
        return math.nan, math.nan
    share = float(positive.mean())
    weight = np.where(positive, prevalence / share,
                      (1.0 - prevalence) / (1.0 - share))
    probability = expit(logits)
    brier = float(np.average((probability - positive) ** 2, weights=weight))
    bins = np.minimum((probability * n_bins).astype(np.int64), n_bins - 1)
    predicted = np.bincount(bins, weights=weight * probability,
                            minlength=n_bins)
    observed = np.bincount(bins, weights=weight * positive,
                           minlength=n_bins)
    ece = float(np.abs(observed - predicted).sum() / weight.sum())
    return ece, brier


def run_single(
    dataset: FlowDataset, external: FlowDataset | None,
    spec: PipelineSpec, seed: int, cfg: ExperimentConfig,
    prevalence: float, device: torch.device,
) -> dict[str, Any]:
    """Execute one pipeline once and return its scores and audit trail.

    Scopes (see the module docstring): ``rep`` is the raw score on the
    pipeline's own test partition, i.e. the number a paper would print;
    ``int`` is the same partition at the reference prevalence; ``real``
    drops the synthetic rows; ``ext`` is the external capture.  The raw
    versions of ``real`` and ``ext`` are kept for transparency.

    For the ``rep``, ``real`` and ``ext`` scopes the record also holds
    ``<scope>_tpr``, ``<scope>_tnr`` and ``<scope>_auroc`` (see
    ``operating_point``) and ``<scope>_ece`` and ``<scope>_brier`` (see
    ``calibration_at``; at the scope's own class share for ``rep``, at
    the reference prevalence for the others).  For ``real`` and ``ext``
    the suffix ``_pc`` marks the same quantities after the prior
    correction of ``prior_shift_offset``: ``<scope>_pc_macro_f1``,
    ``<scope>_pc_attack_f1``, ``<scope>_pc_tpr``, ``<scope>_pc_tnr``,
    ``<scope>_ece_pc`` and ``<scope>_brier_pc``.

    The ``hit_*`` values are the fraction of correctly classified
    minority-class test rows by provenance: real rows, synthetic rows
    with no parent in training, and synthetic rows with a parent in
    training.  A higher hit rate on the last group than on the second is
    direct evidence that pre-split SMOTE carries training information
    into the test partition.
    """
    data = prepare_data(dataset, spec, seed, cfg)
    score, training = fit_model(data, seed, cfg, device)
    logits = score(data.x_test)
    predictions = to_labels(logits)
    offset = prior_shift_offset(data.audit["train_attack_frac"], prevalence)
    bins = cfg.calibration_bins
    y_test, origin = data.y_test, data.test_origin
    real = origin == 0

    record: dict[str, Any] = {"pipeline": spec.key}

    def store(scope: str, scores: tuple[float, float]) -> None:
        for metric, value in zip(METRICS, scores):
            record[f"{scope}_{metric}"] = value

    def diagnose(scope: str, rates: tuple[float, float, float]) -> None:
        for name, value in zip(DIAGNOSTICS, rates):
            record[f"{scope}_{name}"] = value

    def calibrate(scope: str, labels: np.ndarray | None,
                  scores: np.ndarray | None) -> None:
        """Calibration at pi0 and the prior-corrected decision rule."""
        if labels is None or scores is None:
            labels = scores = np.zeros(0)
        raw = calibration_at(labels, scores, prevalence, bins)
        corrected = calibration_at(labels, scores + offset, prevalence, bins)
        decided = to_labels(scores + offset)
        store(f"{scope}_pc", standardised_f1(labels, decided, prevalence))
        rates = operating_point(labels, scores + offset)
        for name, value, shifted in zip(CALIBRATION, raw, corrected):
            record[f"{scope}_{name}"] = value
            record[f"{scope}_{name}_pc"] = shifted
        record[f"{scope}_pc_tpr"], record[f"{scope}_pc_tnr"] = rates[:2]

    store("rep", f1_pair(y_test, predictions))
    store("int", standardised_f1(y_test, predictions, prevalence))
    store("real", standardised_f1(y_test[real], predictions[real],
                                  prevalence))
    store("real_raw", f1_pair(y_test[real], predictions[real]))
    store("ext", (math.nan, math.nan))
    store("ext_raw", (math.nan, math.nan))
    diagnose("rep", operating_point(y_test, logits))
    diagnose("real", operating_point(y_test[real], logits[real]))
    diagnose("ext", (math.nan, math.nan, math.nan))
    # The reported scope is calibrated against its own class share: it
    # shows how well calibrated the model looks to its own protocol.
    record["rep_ece"], record["rep_brier"] = calibration_at(
        y_test, logits, float(y_test.mean()), bins)
    calibrate("real", y_test[real], logits[real])
    external_logits = None
    if external is not None:
        # The external capture goes through the preprocessing exactly as
        # this pipeline fitted it; nothing is refitted or tuned on it.
        inputs = data.preprocessor.transform(
            external.design_matrix(spec.use_identifiers, spec.use_behaviour)
        ).astype(np.float32)
        external_logits = score(inputs)
        external_predictions = to_labels(external_logits)
        store("ext", standardised_f1(external.labels, external_predictions,
                                     prevalence))
        store("ext_raw", f1_pair(external.labels, external_predictions))
        diagnose("ext", operating_point(external.labels, external_logits))
    calibrate("ext", None if external is None else external.labels,
              external_logits)
    record["prior_offset"] = offset

    minority = y_test == data.audit["minority_class"]
    correct = predictions == y_test
    for name, code in (("real", 0), ("synth_clean", 1),
                       ("synth_contaminated", 2)):
        rows = minority & (origin == code)
        record[f"hit_{name}"] = (
            float(correct[rows].mean()) if rows.any() else math.nan
        )
    record.update(training)
    record.update(data.audit)
    return record


def run_experiment(
    dataset: FlowDataset, external: FlowDataset | None,
    pipelines: Sequence[PipelineSpec], cfg: ExperimentConfig,
    prevalence: float, device: torch.device, log: Callable[[str], None],
) -> pd.DataFrame:
    """Run every pipeline for ``cfg.n_runs`` paired repetitions.

    Run ``i`` uses seed ``base_seed + i`` in every pipeline, for the
    split, for SMOTE, for weight initialisation and for mini-batch order.
    The scores of the pipelines are therefore paired by seed, and
    pipelines with the same split unit are scored on the same real rows.
    """
    records = []
    started = time.perf_counter()
    for run in range(cfg.n_runs):
        seed = cfg.base_seed + run
        for spec in pipelines:
            record = run_single(dataset, external, spec, seed, cfg,
                                prevalence, device)
            records.append({"run": run + 1, "seed": seed, **record})
            log(
                f"[run {run + 1:02d}/{cfg.n_runs:02d} seed={seed}] "
                f"{spec.key:<10s} rep={record['rep_macro_f1']:.4f} "
                f"real={record['real_macro_f1']:.4f} "
                f"ext={record['ext_macro_f1']:.4f} "
                f"(Macro-F1) iters={record['epochs_run']:3d}"
            )
    log(f"Elapsed: {time.perf_counter() - started:.1f} s")
    return pd.DataFrame(records)


# ==========================================================================
# 7. Statistical analysis
# ==========================================================================


def paired_comparison(
    flawed: np.ndarray, control: np.ndarray, cfg: ExperimentConfig
) -> dict[str, Any]:
    """Test whether a pipeline's F1 differs from the control's F1.

    The unit of analysis is the paired difference ``flawed - control`` of
    one run.  Shapiro-Wilk is applied to the differences (the quantity
    whose normality the paired t-test assumes): if normality is not
    rejected the paired t-test is used, otherwise the Wilcoxon
    signed-rank test.

    The runs re-split one dataset, so their scores are not independent
    replications and the plain test is anti-conservative.  The corrected
    resampled t-test of Nadeau and Bengio (2003), which inflates the
    variance by ``n_test / n_train``, is therefore reported as a
    sensitivity analysis next to the requested test.

    Returns:
        Descriptive statistics, the normality check, the selected test
        with its statistic and p-value, a 95% confidence interval for the
        mean difference, effect sizes and the corrected test.
    """
    diff = np.asarray(flawed, float) - np.asarray(control, float)
    n_pairs = int(diff.size)
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    result: dict[str, Any] = {
        "n_pairs": n_pairs, "mean_diff": mean, "sd_diff": sd,
        "median_diff": float(np.median(diff)),
        "pairs_flawed_higher": int((diff > 0).sum()),
        "alternative": cfg.alternative,
    }
    if np.allclose(diff, 0.0):
        result.update(
            shapiro_w=math.nan, shapiro_p=math.nan, normal=False,
            test="none (all paired differences are zero)", statistic=0.0,
            p_value=1.0, ci95=(0.0, 0.0), ci_method="degenerate",
            cohens_dz=math.nan, rank_biserial=math.nan,
            corrected_t=math.nan, corrected_p=1.0,
        )
        return result

    shapiro_w, shapiro_p = math.nan, math.nan
    if sd > 1e-12:
        shapiro_w, shapiro_p = (float(v) for v in stats.shapiro(diff))
    normal = bool(shapiro_p >= cfg.alpha)

    if normal:
        test = stats.ttest_rel(flawed, control, alternative=cfg.alternative)
        name = "paired t-test"
        half = stats.t.ppf(0.975, n_pairs - 1) * sd / math.sqrt(n_pairs)
        ci95, ci_method = (mean - half, mean + half), "Student t"
    else:
        test = stats.wilcoxon(diff, zero_method="wilcox",
                              alternative=cfg.alternative, method="auto")
        name = "Wilcoxon signed-rank test"
        rng = np.random.default_rng(cfg.base_seed)
        resampled = rng.choice(diff, (cfg.bootstrap_resamples, n_pairs))
        low, high = np.quantile(resampled.mean(axis=1), [0.025, 0.975])
        ci95, ci_method = (float(low), float(high)), "percentile bootstrap"

    # Effect sizes: standardised mean difference of the pairs, and the
    # matched-pairs rank-biserial correlation (share of rank mass in the
    # positive direction minus the share in the negative direction).
    nonzero = diff[diff != 0]
    ranks = stats.rankdata(np.abs(nonzero))
    rank_biserial = float(
        (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()
    )
    corrected_t, corrected_p = math.nan, math.nan
    if sd > 1e-12:
        ratio = cfg.test_frac / cfg.train_frac
        corrected_t = mean / math.sqrt((1.0 / n_pairs + ratio) * sd**2)
        tail = stats.t.sf(corrected_t, n_pairs - 1)
        if cfg.alternative == "two-sided":
            tail = 2.0 * stats.t.sf(abs(corrected_t), n_pairs - 1)
        corrected_p = float(tail)

    result.update(
        shapiro_w=shapiro_w, shapiro_p=shapiro_p, normal=normal, test=name,
        statistic=float(test.statistic), p_value=float(test.pvalue),
        ci95=(float(ci95[0]), float(ci95[1])), ci_method=ci_method,
        cohens_dz=mean / sd if sd > 1e-12 else math.nan,
        rank_biserial=rank_biserial,
        corrected_t=float(corrected_t), corrected_p=corrected_p,
    )
    return result


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down adjustment for a family of hypothesis tests."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * np.arange(p.size, 0, -1)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
    return adjusted


#: Quantities on which every pipeline is tested against Pipeline B.
QUANTITIES = {
    "rep": "reported F1 (raw, own test partition)",
    "real": "F1 on real test rows at pi0",
    "ext": "F1 on the external capture at pi0",
    "opt": "optimism (reported minus external)",
}


def add_optimism_columns(results: pd.DataFrame) -> pd.DataFrame:
    """Add the optimism of each run and its three additive components.

    ``opt = rep - ext`` is the gap between the number a pipeline reports
    and the number it achieves on the external capture.  It telescopes
    into ``opt_prior = rep - int`` (the test partition has a different
    class prior), ``opt_synth = int - real`` (the test partition
    contains synthetic rows) and ``opt_real = real - ext`` (what remains
    on real rows at a common prior).
    """
    table = results.copy()
    for metric in METRICS:
        rep, internal = table[f"rep_{metric}"], table[f"int_{metric}"]
        real, ext = table[f"real_{metric}"], table[f"ext_{metric}"]
        table[f"opt_{metric}"] = rep - ext
        table[f"opt_prior_{metric}"] = rep - internal
        table[f"opt_synth_{metric}"] = internal - real
        table[f"opt_real_{metric}"] = real - ext
    return table


def describe(values: np.ndarray) -> dict[str, float] | None:
    """Mean, sample standard deviation and range, or None if undefined."""
    if not np.isfinite(values).all():
        return None
    return {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
            "min": float(values.min()), "max": float(values.max())}


def analyse(
    results: pd.DataFrame, pipelines: Sequence[PipelineSpec],
    cfg: ExperimentConfig,
) -> dict[str, Any]:
    """Summarise the runs and test every pipeline against the control.

    Returns a dictionary with

    * ``summary``: mean, sample standard deviation and range of every
      scope, of the optimism and of its components, per pipeline;
    * ``comparisons``: paired tests against Pipeline B on the four
      quantities of ``QUANTITIES``, for Macro-F1 and attack F1;
    * ``interaction``: in the factorial design, the test of whether the
      protocol effect (A minus B) changes when shortcut candidates are
      present, i.e. ``(A+ID - B+ID) - (A - B)``;
    * ``audit``: mean measured contamination per pipeline;
    * ``diagnostics``: operating point, ranking quality and calibration
      per pipeline (descriptive);
    * ``secondary``: paired tests against Pipeline B of the Macro-F1
      obtained with the prior-corrected decision rule on real test rows
      and on the external capture.  They ask whether a difference that
      the primary analysis found on real rows is a difference in the
      operating point only.

    The p-values of ``comparisons`` and ``interaction`` form the primary
    family for the Holm adjustment; ``secondary`` is adjusted on its own
    and is reported as exploratory.  Quantities that need the external
    capture are skipped without it.
    """
    table = add_optimism_columns(results)
    by_seed = table.set_index(["seed", "pipeline"]).sort_index()
    prefixes = (*SCOPES, "real_raw", "ext_raw", "opt", "opt_prior",
                "opt_synth", "opt_real",
                *(f"{scope}_pc" for scope in CORRECTED_SCOPES))
    summary: dict[str, Any] = {}
    for spec in pipelines:
        rows = by_seed.xs(spec.key, level="pipeline")
        entry: dict[str, Any] = {"title": spec.title}
        for prefix in prefixes:
            for metric in METRICS:
                column = f"{prefix}_{metric}"
                entry[column] = describe(rows[column].to_numpy())
        summary[spec.key] = entry

    control = by_seed.xs(PIPELINE_B.key, level="pipeline")
    comparisons: list[dict[str, Any]] = []
    for spec in pipelines:
        if spec.key == PIPELINE_B.key:
            continue
        rows = by_seed.xs(spec.key, level="pipeline")
        if not rows.index.equals(control.index):
            raise RuntimeError("Runs are not paired by seed.")
        for quantity in QUANTITIES:
            for metric in METRICS:
                column = f"{quantity}_{metric}"
                ours, theirs = rows[column].to_numpy(), control[column]
                if not np.isfinite(ours).all():
                    continue  # needs an external capture
                comparisons.append({
                    "pipeline": spec.key, "quantity": quantity,
                    "metric": metric,
                    **paired_comparison(ours, theirs.to_numpy(), cfg),
                })

    interaction: list[dict[str, Any]] = []
    if {"A", "B", "A+ID", "B+ID"} <= {spec.key for spec in pipelines}:
        for quantity in ("rep", "ext"):
            column = f"{quantity}_macro_f1"
            with_ids = (by_seed.xs("A+ID", level="pipeline")[column]
                        - by_seed.xs("B+ID", level="pipeline")[column])
            without = by_seed.xs("A", level="pipeline")[column] - (
                control[column])
            if not (np.isfinite(with_ids).all()
                    and np.isfinite(without).all()):
                continue
            interaction.append({
                "quantity": quantity, "metric": "macro_f1",
                "protocol_effect_without_ids": float(without.mean()),
                "protocol_effect_with_ids": float(with_ids.mean()),
                **paired_comparison(with_ids.to_numpy(),
                                    without.to_numpy(), cfg),
            })

    secondary: list[dict[str, Any]] = []
    for spec in pipelines:
        if spec.key == PIPELINE_B.key:
            continue
        rows = by_seed.xs(spec.key, level="pipeline")
        for scope in CORRECTED_SCOPES:
            column = f"{scope}_pc_macro_f1"
            ours = rows[column].to_numpy()
            if not np.isfinite(ours).all():
                continue  # needs an external capture
            secondary.append({
                "pipeline": spec.key, "quantity": f"{scope}_pc",
                "metric": "macro_f1",
                **paired_comparison(ours, control[column].to_numpy(), cfg),
            })

    def adjust(family: list[dict[str, Any]]) -> None:
        """Add Holm-adjusted p-values and verdict flags to one family."""
        adjusted = holm_adjust([item["p_value"] for item in family])
        for item, p_holm in zip(family, adjusted):
            location = (item["mean_diff"] if item["normal"]
                        else item["median_diff"])
            item["p_holm"] = float(p_holm)
            item["significant"] = bool(item["p_value"] < cfg.alpha)
            item["direction"] = (
                int(np.sign(location)) if item["significant"] else 0
            )
            # Robust = survives the multiplicity adjustment AND the test
            # that accounts for the dependence between re-split runs.
            item["robust"] = bool(
                p_holm < cfg.alpha and item["corrected_p"] < cfg.alpha
            )

    adjust(comparisons + interaction)
    adjust(secondary)

    audit_columns = [
        "test_rows_from_train_sessions", "test_synth_frac",
        "test_attack_frac", "train_attack_frac",
        "train_synth_eval_parent_frac", "test_synth_train_parent_frac",
        "hit_real", "hit_synth_clean", "hit_synth_contaminated",
        "epochs_run", "prior_offset",
    ]
    audit = results.groupby("pipeline")[audit_columns].mean()
    diagnostics: dict[str, Any] = {}
    for spec in pipelines:
        rows = by_seed.xs(spec.key, level="pipeline")
        names = [f"{scope}_{name}" for scope in DIAGNOSTIC_SCOPES
                 for name in (*DIAGNOSTICS, *CALIBRATION)]
        names += [f"{scope}_{name}" for scope in CORRECTED_SCOPES
                  for name in ("ece_pc", "brier_pc", "pc_tpr", "pc_tnr")]
        diagnostics[spec.key] = {
            name: describe(rows[name].to_numpy()) for name in names
        }
    return {"summary": summary, "comparisons": comparisons,
            "interaction": interaction, "secondary": secondary,
            "audit": audit.to_dict(orient="index"),
            "diagnostics": diagnostics}


# ==========================================================================
# 8. Reporting
# ==========================================================================

_SCOPE_TITLES = ("reported (raw)", "internal @pi0", "real rows @pi0",
                 "external @pi0")
# Wording of a significant difference, by quantity and by its sign.
_VERDICTS = {
    "rep": ("the reported F1 is inflated relative to B",
            "the reported F1 is lower than B's"),
    "real": ("F1 on real test rows is higher than B's",
             "F1 on real test rows is lower than B's"),
    "ext": ("the model does better than B's on the external capture",
            "the model does worse than B's on the external capture"),
    "opt": ("the pipeline is more optimistic than B",
            "the pipeline is less optimistic than B"),
}


def _cell(entry: dict[str, float] | None) -> str:
    """Format a summary cell as 'mean ± std', or 'n/a' if undefined."""
    if entry is None:
        return "n/a"
    return f"{entry['mean']:.4f} ± {entry['std']:.4f}"


def _percent(value: float) -> str:
    """Format a fraction as a percentage, or '-' if undefined."""
    return "-" if not math.isfinite(value) else f"{value:.1%}"


def write_report(
    analysis: dict[str, Any], dataset: FlowDataset,
    external: FlowDataset | None, cfg: ExperimentConfig,
    prevalence: float, log: Callable[[str], None],
) -> None:
    """Print the results: scores by scope, optimism, audit and tests."""
    summary, audit = analysis["summary"], analysis["audit"]
    rule = "=" * 78
    log(rule)
    log(f"DATA SOURCE: {dataset.info['source']}")
    log(f"CLASSIFIER: {cfg.model} = {MODEL_FAMILIES[cfg.model]}")
    log(rule)
    log(f"Reference prevalence pi0 = {prevalence:.4f} (attack share of "
        "the benchmark's original rows)")
    for key, entry in summary.items():
        log(f"  {key}: {entry['title']}")

    for metric, title in (("macro_f1", "Macro-F1"),
                          ("attack_f1", "Attack-class F1")):
        log("")
        log(f"{title} by scope: mean ± sample std over {cfg.n_runs} "
            "paired runs")
        log(f"{'pipeline':<11s}"
            + "".join(f"{name:^17s}" for name in _SCOPE_TITLES))
        for key, entry in summary.items():
            log(f"{key:<11s}" + "".join(
                f"{_cell(entry[f'{scope}_{metric}']):^17s}"
                for scope in SCOPES))
    log("reported: what the pipeline itself would publish; @pi0: F1 "
        "standardised to the reference prevalence.")

    log("")
    if external is None:
        log("Optimism: not available (no --external-csv). Without an "
            "external capture the tests below show that protocols "
            "disagree, not which of them is closer to the truth.")
    else:
        log("Macro-F1 optimism (reported - external) and its components: "
            "mean over runs")
        log(f"{'pipeline':<11s}{'total':^17s}{'= prior shift':^15s}"
            f"{'+ synthetic':^15s}{'+ residual':^15s}")
        for key, entry in summary.items():
            parts = [entry[f"opt_{part}macro_f1"]["mean"]
                     for part in ("prior_", "synth_", "real_")]
            log(f"{key:<11s}{_cell(entry['opt_macro_f1']):^17s}"
                + "".join(f"{value:^+15.4f}" for value in parts))
        log("prior shift: reported - internal@pi0; synthetic: internal - "
            "real rows; residual: real rows - external.")

    log("")
    log("Measured contamination: mean over runs")
    log(f"{'pipeline':<11s}{'test rows of':^14s}{'synthetic':^11s}"
        f"{'synth. train':^14s}{'synth. test':^13s}"
        f"{'hit rate on minority':^24s}")
    log(f"{'':<11s}{'seen sessions':^14s}{'test rows':^11s}"
        f"{'eval. parent':^14s}{'train parent':^13s}"
        f"{'real / clean / contam.':^24s}")
    for key in summary:
        row = audit[key]
        hits = " / ".join(
            "-" if not math.isfinite(row[name]) else f"{row[name]:.3f}"
            for name in ("hit_real", "hit_synth_clean",
                         "hit_synth_contaminated"))
        log(f"{key:<11s}"
            f"{_percent(row['test_rows_from_train_sessions']):^14s}"
            f"{_percent(row['test_synth_frac']):^11s}"
            f"{_percent(row['train_synth_eval_parent_frac']):^14s}"
            f"{_percent(row['test_synth_train_parent_frac']):^13s}"
            f"{hits:^24s}")
    log("eval. parent: synthetic training rows interpolated from a "
        "validation/test row; train parent: synthetic test rows "
        "interpolated from a training row; clean/contam.: synthetic "
        "test rows without/with a training parent.")

    log("")
    log("Operating point at the fixed threshold and ranking quality "
        "(descriptive, not tested): mean over runs")
    log(f"{'pipeline':<11s}{'real test rows':^25s}{'external':^25s}"
        f"{'reported':^10s}")
    log(f"{'':<11s}" + f"{'TPR':>8s}{'TNR':>8s}{'AUROC':>8s} " * 2
        + f"{'AUROC':>8s}")

    def _mean(entry: dict[str, float] | None) -> str:
        return f"{'n/a':>8s}" if entry is None else f"{entry['mean']:>8.3f}"

    for key in summary:
        row = analysis["diagnostics"][key]
        log(f"{key:<11s}" + "".join(
            "".join(_mean(row[f"{scope}_{name}"]) for name in DIAGNOSTICS)
            + " " for scope in ("real", "ext"))
            + _mean(row["rep_auroc"]))
    log("TPR/TNR: rates at p = 0.5 from which the standardised F1 is "
        "computed; AUROC does not depend on threshold or prevalence. "
        "Equal AUROC with different F1 = a different operating point, "
        "not a different ranking.")

    log("")
    log("Calibration at pi0 and the prior-corrected decision rule "
        "(descriptive): mean over runs")
    log(f"{'pipeline':<11s}{'real test rows':^41s}{'external':^41s}"
        f"{'rep.':>7s}")
    columns = "".join(f"{name:>8s}" for name in (
        "ECE", "ECE pc", "F1", "F1 pc", "TNR pc")) + " "
    log(f"{'':<11s}" + columns * 2 + f"{'ECE':>7s}")
    for key, entry in summary.items():
        row = analysis["diagnostics"][key]
        log(f"{key:<11s}" + "".join(
            _mean(row[f"{scope}_ece"]) + _mean(row[f"{scope}_ece_pc"])
            + _mean(entry[f"{scope}_macro_f1"])
            + _mean(entry[f"{scope}_pc_macro_f1"])
            + _mean(row[f"{scope}_pc_tnr"]) + " "
            for scope in CORRECTED_SCOPES)
            + _mean(row["rep_ece"])[1:])
    log("ECE: expected calibration error of the attack probability with "
        "rows weighted to pi0 (rep.: at the test partition's own class "
        "share); pc: after adding logit(pi0) - logit(training prior) = "
        f"{audit[PIPELINE_B.key]['prior_offset']:+.3f} (Pipeline B) to "
        "every logit; F1: Macro-F1 at pi0. Nothing is fitted on "
        "validation or test rows.")
    if analysis["secondary"]:
        log("Secondary, exploratory tests against Pipeline B with the "
            "prior-corrected rule (Macro-F1; Holm within these "
            f"{len(analysis['secondary'])} tests):")
        names = {"real_pc": "real pc", "ext_pc": "ext. pc"}
        for c in analysis["secondary"]:
            log(_test_row(c["pipeline"], names[c["quantity"]], c))

    family = len(analysis["comparisons"]) + len(analysis["interaction"])
    log("")
    if cfg.n_runs < 6:
        log(f"NOTE: only {cfg.n_runs} paired runs. With fewer than 6 "
            "pairs the Wilcoxon signed-rank test cannot reach p < 0.05 "
            "(two-sided) and the t-test has very little power: read the "
            "tests below as a smoke test, not as evidence.")
        log("")
    log(f"Primary analysis: Pipeline A against Pipeline B (alpha = "
        f"{cfg.alpha}, {cfg.alternative}; difference = A - B)")
    for c in analysis["comparisons"]:
        if c["pipeline"] != PIPELINE_A.key or c["quantity"] not in (
                "rep", "opt"):
            continue
        log(f"- {QUANTITIES[c['quantity']]} | {c['metric']}")
        log(f"    mean diff = {c['mean_diff']:+.4f} (95% CI "
            f"{c['ci95'][0]:+.4f} to {c['ci95'][1]:+.4f}, "
            f"{c['ci_method']}); higher in "
            f"{c['pairs_flawed_higher']}/{c['n_pairs']} runs")
        log(f"    Shapiro-Wilk on differences: W = {c['shapiro_w']:.4f}, "
            f"p = {c['shapiro_p']:.4g} -> {c['test']}: statistic = "
            f"{c['statistic']:.4f}, p = {c['p_value']:.3g}")
        log(f"    Cohen's dz = {c['cohens_dz']:.2f}, rank-biserial r = "
            f"{c['rank_biserial']:.2f}; Holm-adjusted p = "
            f"{c['p_holm']:.3g}; corrected resampled t-test: t = "
            f"{c['corrected_t']:.3f}, p = {c['corrected_p']:.3g}")
        log(f"    conclusion: {_verdict(c, cfg)}.")

    log("")
    log(f"All paired tests against Pipeline B ({family} tests in the Holm "
        "family; t = paired t-test, W = Wilcoxon signed-rank; SW p = "
        "Shapiro-Wilk p of the differences; corr. p = corrected "
        "resampled t-test)")
    log(f"{'pipeline':<11s}{'quantity':<10s}{'metric':<10s}"
        f"{'mean diff [95% CI]':^28s}{'SW p':>8s}{'test':>5s}"
        f"{'p':>10s}{'Holm p':>10s}{'corr. p':>10s}  result")
    names = {"rep": "reported", "real": "real", "ext": "external",
             "opt": "optimism"}
    for c in analysis["comparisons"]:
        log(_test_row(c["pipeline"], names[c["quantity"]], c))
    for c in analysis["interaction"]:
        log(_test_row("AxID", names[c["quantity"]], c)
            + f" | A - B = {c['protocol_effect_without_ids']:+.4f} "
            f"without, {c['protocol_effect_with_ids']:+.4f} with "
            "shortcut candidates")
    log("result: sign of a significant difference; * = also significant "
        "after Holm adjustment and under the corrected test. AxID: "
        "protocol x shortcut interaction, (A+ID - B+ID) - (A - B).")

    log("")
    log("Caveats: (1) runs re-split one dataset, so p-values are "
        "conditional on this benchmark and, for the external scope, on "
        "one external capture; (2) A-type and B-type pipelines are "
        "scored on different internal test rows by design, which is why "
        "the external scope and the optimism are reported.")
    if dataset.info["source"].startswith("SYNTHETIC"):
        log("(3) SYNTHETIC DATA: this run demonstrates the mechanism. "
            "Effect sizes depend on the generator's parameters and are "
            "not evidence about real traffic.")


def _verdict(c: dict[str, Any], cfg: ExperimentConfig) -> str:
    """Word the outcome of one paired comparison against Pipeline B."""
    if not c["significant"]:
        return (f"H0 is NOT rejected (p >= {cfg.alpha}): no statistically "
                "significant difference")
    wording = _VERDICTS[c["quantity"]][c["direction"] < 0]
    robust = ("; it survives the Holm adjustment and the corrected test"
              if c["robust"] else
              "; it does NOT survive both robustness checks")
    return f"REJECT H0 (p < {cfg.alpha}): {wording}{robust}"


def _test_row(pipeline: str, quantity: str, c: dict[str, Any]) -> str:
    """Format one paired comparison as a single table row."""
    interval = (f"{c['mean_diff']:+.4f} [{c['ci95'][0]:+.4f}, "
                f"{c['ci95'][1]:+.4f}]")
    test = "t" if c["normal"] else "W"
    result = {1: "higher", -1: "lower", 0: "n.s."}[c["direction"]]
    return (f"{pipeline:<11s}{quantity:<10s}{c['metric']:<10s}"
            f"{interval:^28s}{c['shapiro_p']:>8.2g}{test:>5s}"
            f"{c['p_value']:>10.2e}{c['p_holm']:>10.2e}"
            f"{c['corrected_p']:>10.2e}  {result}"
            + ("*" if c["robust"] else ""))


def _optional_version(package: str) -> str | None:
    """Version of an optional package, or None if it is not installed."""
    try:
        module = importlib.import_module(package)
    except ImportError:
        return None
    return str(getattr(module, "__version__", "unknown"))


def to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars, tuples and NaN for JSON."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


# ==========================================================================
# 9. Command-line interface
# ==========================================================================


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Define and parse the command-line options."""
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Paired experiment that separates evaluation leakage "
        "from shortcut learning in encrypted-traffic intrusion detection.",
    )
    data = parser.add_argument_group("data")
    data.add_argument("--csv", type=Path, nargs="+", default=[],
                      help="flow CSV file(s); omit to use synthetic data")
    data.add_argument("--external-csv", "--deploy-csv", type=Path,
                      nargs="+", default=[], dest="external_csv",
                      help="independent capture with the same columns, "
                      "scored by every pipeline but never trained on")
    data.add_argument("--schema", type=Path,
                      help="JSON file with label_col, session_col, "
                      "shortcut_cols, drop_cols, benign_labels and "
                      "session_window (as written by prepare_datasets.py);"
                      " explicit options below take precedence")
    data.add_argument("--label-col", help="label column (auto-detected)")
    data.add_argument("--benign-labels", nargs="+",
                      help="text labels that mean benign")
    data.add_argument("--session-col",
                      help="column that defines the leakage group")
    data.add_argument("--session-window", type=float,
                      help="if there is no session column: cut each host "
                      "pair into windows of this many seconds")
    data.add_argument("--shortcut-cols", "--identifier-cols", nargs="+",
                      dest="shortcut_cols",
                      help="shortcut-candidate columns fed to the +ID "
                      "pipelines (default: detected IP, port and time "
                      "columns)")
    data.add_argument("--drop-cols", nargs="+",
                      help="extra columns to keep away from every model")
    data.add_argument("--max-rows", type=int, default=0,
                      help="sub-sample whole sessions down to this size")
    data.add_argument("--no-log-transform", action="store_true",
                      help="skip the signed log transform of features")

    design = parser.add_argument_group("design")
    design.add_argument("--design", default="ab", choices=sorted(DESIGNS),
                        help="ab: A and B; factorial: adds B+ID and A+ID; "
                        "full: adds B+PREP, B+SMOTE and B+ROWSPLIT")
    design.add_argument("--runs", type=int, default=defaults.n_runs)
    design.add_argument("--seed", type=int, default=defaults.base_seed)
    design.add_argument("--data-seed", type=int, default=defaults.data_seed,
                        help="seed of the synthetic data / sub-sampling")
    design.add_argument("--reference-prevalence", type=float,
                        help="attack prevalence pi0 used to standardise "
                        "F1 (default: attack share of the benchmark)")
    design.add_argument("--alternative", default=defaults.alternative,
                        choices=["two-sided", "greater"],
                        help="alternative hypothesis of the paired tests")
    design.add_argument("--alpha", type=float, default=defaults.alpha)

    model = parser.add_argument_group("model")
    model.add_argument("--model", default=defaults.model,
                       choices=list(MODEL_FAMILIES),
                       help="classifier family: " + "; ".join(
                           f"{key} = {title}"
                           for key, title in MODEL_FAMILIES.items()))
    model.add_argument("--rf-trees", type=int, default=defaults.rf_trees)
    model.add_argument("--xgb-rounds", type=int,
                       default=defaults.xgb_rounds,
                       help="upper bound on boosting rounds (early "
                       "stopping on the validation loss)")
    model.add_argument("--hidden", type=int, nargs="+",
                       default=list(defaults.hidden_dims))
    model.add_argument("--dropout", type=float, default=defaults.dropout)
    model.add_argument("--lr", type=float, default=defaults.learning_rate)
    model.add_argument("--batch-size", type=int,
                       default=defaults.batch_size)
    model.add_argument("--epochs", type=int, default=defaults.max_epochs)
    model.add_argument("--patience", type=int, default=defaults.patience)

    runtime = parser.add_argument_group("runtime")
    runtime.add_argument("--device", default="auto",
                         choices=["auto", "cpu", "cuda"])
    runtime.add_argument("--threads", type=int, default=0,
                         help="CPU threads for PyTorch and the tree "
                         "models (0 = library default / all cores)")
    runtime.add_argument("--allow-nondeterministic", action="store_true",
                         help="warn instead of stopping if an operation "
                         "has no deterministic implementation on this "
                         "device (runs are then not exactly replayable)")
    runtime.add_argument("--output-dir", type=Path,
                         default=Path("results_leakage_shortcut"))
    args = parser.parse_args(argv)
    if args.runs < 3:
        parser.error("--runs must be at least 3 for the paired tests.")
    if min(args.epochs, args.patience, args.rf_trees, args.xgb_rounds,
           *args.hidden) < 1:
        parser.error("--epochs, --patience, --rf-trees, --xgb-rounds and "
                     "--hidden must be positive.")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2 (BatchNorm).")
    if args.reference_prevalence is not None and not (
            0.0 < args.reference_prevalence < 1.0):
        parser.error("--reference-prevalence must be in (0, 1).")
    return args


def build_schema_options(args: argparse.Namespace) -> SchemaOptions:
    """Merge the ``--schema`` file with explicit command-line options."""
    stored: dict[str, Any] = {}
    if args.schema is not None:
        stored = json.loads(args.schema.read_text(encoding="utf-8"))

    def pick(option: Any, key: str, default: Any = None) -> Any:
        """Prefer the command line, then the schema file, then default."""
        return option if option is not None else stored.get(key, default)

    shortcut = pick(args.shortcut_cols, "shortcut_cols")
    benign = pick(args.benign_labels, "benign_labels")
    return SchemaOptions(
        label_col=pick(args.label_col, "label_col"),
        session_col=pick(args.session_col, "session_col"),
        identifier_cols=None if shortcut is None else tuple(shortcut),
        drop_cols=tuple(pick(args.drop_cols, "drop_cols", ())),
        benign_labels=(SchemaOptions().benign_labels if benign is None
                       else frozenset(map(normalize_name, benign))),
        session_window_s=float(pick(args.session_window, "session_window",
                                    0.0)),
        max_rows=args.max_rows,
    )


def main(argv: Sequence[str] | None = None) -> None:
    """Load the data, run the experiment and write the results."""
    args = parse_args(argv)
    cfg = ExperimentConfig(
        n_runs=args.runs, base_seed=args.seed, data_seed=args.data_seed,
        log_transform=not args.no_log_transform, model=args.model,
        rf_trees=args.rf_trees, xgb_rounds=args.xgb_rounds,
        n_jobs=args.threads if args.threads > 0 else -1,
        hidden_dims=tuple(args.hidden), dropout=args.dropout,
        learning_rate=args.lr, batch_size=args.batch_size,
        max_epochs=args.epochs, patience=args.patience,
        alpha=args.alpha, alternative=args.alternative,
    )
    options = build_schema_options(args)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    use_cuda = args.device != "cpu" and torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(
        True, warn_only=args.allow_nondeterministic)
    torch.backends.cudnn.benchmark = False

    lines: list[str] = []

    def log(message: str) -> None:
        print(message, flush=True)
        lines.append(message)

    # ---- Data: real CSV if given, synthetic fallback otherwise ----------
    inputs: list[dict[str, str]] = []
    synthetic_cfg = SyntheticConfig()
    if args.csv:
        frame = read_flow_csvs(args.csv)
        source = "REAL CSV: " + ", ".join(p.name for p in args.csv)
        inputs = [{"path": str(p), "sha256": sha256_of_file(p)}
                  for p in (*args.csv, *args.external_csv)]
        external_frame = (read_flow_csvs(args.external_csv)
                          if args.external_csv else None)
    else:
        log("WARNING: no --csv given; using the SYNTHETIC fallback. "
            "Its results demonstrate the mechanism only.")
        frame = generate_synthetic_https_flows(synthetic_cfg, cfg.data_seed)
        external_frame = generate_synthetic_https_flows(
            synthetic_cfg, cfg.data_seed + 1, external=True
        )
        source = "SYNTHETIC HTTPS flows (fallback generator)"
    schema = resolve_schema(frame, options)
    dataset = build_dataset(frame, schema, options, cfg, source)
    external = None
    if external_frame is not None:
        external = build_dataset(
            external_frame, schema, options, cfg, "external capture",
            dataset.info["identifier_kinds"],
        )
        if external.identifier_names != dataset.identifier_names:
            raise ValueError("The external capture's shortcut candidates "
                             "are encoded differently from the "
                             "benchmark's.")
    prevalence = (args.reference_prevalence
                  if args.reference_prevalence is not None
                  else dataset.info["attack_fraction"])

    info = dataset.info
    log(f"Dataset: {info['rows']} flows, {info['sessions']} sessions "
        f"({info['attack_sessions']} with attacks), attack fraction "
        f"{info['attack_fraction']:.3f}; session = "
        f"{info['session_definition']}")
    log(f"Behavioural features ({len(dataset.behavior_names)}): "
        + ", ".join(dataset.behavior_names))
    log(f"Shortcut-candidate features ({len(dataset.identifier_names)}): "
        + (", ".join(dataset.identifier_names) or "none"))
    if info["excluded_columns"]:
        log("Excluded non-numeric columns: "
            + ", ".join(info["excluded_columns"]))
    if info["missing_cell_fraction"] > 0:
        log(f"Missing or infinite feature values: "
            f"{info['missing_cell_fraction']:.2%} of cells (imputed with "
            "medians fitted as each pipeline dictates); rows dropped "
            f"because every feature was missing: "
            f"{info['rows_dropped_all_missing']}")
    if info["possible_label_proxies"]:
        log("WARNING: features almost identical to the label (check for "
            "label leakage): " + ", ".join(info["possible_label_proxies"]))
    if info["mixed_label_sessions"]:
        log(f"Note: {info['mixed_label_sessions']} sessions contain both "
            "classes.")
    pipelines = list(DESIGNS[args.design])
    if not dataset.identifier_names and args.design != "ab":
        log("WARNING: no shortcut-candidate columns found; the +ID "
            "pipelines are identical to their base pipelines on this "
            "data and ID-ONLY is skipped. Pass --shortcut-cols.")
        pipelines = [spec for spec in pipelines if spec.use_behaviour]
    if external is not None:
        log(f"External capture: {external.info['rows']} flows, attack "
            f"fraction {external.info['attack_fraction']:.3f}")

    # ---- Experiment and analysis ---------------------------------------
    log(f"Classifier: {cfg.model} ({MODEL_FAMILIES[cfg.model]})")
    log(f"Device: {device}; runs: {cfg.n_runs}; design: {args.design} ("
        + ", ".join(spec.key for spec in pipelines) + ")")
    try:
        results = run_experiment(dataset, external, pipelines, cfg,
                                 prevalence, device, log)
    except RuntimeError as error:
        if "deterministic" not in str(error):
            raise
        raise SystemExit(
            f"{error}\nAn operation of --model {cfg.model} has no "
            f"deterministic implementation on {device}. Run on --device "
            "cpu, or add --allow-nondeterministic (runs are then not "
            "exactly replayable; say so in the paper).") from error
    analysis = analyse(results, pipelines, cfg)
    write_report(analysis, dataset, external, cfg, prevalence, log)

    # ---- Persist everything needed to audit or replay the experiment ----
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output_dir / "runs.csv", index=False)
    manifest = {
        "config": asdict(cfg),
        "model": cfg.model,
        "design": args.design,
        "reference_prevalence": prevalence,
        "synthetic_config": None if args.csv else asdict(synthetic_cfg),
        "pipelines": [asdict(spec) for spec in pipelines],
        "seeds": [cfg.base_seed + i for i in range(cfg.n_runs)],
        "inputs": inputs,
        "dataset": dataset.info,
        "external": external.info if external else None,
        "analysis": analysis,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "device": str(device),
            "deterministic": not args.allow_nondeterministic,
            "numpy": np.__version__, "pandas": pd.__version__,
            "torch": torch.__version__, "scikit-learn": sklearn.__version__,
            "xgboost": _optional_version("xgboost"),
        },
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(to_jsonable(manifest), indent=2), encoding="utf-8"
    )
    (args.output_dir / "report.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Results written to {args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
