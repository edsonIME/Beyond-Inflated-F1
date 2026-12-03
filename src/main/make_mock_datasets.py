#!/usr/bin/env python3
"""Write small MOCK copies of the five releases for testing the adapters.

The files follow the layouts of the releases.  For BCCC-UDP-QUIC-IDS-2025,
TQH-C2 and CIC-PQC_OAV the layouts were checked against the released
files (samples, for BCCC); for CIRA-CIC-DoHBrw-2020 and HIKARI-2021
against the column inventory of the released files.  The mocks contain
synthetic traffic and are NOT the datasets; they only let
``prepare_datasets.py`` and the experiment be exercised end to end
without the real files.

Usage: python make_mock_datasets.py OUTPUT_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import https_ids_leakage_experiment as ex

FEATURES = [
    "flow_duration", "fwd_packets", "bwd_packets", "fwd_bytes", "bwd_bytes",
    "pkt_len_mean", "pkt_len_std", "iat_mean", "iat_std", "flow_bytes_per_s",
    "flow_pkts_per_s", "bwd_fwd_bytes_ratio",
]


def flows(seed: int, sessions: int) -> pd.DataFrame:
    """Synthetic flows from the experiment's own generator."""
    config = ex.SyntheticConfig(n_sessions=sessions)
    return ex.generate_synthetic_https_flows(config, seed)


def mock_bccc(out: Path) -> None:
    """The two CSVs of the release's ``CSVs`` folder, in their real layout.

    The layout and the structure of the classes follow samples of the
    released files: ``udp_multiclass.csv`` (snake_case statistics, text
    timestamps, ``label``/``attack_type``/``label_mc``) and
    ``quic_multiclass.csv`` (CamelCase statistics, epoch timestamps,
    connection ids, absolute handshake times, ``label``/``label_mc``).
    As in the release, the attack class is the majority and is one flood
    of a few minutes between one pair of hosts, benign traffic spans two
    days, a few flows are ``suspicious`` and a few timestamps of the UDP
    table are truncated.
    """
    folder = out / "bccc" / "CSVs"
    folder.mkdir(parents=True, exist_ok=True)
    day = 1_709_683_200.0  # 2024-03-06 00:00 UTC
    for name, seed in (("udp", 101), ("quic", 102)):
        frame = flows(seed, 900).reset_index(drop=True)
        rng = np.random.default_rng(seed)
        n = len(frame)
        # The generator's majority class plays the flood.
        flood = (frame["label"] != "ATTACK").to_numpy()
        minor = flood & (rng.random(n) < 0.02)
        seconds = np.where(flood, day + 15.75 * 3600 + rng.random(n) * 600,
                           day + rng.random(n) * 2 * 86_400)
        seconds[minor] = day + 9 * 3600 + rng.random(int(minor.sum())) * 7200
        one_pair = flood & ~minor
        family = np.where(flood, "UDP-RAW", "benign").astype(object)
        family[minor] = rng.choice(["UDP-HULK", "UDP-VSE"], int(minor.sum()))
        label = np.where(flood, "attack", "benign").astype(object)
        suspicious = ~flood & (rng.random(n) < 0.03)
        label[suspicious] = family[suspicious] = "suspicious"
        keys = {
            "flow_id": [f"{name}{i}" for i in range(n)],
            "src_ip": np.where(one_pair, "203.0.113.7", frame["src_ip"]),
            "src_port": np.where(one_pair, 12345, frame["src_port"]),
            "dst_ip": np.where(one_pair, "10.0.2.249", frame["dst_ip"]),
            "dst_port": np.where(one_pair, 53, frame["dst_port"]),
            "protocol": np.where(rng.random(n) < 0.9, 17, 6),
        }
        if name == "udp":
            stamp = pd.to_datetime(seconds, unit="s").strftime(
                "%Y-%m-%d %H:%M:%S.%f").to_numpy(dtype=object)
            broken = np.flatnonzero(~flood)[:4]
            stamp[broken] = "47:28.1"  # truncated, as in the release
            table = pd.DataFrame({"flow_id": keys["flow_id"],
                                  "timestamp": stamp, **keys})
            renamed = dict(zip(FEATURES, (
                "duration", "pkt_count", "bwd_pkt_count", "byte_count",
                "bwd_byte_count", "avg_pkt_size", "size_var", "iat_mean",
                "iat_std", "bps", "pps", "bwd_fwd_ratio")))
            for column, target in renamed.items():
                table[target] = frame[column].to_numpy()
            table.loc[table.index[:5], "bps"] = np.inf
            table["constant_stat"] = 0.0
            table["label"] = label
            attack_type = family.copy()
            attack_type[~flood] = None  # empty for benign, as released
            table["attack_type"] = attack_type
        else:
            table = pd.DataFrame({**keys, "timestamp": seconds})
            table["Duration"] = frame["flow_duration"].to_numpy()
            table["version"] = np.where(flood, rng.integers(2, 2**31, n), 1)
            table["initial_dcid_hex"] = "a1b2c3"
            table["initial_dcid_len"] = 8
            table["initial_scid_hex"] = "d4e5f6"
            table["initial_scid_len"] = 8
            table["PacketsCount"] = (frame["fwd_packets"]
                                     + frame["bwd_packets"]).to_numpy()
            table["FwdTotalPayloadBytes"] = frame["fwd_bytes"].to_numpy()
            table["BwdTotalPayloadBytes"] = frame["bwd_bytes"].to_numpy()
            table["PayloadBytesMean"] = frame["pkt_len_mean"].to_numpy()
            table["PacketsIATMean"] = frame["iat_mean"].to_numpy()
            table["ServerPortIs443"] = (table["dst_port"] == 443).astype(int)
            table["FirstInitialTs"] = seconds
            table["FirstShortTs"] = np.where(flood, np.nan, seconds + 0.05)
            table["HandshakeDuration"] = (
                frame["tls_handshake_duration"].to_numpy())
            table["EmptyStat"] = np.nan
            table["label"] = label
        table["label_mc"] = family
        table.to_csv(folder / f"{name}_multiclass.csv", index=False)


def mock_tqhc2(out: Path) -> None:
    """Feature tables of TQH-C2 in the layout of release v1.2.x.

    One Parquet file per cell (``<testbed>_i<interval>_j<jitter>``) with
    the 27 released columns, plus one ``testbed_<X>.parquet`` per testbed
    that repeats its cells, as the release does.  The C2 server is one
    address per testbed, so addresses and ports identify the class.
    """
    rng = np.random.default_rng(1)
    folders = {"A": "feat_v110/features", "B": "feat_v110/features",
               "C": "feat_v110/features", "D": "feat_D/features_D"}
    encryption = {"A": "tls", "B": "quic", "C": "http", "D": "h2_tls"}
    server = {"A": "172.20.0.10", "B": "172.30.0.10", "C": "192.168.1.99",
              "D": "172.30.0.10"}
    seed = 200
    for profile, folder in folders.items():
        target = out / "tqhc2" / folder
        target.mkdir(parents=True, exist_ok=True)
        cells = []
        for interval in (30, 300, 1800, 3600):
            for jitter in (0, 30, 70):
                seed += 1
                frame = flows(seed, 40).reset_index(drop=True)
                n = len(frame)
                attack = (frame["label"] == "ATTACK").to_numpy()
                label = np.where(attack, "malicious_c2",
                                 "benign").astype(object)
                label[~attack & (rng.random(n) < 0.02)] = "benign_external"
                if profile == "C":
                    label[~attack & (rng.random(n) < 0.05)] = (
                        "malicious_recon")
                packets = frame["fwd_packets"].to_numpy()
                table = pd.DataFrame({
                    "ts": frame["timestamp"].to_numpy() + seed * 3600.0,
                    "uid": [f"C{seed}x{i}" for i in range(n)],
                    "orig_h": frame["src_ip"],
                    "resp_h": np.where(attack, server[profile],
                                       frame["dst_ip"]),
                    "duration": frame["flow_duration"],
                    "orig_bytes": frame["fwd_bytes"],
                    "resp_bytes": frame["bwd_bytes"],
                    "orig_pkts": packets,
                    "resp_pkts": frame["bwd_packets"],
                    "orig_p": frame["src_port"],
                    "resp_p": np.where(attack, 8443, frame["dst_port"]),
                    "proto": "udp" if profile == "B" else "tcp",
                    "conn_state": rng.choice(["SF", "S1", "RSTO"], n,
                                             p=[.8, .1, .1]),
                    "history": rng.choice(
                        np.array(["ShADadFf", "Dd", None], dtype=object), n),
                    "orig_ip_bytes": frame["fwd_bytes"] + 40 * packets,
                    "resp_ip_bytes": frame["bwd_bytes"] + 40 * packets,
                    "missed_bytes": 0,
                    "ja4": None if profile == "C" else np.where(
                        attack, "t13d1516h2_c2", "t13d1715h2_ok"),
                    "ja4s": None if profile == "C" else "t130200_1301_a56c",
                    "ja4h": "ge11nn05_http" if profile == "C" else None,
                    "profile": profile,
                    "encryption_profile": encryption[profile],
                    "interval_s": interval, "jitter_pct": jitter,
                    "capture_id": f"TQHC2-202607-{profile}-i{interval}"
                                  f"-j{jitter}",
                    "label_raw": label,
                    "y": (label == "malicious_c2").astype(int),
                })
                table.to_parquet(
                    target / f"{profile}_i{interval}_j{jitter}.parquet")
                cells.append(table)
        pd.concat(cells, ignore_index=True).to_parquet(
            target / f"testbed_{profile}.parquet")


DOH_STATISTICS = [
    f"{group}{name}"
    for group in ("PacketLength", "PacketTime", "ResponseTimeTime")
    for name in ("Variance", "StandardDeviation", "Mean", "Median", "Mode",
                 "SkewFromMedian", "SkewFromMode", "CoefficientofVariation")
]
DOH_RESOLVERS = ["176.103.130.130", "176.103.130.131", "1.1.1.1", "1.0.0.1",
                 "8.8.8.8", "8.8.4.4", "9.9.9.9", "149.112.112.112"]


def mock_doh(out: Path) -> None:
    """CIRA-CIC-DoHBrw-2020 in the layout of the released CSV folder.

    The layout follows the column inventory of the released files (35
    columns written by DoHLyzer).  ``Total_CSVs`` holds layer 1
    (``Label`` = DoH or NonDoH) and layer 2 (``l2-benign.csv``,
    ``l2-malicious.csv``; ``Label`` = Benign or Malicious); the browser
    captures are also shipped one CSV per capture, with a boolean
    ``DoH`` column instead of ``Label``.  As in the release, benign and
    malicious DoH were captured in different months and from different
    clients, flows are recorded in both directions, the malicious class
    is the majority and two statistics have a few missing values.
    """
    total = out / "doh" / "CSVs" / "Total_CSVs"
    separate = (out / "doh" / "CSVs" / "BenignDoH-NonDoH-CSVs" / "CSVs"
                / "Chrome" / "Separate")
    total.mkdir(parents=True, exist_ok=True)
    separate.mkdir(parents=True, exist_ok=True)
    frame = flows(401, 900).reset_index(drop=True)
    rng = np.random.default_rng(4)
    n = len(frame)
    # The generator's majority class plays the tunnels.
    attack = (frame["label"] != "ATTACK").to_numpy()
    client = np.where(attack, rng.choice(
        ["192.168.20.205", "192.168.20.207", "192.168.20.212"], n),
        "192.168.20.191")
    resolver = rng.choice(DOH_RESOLVERS, n)
    # A resolver outside the well-known list, used by a few tunnels only.
    resolver[attack & (rng.random(n) < 0.03)] = "185.228.168.9"
    seconds = np.where(
        attack, 1_585_094_400.0 + rng.random(n) * 3 * 86_400,   # March 2020
        1_578_960_000.0 + rng.random(n) * 3 * 86_400)           # January
    order = np.argsort(seconds, kind="stable")
    reverse = rng.random(n) < 0.45  # the resolver is the "source"
    port = frame["src_port"].to_numpy()
    table = pd.DataFrame({
        "SourceIP": np.where(reverse, resolver, client),
        "DestinationIP": np.where(reverse, client, resolver),
        "SourcePort": np.where(reverse, 443, port),
        "DestinationPort": np.where(reverse, port, 443),
        "TimeStamp": pd.to_datetime(seconds, unit="s").strftime(
            "%Y-%m-%d %H:%M:%S"),
        "Duration": frame["flow_duration"],
        "FlowBytesSent": frame["fwd_bytes"].round().astype(int),
        "FlowSentRate": frame["flow_bytes_per_s"],
        "FlowBytesReceived": frame["bwd_bytes"].round().astype(int),
        "FlowReceivedRate": frame["flow_pkts_per_s"],
    })
    for index, name in enumerate(DOH_STATISTICS):
        source = frame[FEATURES[index % len(FEATURES)]].to_numpy()
        table[name] = source * (1.0 + 0.03 * index) + 0.01 * index
    for name in ("ResponseTimeTimeMedian", "ResponseTimeTimeSkewFromMedian"):
        table.loc[rng.random(n) < 0.01, name] = np.nan
    table = table.iloc[order].reset_index(drop=True)
    attack = attack[order]
    table[attack].assign(Label="Malicious").to_csv(
        total / "l2-malicious.csv", index=False)
    table[~attack].assign(Label="Benign").to_csv(
        total / "l2-benign.csv", index=False)
    table.assign(Label="DoH").to_csv(total / "l1-doh.csv", index=False)
    table.iloc[::3].assign(Label="NonDoH").to_csv(
        total / "l1-nondoh.csv", index=False)
    table[~attack].iloc[:200].assign(DoH=True).to_csv(
        separate / "dump_00001_20200111222621.25436d.csv", index=False)


HIKARI_FEATURES = dict(zip(FEATURES, (
    "flow_duration", "fwd_pkts_tot", "bwd_pkts_tot", "fwd_pkts_payload.tot",
    "bwd_pkts_payload.tot", "flow_pkts_payload.avg",
    "flow_pkts_payload.std", "flow_iat.avg", "flow_iat.std",
    "payload_bytes_per_second", "flow_pkts_per_sec", "down_up_ratio")))


def mock_hikari(out: Path) -> None:
    """HIKARI-2021 flow table in the layout of the released file.

    The layout follows the column inventory of the released
    ``ALLFLOWMETER_HIKARI2021.csv``: a running index, an index that
    restarts with every block of the file, the connection ``uid``, the
    endpoints, flow statistics with dotted names, ``traffic_category``
    and a 0/1 ``Label``.  There is no timestamp and the file is a
    sequence of blocks, one per traffic category.  As in the release,
    ``Background`` traffic is labelled benign, attacks are a small
    minority and they run between a few attacker and victim hosts.  A
    second, identical copy of the file sits in a sub-folder, as in the
    user's download.
    """
    folder = out / "hikari"
    (folder / "TUDAO").mkdir(parents=True, exist_ok=True)
    frame = flows(501, 900).reset_index(drop=True)
    rng = np.random.default_rng(5)
    n = len(frame)
    attack = (frame["label"] == "ATTACK").to_numpy()
    category = np.where(
        attack, rng.choice(["Bruteforce", "Bruteforce-XML", "Probing",
                            "XMRIGCC CryptoMiner"], n),
        rng.choice(["Benign", "Background"], n, p=[0.65, 0.35]))
    attackers = rng.choice(["103.255.15.20", "103.255.15.23",
                            "103.255.15.27"], n)
    victims = rng.choice(["128.199.242.104", "128.199.88.81"], n)
    table = pd.DataFrame({
        "uid": [f"C{i:08x}Zk" for i in range(n)],
        "originh": np.where(attack, attackers, frame["src_ip"]),
        "originp": frame["src_port"],
        "responh": np.where(attack, victims, frame["dst_ip"]),
        "responp": frame["dst_port"],
    })
    for column, name in HIKARI_FEATURES.items():
        table[name] = frame[column].to_numpy()
    table["fwd_init_window_size"] = np.where(attack, 29200, 64240)
    table["fwd_URG_flag_count"] = 0
    table["traffic_category"] = category
    table["Label"] = attack.astype(int)
    blocks = ["Bruteforce", "Bruteforce-XML", "Background", "Benign",
              "Probing", "XMRIGCC CryptoMiner"]
    parts = [table[table["traffic_category"] == name] for name in blocks]
    # Inside a block the flows keep their order (ports grow with time).
    parts = [part.sort_values("originp", kind="stable") for part in parts]
    table = pd.concat(parts, ignore_index=True)
    table.insert(0, "Unnamed: 0", np.concatenate(
        [np.arange(len(part)) for part in parts]))
    table.insert(0, "Unnamed: 0.1", np.arange(len(table)))
    for target in (folder, folder / "TUDAO"):
        table.to_csv(target / "ALLFLOWMETER_HIKARI2021.csv", index=False)


def mock_pqc(out: Path) -> None:
    """Feature table and manifest laid out like the release.

    Every session is one "run" of a scenario: the manifest numbers them
    (``run_idx``) and the session id is ``<scenario>_run<N>`` (with a
    ``.pcap`` suffix in the manifest only).  Flags are already one-hot
    booleans written as TRUE/FALSE.  One scenario repeats a few feature
    vectors many times, as the real exfiltration scenario does.
    """
    normal = ["normal_X25519_ecdsa_p256_cert", "normal_X25519_rsa_cert",
              "normal_mlkem768_mldsa65_cert", "normal_mlkem768_rsa_cert",
              "normal_mlkem1024_rsa_cert"]
    anomaly = ["anomaly_hybrid_pki", "anomaly_kem_mismatch",
               "net_high_jitter_classic", "raf_downgrade_overt",
               "threat_data_exfil"]
    frame = flows(301, 1200)
    attack = (frame["label"] == "ATTACK").to_numpy()
    rng = np.random.default_rng(2)
    scenario = pd.Series(np.where(attack, rng.choice(anomaly, len(frame)),
                                  rng.choice(normal, len(frame))))
    run_idx = scenario.groupby(scenario).cumcount() + 1
    session = scenario + "_run" + run_idx.astype(str)

    def flag(values: np.ndarray) -> np.ndarray:
        return np.where(values, "TRUE", "FALSE")

    features = pd.DataFrame({
        "e2c_total_bytes": (frame["fwd_bytes"] + frame["bwd_bytes"]).round(),
        "e4_entropy_h": np.round(4 + rng.random(len(frame)), 4),
        "e5_entropy_c": np.round(7 + rng.random(len(frame)), 4),
        "e6_time_char": np.round(frame["iat_mean"], 2),
        "e6b_flow_duration_ms": frame["flow_duration"] * 1000,
        "e2_client_size": frame["tls_client_hello_len"].round(),
        "e2_client_record_len": frame["tls_client_hello_len"].round() + 5,
        "e2_server_record_len": frame["tls_record_len_mean"].round(),
        "e3_cert_parsed": flag(scenario.ne("anomaly_hybrid_pki")),
        "e1_alg_suite_mlkem768": flag(scenario.str.contains("mlkem768")),
        "e1_alg_suite_x25519": flag(scenario.str.contains("X25519")),
        "e1_alg_suite_nan": flag(scenario.eq("anomaly_kem_mismatch")),
        "e8_proto_context_TLSv1.3": flag(scenario.ne("raf_downgrade_overt")),
        "e9_conn_outcome_Failure": flag(scenario.eq("anomaly_kem_mismatch")),
        "e9_conn_outcome_Success": flag(scenario.ne("anomaly_kem_mismatch")),
        "label": attack.astype(int),
        "split": rng.choice(["train", "val", "test"], len(frame)),
        "eval_group": np.where(scenario.str.startswith("net_"),
                               "eval_test_network", "core"),
        "ID": session,
    })
    # A few vectors that recur over the whole run sequence of a scenario.
    behaviour = list(features.columns[:8])
    exfil = features.index[scenario.eq("threat_data_exfil")]
    repeated = exfil[rng.random(exfil.size) < 0.6]
    sources = features.loc[exfil[:3], behaviour].to_numpy()
    features.loc[repeated, behaviour] = sources[
        rng.integers(0, 3, repeated.size)]
    features.loc[features.index[::97], "e4_entropy_h"] = np.nan
    manifest = pd.DataFrame({
        "ID": session + ".pcap", "scenario_id": scenario,
        "taxonomy_class": np.where(attack, "PV", "ML"),
        "subtype": np.where(attack, "anomaly", "baseline_normal"),
        "operational_class": np.where(
            scenario.str.contains("mlkem"), "Compliant_mlkem",
            np.where(attack, "NonCompliant", "Compliant_classic")),
        "anomaly_label": np.where(attack, "Anomaly", "Normal"),
        "run_idx": run_idx,
    })
    (out / "pqc").mkdir(parents=True, exist_ok=True)
    features.to_csv(out / "pqc" / "ml_features_and_labels.csv", index=False)
    manifest.to_csv(out / "pqc" / "scenario_manifest.csv", index=False)
    # The release also ships raw sessions, which the adapter must ignore.
    (out / "pqc" / "raw_sessions.jsonl").write_text(
        '{"ID": "x", "records": [1, 2]}\n', encoding="utf-8")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "mock_data")
    mock_bccc(out)
    mock_tqhc2(out)
    mock_pqc(out)
    mock_doh(out)
    mock_hikari(out)
    print(f"MOCK releases written to {out.resolve()} (synthetic traffic).")


if __name__ == "__main__":
    main()
