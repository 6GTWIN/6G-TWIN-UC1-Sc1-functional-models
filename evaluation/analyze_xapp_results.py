#!/usr/bin/env python3
"""Paired KPI analysis for matched VIAVI xApp-on and xApp-off campaigns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import transforms
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from scipy.stats import mannwhitneyu, wilcoxon


TIME = "time (ms)"
ROBOT = "Robodog-1"
TOPOLOGIES = ("original", "a5")
CONTROLLERS = ("noxapp", "xapp")
EXPECTED_SEEDS = set(range(2001, 2501))
POSITION_COLUMNS = ("Viavi.Geo.x", "Viavi.Geo.y", "Viavi.Geo.z")

DATASETS = {
    "noxapp": Path("dataset_noxapp_exactUEpositions"),
    "xapp": Path("dataset_xapp"),
}
COMPARISON_METRICS = {
    "robot_ul_ge25_pct": "Robot UL at/above 25 Mbps (%)",
    "robot_dl_ge20_pct": "Robot DL at/above 20 Mbps (%)",
    "robot_qos_score_mean": "Robot mean QoS score (higher is better)",
    "robot_qos_le5_pct": "Robot connected time with QoS <=5 (%)",
    "robot_ul_mean_mbps": "Robot mean UL throughput (Mbps)",
    "robot_dl_mean_mbps": "Robot mean DL throughput (Mbps)",
    "robot_latency_p95_ms": "Robot reported DL latency p95 (ms)",
    "legacy_qos_score_mean": "Original static UEs mean QoS score (higher is better)",
    "legacy_dl_target_attainment_pct": "Original static UEs DL target attainment (%)",
    "legacy_sla_users_90pct_pct": "Original UEs meeting DL demand in >=90% of samples (%)",
    "legacy_ue_seconds_satisfied_pct": "Original UE-seconds meeting >=90% DL demand (%)",
    "legacy_qos_le5_pct": "Original connected UE-seconds with QoS score <=5 (%)",
    "a5_sla_users_90pct_pct": "Added A5 UEs meeting DL demand in >=90% of samples (%)",
    "a5_ue_seconds_satisfied_pct": "Added A5 UE-seconds meeting >=90% DL demand (%)",
    "a5_qos_score_mean": "Added A5 UEs mean QoS score (higher is better)",
    "a5_dl_target_attainment_pct": "Added A5 UEs DL target attainment (%)",
    "a5_qos_le5_pct": "Added A5 connected UE-seconds with QoS score <=5 (%)",
    "non_robot_qos_score_mean": "All UEs except the robot, mean QoS score (higher is better)",
    "non_robot_qos_le5_pct": "All UEs except the robot, connected UE-seconds with QoS score <=5 (%)",
    "cell_power_reported_sum_mean": "Sum of cell-reported average power (reported units)",
    "cell_dl_throughput_sum_mean_mbps": "Sum of cell-reported DL throughput (Mbps)",
    "xapp_ric_successful_ho_count": "Successful RIC handovers per run",
    "radio_link_failure_count": "Radio-link failures per run",
    "ping_pong_30s_count": "Return-to-prior-cell handovers within 30 s",
}

HIGHER_IS_BETTER = {
    "robot_ul_ge25_pct",
    "robot_dl_ge20_pct",
    "robot_qos_score_mean",
    "legacy_sla_users_90pct_pct",
    "legacy_qos_score_mean",
    "legacy_ue_seconds_satisfied_pct",
    "a5_sla_users_90pct_pct",
    "a5_qos_score_mean",
    "a5_ue_seconds_satisfied_pct",
    "all_dl_mean_mbps",
    "all_ul_mean_mbps",
    "all_dl_target_attainment_pct",
    "all_ue_seconds_satisfied_pct",
    "all_sla_users_90pct_pct",
    "all_qos_score_mean",
    "legacy_dl_mean_mbps",
    "legacy_ul_mean_mbps",
    "legacy_dl_target_attainment_pct",
    "legacy_qos_score_mean",
    "a5_dl_mean_mbps",
    "a5_ul_mean_mbps",
    "a5_dl_target_attainment_pct",
    "a5_qos_score_mean",
    "non_robot_dl_mean_mbps",
    "non_robot_ul_mean_mbps",
    "non_robot_dl_target_attainment_pct",
    "non_robot_ue_seconds_satisfied_pct",
    "non_robot_sla_users_90pct_pct",
    "non_robot_qos_score_mean",
    "robot_ul_mean_mbps",
    "robot_ul_p95_mbps",
    "robot_dl_mean_mbps",
    "robot_dl_ge40_pct",
    "robot_latency_le20_pct",
    "robot_latency_le40_pct",
    "robot_latency_le100_pct",
    "robot_connected_pct",
    "cell_dl_throughput_sum_mean_mbps",
    "cell_ul_throughput_sum_mean_mbps",
    "active_cells_mean",
    "robot_ho_prediction_accuracy_pct",
    "robot_ho_prediction_precision_pct",
    "robot_ho_prediction_recall_pct",
    "robot_ho_prediction_balanced_accuracy_pct",
    "robot_ho_events_with_alert_pct",
}
LOWER_IS_BETTER = {
    "all_qos_le5_pct",
    "robot_qos_le5_pct",
    "legacy_qos_le5_pct",
    "a5_qos_le5_pct",
    "non_robot_qos_le5_pct",
    "robot_latency_mean_ms",
    "robot_latency_p95_ms",
    "legacy_latency_p95_ms",
    "a5_latency_p95_ms",
    "non_robot_latency_p95_ms",
    "radio_link_failure_count",
    "handover_failure_count",
    "ping_pong_30s_count",
    "cell_power_reported_sum_mean",
    "cell_energy_reported_sum_mean",
    "action_log_skipped_commands",
    "xapp_action_failure_matched",
    "xapp_action_no_matched_outcome",
}

# Scorecard KPIs as (view, metric, label, unit). Units: "Mbps" and "score" are
# compared in % of the no-xApp mean, "pp" (shares of time) in percentage points.
# The headline compares the robot dog with all other UEs on one score.
HEADLINE_KPIS = (
    ("Robot dog", "robot_qos_score_mean", "QoS score", "score"),
    ("Non-robot UEs (aggregated)", "non_robot_qos_score_mean", "QoS score", "score"),
)
SCORECARD_KPIS = (
    ("Robot dog", "robot_ul_mean_mbps", "UL throughput", "Mbps"),
    ("Legacy UEs", "legacy_qos_score_mean", "QoS score", "score"),
    ("A5-added UEs", "a5_qos_score_mean", "QoS score", "score"),
    ("All UEs incl. robot", "all_qos_score_mean", "QoS score", "score"),
)
SECONDARY_KPIS = (
    ("Robot dog", "robot_dl_ge20_pct", "Time with DL >=20 Mbps", "pp"),
    ("Legacy UEs", "legacy_qos_le5_pct", "Time with QoS score <=5", "pp"),
    ("A5-added UEs", "a5_qos_le5_pct", "Time with QoS score <=5", "pp"),
    ("All cells", "cell_dl_throughput_sum_mean_mbps", "Total DL throughput", "Mbps"),
)
# KPIs for comparing the xApp runs with both no-xApp datasets. The robot's QoS
# score only reflects its downlink, so its video uplink is shown as well.
DATASET_KPIS = (
    ("Robot dog", "robot_ul_mean_mbps", "UL throughput", "Mbps"),
    ("Robot dog", "robot_qos_score_mean", "QoS score (DL)", "score"),
    ("Non-robot UEs (aggregated)", "non_robot_qos_score_mean", "QoS score (DL)", "score"),
)
UNIT_LABELS = {"Mbps": "Mbps", "score": "% of target DL rate", "pp": "% of time"}
REFERENCE_LABELS = {
    "same_positions": "vs. Ref. A: fixed UE positions (paired)",
    "random_positions": "vs. Ref. B: randomised UE positions (unpaired)",
}
TOPOLOGY_NAMES = {"original": "Original", "a5": "A5"}
ALPHA = 0.05
VERDICT_PHRASES = {
    "improvement": "significant improvement",
    "degradation": "significant degradation",
    "not significant": "no significant change",
}

# Status colours carry the verdict and are always paired with a text label;
# the rest is recessive ink for text and axes.
BETTER_COLOR = "#0ca30c"
WORSE_COLOR = "#d03b3b"
NEUTRAL_COLOR = "#c3c2b7"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID_COLOR = "#e1e0d9"
AXIS_COLOR = "#c3c2b7"
REFERENCE_BOX_COLOR = "#f0efec"
XAPP_BOX_COLOR = "#cde2fb"
VERDICT_COLORS = {"improvement": BETTER_COLOR, "degradation": WORSE_COLOR, "not significant": NEUTRAL_COLOR}

D41_KPI_COVERAGE = [
    ("KPI_UC_1.1.1", "Video uplink bitrate >=25 Mbps", "Measured proxy", "Robot DRB.UEThpUl; UE-level throughput is available, but it is not separately tagged as a video flow."),
    ("KPI_UC_1.1.2", "Robot/operator end-to-end latency <100 ms", "Uninformative in this dataset", "Viavi.DL.Latency is zero in all 2,000 runs, so it cannot support a latency-performance claim."),
    ("KPI_UC_1.1.3", "Control one-way latency <20 ms", "Unavailable", "No control-command-specific latency field is present; Viavi.DL.Latency is all zero."),
    ("KPI_UC_1.1.4", "Control command RTT <=40 ms", "Unavailable", "No RTT/ping series in these exports."),
    ("KPI_UC_1.1.5", "Camera-to-display video latency <=50-80 ms", "Unavailable", "No camera/display application timestamps."),
    ("KPI_UC_1.1.6", "RTT jitter", "Unavailable", "No RTT sample series from which to calculate jitter."),
    ("KPI_UC_1.1.7", "Handover interruption <=10/50 ms", "Partial", "HO events and report gaps are available; 1-second KPI sampling cannot resolve millisecond interruption duration."),
    ("KPI_UC_1.1.8", "Video packet loss <=1% during HO", "Proxy only", "UL/DL BLER and flow counters are available, not video packet loss."),
    ("KPI_UC_1.1.9", "Robot UL delivery reliability >99.99%", "Proxy only", "Report coverage and BLER can be summarized; end-to-end delivery acknowledgements are absent."),
    ("KPI_UC_1.1.10", "Control delivery reliability >99.999%", "Unavailable", "No control-command delivery/acknowledgement series."),
    ("KPI_UC_1.1.11", "Service availability", "Proxy only", "Connected/idle report presence and throughput-qualified time are measurable, but not application availability."),
    ("KPI_UC_1.1.12", "Predictive RU wake-up lead time", "Not applicable to this xApp", "The tested policy steers UEs and does not trigger predictive RU wake-up."),
    ("KPI_UC_1.1.13", "HO prediction accuracy/timing", "Measured", "Probe probabilities can be compared with subsequent robot HO events; report precision/recall and lead time in addition to accuracy."),
    ("KPI_UC_1.1.14", "Pre-provisioning readiness", "Unavailable", "No bearer/routing/security readiness timestamps."),
    ("KPI_UC_1.1.15", "Telemetry continuity under load", "Proxy", "Robot UL throughput, latency, BLER, and reporting continuity are available."),
    ("KPI_UC_1.1.16", "Controlled background traffic", "Configuration check", "Verify A5 UE target rate and count from configuration/UE reports."),
    ("KPI_UC_1.1.17", "End-to-end energy reduction >=30%", "Proxy only", "Cell PEE.AvgPower/PEE.Energy are available; not full end-to-end energy."),
    ("KPI_UC_1.1.18", "Compute resource reduction", "Unavailable", "No xApp CPU/memory/inference-time telemetry in these run exports."),
    ("KPI_UC_1.1.19", "Dual-robot operation", "Not applicable", "Scenario contains one robot."),
    ("KPI_UC_1.1.20", "Uninterrupted Internet teleoperation", "Unavailable", "No application-level remote session continuity telemetry."),
    ("KPI_UC_1.2.1", "Packet delay <20 ms one-way", "Proxy only", "Viavi.DL.Latency is not identified as packet-level end-to-end delay."),
    ("KPI_UC_1.2.2", "Jitter", "Unavailable", "No packet delay time series at the required application endpoint."),
    ("KPI_UC_1.2.3", "Datarate >=25 Mbps", "Measured", "Use robot UL throughput for video-rate proxy and UE DL throughput/target ratios for background UE service."),
    ("KPI_UC_1.2.4", "Packet loss rate", "Proxy only", "BLER is not equivalent to end-to-end packet loss."),
    ("KPI_UC_1.2.5", "Edge utilization", "Unavailable", "No edge compute utilization telemetry; cell PRB/power are reported separately."),
    ("KPI_UC_1.2.6", "Ping-pong HO rate", "Derived", "Count a UE returning to its prior serving cell within 30 seconds; state this operational definition."),
    ("KPI_UC_1.2.7", "Route optimization functional model", "Not applicable", "Robot path is held fixed across paired runs; no route optimizer is evaluated."),
]


def _read_csv(run_dir: Path, table: str) -> pd.DataFrame:
    for suffix, compression in ((".csv.gz", "gzip"), (".csv", None)):
        path = run_dir / "rsg_data" / f"{table}{suffix}"
        if path.exists():
            return pd.read_csv(path, compression=compression, low_memory=False)
    return pd.DataFrame()


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if frame.empty or column not in frame.columns:
        return pd.Series(dtype="float64")
    return pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _position_signature(connected: pd.DataFrame, idle: pd.DataFrame) -> Tuple[str, str]:
    parts = []
    if not connected.empty:
        parts.append(connected[[TIME, "Viavi.UE.Name", *POSITION_COLUMNS]].copy())
    if not idle.empty and all(column in idle for column in POSITION_COLUMNS):
        parts.append(idle[[TIME, "Viavi.UE.Name", *POSITION_COLUMNS]].copy())
    if not parts:
        return "", ""
    positions = pd.concat(parts, ignore_index=True).dropna(subset=[TIME, "Viavi.UE.Name"])
    positions[TIME] = pd.to_numeric(positions[TIME], errors="coerce")
    first_time = positions[TIME].min()
    first = positions[positions[TIME] == first_time].drop_duplicates("Viavi.UE.Name")
    static = first[first["Viavi.UE.Name"] != ROBOT].sort_values("Viavi.UE.Name")
    static_records = []
    for _, row in static.iterrows():
        static_records.append((str(row["Viavi.UE.Name"]), *[
            None if pd.isna(row[column]) else round(float(row[column]), 6)
            for column in POSITION_COLUMNS
        ]))
    robot = positions[positions["Viavi.UE.Name"] == ROBOT].sort_values(TIME)
    robot_records = []
    for _, row in robot.iterrows():
        robot_records.append((int(row[TIME] - first_time), *[
            None if pd.isna(row[column]) else round(float(row[column]), 6)
            for column in POSITION_COLUMNS
        ]))
    static_hash = hashlib.sha256(json.dumps(static_records, separators=(",", ":")).encode()).hexdigest()
    robot_hash = hashlib.sha256(json.dumps(robot_records, separators=(",", ":")).encode()).hexdigest()
    return static_hash, robot_hash


def _compare_robot_trajectory(noxapp_dir: Path, xapp_dir: Path) -> Dict[str, Any]:
    columns = [TIME, "Viavi.UE.Name", *POSITION_COLUMNS, "Viavi.Cell.Name"]
    robot_frames = []
    for run_dir in (noxapp_dir, xapp_dir):
        ue = _read_csv(run_dir, "UEReports")
        if ue.empty or not set(columns).issubset(ue.columns):
            return {
                "robot_trajectory_match": False,
                "robot_position_samples_common": 0,
                "robot_position_samples_missing_noxapp": np.nan,
                "robot_position_samples_missing_xapp": np.nan,
                "robot_coordinate_mismatches": np.nan,
                "robot_cell_mismatches": np.nan,
            }
        run_start_ms = pd.to_numeric(ue[TIME], errors="coerce").min()
        robot = ue.loc[ue["Viavi.UE.Name"] == ROBOT, columns].copy()
        robot[TIME] = pd.to_numeric(robot[TIME], errors="coerce")
        robot = robot.dropna(subset=[TIME]).sort_values(TIME)
        if robot.empty:
            return {
                "robot_trajectory_match": False,
                "robot_position_samples_common": 0,
                "robot_position_samples_missing_noxapp": np.nan,
                "robot_position_samples_missing_xapp": np.nan,
                "robot_coordinate_mismatches": np.nan,
                "robot_cell_mismatches": np.nan,
            }
        robot["_relative_time_ms"] = robot[TIME] - run_start_ms
        robot_frames.append(robot.drop(columns=[TIME]).drop_duplicates("_relative_time_ms"))

    off, on = robot_frames
    merged = off.merge(on, on="_relative_time_ms", how="outer", suffixes=("_off", "_on"), indicator=True)
    common = merged[merged["_merge"] == "both"]
    coordinate_mismatch = pd.Series(False, index=common.index)
    for column in POSITION_COLUMNS:
        left_values = pd.to_numeric(common[f"{column}_off"], errors="coerce")
        right_values = pd.to_numeric(common[f"{column}_on"], errors="coerce")
        coordinate_mismatch |= ~np.isclose(left_values, right_values, rtol=0, atol=1e-6, equal_nan=True)
    cell_mismatch = common["Viavi.Cell.Name_off"].astype(str) != common["Viavi.Cell.Name_on"].astype(str)
    return {
        "robot_trajectory_match": bool(len(common) > 0 and not coordinate_mismatch.any()),
        "robot_position_samples_common": int(len(common)),
        "robot_position_samples_missing_noxapp": int((merged["_merge"] == "right_only").sum()),
        "robot_position_samples_missing_xapp": int((merged["_merge"] == "left_only").sum()),
        "robot_coordinate_mismatches": int(coordinate_mismatch.sum()),
        "robot_cell_mismatches": int(cell_mismatch.sum()),
    }


def _target_rate(name: str, connected_targets: Dict[str, float]) -> float:
    target = connected_targets.get(name, np.nan)
    if pd.notna(target) and float(target) > 0:
        return float(target)
    if name == ROBOT:
        return 40.0
    if name.startswith("UE-A5-"):
        return 5.0
    return 50.0


def _build_ue_panel(connected: pd.DataFrame, idle: pd.DataFrame) -> Tuple[pd.DataFrame, float, float]:
    connected = connected.copy()
    idle = idle.copy()
    if connected.empty:
        raise ValueError("UEReports is empty")
    connected[TIME] = pd.to_numeric(connected[TIME], errors="coerce")
    if not idle.empty:
        idle[TIME] = pd.to_numeric(idle[TIME], errors="coerce")
    start_ms = int(connected[TIME].dropna().min())
    report_end_ms = int(connected[TIME].dropna().max())
    connected["_connected"] = 1
    target_map_series = _numeric(connected, "Viavi.UE.targetThroughputDl")
    connected["_target"] = target_map_series
    target_map = connected.groupby("Viavi.UE.Name")["_target"].median().to_dict()
    connected["_dl"] = _numeric(connected, "DRB.UEThpDl")
    connected["_ul"] = _numeric(connected, "DRB.UEThpUl")
    connected["_qos"] = _numeric(connected, "Viavi.QoS.Score")
    connected["_latency"] = _numeric(connected, "Viavi.DL.Latency")
    connected["_bler_ul"] = _numeric(connected, "DRB.UEBlerUl")
    connected["_bler_dl"] = _numeric(connected, "DRB.UEBlerDl")

    common = [TIME, "Viavi.UE.Name", "Viavi.Cell.Name", "_connected", "_target", "_dl", "_ul", "_qos", "_latency", "_bler_ul", "_bler_dl"]
    connected_panel = connected[common]
    if idle.empty:
        panel = connected_panel.copy()
    else:
        idle["_connected"] = 0
        idle["_target"] = 0.0
        idle["_dl"] = 0.0
        idle["_ul"] = 0.0
        idle["_qos"] = np.nan
        idle["_latency"] = np.nan
        idle["_bler_ul"] = np.nan
        idle["_bler_dl"] = np.nan
        for column in common:
            if column not in idle.columns:
                idle[column] = np.nan
        panel = pd.concat([connected_panel, idle[common]], ignore_index=True)
        panel = panel.sort_values("_connected", ascending=False).drop_duplicates([TIME, "Viavi.UE.Name"], keep="first")

    panel["_target"] = [
        float(target) if pd.notna(target) and float(target) > 0 else _target_rate(str(name), target_map)
        for name, target in zip(panel["Viavi.UE.Name"], panel["_target"])
    ]
    panel["_target_ratio"] = panel["_dl"] / panel["_target"].where(panel["_target"] > 0)
    panel["_target_ratio_capped"] = panel["_target_ratio"].clip(lower=0.0, upper=1.0)
    panel["_satisfied"] = panel["_target_ratio"] >= 0.9
    panel["_cohort"] = np.select(
        [panel["Viavi.UE.Name"] == ROBOT, panel["Viavi.UE.Name"].astype(str).str.startswith("UE-A5-")],
        ["robot", "a5_added"],
        default="legacy_ue",
    )
    sim_duration_s = (report_end_ms - start_ms) / 1000.0
    return panel, sim_duration_s, len(panel[TIME].dropna().unique())


def _cohort_metrics(panel: pd.DataFrame, cohort: str, prefix: str) -> Dict[str, Any]:
    if cohort == "all":
        frame = panel
    elif cohort == "non_robot":
        frame = panel[panel["_cohort"] != "robot"]
    else:
        frame = panel[panel["_cohort"] == cohort]
    if frame.empty:
        keys = ("configured_ues", "dl_mean_mbps", "ul_mean_mbps", "dl_target_attainment_pct", "ue_seconds_satisfied_pct", "sla_users_90pct_pct", "qos_score_mean", "qos_le5_pct", "latency_p95_ms", "latency_nonzero_samples_pct")
        return {f"{prefix}_{key}": np.nan for key in keys}
    user_satisfaction = frame.groupby("Viavi.UE.Name")["_satisfied"].mean()
    connected = frame[frame["_connected"] == 1]
    scores = connected["_qos"].dropna()
    latency = connected["_latency"].dropna()
    latency_nonzero_pct = float((latency.abs() > 1e-9).mean() * 100) if not latency.empty else np.nan
    latency_informative = bool(not latency.empty and (latency.abs() > 1e-9).any())
    ratio = frame["_target_ratio_capped"].dropna()
    return {
        f"{prefix}_configured_ues": int(frame["Viavi.UE.Name"].nunique()),
        f"{prefix}_dl_mean_mbps": float(frame["_dl"].mean()),
        f"{prefix}_ul_mean_mbps": float(frame["_ul"].mean()),
        f"{prefix}_dl_target_attainment_pct": float(ratio.mean() * 100) if not ratio.empty else np.nan,
        f"{prefix}_ue_seconds_satisfied_pct": float(frame["_satisfied"].mean() * 100),
        f"{prefix}_sla_users_90pct_pct": float((user_satisfaction >= 0.9).mean() * 100),
        f"{prefix}_qos_score_mean": float(scores.mean()) if not scores.empty else np.nan,
        f"{prefix}_qos_le5_pct": float((scores <= 5).mean() * 100) if not scores.empty else np.nan,
        f"{prefix}_latency_p95_ms": float(latency.quantile(0.95)) if latency_informative else np.nan,
        f"{prefix}_latency_nonzero_samples_pct": latency_nonzero_pct,
    }


def _hash_json(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _probe_metrics(run_dir: Path, start_ms: int, events: pd.DataFrame) -> Dict[str, Any]:
    path = run_dir / "probe.jsonl"
    records = []
    if path.exists():
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
    if not records:
        return {"probe_steps": 0, "xapp_commands": 0, "steady_state_commands": 0, "target_arrival_commands": 0}
    probe = pd.DataFrame(records)
    command_count = probe.get("commands", pd.Series([[]] * len(probe))).map(lambda value: len(value or []))
    modes = probe.get("mode", pd.Series([None] * len(probe)))
    result: Dict[str, Any] = {
        "probe_steps": int(len(probe)),
        "xapp_commands": int(command_count.sum()),
        "steady_state_commands": int(command_count[modes == "steady_state"].sum()),
        "target_arrival_commands": int(command_count[modes == "target_arrival"].sum()),
        "robot_ho_probability_mean": float(pd.to_numeric(probe.get("p_robot_ho"), errors="coerce").mean()),
        "robot_ho_alert_steps": int((pd.to_numeric(probe.get("p_robot_ho"), errors="coerce") >= 0.5).sum()),
        "steady_qos_alert_steps": int((pd.to_numeric(probe.get("p_steady_qos"), errors="coerce") >= 0.5).sum()),
        "target_qos_alert_steps": int((pd.to_numeric(probe.get("p_target_qos"), errors="coerce") >= 0.5).sum()),
    }
    if "p_robot_ho" not in probe:
        return result

    robot_events = events[
        (events.get("ue", pd.Series(dtype=str)) == ROBOT)
        & (events.get("event_type", pd.Series(dtype=str)).astype(str).str.lower() == "handover")
        & (events.get("reason", pd.Series(dtype=str)).astype(str).str.lower() == "success")
    ]
    actual_times = (pd.to_numeric(robot_events.get(TIME), errors="coerce") - start_ms).dropna().to_numpy() / 1000.0
    times = pd.to_numeric(probe.get("t"), errors="coerce").to_numpy()
    probs = pd.to_numeric(probe.get("p_robot_ho"), errors="coerce").to_numpy()
    valid = np.isfinite(times) & np.isfinite(probs)
    times, probs = times[valid], probs[valid]
    labels = np.array([np.any((actual_times > t) & (actual_times <= t + 2.0)) for t in times], dtype=int)
    pred = (probs >= 0.5).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    result.update({
        "robot_ho_prediction_accuracy_pct": (tp + tn) / len(labels) * 100 if len(labels) else np.nan,
        "robot_ho_prediction_precision_pct": tp / (tp + fp) * 100 if tp + fp else np.nan,
        "robot_ho_prediction_recall_pct": tp / (tp + fn) * 100 if tp + fn else np.nan,
        "robot_ho_prediction_balanced_accuracy_pct": 0.5 * (tp / (tp + fn) + tn / (tn + fp)) * 100 if tp + fn and tn + fp else np.nan,
        "robot_ho_prediction_test_steps": int(len(labels)),
        "robot_ho_actual_events": int(len(actual_times)),
    })
    hit_leads = []
    for event_time in actual_times:
        alerted = times[(probs >= 0.5) & (times < event_time) & (times >= event_time - 2.0)]
        if len(alerted):
            hit_leads.append(float(event_time - np.max(alerted)))
    result["robot_ho_events_with_alert_pct"] = len(hit_leads) / len(actual_times) * 100 if len(actual_times) else np.nan
    result["robot_ho_alert_lead_median_s"] = float(np.median(hit_leads)) if hit_leads else np.nan
    return result


def _action_metrics(run_dir: Path, events: pd.DataFrame, start_ms: int, probe_metrics: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(probe_metrics)
    action_files = sorted(run_dir.glob("*_actions.csv"))
    sent = []
    action_log_sent = 0
    action_log_skipped = 0
    if action_files:
        try:
            actions = pd.read_csv(action_files[0])
            if "status" in actions:
                action_log_sent = int((actions["status"] == "sent").sum())
                action_log_skipped = int(actions["status"].astype(str).str.startswith("skipped:").sum())
            if {"sim_time", "ue", "to_cell", "status"}.issubset(actions.columns):
                sent = actions[actions["status"] == "sent"].to_dict("records")
        except Exception:
            action_log_skipped = -1

    event_time = pd.to_numeric(events.get(TIME, pd.Series(dtype=float)), errors="coerce")
    rel_time = (event_time - start_ms) / 1000.0
    event_frame = events.copy()
    event_frame["_rel_time_s"] = rel_time
    initiator = event_frame.get("initiator", pd.Series(dtype=str)).astype(str).str.lower()
    event_type = event_frame.get("event_type", pd.Series(dtype=str)).astype(str).str.lower()
    reason = event_frame.get("reason", pd.Series(dtype=str)).astype(str).str.lower()
    ric_success = event_frame[(initiator == "ric") & (event_type == "handover")]
    ric_failure = event_frame[(event_type.str.contains("failed|failure", regex=True)) | (event_type.str.contains("radio link failure", regex=False))]
    rlf = event_frame[event_type.str.contains("radio link failure", regex=False) | reason.str.contains("radio link failure", regex=False)]

    matched_success = 0
    matched_failure = 0
    unmatched = 0
    for command in sent:
        candidates = event_frame[
            (event_frame.get("ue", pd.Series(dtype=str)).astype(str) == str(command.get("ue", "")))
            & (event_frame.get("cell", pd.Series(dtype=str)).astype(str) == str(command.get("to_cell", "")))
            & (event_frame["_rel_time_s"] >= float(command.get("sim_time", 0)))
            & (event_frame["_rel_time_s"] <= float(command.get("sim_time", 0)) + 3.0)
        ]
        outcomes = candidates[(candidates["initiator"].astype(str).str.lower() == "ric") | candidates["event_type"].astype(str).str.lower().str.contains("failed|failure")]
        if outcomes.empty:
            unmatched += 1
        elif (outcomes["initiator"].astype(str).str.lower() == "ric").any():
            matched_success += 1
        else:
            matched_failure += 1

    result.update({
        "action_log_sent_commands": action_log_sent,
        "action_log_skipped_commands": action_log_skipped,
        "ric_handover_success_events": int(len(ric_success)),
        "handover_failure_events": int(len(ric_failure)),
        "radio_link_failure_count": int(len(rlf)),
        "xapp_action_success_matched": matched_success,
        "xapp_action_failure_matched": matched_failure,
        "xapp_action_no_matched_outcome": unmatched,
    })
    return result


def _ping_pong_count(connected: pd.DataFrame, window_s: float = 30.0) -> int:
    if connected.empty:
        return 0
    count = 0
    for _, ue in connected.dropna(subset=[TIME, "Viavi.UE.Name", "Viavi.Cell.Name"]).groupby("Viavi.UE.Name"):
        ue = ue.sort_values(TIME)
        previous_cell = None
        last_change_time = None
        cell_before_last_change = None
        for _, row in ue.iterrows():
            cell = row["Viavi.Cell.Name"]
            timestamp = float(row[TIME]) / 1000.0
            if previous_cell is not None and cell != previous_cell:
                if cell_before_last_change == cell and last_change_time is not None and timestamp - last_change_time <= window_s:
                    count += 1
                cell_before_last_change = previous_cell
                last_change_time = timestamp
                previous_cell = cell
            elif previous_cell is None:
                previous_cell = cell
    return count


def _summarize_run(run_dir: Path, topology: str, controller: str, seed: int) -> Dict[str, Any]:
    connected = _read_csv(run_dir, "UEReports")
    idle = _read_csv(run_dir, "UEReports-idle")
    cells = _read_csv(run_dir, "CellReports")
    events = _read_csv(run_dir, "Events")
    if connected.empty:
        raise ValueError(f"UEReports is missing/empty: {run_dir}")
    connected[TIME] = pd.to_numeric(connected[TIME], errors="coerce")
    if not idle.empty:
        idle[TIME] = pd.to_numeric(idle[TIME], errors="coerce")
    if not cells.empty:
        cells[TIME] = pd.to_numeric(cells[TIME], errors="coerce")
    if not events.empty:
        events[TIME] = pd.to_numeric(events[TIME], errors="coerce")

    start_ms = int(connected[TIME].dropna().min())
    end_ms = int(connected[TIME].dropna().max())
    panel, duration_s, sample_count = _build_ue_panel(connected, idle)
    all_metrics: Dict[str, Any] = {
        "topology": topology,
        "controller": controller,
        "seed": seed,
        "run_dir": str(run_dir),
        "ue_count_configured": int(panel["Viavi.UE.Name"].nunique()),
        "duration_s": duration_s,
        "ue_report_samples": sample_count,
        "ue_seconds_observed": int(len(panel)),
        "ue_seconds_connected_pct": float(panel["_connected"].mean() * 100),
        "rsg_version": _read_json(run_dir / "rsg_data" / "metadata.json").get("System Info", {}).get("VERSION", "unknown"),
        "static_position_signature": "",
        "robot_trajectory_signature": "",
    }
    all_metrics.update(_cohort_metrics(panel, "all", "all"))
    all_metrics.update(_cohort_metrics(panel, "legacy_ue", "legacy"))
    all_metrics.update(_cohort_metrics(panel, "a5_added", "a5"))
    all_metrics.update(_cohort_metrics(panel, "non_robot", "non_robot"))
    robot_panel = panel[panel["Viavi.UE.Name"] == ROBOT]
    if not robot_panel.empty:
        robot_connected = robot_panel[robot_panel["_connected"] == 1]
        robot_ul = robot_connected["_ul"].dropna()
        robot_dl = robot_connected["_dl"].dropna()
        robot_qos = robot_connected["_qos"].dropna()
        robot_latency = robot_connected["_latency"].dropna()
        robot_latency_nonzero_pct = float((robot_latency.abs() > 1e-9).mean() * 100) if not robot_latency.empty else np.nan
        robot_latency_informative = bool(not robot_latency.empty and (robot_latency.abs() > 1e-9).any())
        all_metrics.update({
            "robot_ul_mean_mbps": float(robot_ul.mean()) if not robot_ul.empty else np.nan,
            "robot_ul_p95_mbps": float(robot_ul.quantile(0.95)) if not robot_ul.empty else np.nan,
            "robot_ul_ge25_pct": float((robot_ul >= 25).mean() * 100) if not robot_ul.empty else np.nan,
            "robot_dl_mean_mbps": float(robot_dl.mean()) if not robot_dl.empty else np.nan,
            "robot_dl_ge20_pct": float((robot_dl >= 20).mean() * 100) if not robot_dl.empty else np.nan,
            "robot_dl_ge40_pct": float((robot_dl >= 40).mean() * 100) if not robot_dl.empty else np.nan,
            "robot_qos_score_mean": float(robot_qos.mean()) if not robot_qos.empty else np.nan,
            "robot_qos_le5_pct": float((robot_qos <= 5).mean() * 100) if not robot_qos.empty else np.nan,
            "robot_latency_mean_ms": float(robot_latency.mean()) if robot_latency_informative else np.nan,
            "robot_latency_p95_ms": float(robot_latency.quantile(0.95)) if robot_latency_informative else np.nan,
            "robot_latency_nonzero_samples_pct": robot_latency_nonzero_pct,
            "robot_latency_le20_pct": float((robot_latency <= 20).mean() * 100) if robot_latency_informative else np.nan,
            "robot_latency_le40_pct": float((robot_latency <= 40).mean() * 100) if robot_latency_informative else np.nan,
            "robot_latency_le100_pct": float((robot_latency <= 100).mean() * 100) if robot_latency_informative else np.nan,
            "robot_connected_pct": float(robot_panel["_connected"].mean() * 100),
        })

    if not cells.empty:
        cells = cells.dropna(subset=[TIME])
        per_time = cells.groupby(TIME).agg(
            cell_dl_sum=("DRB.UEThpDl", "sum"),
            cell_ul_sum=("DRB.UEThpUl", "sum"),
            prb_used_dl_sum=("RRU.PrbUsedDl", "sum"),
            prb_total_dl_sum=("RRU.PrbTotDl", "sum"),
            conn_mean_sum=("RRC.ConnMean", "sum"),
            power_sum=("PEE.AvgPower", "sum"),
            energy_sum=("PEE.Energy", "sum"),
            active_cells=("Viavi.isEnergySaving", lambda x: int((pd.to_numeric(x, errors="coerce") == 0).sum())),
        )
        for source, output in (
            ("cell_dl_sum", "cell_dl_throughput_sum_mean_mbps"),
            ("cell_ul_sum", "cell_ul_throughput_sum_mean_mbps"),
            ("prb_used_dl_sum", "cell_prb_used_dl_raw_mean"),
            ("prb_total_dl_sum", "cell_prb_total_dl_raw_mean"),
            ("conn_mean_sum", "cell_connected_users_reported_mean"),
            ("power_sum", "cell_power_reported_sum_mean"),
            ("energy_sum", "cell_energy_reported_sum_mean"),
            ("active_cells", "active_cells_mean"),
        ):
            all_metrics[output] = float(per_time[source].mean()) if source in per_time else np.nan
        all_metrics["cell_prb_used_exceeds_total_pct"] = float(
            (per_time["prb_used_dl_sum"] > per_time["prb_total_dl_sum"]).mean() * 100
        )
    else:
        for name in ("cell_dl_throughput_sum_mean_mbps", "cell_ul_throughput_sum_mean_mbps", "cell_prb_used_dl_raw_mean", "cell_prb_total_dl_raw_mean", "cell_connected_users_reported_mean", "cell_power_reported_sum_mean", "cell_energy_reported_sum_mean", "active_cells_mean", "cell_prb_used_exceeds_total_pct"):
            all_metrics[name] = np.nan

    if not events.empty:
        event_type = events.get("event_type", pd.Series(dtype=str)).astype(str).str.lower()
        initiator = events.get("initiator", pd.Series(dtype=str)).astype(str).str.lower()
        reason = events.get("reason", pd.Series(dtype=str)).astype(str).str.lower()
        robot_events = events[(events.get("ue", pd.Series(dtype=str)) == ROBOT) & (event_type == "handover")]
        all_metrics["robot_ho_success_count"] = int((reason[robot_events.index] == "success").sum())
        ric_events = events[(initiator == "ric") & (event_type == "handover")]
        all_metrics["xapp_ric_successful_ho_count"] = int(len(ric_events))
        all_metrics["handover_failure_count"] = int(event_type.str.contains("failed|failure", regex=True).sum())
        all_metrics["radio_link_failure_count"] = int((event_type.str.contains("radio link failure", regex=False) | reason.str.contains("radio link failure", regex=False)).sum())
    else:
        all_metrics.update({"robot_ho_success_count": 0, "xapp_ric_successful_ho_count": 0, "handover_failure_count": 0, "radio_link_failure_count": 0})
    all_metrics["ping_pong_30s_count"] = _ping_pong_count(connected)

    probe_metrics = _probe_metrics(run_dir, start_ms, events)
    all_metrics.update(_action_metrics(run_dir, events, start_ms, probe_metrics))
    all_metrics["xapp_intervened"] = bool(all_metrics.get("xapp_commands", 0) > 0)
    static_hash, robot_hash = _position_signature(connected, idle)
    all_metrics["static_position_signature"] = static_hash
    all_metrics["robot_trajectory_signature"] = robot_hash
    variation_files = sorted(run_dir.glob("*_variation.json"))
    variation = _read_json(variation_files[0]) if variation_files else {}
    all_metrics["variation_seed"] = variation.get("seed", seed)
    all_metrics["variation_jitter_signature"] = hashlib.sha256(
        json.dumps(variation.get("jitter", []), sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return all_metrics


def _bootstrap_mean_ci(values: np.ndarray, iterations: int, rng: np.random.Generator) -> Tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) == 1:
        return float(values[0]), float(values[0])
    draws = rng.choice(values, size=(iterations, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _paired_effects(
    runs: pd.DataFrame,
    condition: str,
    left_filter: Dict[str, Any],
    right_filter: Dict[str, Any],
    left_name: str,
    right_name: str,
    metrics: Sequence[str],
    iterations: int,
    rng: np.random.Generator,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    left = runs.copy()
    right = runs.copy()
    for key, value in left_filter.items():
        left = left[left[key] == value]
    for key, value in right_filter.items():
        right = right[right[key] == value]
    left = left.set_index("seed")
    right = right.set_index("seed")
    common = sorted(set(left.index) & set(right.index))
    paired_columns: Dict[str, Any] = {"seed": common}
    result_rows = []
    for metric in metrics:
        if metric not in left or metric not in right:
            continue
        lvals = pd.to_numeric(left.loc[common, metric], errors="coerce").to_numpy()
        rvals = pd.to_numeric(right.loc[common, metric], errors="coerce").to_numpy()
        paired_columns[f"{metric}_left"] = lvals
        paired_columns[f"{metric}_right"] = rvals
        delta = rvals - lvals
        paired_columns[f"{metric}_delta"] = delta
        valid = delta[np.isfinite(delta)]
        lo, hi = _bootstrap_mean_ci(valid, iterations, rng)
        direction = 1 if metric in HIGHER_IS_BETTER else -1 if metric in LOWER_IS_BETTER else 0
        oriented = valid * direction if direction else np.array([], dtype=float)
        n_improved = int((oriented > 0).sum()) if direction else 0
        n_worsened = int((oriented < 0).sum()) if direction else 0
        n_unchanged = int((oriented == 0).sum()) if direction else 0
        if direction and len(valid):
            oriented_ci_low, oriented_ci_high = (lo, hi) if direction > 0 else (-hi, -lo)
            interpretation = (
                "average improvement" if oriented_ci_low > 0 else
                "average degradation" if oriented_ci_high < 0 else
                "no clear average change"
            )
        else:
            oriented_ci_low, oriented_ci_high = np.nan, np.nan
            interpretation = "not directionally classified"
        result_rows.append({
            "comparison": condition,
            "left": left_name,
            "right": right_name,
            "metric": metric,
            "n_pairs": int(len(valid)),
            "left_mean": float(np.nanmean(lvals)) if np.isfinite(lvals).any() else np.nan,
            "right_mean": float(np.nanmean(rvals)) if np.isfinite(rvals).any() else np.nan,
            "delta_mean_right_minus_left": float(np.mean(valid)) if len(valid) else np.nan,
            "delta_median_right_minus_left": float(np.median(valid)) if len(valid) else np.nan,
            "delta_std": float(np.std(valid, ddof=1)) if len(valid) > 1 else np.nan,
            "delta_ci95_low": lo,
            "delta_ci95_high": hi,
            "metric_direction": "higher_is_better" if direction > 0 else "lower_is_better" if direction < 0 else "unclassified",
            "mean_benefit_oriented_delta": float(np.mean(oriented)) if len(oriented) else np.nan,
            "median_benefit_oriented_delta": float(np.median(oriented)) if len(oriented) else np.nan,
            "benefit_oriented_ci95_low": oriented_ci_low,
            "benefit_oriented_ci95_high": oriented_ci_high,
            "n_runs_improved": n_improved,
            "pct_runs_improved": n_improved / len(valid) * 100 if direction and len(valid) else np.nan,
            "n_runs_worsened": n_worsened,
            "pct_runs_worsened": n_worsened / len(valid) * 100 if direction and len(valid) else np.nan,
            "n_runs_unchanged": n_unchanged,
            "direction_interpretation": (
                "no valid pairs" if len(valid) == 0 else interpretation
            ),
        })
    return pd.DataFrame(result_rows), pd.DataFrame(paired_columns)


def _write_kpi_coverage(output_dir: Path) -> None:
    pd.DataFrame(D41_KPI_COVERAGE, columns=["KPI_ID", "KPI", "Coverage", "Measurement_note"]).to_csv(
        output_dir / "d41_kpi_coverage.csv", index=False
    )


def _make_plots(run_metrics: pd.DataFrame, action_summary: pd.DataFrame, output_dir: Path) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    plot_metrics = [
        ("robot_ul_mean_mbps", "Robot mean UL throughput (Mbps)"),
        ("robot_dl_ge20_pct", "Robot time at/above 20 Mbps DL (%)"),
        ("legacy_qos_score_mean", "Legacy UE mean QoS score"),
        ("legacy_dl_target_attainment_pct", "Legacy UE DL target attainment (%)"),
        ("cell_power_reported_sum_mean", "Reported cell power sum (units)"),
        ("a5_qos_le5_pct", "A5-added UE-seconds QoS <=5 (%)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for axis, (metric, title) in zip(axes.flat, plot_metrics):
        if metric not in run_metrics:
            axis.set_visible(False)
            continue
        groups = []
        labels = []
        colors = []
        for topology in TOPOLOGIES:
            for controller in ("noxapp", "noxapp_random", "xapp"):
                if metric.startswith("a5_") and topology == "original":
                    continue
                subset = run_metrics[(run_metrics.topology == topology) & (run_metrics.controller == controller)][metric]
                values = pd.to_numeric(subset, errors="coerce").dropna().to_numpy()
                if len(values):
                    groups.append(values)
                    arm_label = {
                        "noxapp": "no-xApp\nmatched",
                        "noxapp_random": "no-xApp\nrandom positions",
                        "xapp": "xApp",
                    }.get(controller, controller)
                    labels.append(f"{topology}\n{arm_label}\nN={len(values)}")
                    colors.append({"xapp": "#d95f02", "noxapp": "#1b9e77", "noxapp_random": "#80b1d3"}.get(controller, "#999999"))
        if groups:
            parts = axis.boxplot(groups, tick_labels=labels, patch_artist=True, showfliers=False)
            for patch, color in zip(parts["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.65)
        else:
            axis.text(0.5, 0.5, "Unavailable (no nonzero samples)", ha="center", va="center", transform=axis.transAxes)
            axis.set_xticks([])
        axis.set_title(title)
        axis.tick_params(axis="x", labelrotation=0, labelsize=8)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("KPI distributions across runs (N shown; random-position no-xApp arm is unpaired)", fontsize=14)
    fig.tight_layout()
    fig.savefig(figure_dir / "01_kpi_run_distributions.png", dpi=180)
    plt.close(fig)

    intervention = action_summary.copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    topology_rows = intervention.set_index("topology")
    coverage_bars = axes[0].bar(
        list(TOPOLOGIES),
        [topology_rows.loc[topology, "runs_with_intervention"] / topology_rows.loc[topology, "run_count"] * 100 for topology in TOPOLOGIES],
        color=["#1b9e77", "#d95f02"],
    )
    for bar, topology in zip(coverage_bars, TOPOLOGIES):
        row = topology_rows.loc[topology]
        axes[0].annotate(
            f"{int(row['runs_with_intervention'])}/{int(row['run_count'])} runs",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5), textcoords="offset points", ha="center", fontsize=9,
        )
    x = np.arange(len(TOPOLOGIES))
    width = 0.34
    steady = [topology_rows.loc[topology, "steady_state_commands"] for topology in TOPOLOGIES]
    target = [topology_rows.loc[topology, "target_arrival_commands"] for topology in TOPOLOGIES]
    steady_bars = axes[1].bar(x - width / 2, steady, width, color="#7570b3", label="Steady-state")
    target_bars = axes[1].bar(x + width / 2, target, width, color="#e7298a", label="Target-arrival")
    for bars in (steady_bars, target_bars):
        axes[1].bar_label(bars, padding=3, fontsize=9)
    axes[0].set_title("Runs with at least one command")
    axes[0].set_ylabel("Runs (%)")
    axes[0].set_ylim(0, 100)
    axes[0].bar_label(
        coverage_bars,
        labels=[f"{topology_rows.loc[t, 'intervention_run_pct']:.1f}%" for t in TOPOLOGIES],
        padding=22, fontsize=9,
    )
    axes[1].set_title("Commands returned by mode (total)")
    axes[1].set_ylabel("Commands")
    axes[1].set_xticks(x, TOPOLOGIES)
    axes[1].legend()
    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "02_xapp_intervention_frequency.png", dpi=180)
    plt.close(fig)


def _direction(metric: str) -> int:
    return 1 if metric in HIGHER_IS_BETTER else -1 if metric in LOWER_IS_BETTER else 0


def _seed_pairs(runs: pd.DataFrame, topology: str, metrics: Sequence[str]) -> pd.DataFrame:
    """One row per matched seed: no-xApp value, xApp value, and direction-adjusted gain per metric."""
    off = runs[(runs.topology == topology) & (runs.controller == "noxapp")].set_index("seed")
    on = runs[(runs.topology == topology) & (runs.controller == "xapp")].set_index("seed")
    common = sorted(set(off.index) & set(on.index))
    pairs = pd.DataFrame({
        "seed": common,
        "intervened": on.loc[common, "xapp_intervened"].astype(bool).to_numpy(),
    })
    for metric in metrics:
        if metric not in off or metric not in on:
            continue
        left = pd.to_numeric(off.loc[common, metric], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(on.loc[common, metric], errors="coerce").to_numpy(dtype=float)
        pairs[f"{metric}_off"] = left
        pairs[f"{metric}_on"] = right
        pairs[f"{metric}_gain"] = (right - left) * _direction(metric)
    return pairs


def _paired_p_value(on: np.ndarray, off: np.ndarray) -> float:
    try:
        return float(wilcoxon(on, off).pvalue)
    except ValueError:
        # Every pair is identical, so there is nothing to test.
        return 1.0


def _verdict(p_value: float, oriented_effect: float) -> str:
    if p_value >= ALPHA or oriented_effect == 0:
        return "not significant"
    return "improvement" if oriented_effect > 0 else "degradation"


def _relative_change(treated: Any, reference: Any, unit: str) -> Any:
    """Treated vs. reference mean: percentage points for shares of time, otherwise % of the reference mean."""
    difference = treated - reference
    return difference if unit == "pp" else difference / np.abs(reference) * 100


def _ci95(draws: np.ndarray) -> Tuple[float, float]:
    return float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def _probability_of_superiority(treated: np.ndarray, reference: np.ndarray) -> float:
    """P(treated > reference) + 0.5 P(tie) over all cross pairs, in % (Vargha-Delaney A12, equal to U / (n1 n2))."""
    ordered = np.sort(reference)
    below = np.searchsorted(ordered, treated, side="left")
    tied = np.searchsorted(ordered, treated, side="right") - below
    return float((below + 0.5 * tied).sum() / (len(treated) * len(reference)) * 100)


def _paired_superiority(gains: np.ndarray) -> np.ndarray:
    """P(D > 0) + 0.5 P(D = 0) for direction-adjusted paired differences D, in %; one value per row."""
    gains = np.atleast_2d(gains)
    return ((gains > 0).mean(axis=1) + 0.5 * (gains == 0).mean(axis=1)) * 100


def _scorecard(
    runs: pd.DataFrame,
    kpis: Sequence[Tuple[str, str, str, str]],
    population: str,
    iterations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Relative change in the mean (paired bootstrap 95% CI), Wilcoxon signed-rank test, and the
    classification of each seed-matched difference against the simulator noise band.

    population is "all_runs" or "runs_with_commands". The noise band is ±2 sigma_0, where sigma_0 is
    the SD of the paired differences in pairs where the xApp issued no command.
    """
    rows = []
    for topology in TOPOLOGIES:
        pairs = _seed_pairs(runs, topology, [metric for _, metric, _, _ in kpis])
        acted = pairs["intervened"].to_numpy()
        for view, metric, label, unit in kpis:
            if f"{metric}_gain" not in pairs:
                continue
            gain = pairs[f"{metric}_gain"].to_numpy()
            valid = np.isfinite(gain)
            noise = gain[valid & ~acted]
            band = 2 * float(np.std(noise, ddof=1)) if len(noise) > 1 else 0.0
            mask = valid & acted if population == "runs_with_commands" else valid
            if not mask.any():
                continue
            on = pairs[f"{metric}_on"].to_numpy()[mask]
            off = pairs[f"{metric}_off"].to_numpy()[mask]
            gain = gain[mask]
            index = rng.integers(0, len(on), size=(iterations, len(on)))
            low, high = _ci95(_relative_change(on[index].mean(axis=1), off[index].mean(axis=1), unit))
            p_value = _paired_p_value(on, off)
            rows.append({
                "population": population,
                "topology": topology,
                "view": view,
                "metric": metric,
                "kpi": label,
                "unit": unit,
                "n_pairs": int(mask.sum()),
                "mean_no_xapp": float(off.mean()),
                "mean_xapp": float(on.mean()),
                "change": float(_relative_change(on.mean(), off.mean(), unit)),
                "change_ci95_low": low,
                "change_ci95_high": high,
                "change_unit": "pp" if unit == "pp" else "%",
                "pairs_improved_pct": float((gain > band).mean() * 100),
                "pairs_within_noise_pct": float((np.abs(gain) <= band).mean() * 100),
                "pairs_degraded_pct": float((gain < -band).mean() * 100),
                "noise_band_2sigma0": band,
                "test": "Wilcoxon signed-rank",
                "p_value": p_value,
                "verdict": _verdict(p_value, float(gain.mean())),
            })
    return pd.DataFrame(rows)


def _position_check(runs: pd.DataFrame, kpis: Sequence[Tuple[str, str, str, str]]) -> pd.DataFrame:
    """Compare fixed-position and random-position no-xApp runs (unpaired) to test whether the fixed positions are typical."""
    rows = []
    for topology in TOPOLOGIES:
        arm = runs[runs.topology == topology]
        for view, metric, label, unit in kpis:
            if metric not in arm:
                continue
            fixed = pd.to_numeric(arm.loc[arm.controller == "noxapp", metric], errors="coerce").dropna()
            random = pd.to_numeric(arm.loc[arm.controller == "noxapp_random", metric], errors="coerce").dropna()
            if fixed.empty or random.empty:
                continue
            p_value = float(mannwhitneyu(fixed, random).pvalue)
            rows.append({
                "topology": topology,
                "view": view,
                "metric": metric,
                "kpi": label,
                "unit": unit,
                "n_fixed_position_runs": int(len(fixed)),
                "n_random_position_runs": int(len(random)),
                "mean_fixed_positions": float(fixed.mean()),
                "mean_random_positions": float(random.mean()),
                "difference_pct": float((fixed.mean() - random.mean()) / abs(random.mean()) * 100),
                "random_run_cv_pct": float(random.std(ddof=1) / abs(random.mean()) * 100),
                "test": "Mann-Whitney U",
                "p_value": p_value,
                "verdict": "no significant difference" if p_value >= ALPHA else "significant difference",
            })
    return pd.DataFrame(rows)


def _dataset_comparison(
    runs: pd.DataFrame,
    kpis: Sequence[Tuple[str, str, str, str]],
    iterations: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Compare the xApp runs with both no-xApp reference datasets.

    Reference A (fixed UE positions) is seed-matched: bootstrap over pairs, Wilcoxon signed-rank
    test, probability of superiority (PS) over the paired differences. Reference B (randomised UE
    positions) is independent: each dataset is resampled separately, Mann-Whitney U test, PS over
    all cross pairs (Vargha-Delaney A12).
    """
    rows = []
    for topology in TOPOLOGIES:
        arm = runs[runs.topology == topology]
        pairs = _seed_pairs(runs, topology, [metric for _, metric, _, _ in kpis])
        for view, metric, label, unit in kpis:
            direction = _direction(metric) or 1
            results = []
            if f"{metric}_gain" in pairs:
                on = pairs[f"{metric}_on"].to_numpy()
                off = pairs[f"{metric}_off"].to_numpy()
                gain = pairs[f"{metric}_gain"].to_numpy()
                valid = np.isfinite(on) & np.isfinite(off)
                if valid.any():
                    on, off, gain = on[valid], off[valid], gain[valid]
                    index = rng.integers(0, len(on), size=(iterations, len(on)))
                    results.append(("same_positions", "paired", "Wilcoxon signed-rank", on, off,
                                    _ci95(_relative_change(on[index].mean(axis=1), off[index].mean(axis=1), unit)),
                                    float(_paired_superiority(gain)[0]), _ci95(_paired_superiority(gain[index])),
                                    _paired_p_value(on, off)))
            xapp = pd.to_numeric(arm.loc[arm.controller == "xapp", metric], errors="coerce").dropna().to_numpy()
            random = pd.to_numeric(arm.loc[arm.controller == "noxapp_random", metric], errors="coerce").dropna().to_numpy()
            if len(xapp) and len(random):
                xapp_index = rng.integers(0, len(xapp), size=(iterations, len(xapp)))
                random_index = rng.integers(0, len(random), size=(iterations, len(random)))
                superiority_draws = np.array([
                    _probability_of_superiority(xapp[a] * direction, random[b] * direction)
                    for a, b in zip(xapp_index, random_index)
                ])
                results.append(("random_positions", "unpaired", "Mann-Whitney U", xapp, random,
                                _ci95(_relative_change(xapp[xapp_index].mean(axis=1), random[random_index].mean(axis=1), unit)),
                                _probability_of_superiority(xapp * direction, random * direction), _ci95(superiority_draws),
                                float(mannwhitneyu(xapp, random).pvalue)))
            for reference, design, test, xapp_values, reference_values, change_ci, superiority, superiority_ci, p_value in results:
                mean_xapp = float(xapp_values.mean())
                mean_reference = float(reference_values.mean())
                rows.append({
                    "topology": topology,
                    "view": view,
                    "metric": metric,
                    "kpi": label,
                    "unit": unit,
                    "reference": reference,
                    "design": design,
                    "test": test,
                    "n_xapp_runs": int(len(xapp_values)),
                    "n_reference_runs": int(len(reference_values)),
                    "mean_xapp": mean_xapp,
                    "mean_reference": mean_reference,
                    "change": float(_relative_change(mean_xapp, mean_reference, unit)),
                    "change_ci95_low": change_ci[0],
                    "change_ci95_high": change_ci[1],
                    "change_unit": "pp" if unit == "pp" else "%",
                    "prob_superiority_pct": superiority,
                    "prob_superiority_ci95_low": superiority_ci[0],
                    "prob_superiority_ci95_high": superiority_ci[1],
                    "p_value": p_value,
                    "verdict": _verdict(p_value, (mean_xapp - mean_reference) * direction),
                })
    return pd.DataFrame(rows)


def _quiet_axis(axis: plt.Axes, grid_axis: str = "both") -> None:
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(AXIS_COLOR)
    axis.tick_params(colors=AXIS_COLOR, labelcolor=INK_SECONDARY)
    axis.grid(axis=grid_axis, color=GRID_COLOR, linewidth=0.6)
    axis.set_axisbelow(True)


def _format_change(row: Any) -> str:
    return f"{row.change:+.1f}{'%' if row.change_unit == '%' else ' pp'}"


def _format_change_ci(row: Any) -> str:
    return f"{_format_change(row)} [{row.change_ci95_low:+.1f}, {row.change_ci95_high:+.1f}]"


def _format_p(p_value: float) -> str:
    return "<0.001" if p_value < 0.001 else f"{p_value:.3f}"


def _p_statement(p_value: float) -> str:
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"


def _significance_stars(p_value: float) -> str:
    return "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < ALPHA else "n.s."


def _text_column(axis: plt.Axes, headers: Sequence[Tuple[float, str]], entries: Sequence[Tuple[float, Sequence[str]]]) -> None:
    """Text table aligned with the bar rows of a neighbouring axis (shared y)."""
    axis.axis("off")
    row_transform = transforms.blended_transform_factory(axis.transAxes, axis.transData)
    for x, header in headers:
        axis.text(x, 1.0, header, transform=axis.transAxes, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
    for y, texts in entries:
        for (x, _), text in zip(headers, texts):
            axis.text(x, y, text, transform=row_transform, ha="left", va="center", fontsize=9.5, color=INK)


def _bar_rows(
    scorecard: pd.DataFrame, kpis: Sequence[Tuple[str, str, str, str]], key: str, labels: Dict[str, str],
) -> List[Tuple[str, Optional[Any]]]:
    """Row layout: with one value of `key` there is one row per KPI; otherwise each KPI is a bold
    header followed by one row per value of `key`, labelled through `labels`."""
    values = [value for value in labels if (scorecard[key] == value).any()]
    layout: List[Tuple[str, Optional[Any]]] = []
    for view, metric, label, unit in kpis:
        rows = scorecard[scorecard.metric == metric]
        if rows.empty:
            continue
        name = f"{label} [{UNIT_LABELS[unit]}]"
        if len(values) == 1:
            layout.append((f"{view}\n{name}", rows.iloc[0]))
            continue
        layout.append((f"{view}\n{name}", None))
        for value in values:
            match = rows[rows[key] == value]
            if not match.empty:
                layout.append((labels[value], match.iloc[0]))
    return layout


def _draw_change_bars(axis: plt.Axes, layout: List[Tuple[str, Optional[Any]]], y_positions: np.ndarray, limit: float) -> None:
    axis.axvline(0, color=INK_SECONDARY, linewidth=1, zorder=3)
    for y, (_, row) in zip(y_positions, layout):
        if row is None:
            continue
        axis.barh(y, row.change, height=0.55, color=VERDICT_COLORS[row.verdict], zorder=2)
        axis.errorbar(
            row.change, y, xerr=[[row.change - row.change_ci95_low], [row.change_ci95_high - row.change]],
            fmt="none", ecolor=INK, elinewidth=1.2, capsize=3.5, zorder=4,
        )
    axis.set_xlim(-limit, limit)


def _label_rows(axis: plt.Axes, layout: List[Tuple[str, Optional[Any]]], y_positions: np.ndarray) -> None:
    axis.set_ylim(y_positions[-1] - 0.7, y_positions[0] + 0.7)
    axis.set_yticks(y_positions, [label for label, _ in layout])
    axis.tick_params(axis="y", length=0)
    for tick, (_, row) in zip(axis.get_yticklabels(), layout):
        tick.set_fontweight("bold" if row is None else "normal")
        tick.set_color(INK if row is None else INK_SECONDARY)


def _significance_handles() -> List[Patch]:
    return [
        Patch(facecolor=BETTER_COLOR, label="Significant improvement"),
        Patch(facecolor=NEUTRAL_COLOR, label="Not significant"),
        Patch(facecolor=WORSE_COLOR, label="Significant degradation"),
    ]


def _label_width_inches(fig: plt.Figure, axes: Sequence[plt.Axes]) -> float:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return max(label.get_window_extent(renderer).width for axis in axes for label in axis.get_yticklabels()) / fig.dpi


def _plot_scorecard(
    scorecard: pd.DataFrame,
    kpis: Sequence[Tuple[str, str, str, str]],
    title: str,
    path: Path,
    iterations: int,
    limit: Optional[float] = None,
) -> None:
    """(a) relative change in the mean with 95% CI and Wilcoxon p; (b) classification of the
    seed-matched paired differences against the simulator noise band."""
    layout = _bar_rows(scorecard, kpis, "topology", TOPOLOGY_NAMES)
    y_positions = -np.arange(len(layout), dtype=float)
    bars = [row for _, row in layout if row is not None]
    if limit is None:
        limit = max(1.0, max(max(abs(row.change_ci95_low), abs(row.change_ci95_high)) for row in bars)) * 1.15

    # Layout in inches; the left margin is set from the measured row-label width below.
    width, top, bottom, right_margin = 16.0, 1.3, 1.95, 2.45
    height = top + 0.5 * len(layout) + 0.4 + bottom
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(
        1, 3, width_ratios=[1.0, 0.55, 0.95], wspace=0.08,
        left=0.25, right=1 - right_margin / width, top=1 - top / height, bottom=bottom / height,
    )
    left = fig.add_subplot(grid[0, 0])
    numbers = fig.add_subplot(grid[0, 1], sharey=left)
    right = fig.add_subplot(grid[0, 2], sharey=left)
    for axis in (left, right):
        _quiet_axis(axis, grid_axis="x")
    _draw_change_bars(left, layout, y_positions, limit)
    _label_rows(left, layout, y_positions)
    right.tick_params(axis="y", length=0, labelleft=False)
    entries = []
    for y, (_, row) in zip(y_positions, layout):
        if row is None:
            continue
        entries.append((y, [_format_change_ci(row), f"{_format_p(row.p_value)} {_significance_stars(row.p_value)}"]))
        start = 0.0
        for share, color in (
            (row.pairs_improved_pct, BETTER_COLOR),
            (row.pairs_within_noise_pct, NEUTRAL_COLOR),
            (row.pairs_degraded_pct, WORSE_COLOR),
        ):
            right.barh(y, share, left=start, height=0.55, color=color, edgecolor="white", linewidth=1.5, zorder=2)
            start += share
        right.text(
            102, y, f"{row.pairs_improved_pct:.1f} / {row.pairs_within_noise_pct:.1f} / {row.pairs_degraded_pct:.1f}",
            ha="left", va="center", fontsize=9, color=INK, clip_on=False,
        )
    _text_column(numbers, ((0.04, "Change [95% CI]"), (0.68, "p")), entries)
    right.text(
        102, 1.0, "Improved / within / degraded [%]",
        transform=transforms.blended_transform_factory(right.transData, right.transAxes),
        ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=INK, clip_on=False,
    )
    right.set_xlim(0, 100)
    left.set_title("(a) Relative change in mean, xApp vs. no xApp", loc="left", fontsize=11.5, color=INK, pad=18)
    right.set_title(r"(b) Classification of paired differences $\Delta$", loc="left", fontsize=11.5, color=INK, pad=18)
    left.set_xlabel("Relative change in mean [%]", color=INK_SECONDARY)
    right.set_xlabel("Seed-matched run pairs [%]", color=INK_SECONDARY)
    fig.suptitle(title, y=1 - 0.12 / height, va="top", fontsize=13.5, color=INK, linespacing=1.4)
    grid.update(left=(_label_width_inches(fig, [left]) + 0.3) / width)

    legend_top = (bottom - 0.5) / height
    for axis, handles, legend_title in (
        (left, _significance_handles(), rf"Wilcoxon signed-rank test, $\alpha$ = {ALPHA}"),
        (right, [
            Patch(facecolor=BETTER_COLOR, label=r"Improved: $\Delta > +2\sigma_0$"),
            Patch(facecolor=NEUTRAL_COLOR, label=r"Within noise band: $|\Delta| \leq 2\sigma_0$"),
            Patch(facecolor=WORSE_COLOR, label=r"Degraded: $\Delta < -2\sigma_0$"),
        ], "Per-pair classification"),
    ):
        box = axis.get_position()
        fig.legend(handles=handles, title=legend_title, loc="upper center", ncol=3, frameon=False, fontsize=9,
                   title_fontsize=9, bbox_to_anchor=((box.x0 + box.x1) / 2, legend_top))
    fig.text(
        0.012, 0.12 / height,
        f"(a) Bars: relative change in the mean over seed-matched run pairs (identical UE positions); whiskers: 95% bootstrap CI "
        f"({iterations:,} resamples of pairs). p: two-sided Wilcoxon signed-rank test; *** p < 0.001, ** p < 0.01, * p < 0.05, "
        f"n.s. p ≥ 0.05.\n(b) Δ: per-pair difference, xApp − no xApp, sign-adjusted so that Δ > 0 is an improvement; σ₀: SD of Δ "
        f"over pairs without xApp commands (simulator run-to-run variability). QoS score: delivered DL throughput as % of the "
        f"UE's target DL rate.",
        ha="left", va="bottom", fontsize=8.3, color=INK_SECONDARY, linespacing=1.5,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _draw_dataset_schematic(axis: plt.Axes, runs: pd.DataFrame) -> None:
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")

    def folder(controller: str) -> str:
        run_dirs = runs.loc[runs.controller == controller, "run_dir"]
        return f"{Path(str(run_dirs.iloc[0])).parts[0]}/" if not run_dirs.empty else ""

    def counts(controller: str) -> str:
        sizes = runs[runs.controller == controller].groupby("topology").size()
        return ", ".join(f"n = {int(sizes[t])} ({TOPOLOGY_NAMES[t]})" for t in TOPOLOGIES if t in sizes)

    for center, width, controller, role, heading, color in (
        (0.13, 0.24, "noxapp", "Reference A", "no xApp, fixed UE positions", REFERENCE_BOX_COLOR),
        (0.50, 0.20, "xapp", "Treatment", "xApp, fixed UE positions", XAPP_BOX_COLOR),
        (0.87, 0.24, "noxapp_random", "Reference B", "no xApp, randomised UE positions", REFERENCE_BOX_COLOR),
    ):
        axis.add_patch(FancyBboxPatch(
            (center - width / 2, 0.06), width, 0.74, boxstyle="round,pad=0,rounding_size=0.015",
            facecolor=color, edgecolor="none",
        ))
        axis.text(center, 0.62, f"{role}\n{heading}", ha="center", va="center", fontsize=11, fontweight="bold", color=INK, linespacing=1.4)
        axis.text(center, 0.24, f"{folder(controller)}\n{counts(controller)}", ha="center", va="center", fontsize=9, color=INK_SECONDARY, linespacing=1.4)
    for start, end, label in (
        (0.25, 0.40, "Paired comparison\nseed-matched runs,\nidentical UE positions\nWilcoxon signed-rank test"),
        (0.60, 0.75, "Unpaired comparison\nindependent samples,\ndifferent UE positions\nMann–Whitney U test"),
    ):
        axis.add_patch(FancyArrowPatch(
            (start + 0.006, 0.26), (end - 0.006, 0.26), arrowstyle="<|-|>", mutation_scale=14,
            color=INK_SECONDARY, linewidth=1.4,
        ))
        axis.text((start + end) / 2, 0.33, label, ha="center", va="bottom", fontsize=9, color=INK, linespacing=1.35)
    axis.set_title("(a) Experimental design", loc="left", fontsize=12, color=INK)


def _plot_dataset_comparison(comparison: pd.DataFrame, runs: pd.DataFrame, path: Path, iterations: int) -> None:
    topologies = [topology for topology in TOPOLOGIES if (comparison.topology == topology).any()]
    layouts = {
        topology: _bar_rows(comparison[comparison.topology == topology], DATASET_KPIS, "reference", REFERENCE_LABELS)
        for topology in topologies
    }
    change_limit = max(1.0, float(comparison[["change_ci95_low", "change_ci95_high"]].abs().max().max())) * 1.15
    superiority_limit = max(10.0, float((comparison[["prob_superiority_ci95_low", "prob_superiority_ci95_high"]] - 50).abs().max().max()) * 1.15)

    # Layout in inches from the top: title, design diagram, one block per topology, legend and footnote.
    # The left margin is set from the measured row-label width below.
    width, head, diagram, block_pad_top, row_height, block_pad_bottom, foot = 16.0, 0.7, 2.4, 0.75, 0.46, 0.7, 1.75
    rows = max(len(layout) for layout in layouts.values())
    block = block_pad_top + row_height * rows + block_pad_bottom
    height = head + diagram + block * len(topologies) + foot
    fig = plt.figure(figsize=(width, height))
    schematic = fig.add_axes([0.02, 1 - (head + diagram) / height, 0.96, diagram / height])
    _draw_dataset_schematic(schematic, runs)
    grids, label_axes = [], []
    for index, topology in enumerate(topologies):
        layout = layouts[topology]
        y_positions = -np.arange(len(layout), dtype=float)
        axes_top = head + diagram + index * block + block_pad_top
        grid = fig.add_gridspec(
            1, 4, width_ratios=[1.0, 0.5, 0.75, 0.3], wspace=0.06, left=0.25, right=0.985,
            top=1 - axes_top / height, bottom=1 - (axes_top + row_height * rows) / height,
        )
        grids.append(grid)
        change_axis = fig.add_subplot(grid[0, 0])
        change_text = fig.add_subplot(grid[0, 1], sharey=change_axis)
        superiority_axis = fig.add_subplot(grid[0, 2], sharey=change_axis)
        superiority_text = fig.add_subplot(grid[0, 3], sharey=change_axis)
        label_axes.append(change_axis)
        for axis in (change_axis, superiority_axis):
            _quiet_axis(axis, grid_axis="x")
        _draw_change_bars(change_axis, layout, y_positions, change_limit)
        _label_rows(change_axis, layout, y_positions)
        superiority_axis.tick_params(axis="y", length=0, labelleft=False)
        superiority_axis.axvline(50, color=INK_SECONDARY, linewidth=1, zorder=3)
        change_entries, superiority_entries = [], []
        for y, (_, row) in zip(y_positions, layout):
            if row is None:
                continue
            change_entries.append((y, [_format_change_ci(row), f"{_format_p(row.p_value)} {_significance_stars(row.p_value)}"]))
            superiority_entries.append((y, [
                f"{row.prob_superiority_pct:.1f} [{row.prob_superiority_ci95_low:.1f}, {row.prob_superiority_ci95_high:.1f}]",
            ]))
            superiority_axis.barh(y, row.prob_superiority_pct - 50, left=50, height=0.55, color=VERDICT_COLORS[row.verdict], zorder=2)
            superiority_axis.errorbar(
                row.prob_superiority_pct, y,
                xerr=[[row.prob_superiority_pct - row.prob_superiority_ci95_low], [row.prob_superiority_ci95_high - row.prob_superiority_pct]],
                fmt="none", ecolor=INK, elinewidth=1.2, capsize=3.5, zorder=4,
            )
        _text_column(change_text, ((0.04, "Change [95% CI]"), (0.7, "p")), change_entries)
        _text_column(superiority_text, ((0.06, "PS [95% CI], %"),), superiority_entries)
        superiority_axis.set_xlim(50 - superiority_limit, 50 + superiority_limit)
        change_axis.set_title(f"({'bcdefg'[index]}) {TOPOLOGY_NAMES[topology]} topology", loc="left", fontsize=12, color=INK, pad=20)
        change_axis.set_xlabel("Relative change in mean vs. reference [%]", color=INK_SECONDARY)
        superiority_axis.set_xlabel(r"Probability of superiority, $P(X_{\mathrm{xApp}} > X_{\mathrm{ref}})$ [%]", color=INK_SECONDARY)
    fig.suptitle("Effect of the xApp relative to two no-xApp reference datasets", y=1 - 0.15 / height, va="top", fontsize=14, color=INK)
    left_margin = (_label_width_inches(fig, label_axes) + 0.3) / width
    for grid in grids:
        grid.update(left=left_margin)
    fig.legend(handles=_significance_handles(), title=rf"Two-sided test, $\alpha$ = {ALPHA}", loc="upper center", ncol=3,
               frameon=False, fontsize=9.5, title_fontsize=9.5, bbox_to_anchor=(0.5, (foot - 0.05) / height))
    fig.text(
        0.012, 0.12 / height,
        f"Bars: point estimates; whiskers: 95% bootstrap CI ({iterations:,} resamples; seed pairs for Ref. A, each dataset "
        f"independently for Ref. B). Ref. A: two-sided Wilcoxon signed-rank test; PS = P(Δ > 0) + ½P(Δ = 0) over seed-matched pairs.\n"
        f"Ref. B: two-sided Mann–Whitney U test; PS = U/(n₁n₂) over all xApp × reference run pairs (Vargha–Delaney A₁₂). "
        f"PS = 50% indicates no effect. *** p < 0.001, ** p < 0.01, * p < 0.05, n.s. p ≥ 0.05.\n"
        f"QoS score: delivered DL throughput as % of the UE's target DL rate. Effects are sign-adjusted so that positive values "
        f"and PS > 50% indicate an improvement with the xApp.",
        ha="left", va="bottom", fontsize=8.3, color=INK_SECONDARY, linespacing=1.5,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _render_outputs(
    runs: pd.DataFrame,
    position_audit: pd.DataFrame,
    action_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    treated_summary: pd.DataFrame,
    missing_runs: List[Dict[str, Any]],
    output_dir: Path,
    iterations: int,
    random_state: int,
) -> Path:
    _make_plots(runs, action_summary, output_dir)
    # Own generator, so these intervals are identical between full and --figures-only runs.
    rng = np.random.default_rng(random_state)
    kpis = HEADLINE_KPIS + SCORECARD_KPIS + SECONDARY_KPIS
    scorecard = pd.concat(
        [_scorecard(runs, kpis, "all_runs", iterations, rng), _scorecard(runs, kpis, "runs_with_commands", iterations, rng)],
        ignore_index=True,
    )
    scorecard.to_csv(output_dir / "xapp_scorecard.csv", index=False)
    position_check = _position_check(runs, HEADLINE_KPIS + SCORECARD_KPIS)
    position_check.to_csv(output_dir / "position_representativeness.csv", index=False)
    dataset_comparison = _dataset_comparison(runs, DATASET_KPIS, iterations, rng)
    dataset_comparison.to_csv(output_dir / "xapp_vs_no_xapp_datasets.csv", index=False)

    figure_dir = output_dir / "figures"
    _plot_dataset_comparison(dataset_comparison, runs, figure_dir / "05_xapp_vs_both_no_xapp_datasets.png", iterations)
    headline = scorecard[
        (scorecard.population == "all_runs")
        & scorecard.metric.isin([metric for _, metric, _, _ in HEADLINE_KPIS])
    ]
    # One x-scale for both topology figures so their bars can be compared directly.
    shared_limit = max(1.0, float(headline[["change_ci95_low", "change_ci95_high"]].abs().max().max())) * 1.15
    for suffix, topology in (("a", "original"), ("b", "a5")):
        subset = headline[headline.topology == topology]
        if subset.empty:
            continue
        n_pairs = int(subset.n_pairs.max())
        n_ues = int(runs.loc[(runs.topology == topology) & (runs.controller == "xapp"), "non_robot_configured_ues"].max())
        _plot_scorecard(
            subset, HEADLINE_KPIS,
            f"Effect of the xApp on robot and non-robot UE QoS: {TOPOLOGY_NAMES[topology]} topology\n"
            f"n = {n_pairs} seed-matched run pairs with identical UE positions; {n_ues} non-robot UEs",
            figure_dir / f"03{suffix}_xapp_scorecard_{topology}.png",
            iterations,
            limit=shared_limit,
        )
    acting = scorecard[
        (scorecard.population == "runs_with_commands")
        & scorecard.metric.isin([metric for _, metric, _, _ in SCORECARD_KPIS])
    ]
    counts = ", ".join(
        f"{TOPOLOGY_NAMES[topology]} n = {int(acting.loc[acting.topology == topology, 'n_pairs'].max())}"
        for topology in TOPOLOGIES if (acting.topology == topology).any()
    )
    _plot_scorecard(
        acting, SCORECARD_KPIS,
        f"Effect of the xApp in run pairs with at least one xApp command\nseed-matched run pairs: {counts}",
        figure_dir / "04_xapp_scorecard_when_acting.png",
        iterations,
    )
    return _write_report(
        runs, position_audit, action_summary, paired_summary, treated_summary,
        scorecard, position_check, dataset_comparison, missing_runs, output_dir, iterations,
    )


def _load_saved_outputs(output_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, Any]]]:
    # pandas' default float parser can be off by one bit, which turns identical
    # paired values into tiny non-zero differences and shifts the paired tests.
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(output_dir / name, low_memory=False, float_precision="round_trip")

    runs = read("run_metrics.csv")
    runs["xapp_intervened"] = runs["xapp_intervened"].astype(str).str.lower().isin(("true", "1"))
    try:
        missing_runs = pd.read_csv(output_dir / "excluded_runs.csv").to_dict("records")
    except pd.errors.EmptyDataError:
        missing_runs = []
    return (
        runs,
        read("paired_position_audit.csv"),
        read("xapp_intervention_summary.csv"),
        read("paired_effect_summary.csv"),
        read("intervention_run_conditioned_effects.csv"),
        missing_runs,
    )


def analyze(args: argparse.Namespace) -> Path:
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    missing_runs: List[Dict[str, Any]] = []
    for topology in TOPOLOGIES:
        for controller in CONTROLLERS:
            source = DATASETS[controller] / topology
            run_dirs = sorted(source.glob("seed_*"))
            for run_dir in run_dirs:
                try:
                    seed = int(run_dir.name.split("_")[-1])
                except ValueError:
                    continue
                if not (run_dir / "DONE").exists():
                    missing_runs.append({"topology": topology, "controller": controller, "seed": seed, "reason": "missing DONE"})
                    continue
                try:
                    records.append(_summarize_run(run_dir, topology, controller, seed))
                except Exception as error:
                    missing_runs.append({"topology": topology, "controller": controller, "seed": seed, "reason": f"{type(error).__name__}: {error}"})
            print(f"Processed {topology}/{controller}: {len([r for r in records if r['topology']==topology and r['controller']==controller])}/{len(run_dirs)}")

    # This arm adds an unpaired no-xApp reference distribution. It is kept out
    # of the seed-paired controller-effect calculation because positions differ.
    random_reference_run_count = 0
    if args.random_noxapp_dir.exists():
        for topology in TOPOLOGIES:
            source = args.random_noxapp_dir / topology
            run_dirs = sorted(source.glob("seed_*"))
            for run_dir in run_dirs:
                try:
                    seed = int(run_dir.name.split("_")[-1])
                except ValueError:
                    continue
                if not (run_dir / "DONE").exists():
                    missing_runs.append({"topology": topology, "controller": "noxapp_random", "seed": seed, "reason": "missing DONE"})
                    continue
                try:
                    records.append(_summarize_run(run_dir, topology, "noxapp_random", seed))
                    random_reference_run_count += 1
                except Exception as error:
                    missing_runs.append({"topology": topology, "controller": "noxapp_random", "seed": seed, "reason": f"{type(error).__name__}: {error}"})
            print(f"Processed {topology}/noxapp_random: {sum(r['topology']==topology and r['controller']=='noxapp_random' for r in records)}/{len(run_dirs)}")
    print(f"Random-position no-xApp reference runs included: {random_reference_run_count}")

    runs = pd.DataFrame(records)
    if runs.empty:
        raise RuntimeError("No complete runs could be analyzed.")
    runs.to_csv(output_dir / "run_metrics.csv", index=False)
    pd.DataFrame(missing_runs).to_csv(output_dir / "excluded_runs.csv", index=False)

    pair_positions = []
    for topology in TOPOLOGIES:
        off = runs[(runs.topology == topology) & (runs.controller == "noxapp")].set_index("seed")
        on = runs[(runs.topology == topology) & (runs.controller == "xapp")].set_index("seed")
        for seed in sorted(set(off.index) & set(on.index)):
            position_check = _compare_robot_trajectory(
                DATASETS["noxapp"] / topology / f"seed_{seed}",
                DATASETS["xapp"] / topology / f"seed_{seed}",
            )
            pair_positions.append({
                "topology": topology,
                "seed": seed,
                "static_positions_match": off.loc[seed, "static_position_signature"] == on.loc[seed, "static_position_signature"],
                "variation_jitter_match": off.loc[seed, "variation_jitter_signature"] == on.loc[seed, "variation_jitter_signature"],
                **position_check,
            })
    position_audit = pd.DataFrame(pair_positions)
    position_audit.to_csv(output_dir / "paired_position_audit.csv", index=False)

    numeric_metrics = [column for column in runs.select_dtypes(include=[np.number]).columns if column not in {"seed"}]
    rng = np.random.default_rng(args.random_state)
    all_effects = []
    all_pairs = []
    for topology in TOPOLOGIES:
        summary, paired = _paired_effects(
            runs, "xapp_effect", {"topology": topology, "controller": "noxapp"},
            {"topology": topology, "controller": "xapp"}, "noxapp", "xapp",
            numeric_metrics, args.bootstrap_iterations, rng,
        )
        if not summary.empty:
            summary["topology"] = topology
            all_effects.append(summary)
        if not paired.empty:
            paired["topology"] = topology
            all_pairs.append(paired)


    for controller in CONTROLLERS:
        topology_summary, _ = _paired_effects(
            runs, f"topology_effect_under_{controller}",
            {"topology": "original", "controller": controller},
            {"topology": "a5", "controller": controller},
            f"original_{controller}", f"a5_{controller}",
            numeric_metrics, args.bootstrap_iterations, rng,
        )
        if not topology_summary.empty:
            topology_summary["topology"] = "a5_minus_original"
            topology_summary["controller"] = controller
            all_effects.append(topology_summary)

    paired_summary = pd.concat(all_effects, ignore_index=True) if all_effects else pd.DataFrame()
    if not paired_summary.empty:
        paired_summary.to_csv(output_dir / "paired_effect_summary.csv", index=False)
    if all_pairs:
        pd.concat(all_pairs, ignore_index=True).to_csv(output_dir / "paired_run_differences.csv", index=False)

    treated_rows = []
    for topology in TOPOLOGIES:
        off = runs[(runs.topology == topology) & (runs.controller == "noxapp")].set_index("seed")
        on = runs[(runs.topology == topology) & (runs.controller == "xapp")].set_index("seed")
        common = sorted(set(off.index) & set(on.index))
        treated = [seed for seed in common if bool(on.loc[seed, "xapp_intervened"])]
        for metric in COMPARISON_METRICS:
            if metric not in off or metric not in on:
                continue
            delta = pd.to_numeric(on.loc[treated, metric], errors="coerce") - pd.to_numeric(off.loc[treated, metric], errors="coerce")
            values = delta.replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
            lo, hi = _bootstrap_mean_ci(values, args.bootstrap_iterations, rng)
            direction = 1 if metric in HIGHER_IS_BETTER else -1 if metric in LOWER_IS_BETTER else 0
            oriented = values * direction if direction else np.array([], dtype=float)
            treated_rows.append({
                "topology": topology,
                "metric": metric,
                "n_runs_with_intervention": len(treated),
                "n_valid_pairs": int(len(values)),
                "mean_xapp_on": float(pd.to_numeric(on.loc[treated, metric], errors="coerce").mean()) if treated else np.nan,
                "mean_matched_noxapp": float(pd.to_numeric(off.loc[treated, metric], errors="coerce").mean()) if treated else np.nan,
                "mean_paired_delta": float(np.mean(values)) if len(values) else np.nan,
                "median_paired_delta": float(np.median(values)) if len(values) else np.nan,
                "std_paired_delta": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                "mean_benefit_oriented_delta": float(np.mean(oriented)) if len(oriented) else np.nan,
                "median_benefit_oriented_delta": float(np.median(oriented)) if len(oriented) else np.nan,
                "n_runs_improved": int((oriented > 0).sum()) if direction else 0,
                "pct_runs_improved": float((oriented > 0).mean() * 100) if direction and len(oriented) else np.nan,
                "n_runs_worsened": int((oriented < 0).sum()) if direction else 0,
                "pct_runs_worsened": float((oriented < 0).mean() * 100) if direction and len(oriented) else np.nan,
                "ci95_low": lo,
                "ci95_high": hi,
                "benefit_oriented_ci95_low": (lo if direction > 0 else -hi) if direction and len(values) else np.nan,
                "benefit_oriented_ci95_high": (hi if direction > 0 else -lo) if direction and len(values) else np.nan,
                "interpretation": "descriptive treated-run subset; selection-biased, not the primary causal estimate",
            })
    treated_summary = pd.DataFrame(treated_rows)
    treated_summary.to_csv(output_dir / "intervention_run_conditioned_effects.csv", index=False)

    action_rows = []
    for topology in TOPOLOGIES:
        subset = runs[(runs.topology == topology) & (runs.controller == "xapp")]
        action_rows.append({
            "topology": topology,
            "run_count": int(len(subset)),
            "runs_with_intervention": int(subset["xapp_intervened"].sum()),
            "runs_without_intervention": int((~subset["xapp_intervened"]).sum()),
            "intervention_run_pct": float(subset["xapp_intervened"].mean() * 100),
            "commands_total": int(subset["xapp_commands"].sum()),
            "mean_commands_per_run": float(subset["xapp_commands"].mean()),
            "steady_state_commands": int(subset["steady_state_commands"].sum()),
            "target_arrival_commands": int(subset["target_arrival_commands"].sum()),
            "action_log_sent_commands": int(subset["action_log_sent_commands"].sum()),
            "ric_success_events": int(subset["xapp_ric_successful_ho_count"].sum()),
            "matched_action_successes": int(subset["xapp_action_success_matched"].sum()),
            "matched_action_failures": int(subset["xapp_action_failure_matched"].sum()),
            "action_outcome_unmatched": int(subset["xapp_action_no_matched_outcome"].sum()),
            "radio_link_failures": int(subset["radio_link_failure_count"].sum()),
        })
    action_summary = pd.DataFrame(action_rows)
    action_summary.to_csv(output_dir / "xapp_intervention_summary.csv", index=False)

    position_summary = position_audit.groupby("topology")[[
        "static_positions_match",
        "robot_trajectory_match",
        "variation_jitter_match",
        "robot_coordinate_mismatches",
        "robot_cell_mismatches",
        "robot_position_samples_missing_noxapp",
        "robot_position_samples_missing_xapp",
    ]].agg(["sum", "count"])
    position_summary.to_csv(output_dir / "position_pair_audit_summary.csv")
    _write_kpi_coverage(output_dir)

    arm_summary = runs.groupby(["topology", "controller"])[numeric_metrics].agg(["mean", "median", "std"]).reset_index()
    arm_summary.to_csv(output_dir / "arm_run_level_summary.csv", index=False)
    return _render_outputs(
        runs, position_audit, action_summary, paired_summary, treated_summary, missing_runs, output_dir,
        args.bootstrap_iterations, args.random_state,
    )


def _write_report(
    runs: pd.DataFrame,
    position_audit: pd.DataFrame,
    action_summary: pd.DataFrame,
    paired_summary: pd.DataFrame,
    treated_summary: pd.DataFrame,
    scorecard: pd.DataFrame,
    position_check: pd.DataFrame,
    dataset_comparison: pd.DataFrame,
    missing_runs: List[Dict[str, Any]],
    output_dir: Path,
    iterations: int,
) -> Path:
    paired_lines = []
    selected = [
        "robot_ul_mean_mbps", "robot_dl_ge20_pct", "robot_qos_score_mean",
        "robot_qos_le5_pct",
        "legacy_qos_score_mean", "legacy_qos_le5_pct",
        "legacy_dl_target_attainment_pct", "a5_qos_score_mean",
        "a5_qos_le5_pct", "a5_dl_target_attainment_pct",
        "cell_power_reported_sum_mean",
    ]
    for topology in TOPOLOGIES:
        sub = paired_summary[(paired_summary.comparison == "xapp_effect") & (paired_summary.topology == topology) & paired_summary.metric.isin(selected)]
        for _, row in sub.iterrows():
            if not np.isfinite(row["delta_mean_right_minus_left"]):
                continue
            paired_lines.append(
                f"| {topology} | {COMPARISON_METRICS.get(row['metric'], row['metric'])} | "
                f"{row['left_mean']:.3f} | {row['right_mean']:.3f} | "
                f"{row['mean_benefit_oriented_delta']:+.3f} | "
                f"{row['median_benefit_oriented_delta']:+.3f} | {row['delta_std']:.3f} | "
                f"[{row['benefit_oriented_ci95_low']:+.3f}, {row['benefit_oriented_ci95_high']:+.3f}] | "
                f"{int(row['n_runs_improved'])}/{int(row['n_pairs'])} ({row['pct_runs_improved']:.1f}%) | "
                f"{int(row['n_runs_worsened'])}/{int(row['n_pairs'])} ({row['pct_runs_worsened']:.1f}%) | "
                f"{row['direction_interpretation']} |"
            )
    action_table = "\n".join(
        f"| {row.topology} | {int(row.run_count)} | {int(row.runs_with_intervention)} | "
        f"{row.intervention_run_pct:.1f}% | {int(row.commands_total)} | {row.mean_commands_per_run:.2f} | "
        f"{int(row.steady_state_commands)} | {int(row.target_arrival_commands)} | "
        f"{int(row.action_log_sent_commands)} | "
        f"{int(row.matched_action_successes)} | {int(row.matched_action_failures)} | {int(row.radio_link_failures)} |"
        for row in action_summary.itertuples(index=False)
    )
    position_lines = []
    for topology, group in position_audit.groupby("topology"):
        position_lines.append(
            f"| {topology} | {int(group.static_positions_match.sum())}/{len(group)} | "
            f"{int(group.robot_trajectory_match.sum())}/{len(group)} | "
            f"{int(group.robot_coordinate_mismatches.sum())} | "
            f"{int(group.robot_cell_mismatches.sum())} | "
            f"{int(group.robot_position_samples_missing_noxapp.sum())}/"
            f"{int(group.robot_position_samples_missing_xapp.sum())} | "
            f"{int(group.variation_jitter_match.sum())}/{len(group)} |"
        )
    intervention_effect_rows = paired_summary[
        (paired_summary.comparison == "xapp_effect")
        & paired_summary.metric.isin((
            "robot_ul_mean_mbps", "robot_dl_ge20_pct", "robot_qos_score_mean",
            "robot_qos_le5_pct", "legacy_qos_score_mean",
            "legacy_qos_le5_pct", "legacy_dl_target_attainment_pct",
            "a5_qos_score_mean", "a5_qos_le5_pct",
            "a5_dl_target_attainment_pct", "cell_power_reported_sum_mean",
        ))
    ]
    xapp_effect_lines = []
    for _, row in intervention_effect_rows.iterrows():
        if not np.isfinite(row["delta_mean_right_minus_left"]):
            continue
        xapp_effect_lines.append(
            f"| {row['topology']} | {COMPARISON_METRICS.get(row['metric'], row['metric'])} | {int(row['n_pairs'])} | "
            f"{row['left_mean']:.3f} | {row['right_mean']:.3f} | "
            f"{row['delta_mean_right_minus_left']:+.3f} | "
            f"[{row['delta_ci95_low']:+.3f}, {row['delta_ci95_high']:+.3f}] |"
        )
    build_lines = []
    for (topology, controller), group in runs.groupby(["topology", "controller"]):
        versions = ", ".join(sorted(group["rsg_version"].dropna().astype(str).unique()))
        build_lines.append(f"- {topology}/{controller}: {versions}")
    treated_lines = []
    treated_metrics = {
        "robot_ul_mean_mbps", "robot_dl_ge20_pct", "robot_qos_score_mean",
        "robot_qos_le5_pct", "legacy_qos_score_mean",
        "legacy_qos_le5_pct", "legacy_dl_target_attainment_pct",
        "a5_qos_score_mean", "a5_qos_le5_pct", "a5_dl_target_attainment_pct",
    }
    for _, row in treated_summary[treated_summary.metric.isin(treated_metrics)].iterrows():
        if not np.isfinite(row["mean_paired_delta"]):
            continue
        treated_lines.append(
            f"| {row['topology']} | {COMPARISON_METRICS.get(row['metric'], row['metric'])} | {int(row['n_valid_pairs'])} | "
            f"{row['mean_matched_noxapp']:.3f} | {row['mean_xapp_on']:.3f} | "
            f"{row['mean_benefit_oriented_delta']:+.3f} | {row['median_benefit_oriented_delta']:+.3f} | "
            f"{row['std_paired_delta']:.3f} | [{row['benefit_oriented_ci95_low']:+.3f}, {row['benefit_oriented_ci95_high']:+.3f}] | "
            f"{int(row['n_runs_improved'])}/{int(row['n_valid_pairs'])} ({row['pct_runs_improved']:.1f}%) | "
            f"{int(row['n_runs_worsened'])}/{int(row['n_valid_pairs'])} ({row['pct_runs_worsened']:.1f}%) |"
        )
    topology_effect_metrics = {
        "robot_ul_mean_mbps", "robot_dl_ge20_pct", "robot_qos_score_mean",
        "robot_qos_le5_pct", "legacy_qos_score_mean", "legacy_qos_le5_pct",
        "legacy_dl_target_attainment_pct", "a5_qos_score_mean", "a5_qos_le5_pct",
        "a5_dl_target_attainment_pct",
    }
    topology_effect_lines = []
    topology_effect_rows = paired_summary[
        paired_summary.comparison.isin(("topology_effect_under_noxapp", "topology_effect_under_xapp"))
        & paired_summary.metric.isin(topology_effect_metrics)
    ]
    for _, row in topology_effect_rows.iterrows():
        if not np.isfinite(row["delta_mean_right_minus_left"]):
            continue
        topology_effect_lines.append(
            f"| {row['controller']} | {COMPARISON_METRICS.get(row['metric'], row['metric'])} | {int(row['n_pairs'])} | "
            f"{row['left_mean']:.3f} | {row['right_mean']:.3f} | "
            f"{row['delta_mean_right_minus_left']:+.3f} | "
            f"[{row['delta_ci95_low']:+.3f}, {row['delta_ci95_high']:+.3f}] |"
        )
    distribution_metrics = [
        ("robot_qos_score_mean", "Robot mean QoS score"),
        ("robot_dl_ge20_pct", "Robot time DL >=20 Mbps (%)"),
        ("legacy_qos_score_mean", "Original UE mean QoS score"),
        ("legacy_qos_le5_pct", "Original UE QoS <=5 (%)"),
        ("legacy_dl_target_attainment_pct", "Original UE demand attainment (%)"),
        ("a5_qos_score_mean", "A5 UE mean QoS score"),
        ("a5_qos_le5_pct", "A5 UE QoS <=5 (%)"),
        ("a5_dl_target_attainment_pct", "A5 UE demand attainment (%)"),
    ]
    distribution_lines = []
    for topology in TOPOLOGIES:
        for metric, label in distribution_metrics:
            if metric.startswith("a5_") and topology == "original":
                continue
            for controller, arm_label in (
                ("noxapp", "No-xApp, exact-position matched arm"),
                ("noxapp_random", "No-xApp, random-position reference"),
                ("xapp", "xApp, exact-position matched arm"),
            ):
                values = pd.to_numeric(
                    runs.loc[(runs.topology == topology) & (runs.controller == controller), metric],
                    errors="coerce",
                ).dropna()
                if values.empty:
                    continue
                distribution_lines.append(
                    f"| {topology} | {label} | {arm_label} | {len(values)} | "
                    f"{values.mean():.3f} | {values.median():.3f} | {values.std(ddof=1):.3f} |"
                )
    def value_text(value: float, unit: str) -> str:
        return f"{value:.1f}%" if unit == "pp" else f"{value:.2f} Mbps" if unit == "Mbps" else f"{value:.2f}"

    def p_text(p_value: float) -> str:
        return f"{_format_p(p_value)} {_significance_stars(p_value)}"

    def scorecard_row(population: str, metric: str, topology: str) -> Optional[pd.Series]:
        match = scorecard[(scorecard.population == population) & (scorecard.metric == metric) & (scorecard.topology == topology)]
        return None if match.empty else match.iloc[0]

    def scorecard_lines(kpis: Sequence[Tuple[str, str, str, str]]) -> List[str]:
        lines = []
        for view, metric, label, unit in kpis:
            for topology in TOPOLOGIES:
                row = scorecard_row("all_runs", metric, topology)
                if row is None:
                    continue
                acted = scorecard_row("runs_with_commands", metric, topology)
                acted_text = f"{_format_change_ci(acted)}, {acted.verdict}" if acted is not None else "n/a"
                lines.append(
                    f"| {view} | {label} | {TOPOLOGY_NAMES[topology]} | {int(row.n_pairs)} | {value_text(row.mean_no_xapp, unit)} | "
                    f"{value_text(row.mean_xapp, unit)} | {_format_change_ci(row)} | {p_text(row.p_value)} | **{row.verdict}** | "
                    f"{row.pairs_improved_pct:.1f} / {row.pairs_within_noise_pct:.1f} / {row.pairs_degraded_pct:.1f} | {acted_text} |"
                )
        return lines

    verdict_lines = []
    for view, metric, label, _ in HEADLINE_KPIS:
        parts = [
            f"{VERDICT_PHRASES[row.verdict]} in {TOPOLOGY_NAMES[topology]} ({_format_change_ci(row)}, {_p_statement(row.p_value)})"
            for topology in TOPOLOGIES
            for row in [scorecard_row("all_runs", metric, topology)]
            if row is not None
        ]
        if parts:
            verdict_lines.append(f"- **{view}** ({label}): {'; '.join(parts)}.")
    dataset_comparison_lines = [
        f"| {TOPOLOGY_NAMES[row.topology]} | {row.view} | {row.kpi} | {REFERENCE_LABELS[row.reference].removeprefix('vs. ')} | "
        f"{row.test} | {row.n_xapp_runs} / {row.n_reference_runs} | {value_text(row.mean_xapp, row.unit)} | "
        f"{value_text(row.mean_reference, row.unit)} | {_format_change_ci(row)} | "
        f"{row.prob_superiority_pct:.1f} [{row.prob_superiority_ci95_low:.1f}, {row.prob_superiority_ci95_high:.1f}] | "
        f"{p_text(row.p_value)} | **{row.verdict}** |"
        for row in dataset_comparison.itertuples(index=False)
    ]
    position_check_lines = [
        f"| {TOPOLOGY_NAMES[row.topology]} | {row.view} | {row.kpi} | {value_text(row.mean_fixed_positions, row.unit)} | "
        f"{value_text(row.mean_random_positions, row.unit)} | {row.difference_pct:+.1f}% | {row.random_run_cv_pct:.0f}% | "
        f"{p_text(row.p_value)} | {row.verdict} |"
        for row in position_check.itertuples(index=False)
    ]
    random_reference_runs = int((runs.controller == "noxapp_random").sum())
    exclusions = f"{len(missing_runs)} runs excluded due to missing completion/data or processing errors." if missing_runs else "No runs were excluded."
    report_path = output_dir / "XAPP_KPI_COMPARISON_REPORT.md"
    report_path.write_text(f"""# Simulator KPI Evaluation: xApp On vs Off

## Executive summary

This analysis compares 500 matched no-xApp/xApp runs in each topology: Original and A5. The primary xApp effect is the paired per-seed difference (xApp minus no-xApp) within each topology. A5-versus-Original differences are reported separately as the topology/load effect under each controller. Do not infer xApp benefit by comparing A5+xApp directly with Original+no-xApp.

The intervention-conditioned table is secondary and descriptive: it compares no-xApp runs only for seeds where the xApp-on counterpart issued at least one command. Since intervention is triggered by observed risk, that subset is selected and is not the primary causal estimate.

## Scorecard: effect of the xApp

{chr(10).join(verdict_lines)}

The headline compares the robot dog with the aggregated non-robot UEs on the QoS score (delivered DL throughput as % of the UE's target DL rate). Every comparison uses seed-matched run pairs with identical UE positions, with and without the xApp.

- **Relative change [95% CI]:** change in the mean with the xApp, in % of the no-xApp mean (percentage points for shares of time), with a 95% bootstrap confidence interval ({iterations:,} resamples of seed pairs).
- **p:** two-sided Wilcoxon signed-rank test on the paired values. The result is a significant improvement or degradation when p < {ALPHA}, otherwise not significant. *** p < 0.001, ** p < 0.01, * p < 0.05, n.s. p ≥ 0.05.
- **Pairs improved / within noise / degraded (%):** each sign-adjusted paired difference Δ (xApp − no xApp) is compared with the simulator noise band ±2σ₀, where σ₀ is the SD of Δ over pairs in which the xApp issued no command.

The last column repeats the relative change for pairs in which the xApp issued at least one command; this subset is descriptive, as explained under the intervention-conditioned table below.

| Point of view | KPI | Topology | n pairs | No xApp (mean) | xApp (mean) | Relative change [95% CI] | p | Result | Pairs improved / within noise / degraded (%) | Relative change, pairs with xApp commands |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
{chr(10).join(scorecard_lines(HEADLINE_KPIS))}

Figures `figures/03a_xapp_scorecard_original.png` and `figures/03b_xapp_scorecard_a5.png` show this table for each topology on a common x-axis.

By user group and robot UL throughput, same method:

| Point of view | KPI | Topology | n pairs | No xApp (mean) | xApp (mean) | Relative change [95% CI] | p | Result | Pairs improved / within noise / degraded (%) | Relative change, pairs with xApp commands |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
{chr(10).join(scorecard_lines(SCORECARD_KPIS))}

Secondary KPIs, same method:

| Point of view | KPI | Topology | n pairs | No xApp (mean) | xApp (mean) | Relative change [95% CI] | p | Result | Pairs improved / within noise / degraded (%) | Relative change, pairs with xApp commands |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|
{chr(10).join(scorecard_lines(SECONDARY_KPIS))}

Figure `figures/04_xapp_scorecard_when_acting.png` shows the user-group rows for pairs with at least one xApp command. Full values: `xapp_scorecard.csv`.

### Are the fixed UE positions representative?

The randomised-position no-xApp runs (Reference B) have no xApp counterpart, so they cannot measure the xApp effect directly. Comparing them with the fixed-position no-xApp runs (Reference A) tests whether the fixed positions are typical (two-sided Mann–Whitney U test). CV is the between-run coefficient of variation across randomised positions; it is much larger than the xApp effect, which is why the effect is estimated on seed-matched pairs.

| Topology | Point of view | KPI | Ref. A: fixed positions (mean) | Ref. B: randomised positions (mean) | Difference | Between-run CV, Ref. B | p | Result |
|---|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(position_check_lines)}

Full values: `position_representativeness.csv`.

### xApp runs compared with both no-xApp reference datasets

Figure `figures/05_xapp_vs_both_no_xapp_datasets.png` compares the xApp runs (treatment) with two no-xApp reference datasets. Reference A uses the same seeds and UE positions as the xApp runs, so each xApp run is paired with its reference run (two-sided Wilcoxon signed-rank test; bootstrap over seed pairs). Reference B uses randomised UE positions, so the two datasets are independent samples (two-sided Mann–Whitney U test; each dataset bootstrapped separately).

The probability of superiority (PS) is the probability that the xApp value is better than the reference value, with ties counted as one half: over seed-matched pairs for Reference A, and over all xApp × Reference B run pairs for Reference B (the Vargha–Delaney A₁₂ statistic, equal to U/(n₁n₂)). PS = 50% indicates no effect.

Randomised UE positions widen the between-run spread of the UE QoS score (see the CV column above), so the unpaired comparison has much lower statistical power than the paired one. A non-significant result against Reference B therefore does not show that there is no effect.

| Topology | Point of view | KPI | Reference | Test | n (xApp / ref.) | xApp (mean) | Reference (mean) | Relative change [95% CI] | PS [95% CI], % | p | Result |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(dataset_comparison_lines)}

Full values: `xapp_vs_no_xapp_datasets.csv`.

## Data integrity and matching

- Original: {int(((runs.topology == 'original') & (runs.controller == 'noxapp')).sum())} no-xApp and {int(((runs.topology == 'original') & (runs.controller == 'xapp')).sum())} xApp runs.
- A5: {int(((runs.topology == 'a5') & (runs.controller == 'noxapp')).sum())} no-xApp and {int(((runs.topology == 'a5') & (runs.controller == 'xapp')).sum())} xApp runs.
- Position/jitter audit by same topology and seed:

| Topology | Static positions identical | Robot coordinates identical on shared samples | Coordinate mismatches | Serving-cell mismatches | Missing robot samples (off/on) | Waypoint jitter identical |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(position_lines)}

The trajectory check compares robot coordinates and serving cell at shared relative timestamps. Missing robot reports are counted separately rather than classified as a coordinate-path difference. Static UE position equality and waypoint-jitter equality are exact-signature checks.

RSG build by arm:

{chr(10).join(build_lines)}

{exclusions}

## xApp interventions

| Topology | xApp runs | Runs with commands (n) | Runs with commands (%) | Commands returned | Mean returned/run | Steady-state commands | Target-arrival commands | Sent to simulator | Matched RIC successes | Matched failures | RLF events |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{action_table}

The command count comes from commands returned by the xApp in `probe.jsonl`; mode totals are split into steady-state and target-arrival. “Runs with commands” is the number of xApp runs with at least one returned command. Action-log `sent` means submitted to the simulator, not success. Matched RIC outcomes and RLF are shown separately.

Figure `figures/02_xapp_intervention_frequency.png` shows intervention coverage and total commands by mode.

## QoS and performance in runs where the xApp intervened

The table below restricts the comparison to seeds where the xApp-on run returned at least one command, then compares the whole run with its same-seed no-xApp counterpart. It reports the mean QoS in the intervened runs and the paired change associated with xApp-on. QoS score is higher-is-better; QoS <=5 share is lower-is-better. The UE rows cover all original static UEs or all added A5 UEs in those runs, not only the UE that received a command. Percentages are percentage points; QoS score differences are QoS points. This subset is selected by predicted risk, so these estimates are descriptive and must not be read as the causal effect of a single command.

| Topology | KPI | Treated pairs | No-xApp avg | xApp avg | Avg gain | Median gain | SD of changes | 95% CI for gain | Seeds improved | Seeds worsened |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(treated_lines)}

`intervention_run_conditioned_effects.csv` contains these estimates for all selected KPIs. Figure `figures/04_xapp_scorecard_when_acting.png` shows the headline KPIs for these runs in the scorecard format.

## Paired xApp effect

Each row reports no-xApp and xApp averages, plus paired effect summaries. The gain columns are adjusted so positive always means better; the original-unit averages and SD remain unchanged. Percentage metrics are percentage points; QoS score changes are QoS points.

| Topology | KPI | No-xApp avg | xApp avg | Avg gain | Median gain | SD of changes | 95% CI for gain | Seeds improved | Seeds worsened | Average result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(paired_lines)}

“Avg gain” and “Median gain” are direction-adjusted so positive always means better: throughput and QoS scores keep their sign, while QoS <=5 shares are sign-reversed. SD is the spread of raw paired changes in the KPI's units. “Seeds improved/worsened” counts each seed using the same good/bad direction. “Average result” comes from the 95% interval: wholly above zero means average improvement; wholly below zero means average degradation; crossing zero means no clear average change. These intent-to-treat results include every matched seed, including xApp runs with no command.

## Added-topology effect: A5 minus Original

The following paired contrasts compare A5 with Original at the same seed and under the same controller. They quantify the effect associated with the added A5 topology/load; they are separate from the xApp-on/off effects above.

| Controller | Metric | Seed pairs | Original mean | A5 mean | A5 - Original | 95% CI |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(topology_effect_lines)}

Full result tables: `paired_effect_summary.csv`, `paired_run_differences.csv`, `intervention_run_conditioned_effects.csv`, and `arm_run_level_summary.csv`.

## Run-to-run performance distribution, including random-position controls

The project includes {random_reference_runs} completed no-xApp random-position runs. The table and `figures/01_kpi_run_distributions.png` show each arm's average, median, and standard deviation across runs. The random-position no-xApp arm adds an independent performance reference; its positions are not matched to the xApp runs, so compare distributions descriptively and do not treat those differences as paired xApp effects. The matched xApp effect above remains the primary effect estimate.

| Topology | KPI | Arm | Runs | Average | Median | SD across runs |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(distribution_lines)}

## Figures

- `figures/01_kpi_run_distributions.png`: run-level outcome distributions, including the unpaired random-position no-xApp reference.
- `figures/02_xapp_intervention_frequency.png`: count and percentage of runs with interventions plus command totals by mode.
- `figures/03a_xapp_scorecard_original.png` and `figures/03b_xapp_scorecard_a5.png`: effect of the xApp on the QoS score of the robot dog and of the aggregated non-robot UEs, one figure per topology. (a) Relative change in the mean with 95% bootstrap CI and Wilcoxon signed-rank p-value; (b) classification of the seed-matched paired differences against the simulator noise band ±2σ₀.
- `figures/04_xapp_scorecard_when_acting.png`: same layout for robot UL throughput and the QoS score of each UE group, restricted to seed pairs in which the xApp issued at least one command.
- `figures/05_xapp_vs_both_no_xapp_datasets.png`: (a) experimental design, with the xApp dataset, the two no-xApp reference datasets, and the test used for each comparison; (b, c) relative change in the mean and probability of superiority with 95% bootstrap CIs for each topology.
## D4.1 KPI interpretation

`d41_kpi_coverage.csv` lists the relevant D4.1 KPIs and whether these exports directly measure them. Directly assessable measures include robot UL bitrate versus 25 Mbps, achieved UE DL rate versus configured demand, QoS score, reported DL latency, HO counts/outcomes, HO prediction indicators from the probe, cell-reported power, and load. UE target-rate attainment, per-cohort QoS, and 30-second ping-pong are added analyses.

The exports do not contain application RTT/jitter, video packet loss, millisecond HO interruption, end-to-end delivery reliability, or edge CPU/memory. Although `Viavi.DL.Latency` is present in the schema, it is zero in these runs and is excluded from performance conclusions. BLER, reporting coverage, and cell-reported power are explicitly treated as proxies, not as the corresponding end-to-end KPI. PRB used is reported raw; no PRB utilization ratio is calculated because reported used values can exceed the reported total.

## Statistical interpretation and limitations

The run/seed is the unit of inference; time samples are not independent replicates. Main confidence intervals use paired bootstrap resampling of 500 seeds. Results should be interpreted with per-run distributions and cohort splits, especially the ten A5-added UEs, so their outcomes cannot mask effects on the original UEs or robot.

An xApp-on/off paired difference estimates the effect of the deployed policy under this simulator build and scenario, subject to deterministic placement checks. It does not isolate the learned model from the policy/safety guard. The action-conditioned subset is subject to selection bias. Handover success does not by itself imply QoS benefit; evaluate the affected UE, its source/target cells, and robot guardrails together.

See `d41_kpi_coverage.csv` for unavailable measurements and recommended additional telemetry. This report summarizes simulator results only and does not claim an operational 5G network KPI result.
""")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noxapp-dir", type=Path, default=Path("dataset_noxapp_exactUEpositions"))
    parser.add_argument("--xapp-dir", type=Path, default=Path("dataset_xapp"))
    parser.add_argument("--random-noxapp-dir", type=Path, default=Path("dataset_noxapp_random"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/xapp_simulator_evaluation"))
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--figures-only", action="store_true",
        help="Rebuild figures, derived tables, and the report from CSVs already in --output-dir instead of re-reading every run.",
    )
    args = parser.parse_args()
    if args.bootstrap_iterations < 100:
        parser.error("--bootstrap-iterations must be at least 100")
    DATASETS["noxapp"] = args.noxapp_dir
    DATASETS["xapp"] = args.xapp_dir
    if args.figures_only:
        report = _render_outputs(
            *_load_saved_outputs(args.output_dir), args.output_dir, args.bootstrap_iterations, args.random_state,
        )
    else:
        report = analyze(args)
    print(f"Analysis report: {report}")
    print(f"Tables and figures: {args.output_dir}")


if __name__ == "__main__":
    main()
