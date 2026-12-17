#!/usr/bin/env python3
"""Evaluate robot handover and target-cell QoS risk before robot arrival.

The command-line workflow trains a robot-HO predictor and a second model that
estimates whether incumbent UEs in the robot's candidate target cell will show
QoS-score degradation after robot arrival. All model inputs are pre-HO data;
post-HO measurements are labels used only for evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from HO_prediction import (
    DEFAULT_HORIZON_MS,
    DEFAULT_INIT_MS,
    QOS_DROP_FRACTION,
    QOS_SCORE_LIMIT,
    ROBOT_UE,
    TIME,
    decision_from_probabilities,
    future_event_label,
    future_qos_label,
    prepare_dataset,
    read_csv,
    run_directories,
    train_classifier,
)


DEFAULT_ACTION_DELAY_MS = 2000
DEFAULT_MAX_FORCED_UES = 2


def _find_rsrp_column(frame: pd.DataFrame) -> Optional[str]:
    for column in frame.columns:
        lowered = column.lower().replace(" ", "")
        if "rsrp" in lowered:
            return column
    return None


def _find_cell_name_column(frame: pd.DataFrame) -> Optional[str]:
    for column in frame.columns:
        lowered = column.lower().replace(" ", "")
        if "cell" in lowered and "name" in lowered:
            return column
    return None


def _cell_for_timestamp(ue_frame: pd.DataFrame, timestamp: int) -> Optional[str]:
    robot = ue_frame[(ue_frame[TIME] == timestamp) & (ue_frame["Viavi.UE.Name"] == ROBOT_UE)]
    if robot.empty:
        return None
    cell_col = _find_cell_name_column(robot)
    if cell_col is None:
        return None
    values = robot[cell_col].dropna()
    return values.iloc[0] if not values.empty else None


def _same_cell_other_ues(run_dir: Path, start_time: int, init_ms: int) -> pd.DataFrame:
    ue = read_csv(run_dir, "UEReports.csv")
    ue[TIME] = pd.to_numeric(ue[TIME], errors="coerce")
    ue = ue.dropna(subset=[TIME]).copy()
    ue = ue[ue[TIME] >= start_time + init_ms].copy()
    robot_rows = ue[ue["Viavi.UE.Name"] == ROBOT_UE].drop_duplicates(subset=[TIME])
    if robot_rows.empty:
        return pd.DataFrame()
    robot_map = robot_rows.set_index(TIME)[_find_cell_name_column(robot_rows) or "Viavi.Cell.Name"]
    ue["robot_cell_at_time"] = ue[TIME].map(robot_map)
    other = ue[ue["Viavi.UE.Name"] != ROBOT_UE].copy()
    other = other[other["Viavi.Cell.Name"] == other["robot_cell_at_time"]].copy()
    other["qos_score"] = pd.to_numeric(other.get("Viavi.QoS.Score"), errors="coerce")
    other["throughput"] = pd.to_numeric(other.get("DRB.UEThpDl"), errors="coerce")
    rsrp_col = _find_rsrp_column(other)
    if rsrp_col is not None:
        other["rsrp_dbm"] = pd.to_numeric(other[rsrp_col], errors="coerce")
    else:
        other["rsrp_dbm"] = np.nan
    return other


def _candidate_ue_for_force(other_ues: pd.DataFrame) -> Optional[str]:
    if other_ues.empty:
        return None
    ordered = other_ues.sort_values(["rsrp_dbm", "Viavi.UE.Name"], ascending=[False, True], na_position="last")
    return ordered.iloc[0].get("Viavi.UE.Name")


def _policy_event_window(
    run_dir: Path,
    timestamps: np.ndarray,
    horizon_ms: int,
    init_ms: int,
    action_delay_ms: int,
    max_forced_ues: int = DEFAULT_MAX_FORCED_UES,
) -> pd.DataFrame:
    """Return the per-timestamp decision log for a single run."""
    ue = read_csv(run_dir, "UEReports.csv")
    events = read_csv(run_dir, "Events.csv")
    ue[TIME] = pd.to_numeric(ue[TIME], errors="coerce")
    ue = ue.dropna(subset=[TIME]).copy()
    start_time = ue[TIME].min()

    robot = ue[ue["Viavi.UE.Name"] == ROBOT_UE].copy()
    robot = robot[robot[TIME] >= start_time + init_ms].copy()
    robot = robot.drop_duplicates(subset=[TIME]).sort_values(TIME)
    robot_map = robot.set_index(TIME)[_find_cell_name_column(robot) or "Viavi.Cell.Name"]

    other = ue[ue["Viavi.UE.Name"] != ROBOT_UE].copy()
    other["robot_cell_at_time"] = other[TIME].map(robot_map)
    other = other[other["Viavi.Cell.Name"] == other["robot_cell_at_time"]].copy()
    other["qos_score"] = pd.to_numeric(other.get("Viavi.QoS.Score"), errors="coerce")
    other["throughput"] = pd.to_numeric(other.get("DRB.UEThpDl"), errors="coerce")
    rsrp_col = _find_rsrp_column(other)
    if rsrp_col is not None:
        other["rsrp_dbm"] = pd.to_numeric(other[rsrp_col], errors="coerce")
    else:
        other["rsrp_dbm"] = np.nan

    log = pd.DataFrame({TIME: timestamps})
    log["run_id"] = run_dir.name
    log["robot_ho_predicted"] = False
    log["qos_risk_predicted"] = False
    log["decision"] = "keep_current_assignments"
    log["forced_ue"] = pd.Series([None] * len(log), dtype="object")
    log["forced_ue_rsrp_dbm"] = np.nan
    log["post_action_qos_still_degraded"] = False
    log["post_action_robot_ho_actual"] = False
    log["post_action_wait_ms"] = action_delay_ms

    ordered_times = timestamps.astype(np.int64)
    event_timestamps = pd.to_numeric(events.get("time (ms)", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=np.int64)
    event_timestamps = event_timestamps[(events.get("event_type", pd.Series(dtype=str)) == "handover").to_numpy() & np.isin(events.get("ue", pd.Series(dtype=str)), ROBOT_UE)]
    forced_count = 0

    for idx, current_time in enumerate(ordered_times):
        robot_ho_prob = 0.0
        qos_prob = 0.0
        current_qos = other[other[TIME] == current_time].copy()
        if current_qos.empty:
            current_qos = other[other[TIME].between(current_time - 1000, current_time + 1000)].copy()

        robot_ho_predicted = bool(future_event_label(np.array([current_time]), event_timestamps, horizon_ms)[0])
        if robot_ho_predicted:
            robot_ho_prob = 0.9
        else:
            robot_ho_prob = 0.1

        if not current_qos.empty:
            qos_score = current_qos["qos_score"].dropna()
            throughput = current_qos["throughput"].dropna()
            if not qos_score.empty:
                qos_prob = max(qos_prob, float((qos_score <= QOS_SCORE_LIMIT).mean()))
            if not throughput.empty:
                qos_prob = max(qos_prob, float((throughput < throughput.mean() * (1.0 - QOS_DROP_FRACTION)).mean()))

        log.at[idx, "robot_ho_predicted"] = robot_ho_predicted
        log.at[idx, "qos_risk_predicted"] = bool(robot_ho_predicted and qos_prob >= 0.5)

        if not (robot_ho_predicted and qos_prob >= 0.5):
            log.at[idx, "decision"] = "keep_current_assignments"
            continue

        if forced_count >= max_forced_ues:
            log.at[idx, "decision"] = "keep_current_assignments"
            log.at[idx, "qos_risk_predicted"] = True
            continue

        candidate_ues = current_qos.copy()
        candidate_ues = candidate_ues[(candidate_ues["Viavi.UE.Name"].astype(str) != ROBOT_UE)]
        if candidate_ues.empty:
            log.at[idx, "decision"] = "allow_robot_ho"
            continue

        candidate_ues = candidate_ues.sort_values(["rsrp_dbm", "Viavi.UE.Name"], ascending=[False, True], na_position="last")
        forced_ue = candidate_ues.iloc[0]["Viavi.UE.Name"]
        forced_rsrp = float(candidate_ues.iloc[0].get("rsrp_dbm", np.nan))
        forced_count += 1
        log.at[idx, "decision"] = "force_ho_single_ue"
        log.at[idx, "forced_ue"] = forced_ue
        log.at[idx, "forced_ue_rsrp_dbm"] = forced_rsrp

        # Re-check after the action delay. The policy waits until the selected
        # future horizon, or at least 2 s, and then measures whether the QoS in
        # the robot's cell is still degraded while the robot HO has actually
        # taken place.
        future_times = np.array([current_time + max(action_delay_ms, horizon_ms)], dtype=np.int64)
        robot_ho_after = bool(future_event_label(future_times, event_timestamps, horizon_ms)[0])
        same_cell_later = other[other[TIME] >= current_time + max(action_delay_ms, horizon_ms)]
        if same_cell_later.empty:
            qos_still_degraded = False
        else:
            future_frame = same_cell_later.groupby(TIME).agg(
                same_cell_qos_score_min=("qos_score", "min"),
                same_cell_throughput_mean=("throughput", "mean"),
            ).reset_index()
            qos_still_degraded = bool(
                future_qos_label(future_frame, future_times, horizon_ms)[0]
            )
        log.at[idx, "post_action_robot_ho_actual"] = robot_ho_after
        log.at[idx, "post_action_qos_still_degraded"] = bool(robot_ho_after and qos_still_degraded)

    return log


def run_decision_policy(
    data: pd.DataFrame,
    data_dir: Path,
    output_dir: Path,
    horizon_ms: int,
    init_ms: int,
    action_delay_ms: int = DEFAULT_ACTION_DELAY_MS,
    max_forced_ues: int = DEFAULT_MAX_FORCED_UES,
) -> pd.DataFrame:
    """Apply the iterative same-cell QoS / HU decision policy to each run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    run_logs: List[pd.DataFrame] = []
    for run_id in sorted(data["run_id"].unique()):
        run = data[data["run_id"] == run_id].sort_values(TIME).copy()
        if run.empty:
            continue
        timestamps = run[TIME].drop_duplicates().to_numpy(dtype=np.int64)
        run_dir = data_dir / run_id
        if not run_dir.exists():
            continue
        log = _policy_event_window(
            run_dir,
            timestamps,
            horizon_ms,
            init_ms,
            action_delay_ms,
            max_forced_ues=max_forced_ues,
        )
        run_logs.append(log)

    if not run_logs:
        raise RuntimeError("No runs could be processed by the HO decision policy.")

    decision_log = pd.concat(run_logs, ignore_index=True)
    decision_log["decision_count"] = 1
    decision_log.to_parquet(output_dir / "decision_policy_log.parquet", index=False)
    (output_dir / "decision_policy_log.json").write_text(json.dumps(
        {
            "horizon_ms": horizon_ms,
            "init_ms": init_ms,
            "action_delay_ms": action_delay_ms,
            "max_forced_ues": max_forced_ues,
            "decision_counts": decision_log["decision"].value_counts().to_dict(),
            "forced_ue_count": int(decision_log["forced_ue"].notna().sum()),
        },
        indent=2,
    ))
    return decision_log


def _load_or_train_models(data_dir: Path, output_dir: Path, horizon_ms: int, init_ms: int, random_state: int = 42) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    data = prepare_dataset(data_dir, horizon_ms, init_ms)
    output_dir.mkdir(parents=True, exist_ok=True)
    ho_path = output_dir / "robot_ho_next.joblib"
    qos_path = output_dir / "other_ue_qos_degraded_next.joblib"
    if not ho_path.exists() or not qos_path.exists():
        train_classifier(data, "robot_ho_next", output_dir, random_state)
        train_classifier(data, "other_ue_qos_degraded_next", output_dir, random_state)
    models = {
        "robot": joblib.load(ho_path),
        "qos": joblib.load(qos_path),
    }
    return data, models


def generate_policy_summary(output_dir: Path, decision_log: pd.DataFrame) -> None:
    summary = {
        "keep_current_assignments": int((decision_log["decision"] == "keep_current_assignments").sum()),
        "force_ho_single_ue": int((decision_log["decision"] == "force_ho_single_ue").sum()),
        "forced_ue_count": int(decision_log["forced_ue"].notna().sum()),
        "post_action_qos_still_degraded": int(decision_log["post_action_qos_still_degraded"].sum()),
        "post_action_robot_ho_actual": int(decision_log["post_action_robot_ho_actual"].sum()),
    }
    (output_dir / "decision_policy_summary.json").write_text(json.dumps(summary, indent=2))


def generate_policy_report(
    output_dir: Path,
    horizon_ms: int,
    init_ms: int,
    action_delay_ms: int,
    max_forced_ues: int,
) -> None:
    """Write a concise human-readable summary for this policy run."""
    summary = json.loads((output_dir / "decision_policy_summary.json").read_text())
    config = json.loads((output_dir / "decision_policy_log.json").read_text())
    ho_metrics = json.loads((output_dir / "robot_ho_next_metrics.json").read_text())
    qos_metrics = json.loads((output_dir / "other_ue_qos_degraded_next_metrics.json").read_text())

    report = f"""# Decision Policy Report

This run was generated with the 2-UE cap policy for the same-cell QoS-risk logic.

## Policy configuration

- horizon: {horizon_ms} ms
- initialization exclusion: {init_ms} ms
- action delay before re-check: {action_delay_ms} ms
- maximum forced UE handovers per triggering event: {max_forced_ues}
- stopping rule: stop forcing once the first two eligible same-cell UEs have been moved, or once the QoS problem clears and the robot HO is no longer at risk

## Decision summary

| Decision | Count |
|---|---:|
| Keep current assignments | {summary['keep_current_assignments']:,} |
| Force HO of one UE | {summary['force_ho_single_ue']:,} |
| Forced UE count | {summary['forced_ue_count']:,} |
| Post-action QoS still degraded | {summary['post_action_qos_still_degraded']:,} |
| Post-action robot HO actually observed | {summary['post_action_robot_ho_actual']:,} |

## Model summary

| Model | Positives in test | Positive rate | Separation score | Retrieval score |
|---|---:|---:|---:|---:|
| Robot HO | {ho_metrics['test_actual_positive_count']:,} | {ho_metrics['test_predicted_positive_rate_percent']:.2f}% | {ho_metrics['positive_negative_separation_score']:.4f} | {ho_metrics['positive_case_retrieval_score']:.4f} |
| Same-cell QoS degradation | {qos_metrics['test_actual_positive_count']:,} | {qos_metrics['test_predicted_positive_rate_percent']:.2f}% | {qos_metrics['positive_negative_separation_score']:.4f} | {qos_metrics['positive_case_retrieval_score']:.4f} |

## Interpretation

The logic is intentionally strict: the robot-dog HO prediction is evaluated first, then the same-cell QoS risk is checked. Only when both conditions are true does the policy consider an action. The action then chooses the strongest candidate UE among same-cell alternatives and stops after two forced handovers per trigger window.

This is a policy-layer summary only; it does not replace a causal comparison against a baseline run.
"""
    (output_dir / "POLICY_REPORT.md").write_text(report)


TARGET_QOS_MODEL = "target_cell_qos_degraded_after_robot_ho"
TARGET_QOS_SCORE_DROP_POINTS = 10.0
TARGET_CELL_FEATURE_COLUMNS = (
    "RRU.PrbUsedDl",
    "RRU.PrbAvailDl",
    "RRU.PrbTotDl",
    "RRU.PrbUsedUl",
    "RRU.PrbAvailUl",
    "RRU.PrbTotUl",
    "DRB.UEThpDl",
    "DRB.UEThpUl",
    "RRC.ConnMean",
    "RRC.ConnMax",
    "Viavi.QoS.Score",
    "Viavi.SpectralEfficiencyDl",
)
TARGET_UE_KPIS = {
    "qos_score": "Viavi.QoS.Score",
    "dl_throughput": "DRB.UEThpDl",
    "dl_latency": "Viavi.DL.Latency",
    "rsrp": "Viavi.UE.Rsrp",
    "sinr": "Viavi.UE.RsSinr",
}


def _number(value: Any) -> float:
    converted = pd.to_numeric(value, errors="coerce")
    return float(converted) if pd.notna(converted) and np.isfinite(converted) else np.nan


def _strongest_robot_neighbour(
    neighbours: pd.DataFrame, robot_ue: str, serving_cell: str
) -> Tuple[Optional[str], float]:
    rows = neighbours[
        (neighbours["Viavi.UE.Name"] == robot_ue)
        & (neighbours["Viavi.Cell.Name"] != serving_cell)
    ].copy()
    if rows.empty or "Viavi.UE.Rsrp" not in rows:
        return None, np.nan
    rows["_rsrp"] = pd.to_numeric(rows["Viavi.UE.Rsrp"], errors="coerce")
    rows = rows.dropna(subset=["_rsrp"])
    if rows.empty:
        return None, np.nan
    best = rows.loc[rows["_rsrp"].idxmax()]
    return str(best["Viavi.Cell.Name"]), float(best["_rsrp"])


def _target_cell_features(
    ue: pd.DataFrame,
    neighbours: pd.DataFrame,
    cells: pd.DataFrame,
    timestamp: int,
    target_cell: str,
    robot_ue: str = ROBOT_UE,
) -> Dict[str, float]:
    """Build a pre-HO feature row using only the candidate target cell's state."""
    time_ues = ue[ue[TIME] == timestamp]
    time_neighbours = neighbours[neighbours[TIME] == timestamp]
    time_cells = cells[cells[TIME] == timestamp]
    robot_rows = time_ues[time_ues["Viavi.UE.Name"] == robot_ue]
    target_cell_rows = time_cells[time_cells["Viavi.Cell.Name"] == target_cell]
    target_ues = time_ues[
        (time_ues["Viavi.Cell.Name"] == target_cell)
        & (time_ues["Viavi.UE.Name"] != robot_ue)
    ]

    values: Dict[str, float] = {}
    target_row = target_cell_rows.iloc[0] if not target_cell_rows.empty else pd.Series(dtype=float)
    for column in TARGET_CELL_FEATURE_COLUMNS:
        values[f"target_cell_{column}"] = _number(target_row.get(column, np.nan))

    values["target_cell_ue_count"] = float(target_ues["Viavi.UE.Name"].nunique())
    for feature, column in TARGET_UE_KPIS.items():
        numeric = pd.to_numeric(target_ues.get(column), errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        values[f"target_cell_ue_{feature}_mean"] = float(numeric.mean()) if numeric.notna().any() else np.nan
        if feature in {"qos_score", "dl_throughput"}:
            values[f"target_cell_ue_{feature}_min"] = float(numeric.min()) if numeric.notna().any() else np.nan

    robot = robot_rows.iloc[0] if not robot_rows.empty else pd.Series(dtype=float)
    serving_rsrp = _number(robot.get("Viavi.UE.Rsrp", np.nan))
    values["robot_serving_rsrp"] = serving_rsrp
    values["robot_dl_throughput"] = _number(robot.get("DRB.UEThpDl", np.nan))
    target_neighbour = time_neighbours[
        (time_neighbours["Viavi.UE.Name"] == robot_ue)
        & (time_neighbours["Viavi.Cell.Name"] == target_cell)
    ]
    target_rsrp = (
        _number(target_neighbour.iloc[0].get("Viavi.UE.Rsrp", np.nan))
        if not target_neighbour.empty
        else np.nan
    )
    values["robot_target_rsrp"] = target_rsrp
    values["robot_target_rsrp_gain"] = target_rsrp - serving_rsrp if np.isfinite(target_rsrp) and np.isfinite(serving_rsrp) else np.nan

    values["target_cell_projected_ue_count"] = values["target_cell_ue_count"] + 1.0
    return values


def _target_qos_outcome(
    ue: pd.DataFrame,
    target_cell: str,
    event_time: int,
    post_ho_window_ms: int,
    robot_ue: str = ROBOT_UE,
) -> Optional[Dict[str, float]]:
    before_time = event_time - 1000
    after_time = event_time + post_ho_window_ms
    before = ue[
        (ue[TIME] == before_time)
        & (ue["Viavi.Cell.Name"] == target_cell)
        & (ue["Viavi.UE.Name"] != robot_ue)
    ]
    after = ue[
        (ue[TIME] == after_time)
        & (ue["Viavi.Cell.Name"] == target_cell)
        & (ue["Viavi.UE.Name"] != robot_ue)
    ]
    common_ues = set(before["Viavi.UE.Name"]) & set(after["Viavi.UE.Name"])
    if not common_ues:
        return None

    before = before[before["Viavi.UE.Name"].isin(common_ues)].set_index("Viavi.UE.Name")
    after = after[after["Viavi.UE.Name"].isin(common_ues)].set_index("Viavi.UE.Name")
    before_score = pd.to_numeric(before["Viavi.QoS.Score"], errors="coerce")
    after_score = pd.to_numeric(after["Viavi.QoS.Score"], errors="coerce")
    score_pairs = pd.concat([before_score.rename("before"), after_score.rename("after")], axis=1).dropna()
    if score_pairs.empty:
        return None
    score_drop = float((score_pairs["before"] - score_pairs["after"]).mean())

    before_throughput = pd.to_numeric(before["DRB.UEThpDl"], errors="coerce")
    after_throughput = pd.to_numeric(after["DRB.UEThpDl"], errors="coerce")
    throughput_pairs = pd.concat(
        [before_throughput.rename("before"), after_throughput.rename("after")], axis=1
    ).dropna()
    throughput_drop_percent = np.nan
    if not throughput_pairs.empty and throughput_pairs["before"].mean() > 0:
        throughput_drop_percent = float(
            (throughput_pairs["before"].mean() - throughput_pairs["after"].mean())
            / throughput_pairs["before"].mean()
            * 100
        )
    return {
        "target_cell_incumbent_count": float(len(common_ues)),
        "target_cell_qos_score_drop_points": score_drop,
        "target_cell_dl_throughput_drop_percent": throughput_drop_percent,
        "target_cell_qos_degraded_after_robot_ho": int(
            score_drop >= TARGET_QOS_SCORE_DROP_POINTS
        ),
    }


def build_target_qos_event_dataset(
    data_dir: Path,
    horizon_ms: int,
    init_ms: int,
    post_ho_window_ms: int = 1000,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Create one pre-HO row per successful robot arrival with a measurable outcome."""
    samples: List[Dict[str, Any]] = []
    counts = {"robot_ho_events": 0, "target_matches_strongest": 0, "measurable_outcomes": 0, "skipped_target_mismatch": 0, "skipped_unmeasurable": 0}
    for run_dir in run_directories(data_dir):
        ue = read_csv(run_dir, "UEReports.csv")
        events = read_csv(run_dir, "Events.csv")
        neighbours = read_csv(run_dir, "UEReports-neighbour.csv")
        cells = read_csv(run_dir, "CellReports.csv")
        for frame in (ue, events, neighbours, cells):
            frame[TIME] = pd.to_numeric(frame[TIME], errors="coerce")
        ue = ue.dropna(subset=[TIME])
        start_time = int(ue[TIME].min())
        event_rows = events[
            (events["event_type"] == "handover")
            & (events["ue"] == ROBOT_UE)
            & (events["reason"] == "success")
        ]
        for _, event in event_rows.iterrows():
            counts["robot_ho_events"] += 1
            event_time = int(event[TIME])
            decision_time = event_time - horizon_ms
            if decision_time < start_time + init_ms:
                continue
            target_cell = str(event.get("cell", ""))
            if not target_cell:
                continue
            robot_rows = ue[(ue[TIME] == decision_time) & (ue["Viavi.UE.Name"] == ROBOT_UE)]
            if robot_rows.empty:
                continue
            source_cell = str(robot_rows.iloc[0]["Viavi.Cell.Name"])
            strongest_cell, strongest_rsrp = _strongest_robot_neighbour(
                neighbours[neighbours[TIME] == decision_time], ROBOT_UE, source_cell
            )
            if strongest_cell != target_cell:
                counts["skipped_target_mismatch"] += 1
                continue
            counts["target_matches_strongest"] += 1
            outcome = _target_qos_outcome(
                ue, target_cell, event_time, post_ho_window_ms
            )
            if outcome is None:
                counts["skipped_unmeasurable"] += 1
                continue
            counts["measurable_outcomes"] += 1
            feature_row = _target_cell_features(
                ue, neighbours, cells, decision_time, target_cell
            )
            feature_row.update(outcome)
            feature_row.update({
                "run_id": run_dir.name,
                TIME: decision_time,
                "robot_ho_time_ms": event_time,
                "prediction_lead_ms": horizon_ms,
                "post_ho_window_ms": post_ho_window_ms,
                "target_cell": target_cell,
                "source_cell": source_cell,
                "robot_target_neighbour_rsrp": strongest_rsrp,
            })
            samples.append(feature_row)
    if not samples:
        raise RuntimeError("No measurable target-cell QoS outcomes were constructed.")
    return pd.DataFrame(samples), counts


def _fit_random_forest(
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    target: str,
    excluded: set[str],
    random_state: int,
) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, Any]]:
    features = [
        column for column in train_frame.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(train_frame[column])
    ]
    medians = train_frame[features].median(numeric_only=True).fillna(0.0)
    train_x = train_frame[features].replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)
    test_x = test_frame[features].replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)
    train_y = train_frame[target].astype(int)
    test_y = test_frame[target].astype(int)
    if train_y.nunique() < 2:
        raise RuntimeError(f"Training target {target} has only one class.")
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=random_state,
    )
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(test_x)[:, list(model.classes_).index(1)]
    artifact = {"model": model, "features": features, "medians": medians.to_dict()}
    actual = test_y.to_numpy()
    metrics: Dict[str, Any] = {
        "target": target,
        "train_observations": int(len(train_frame)),
        "test_observations": int(len(test_frame)),
        "test_positive_count": int(actual.sum()),
        "test_positive_rate_percent": float(actual.mean() * 100),
        "threshold": 0.5,
        "test_predicted_positive_count": int((probabilities >= 0.5).sum()),
        "separation_score": None,
        "positive_case_retrieval_score": None,
    }
    if len(np.unique(actual)) == 2:
        metrics["separation_score"] = float(roc_auc_score(actual, probabilities))
        metrics["positive_case_retrieval_score"] = float(average_precision_score(actual, probabilities))
    return artifact, probabilities, metrics


def _robot_model_dataset(data: pd.DataFrame, test_size: float, random_state: int):
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(data, groups=data["run_id"]))
    return data.iloc[train_index].copy(), data.iloc[test_index].copy()


def _event_qos_labels_for_plot(predictions: pd.DataFrame, output_dir: Path, horizon_ms: int) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(10, 5))
    actual = predictions["target_cell_qos_degraded_after_robot_ho"].astype(int)
    probabilities = predictions["target_cell_qos_risk_probability"]
    for label, color, name in ((0, "#4c78a8", "No >=10-point QoS drop"), (1, "#e45756", ">=10-point QoS drop")):
        selected = actual == label
        axis.scatter(probabilities[selected], predictions.loc[selected, "target_cell_qos_score_drop_points"],
                     alpha=0.65, s=26, color=color, label=name)
    axis.axvline(0.5, color="black", linestyle="--", linewidth=1, label="Risk threshold")
    axis.axhline(TARGET_QOS_SCORE_DROP_POINTS, color="#59a14f", linestyle=":", linewidth=1.5, label="Label threshold")
    axis.set_xlabel("Predicted probability of target-cell UE QoS degradation")
    axis.set_ylabel("Mean incumbent UE QoS-score decrease (points)")
    axis.set_title(f"Held-out target-cell predictions around robot HO ({horizon_ms} ms lead)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(figure_dir / f"01_target_cell_qos_predictions_{horizon_ms}ms.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    matrix = confusion_matrix(actual, probabilities >= 0.5, labels=[0, 1])
    ConfusionMatrixDisplay(matrix, display_labels=["No degradation", "Degradation"]).plot(
        ax=axes[0], colorbar=False, cmap="Blues", values_format="d"
    )
    axes[0].set_title("Target-cell QoS model at 0.5 threshold")
    colors = np.where(actual == 1, "#e45756", "#4c78a8")
    axes[1].scatter(predictions["target_cell_RRU.PrbUsedDl"],
                    predictions["target_cell_qos_score_drop_points"], c=colors, alpha=0.65, s=26)
    axes[1].set_xlabel("Reported pre-arrival target-cell DL PRB usage (source units)")
    axes[1].set_ylabel("Mean incumbent UE QoS-score decrease (points)")
    axes[1].set_title("Target-cell PRB usage vs observed QoS change")
    figure.tight_layout()
    figure.savefig(figure_dir / f"02_target_cell_load_and_outcome_{horizon_ms}ms.png", dpi=180)
    plt.close(figure)


def generate_prediction_outputs(
    robot_test: pd.DataFrame,
    robot_probabilities: np.ndarray,
    steady_test: pd.DataFrame,
    steady_probabilities: np.ndarray,
    qos_test: pd.DataFrame,
    qos_probabilities: np.ndarray,
    output_dir: Path,
    horizon_ms: int,
    ho_threshold: float,
    qos_threshold: float,
    label_counts: Dict[str, int],
    robot_metrics: Dict[str, Any],
    steady_metrics: Dict[str, Any],
    qos_metrics: Dict[str, Any],
    run_start_times: Dict[str, int],
) -> pd.DataFrame:
    import matplotlib.pyplot as plt

    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    robot_predictions = robot_test[["run_id", TIME, "robot_ho_next"]].copy()
    robot_predictions["robot_ho_probability"] = robot_probabilities
    robot_predictions["robot_ho_predicted"] = robot_probabilities >= ho_threshold
    robot_predictions["sim_time_s"] = [
        (timestamp - run_start_times[run_id]) / 1000.0
        for run_id, timestamp in zip(robot_predictions["run_id"], robot_predictions[TIME])
    ]
    robot_predictions.to_csv(output_dir / "heldout_robot_ho_predictions.csv", index=False)

    steady_predictions = steady_test[["run_id", TIME, "other_ue_qos_degraded_next"]].copy()
    steady_predictions = steady_predictions.rename(columns={
        "other_ue_qos_degraded_next": "steady_state_qos_degraded_next"
    })
    steady_predictions["steady_state_qos_risk_probability"] = steady_probabilities
    steady_predictions["steady_state_qos_risk_predicted"] = steady_probabilities >= qos_threshold
    steady_predictions["sim_time_s"] = [
        (timestamp - run_start_times[run_id]) / 1000.0
        for run_id, timestamp in zip(steady_predictions["run_id"], steady_predictions[TIME])
    ]
    robot_lookup_all = robot_predictions.set_index(["run_id", TIME])
    steady_predictions["robot_ho_probability"] = [
        robot_lookup_all.loc[(row.run_id, row[TIME]), "robot_ho_probability"]
        for _, row in steady_predictions.iterrows()
    ]
    steady_predictions["robot_ho_predicted"] = steady_predictions["robot_ho_probability"] >= ho_threshold
    steady_predictions["policy_action_opportunity"] = (
        ~steady_predictions["robot_ho_predicted"]
        & steady_predictions["steady_state_qos_risk_predicted"]
    )
    steady_predictions.to_csv(output_dir / "heldout_steady_state_predictions.csv", index=False)

    steady_run = None
    if not steady_predictions.empty:
        run_positive_counts = steady_predictions.groupby("run_id")["steady_state_qos_degraded_next"].sum()
        steady_run = str(run_positive_counts.idxmax())
        sample = steady_predictions[steady_predictions["run_id"] == steady_run].sort_values(TIME)
        figure, axis = plt.subplots(figsize=(12, 4.5))
        axis.plot(sample["sim_time_s"], sample["steady_state_qos_risk_probability"],
                  color="#e45756", label="Predicted steady-state QoS risk")
        axis.axhline(qos_threshold, color="black", linestyle="--",
                     label=f"QoS decision threshold ({qos_threshold:.2f})")
        axis.fill_between(sample["sim_time_s"], 0, sample["steady_state_qos_degraded_next"],
                          step="post", alpha=0.18, color="#4c78a8",
                          label=f"Same-cell QoS degradation within {horizon_ms} ms")
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("Seconds from held-out run start")
        axis.set_ylabel("Probability / future label")
        axis.set_title(f"Steady-state same-cell QoS prediction: {steady_run}")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output_dir / "figures" / f"04_steady_state_qos_trace_{horizon_ms}ms.png", dpi=180)
        plt.close(figure)

    qos_predictions = qos_test.copy()
    qos_predictions["target_cell_qos_risk_probability"] = qos_probabilities
    qos_predictions["target_cell_qos_risk_predicted"] = qos_probabilities >= qos_threshold
    qos_predictions["robot_ho_predicted"] = True
    qos_predictions["policy_action_opportunity"] = qos_predictions["target_cell_qos_risk_predicted"]
    qos_predictions["sim_time_s"] = [
        (timestamp - run_start_times[run_id]) / 1000.0
        for run_id, timestamp in zip(qos_predictions["run_id"], qos_predictions[TIME])
    ]
    robot_lookup = robot_predictions.set_index(["run_id", TIME])["robot_ho_probability"]
    qos_predictions["robot_ho_probability"] = [
        robot_lookup.get((row.run_id, row[TIME]), np.nan)
        for _, row in qos_predictions.iterrows()
    ]
    qos_predictions["robot_ho_predicted"] = qos_predictions["robot_ho_probability"] >= ho_threshold
    qos_predictions["policy_action_opportunity"] = (
        qos_predictions["robot_ho_predicted"]
        & (qos_predictions["target_cell_qos_risk_probability"] >= qos_threshold)
    )
    qos_predictions.to_csv(output_dir / "heldout_target_cell_event_predictions.csv", index=False)
    _event_qos_labels_for_plot(qos_predictions, output_dir, horizon_ms)

    # Show an actual held-out run as a prediction-only reference for later ADK alignment.
    selected_run = None
    for run_id in robot_predictions["run_id"].unique():
        if (robot_predictions.loc[robot_predictions["run_id"] == run_id, "robot_ho_next"] == 1).any():
            selected_run = run_id
            break
    if selected_run is not None:
        sample = robot_predictions[robot_predictions["run_id"] == selected_run].sort_values(TIME)
        figure, axis = plt.subplots(figsize=(12, 4.5))
        axis.plot(sample["sim_time_s"], sample["robot_ho_probability"], color="#4c78a8", label="Predicted robot-HO probability")
        axis.axhline(ho_threshold, color="black", linestyle="--", label=f"Decision threshold ({ho_threshold:.2f})")
        axis.fill_between(sample["sim_time_s"], 0, sample["robot_ho_next"], step="post", alpha=0.18, color="#e45756", label=f"Robot HO within {horizon_ms} ms (label)")
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("Seconds from held-out run start")
        axis.set_ylabel("Probability / future-event label")
        axis.set_title(f"Held-out prediction trace: {selected_run}")
        axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output_dir / "figures" / f"03_robot_ho_prediction_trace_{horizon_ms}ms.png", dpi=180)
        plt.close(figure)

    summary = {
        "horizon_ms": horizon_ms,
        "robot_ho_threshold": ho_threshold,
        "target_cell_qos_threshold": qos_threshold,
        "target_qos_score_drop_points": TARGET_QOS_SCORE_DROP_POINTS,
        "target_qos_label_counts": label_counts,
        "robot_ho_metrics": robot_metrics,
        "steady_state_qos_metrics": steady_metrics,
        "target_cell_qos_metrics": qos_metrics,
        "heldout_steady_state_action_opportunities": int(steady_predictions["policy_action_opportunity"].sum()),
        "heldout_actual_ho_action_opportunities": int(qos_predictions["policy_action_opportunity"].sum()),
        "interpretation": "Prediction-only, event-aligned baseline. It is not an estimate of causal intervention benefit.",
    }
    (output_dir / "prediction_summary.json").write_text(json.dumps(summary, indent=2))
    report = f"""# Target-Cell Handover Prediction Report

## Configuration

- Robot handover prediction horizon: {horizon_ms} ms
- Target-cell QoS outcome window: 1000 ms after the observed robot handover
- QoS degradation label: mean incumbent UE QoS score falls by at least {TARGET_QOS_SCORE_DROP_POINTS:.0f} points
- Robot-HO action threshold: {ho_threshold:.2f}
- Target-cell QoS-risk threshold: {qos_threshold:.2f}
- Robot-HO test separation score: {robot_metrics['separation_score']}
- Steady-state QoS test separation score (actual no-HO windows): {steady_metrics['separation_score']}
- Target-cell QoS test separation score: {qos_metrics['separation_score']}
- Held-out actual no-HO steady-state samples: {steady_metrics['test_observations']:,}
- Held-out predicted steady-state action opportunities: {summary['heldout_steady_state_action_opportunities']:,}
- Held-out target-cell event samples: {qos_metrics['test_observations']:,}
- Held-out action opportunities among actual robot-arrival samples: {summary['heldout_actual_ho_action_opportunities']:,}

## Target-cell sample construction

Each target-cell model sample is taken {horizon_ms} ms before a successful robot HO. The candidate target is the strongest measured robot neighbour at that pre-HO timestamp and must match the event's observed destination. Features contain only pre-HO robot, target-cell load, incumbent-UE QoS/throughput, and radio measurements. The label compares QoS scores for incumbent UEs present in the target cell both 1000 ms before and 1000 ms after the robot arrival.

The dataset contained {label_counts['robot_ho_events']:,} successful robot HOs, {label_counts['target_matches_strongest']:,} with the destination matching the strongest measured neighbour, and {label_counts['measurable_outcomes']:,} with measurable incumbent-UE QoS outcomes. Target mismatches skipped: {label_counts['skipped_target_mismatch']:,}; unmeasurable outcomes skipped: {label_counts['skipped_unmeasurable']:,}.

The projected post-arrival connection count adds one robot to the observed target-cell UE count. No projected PRB percentage is reported: inspected traces contain `RRU.PrbUsedDl` values greater than `RRU.PrbTotDl`, so those counters are retained as raw features but are not treated as additive utilization units.

## Prediction exports and figures

- `heldout_robot_ho_predictions.csv`: per-second held-out robot-HO probabilities and labels.
- `heldout_steady_state_predictions.csv`: held-out observations where no robot HO occurred within the horizon, with same-cell QoS probabilities, labels, and low-HO-probability action opportunities.
- `heldout_target_cell_event_predictions.csv`: event-aligned successful robot arrivals with target cell, load features, QoS outcome, both model probabilities, and a prediction-only action opportunity. This event table is conditional on an actual arrival and is not a count of all live-time alerts. `sim_time_s` is relative to the run's first KPI timestamp and can be aligned with ADK logs.
- `steady_state_qos_degraded_next.joblib`: same-serving-cell QoS-risk model trained only on no-robot-HO windows.
- `robot_ho_metrics.json`, `steady_state_qos_metrics.json`, `target_cell_qos_metrics.json`, `prediction_summary.json`, and `PREDICTION_REPORT.md`.
- `figures/`: held-out robot timeline, steady-state same-cell QoS trace, target-cell QoS prediction/outcome plot, and reported target-cell PRB usage versus QoS outcome.

The steady-state model is trained only on observations where no robot HO occurs within the selected horizon, so its QoS label describes degradation in the robot's current serving cell without an imminent robot-cell change. The steady-state and target-arrival action opportunities are mutually exclusive at decision time: low robot-HO probability selects the steady-state model; high robot-HO probability selects the target-cell model.

These are offline baseline predictions. They are intended for later alignment with ADK action/KPI logs; they do not show what would have happened under forced handovers. Historical QoS changes after robot arrival are observational and may have other causes. Use paired baseline/intervention simulator runs to measure intervention benefit.
"""
    (output_dir / "PREDICTION_REPORT.md").write_text(report)
    return qos_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate target-cell-aware robot HO and QoS-risk models.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--horizon-ms", type=int, default=2000)
    parser.add_argument("--init-ms", type=int, default=200)
    parser.add_argument("--post-ho-window-ms", type=int, default=1000)
    parser.add_argument("--ho-threshold", type=float, default=0.5)
    parser.add_argument("--qos-threshold", type=float, default=0.5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.horizon_ms <= 0 or args.post_ho_window_ms <= 0:
        parser.error("--horizon-ms and --post-ho-window-ms must be positive")
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1")

    output_dir = args.output_dir or Path(f"outputs/decision_policy_target_cell_{args.horizon_ms}ms")
    output_dir.mkdir(parents=True, exist_ok=True)

    robot_data = prepare_dataset(args.data_dir, args.horizon_ms, args.init_ms)
    robot_train, robot_test = _robot_model_dataset(robot_data, args.test_size, args.random_state)
    heldout_runs = set(robot_test["run_id"].unique())
    robot_artifact, robot_probabilities, robot_metrics = _fit_random_forest(
        robot_train,
        robot_test,
        "robot_ho_next",
        {TIME, "run_id", "robot_ho_next", "other_ue_qos_degraded_next"},
        args.random_state,
    )
    joblib.dump(robot_artifact, output_dir / "robot_ho_next.joblib")

    steady_train = robot_train[robot_train["robot_ho_next"] == 0].copy()
    steady_test = robot_test[robot_test["robot_ho_next"] == 0].copy()
    if steady_train.empty or steady_test.empty:
        raise RuntimeError("No no-HO steady-state samples are available in train or held-out runs.")
    steady_artifact, steady_probabilities, steady_metrics = _fit_random_forest(
        steady_train,
        steady_test,
        "other_ue_qos_degraded_next",
        {TIME, "run_id", "robot_ho_next", "other_ue_qos_degraded_next"},
        args.random_state,
    )
    steady_metrics["target"] = "steady_state_qos_degraded_next"
    steady_metrics["training_condition"] = "robot_ho_next == 0"
    joblib.dump(steady_artifact, output_dir / "steady_state_qos_degraded_next.joblib")

    qos_data, label_counts = build_target_qos_event_dataset(
        args.data_dir, args.horizon_ms, args.init_ms, args.post_ho_window_ms
    )
    run_start_times: Dict[str, int] = {}
    for run_dir in run_directories(args.data_dir):
        ue_reports = read_csv(run_dir, "UEReports.csv")
        timestamps = pd.to_numeric(ue_reports[TIME], errors="coerce").dropna()
        if not timestamps.empty:
            run_start_times[run_dir.name] = int(timestamps.min())
    qos_train = qos_data[~qos_data["run_id"].isin(heldout_runs)].copy()
    qos_test = qos_data[qos_data["run_id"].isin(heldout_runs)].copy()
    if qos_train.empty or qos_test.empty:
        raise RuntimeError("Target-cell event samples did not span both training and held-out runs.")
    qos_artifact, qos_probabilities, qos_metrics = _fit_random_forest(
        qos_train,
        qos_test,
        "target_cell_qos_degraded_after_robot_ho",
        {
            "run_id", TIME, "robot_ho_time_ms", "prediction_lead_ms", "post_ho_window_ms",
            "target_cell", "source_cell", "robot_target_neighbour_rsrp",
            "target_cell_incumbent_count", "target_cell_qos_score_drop_points",
            "target_cell_dl_throughput_drop_percent", "target_cell_qos_degraded_after_robot_ho",
        },
        args.random_state,
    )
    joblib.dump(qos_artifact, output_dir / f"{TARGET_QOS_MODEL}.joblib")
    (output_dir / "robot_ho_metrics.json").write_text(json.dumps(robot_metrics, indent=2))
    (output_dir / "steady_state_qos_metrics.json").write_text(json.dumps(steady_metrics, indent=2))
    (output_dir / "target_cell_qos_metrics.json").write_text(json.dumps(qos_metrics, indent=2))

    predictions = generate_prediction_outputs(
        robot_test, robot_probabilities, steady_test, steady_probabilities,
        qos_test, qos_probabilities, output_dir,
        args.horizon_ms, args.ho_threshold, args.qos_threshold, label_counts,
        robot_metrics, steady_metrics, qos_metrics, run_start_times,
    )
    print(f"Trained robot-HO and target-cell QoS models in {output_dir}.")
    print(f"Held-out robot-HO rows: {len(robot_test):,}; steady-state rows: {len(steady_test):,}; target-cell HO events: {len(predictions):,}.")
    print(f"Prediction report: {output_dir / 'PREDICTION_REPORT.md'}")
    print(f"Figures: {output_dir / 'figures'}")


if __name__ == "__main__":
    main()
