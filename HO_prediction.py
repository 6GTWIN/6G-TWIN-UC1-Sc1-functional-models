#!/usr/bin/env python3
"""Train and evaluate a location-independent handover decision pipeline.

The pipeline uses observations at time t to predict a robot-dog handover in
(t, t + horizon_ms] and degradation of non-robot UE QoS in the same future
window. Runs, rather than rows, are used for the train/test split.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
	ConfusionMatrixDisplay,
	average_precision_score,
	classification_report,
	confusion_matrix,
	precision_recall_curve,
	roc_auc_score,
	roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit


ROBOT_UE = "Robodog-1"
TIME = "time (ms)"
LOCATION_TOKENS = ("geo.", ".geo", "servingdistance", ",x", ",y", ",z")
DEFAULT_HORIZON_MS = 3000
DEFAULT_INIT_MS = 2000
QOS_SCORE_LIMIT = 5.0
QOS_DROP_FRACTION = 0.20
ROBOT_GUARANTEED_BITRATE_MBPS = 20.0
ROBOT_SIMULATION_TARGET_MBPS = 40.0


def decompress_csv_files(data_dir: Path, overwrite: bool = False) -> int:
	"""Expand all CSV gzip files next to their source files."""
	count = 0
	for source in sorted(data_dir.rglob("*.csv.gz")):
		target = source.with_suffix("")
		if target.exists() and not overwrite:
			continue
		with gzip.open(source, "rb") as input_file, target.open("wb") as output_file:
			shutil.copyfileobj(input_file, output_file)
		count += 1
	return count


def run_directories(data_dir: Path) -> Iterable[Path]:
	return sorted(path for path in data_dir.glob("run_*") if path.is_dir())


def read_csv(run_dir: Path, name: str) -> pd.DataFrame:
	path = run_dir / name
	if not path.exists():
		compressed = run_dir / f"{name}.gz"
		if compressed.exists():
			return pd.read_csv(compressed, compression="gzip", low_memory=False)
		raise FileNotFoundError(path)
	return pd.read_csv(path, low_memory=False)


def numeric_columns(frame: pd.DataFrame, excluded: Sequence[str] = ()) -> List[str]:
	columns = []
	for column in frame.select_dtypes(include=[np.number]).columns:
		normalized = re.sub(r"[^a-z0-9]", "", column.lower())
		if column in excluded or any(token.replace(".", "") in normalized for token in ("geox", "geoy", "geoz")):
			continue
		columns.append(column)
	return columns


def without_location_columns(frame: pd.DataFrame) -> pd.DataFrame:
	keep = []
	for column in frame.columns:
		normalized = column.lower().replace(" ", "")
		if any(token in normalized for token in LOCATION_TOKENS):
			continue
		keep.append(column)
	return frame[keep]


def aggregate_numeric(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
	if frame.empty:
		return pd.DataFrame(columns=[TIME])
	frame = without_location_columns(frame.copy())
	columns = numeric_columns(frame, excluded=(TIME,))
	if not columns:
		return frame[[TIME]].drop_duplicates()
	result = frame.groupby(TIME)[columns].agg(["mean", "min", "max"]).reset_index()
	result.columns = [TIME] + [f"{prefix}_{column}_{stat}" for column, stat in result.columns[1:]]
	return result


def event_times(events: pd.DataFrame) -> np.ndarray:
	selected = events[
		(events.get("event_type", "") == "handover")
		& (events.get("ue", "") == ROBOT_UE)
	]
	return pd.to_numeric(selected[TIME], errors="coerce").dropna().to_numpy(dtype=np.int64)


def future_event_label(times: np.ndarray, event_timestamps: np.ndarray, horizon_ms: int) -> np.ndarray:
	if len(event_timestamps) == 0:
		return np.zeros(len(times), dtype=np.int8)
	positions = np.searchsorted(event_timestamps, times, side="right")
	valid = positions < len(event_timestamps)
	labels = np.zeros(len(times), dtype=np.int8)
	labels[valid] = (event_timestamps[positions[valid]] <= times[valid] + horizon_ms).astype(np.int8)
	return labels


def future_qos_label(
	other_qos: pd.DataFrame, times: np.ndarray, horizon_ms: int
) -> np.ndarray:
	"""Label a future QoS problem using only non-robot UE observations.

	A positive means that within the horizon at least one non-robot UE reaches
	the configured low QoS score or its aggregate throughput drops by 20%.
	"""
	if other_qos.empty:
		return np.zeros(len(times), dtype=np.int8)
	indexed = other_qos.set_index(TIME).sort_index()
	current = indexed.reindex(times).ffill().bfill()
	future_min_score = np.array([
		indexed.loc[(indexed.index > t) & (indexed.index <= t + horizon_ms), "same_cell_qos_score_min"].min()
		for t in times
	])
	future_mean_throughput = np.array([
		indexed.loc[(indexed.index > t) & (indexed.index <= t + horizon_ms), "same_cell_throughput_mean"].mean()
		for t in times
	])
	current_throughput = current["same_cell_throughput_mean"].to_numpy(dtype=float)
	throughput_drop = future_mean_throughput < current_throughput * (1.0 - QOS_DROP_FRACTION)
	score_drop = future_min_score <= QOS_SCORE_LIMIT
	return (np.nan_to_num(score_drop, nan=False) | np.nan_to_num(throughput_drop, nan=False)).astype(np.int8)


def build_run_frame(run_dir: Path, horizon_ms: int, init_ms: int) -> pd.DataFrame:
	ue = read_csv(run_dir, "UEReports.csv")
	events = read_csv(run_dir, "Events.csv")
	neighbour = read_csv(run_dir, "UEReports-neighbour.csv")
	cell = read_csv(run_dir, "CellReports.csv")

	ue[TIME] = pd.to_numeric(ue[TIME], errors="coerce")
	ue = ue.dropna(subset=[TIME])
	start_time = ue[TIME].min()
	robot = ue[ue["Viavi.UE.Name"] == ROBOT_UE].copy()
	robot = robot[robot[TIME] >= start_time + init_ms]
	if robot.empty:
		return pd.DataFrame()
	robot_cell_by_time = robot.drop_duplicates(subset=[TIME]).set_index(TIME)["Viavi.Cell.Name"]

	robot = without_location_columns(robot)
	robot = robot.drop(columns=["Viavi.UE.Name", "Viavi.UE.id"], errors="ignore")
	robot = robot.drop_duplicates(subset=[TIME]).set_index(TIME)
	robot.columns = [f"robot_{column}" for column in robot.columns]

	neighbour[TIME] = pd.to_numeric(neighbour[TIME], errors="coerce")
	neighbour = neighbour[neighbour.get("Viavi.UE.Name", "") == ROBOT_UE]
	neighbour_features = aggregate_numeric(neighbour, "neighbour").set_index(TIME)
	neighbour_features["neighbour_count"] = neighbour.groupby(TIME).size()

	cell[TIME] = pd.to_numeric(cell[TIME], errors="coerce")
	cell_features = aggregate_numeric(cell, "cell").set_index(TIME)

	other = ue[ue["Viavi.UE.Name"] != ROBOT_UE].copy()
	other["robot_cell_at_time"] = other[TIME].map(robot_cell_by_time)
	other = other[other["Viavi.Cell.Name"] == other["robot_cell_at_time"]].copy()
	other["qos_score"] = pd.to_numeric(other.get("Viavi.QoS.Score"), errors="coerce")
	other["throughput"] = pd.to_numeric(other.get("DRB.UEThpDl"), errors="coerce")
	other_qos = other.groupby(TIME).agg(
		same_cell_qos_score_mean=("qos_score", "mean"),
		same_cell_qos_score_min=("qos_score", "min"),
		same_cell_throughput_mean=("throughput", "mean"),
		same_cell_ue_count=("Viavi.UE.Name", "nunique"),
	)

	result = robot.join(neighbour_features, how="left").join(cell_features, how="left").join(other_qos, how="left")
	result = result.reset_index().sort_values(TIME)
	result["run_id"] = run_dir.name
	timestamps = result[TIME].to_numpy(dtype=np.int64)
	result["robot_ho_next"] = future_event_label(timestamps, event_times(events), horizon_ms)
	result["other_ue_qos_degraded_next"] = future_qos_label(other_qos.reset_index(), timestamps, horizon_ms)
	return result


def prepare_dataset(data_dir: Path, horizon_ms: int, init_ms: int) -> pd.DataFrame:
	frames = []
	for run_dir in run_directories(data_dir):
		frame = build_run_frame(run_dir, horizon_ms, init_ms)
		if not frame.empty:
			frames.append(frame)
	if not frames:
		raise RuntimeError("No Robodog-1 observations were found after initialization filtering.")
	data = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
	return data


def train_classifier(
	data: pd.DataFrame, target: str, output_dir: Path, random_state: int
) -> Tuple[RandomForestClassifier, List[str]]:
	excluded = {TIME, "run_id", "robot_ho_next", "other_ue_qos_degraded_next", target}
	features = [column for column in data.columns if column not in excluded and pd.api.types.is_numeric_dtype(data[column])]
	x = data[features].fillna(data[features].median(numeric_only=True)).fillna(0.0)
	y = data[target].astype(int)
	if y.nunique() < 2:
		raise RuntimeError(f"Target {target} has only one class; more varied runs are needed.")
	splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
	train_index, test_index = next(splitter.split(x, y, groups=data["run_id"]))
	model = RandomForestClassifier(
		n_estimators=300,
		min_samples_leaf=5,
		class_weight="balanced_subsample",
		n_jobs=-1,
		random_state=random_state,
	)
	model.fit(x.iloc[train_index], y.iloc[train_index])
	probabilities = model.predict_proba(x.iloc[test_index])[:, 1]
	predictions = (probabilities >= 0.5).astype(int)
	test_rows = data.iloc[test_index][["run_id", TIME]].copy()
	test_rows["prediction"] = predictions
	test_rows = test_rows.sort_values(["run_id", TIME])
	previous_prediction = test_rows.groupby("run_id")["prediction"].shift(fill_value=0)
	predicted_action_episodes = int(((test_rows["prediction"] == 1) & (previous_prediction == 0)).sum())
	report = classification_report(y.iloc[test_index], predictions, zero_division=0)
	metrics = {
		"target": target,
		"positive_negative_separation_score": None,
		"positive_case_retrieval_score": None,
		"test_runs": int(data.iloc[test_index]["run_id"].nunique()),
		"test_actual_positive_count": int(y.iloc[test_index].sum()),
		"test_predicted_positive_count": int(predictions.sum()),
		"test_predicted_positive_rate_percent": float(predictions.mean() * 100),
		"test_predicted_positive_episode_count": predicted_action_episodes,
	}
	if y.iloc[test_index].nunique() == 2:
		metrics["positive_negative_separation_score"] = float(roc_auc_score(y.iloc[test_index], probabilities))
		metrics["positive_case_retrieval_score"] = float(average_precision_score(y.iloc[test_index], probabilities))
	output_dir.mkdir(parents=True, exist_ok=True)
	joblib.dump({"model": model, "features": features}, output_dir / f"{target}.joblib")
	(output_dir / f"{target}_classification_report.txt").write_text(report)
	pd.Series(model.feature_importances_, index=features).sort_values(ascending=False).to_csv(output_dir / f"{target}_feature_importance.csv")
	pd.Series(metrics).to_json(output_dir / f"{target}_metrics.json", indent=2)
	return model, features


def decision_from_probabilities(
	robot_ho_probability: float,
	qos_degradation_probability: float,
	ho_threshold: float = 0.5,
	qos_threshold: float = 0.5,
) -> str:
	"""Return the operational action for one prediction timestamp.

	Other UEs are moved only when a robot HO is likely and their QoS is likely
	to degrade. Otherwise the robot HO is allowed or the current assignment is
	kept.
	"""
	if robot_ho_probability >= ho_threshold and qos_degradation_probability >= qos_threshold:
		return "force_ho_other_ues"
	if robot_ho_probability >= ho_threshold:
		return "allow_robot_ho"
	return "keep_current_assignments"


TABLE4_KPIS = (
	("KPI_UC_1.1.1", "Video streaming", "Uplink bitrate", ">= 25 Mbps"),
	("KPI_UC_1.1.2", "Robot-operator latency", "Two-way end-to-end latency", "< 100 ms"),
	("KPI_UC_1.1.3", "Control latency", "Operator-to-robot one-way latency", "< 20 ms"),
	("KPI_UC_1.1.4", "Control-command RTT", "Control-command round-trip time", "<= 40 ms"),
	("KPI_UC_1.1.5", "Video latency", "Camera-to-display latency", "<= 50-80 ms"),
	("KPI_UC_1.1.6", "RTT jitter", "RTT variation during steady state and HO", "<= alpha * control period"),
	("KPI_UC_1.1.7", "Seamless RU1-RU2 handover", "HO interruption time", "<= 10 ms strict; <= 50 ms relaxed"),
	("KPI_UC_1.1.8", "Packet loss during HO", "Packet loss during HO window", "<= 1% video loss"),
	("KPI_UC_1.1.9", "Robot uplink reliability", "Robot-to-operator delivery reliability", "> 99.99%"),
	("KPI_UC_1.1.10", "Control reliability", "Control-command delivery reliability", "> 99.999%"),
	("KPI_UC_1.1.11", "Service availability", "Service availability over the experiment", "> 99% UL; > 99.999% DL"),
	("KPI_UC_1.1.12", "Predictive wake-up", "Wake-up lead time before predicted HO", "wake + config + safety margin"),
	("KPI_UC_1.1.13", "HO prediction", "Prediction accuracy and timing error", "95-98% accuracy"),
	("KPI_UC_1.1.14", "Pre-provisioning", "Bearer, routing, and security readiness", "Ready before robot arrival"),
	("KPI_UC_1.1.15", "Telemetry continuity under load", "Telemetry/video continuity under background load", "Stable video"),
	("KPI_UC_1.1.16", "Background traffic", "Controlled COTS UE background load", "Several loaded UEs"),
	("KPI_UC_1.1.19", "Dual-robot operation", "Concurrent robot operation with QoS", "QoS maintained"),
	("KPI_UC_1.1.20", "Remote teleoperation", "Remote operation without critical interruption", "No critical interruption"),
)


def generate_kpi_report(
	data: pd.DataFrame,
	output_dir: Path,
	horizon_ms: int,
	init_ms: int,
	random_state: int,
) -> None:
	"""Write a KPI report scoped to this exact horizon and output directory."""
	splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
	train_index, test_index = next(splitter.split(data, groups=data["run_id"]))
	metrics = {}
	test_predictions = {}
	for target in ("robot_ho_next", "other_ue_qos_degraded_next"):
		metrics[target] = json.loads((output_dir / f"{target}_metrics.json").read_text())
		artifact = joblib.load(output_dir / f"{target}.joblib")
		features = artifact["features"]
		values = data[features].fillna(data[features].median(numeric_only=True)).fillna(0.0)
		test_predictions[target] = artifact["model"].predict_proba(values.iloc[test_index])[:, 1] >= 0.5
	robot_ho_predictions = test_predictions["robot_ho_next"]
	qos_predictions = test_predictions["other_ue_qos_degraded_next"]
	force_ue_ho = robot_ho_predictions & qos_predictions
	test_actions = data.iloc[test_index][["run_id", TIME]].copy()
	test_actions["force_ue_ho"] = force_ue_ho
	test_actions = test_actions.sort_values(["run_id", TIME])
	previous_force_action = test_actions.groupby("run_id")["force_ue_ho"].shift(fill_value=False)
	force_ue_ho_episode_count = int(((test_actions["force_ue_ho"]) & (~previous_force_action)).sum())
	(output_dir / "policy_action_metrics.json").write_text(json.dumps({
		"test_qos_risk_action_timestamp_count": int(qos_predictions.sum()),
		"test_qos_risk_action_episode_count": metrics["other_ue_qos_degraded_next"]["test_predicted_positive_episode_count"],
		"test_force_other_ue_ho_timestamp_count": int(force_ue_ho.sum()),
		"test_force_other_ue_ho_episode_count": force_ue_ho_episode_count,
	}, indent=2))
	policy_metrics = json.loads((output_dir / "policy_action_metrics.json").read_text())
	robot_throughput = pd.to_numeric(data.get("robot_DRB.UEThpDl"), errors="coerce")
	valid_robot_throughput = robot_throughput.dropna()
	guaranteed_percent = (
		float((valid_robot_throughput >= ROBOT_GUARANTEED_BITRATE_MBPS).mean() * 100)
		if not valid_robot_throughput.empty
		else None
	)
	(output_dir / "robot_qos_metrics.json").write_text(json.dumps({
		"operational_guaranteed_bitrate_mbps": ROBOT_GUARANTEED_BITRATE_MBPS,
		"simulation_configured_target_mbps": ROBOT_SIMULATION_TARGET_MBPS,
		"valid_observations": int(len(valid_robot_throughput)),
		"guaranteed_time_percent": guaranteed_percent,
		"mean_achieved_dl_throughput_mbps": float(valid_robot_throughput.mean()),
		"median_achieved_dl_throughput_mbps": float(valid_robot_throughput.median()),
	}, indent=2))

	rows = "\n".join(
		f"| {kpi_id} | {short_name} | {description} | {target} |"
		for kpi_id, short_name, description, target in TABLE4_KPIS
	)
	report = f"""# KPI Report: {horizon_ms} ms Horizon

This report belongs to this training run: `{output_dir}`.
It uses a `{horizon_ms}` ms prediction horizon and excludes the first
`{init_ms}` ms of every run as initialization.

## Run results

| Quantity | Value |
|---|---:|
| Runs | {data['run_id'].nunique()} |
| Observations | {len(data):,} |
| Training runs | {data.iloc[train_index]['run_id'].nunique()} |
| Held-out test runs | {data.iloc[test_index]['run_id'].nunique()} |
| Robot HO positives | {int(data['robot_ho_next'].sum()):,} |
| Other-UE QoS positives | {int(data['other_ue_qos_degraded_next'].sum()):,} |
| Held-out QoS-risk action episodes | {policy_metrics['test_qos_risk_action_episode_count']:,} |
| Held-out forced-other-UE-HO episodes | {policy_metrics['test_force_other_ue_ho_episode_count']:,} |

| Model | Actual positives in test | Predicted positives in test | Predicted action episodes | Predicted positive rate | Positive/negative separation | Positive-case retrieval |
|---|---:|---:|---:|---:|---:|---:|
| Robot HO within {horizon_ms} ms | {metrics['robot_ho_next']['test_actual_positive_count']:,} | {metrics['robot_ho_next']['test_predicted_positive_count']:,} | {metrics['robot_ho_next']['test_predicted_positive_episode_count']:,} | {metrics['robot_ho_next']['test_predicted_positive_rate_percent']:.2f}% | {metrics['robot_ho_next']['positive_negative_separation_score']:.5f} | {metrics['robot_ho_next']['positive_case_retrieval_score']:.5f} |
| Other-UE QoS degradation within {horizon_ms} ms | {metrics['other_ue_qos_degraded_next']['test_actual_positive_count']:,} | {metrics['other_ue_qos_degraded_next']['test_predicted_positive_count']:,} | {metrics['other_ue_qos_degraded_next']['test_predicted_positive_episode_count']:,} | {metrics['other_ue_qos_degraded_next']['test_predicted_positive_rate_percent']:.2f}% | {metrics['other_ue_qos_degraded_next']['positive_negative_separation_score']:.5f} | {metrics['other_ue_qos_degraded_next']['positive_case_retrieval_score']:.5f} |

The models are two Random Forest binary classifiers. Metrics are calculated
on held-out complete runs, not on the training rows.

## Logic behind the other-UE QoS feature and action count

The aggregated other-UE measurements come from `UEReports.csv`. At each
timestamp, the robot serving cell is identified, the robot row is removed, and
only non-robot UEs serving that same cell are grouped by `time (ms)`. The
model receives these aggregated names:

- `same_cell_qos_score_min`: minimum current `Viavi.QoS.Score` among non-robot UEs in the robot's cell.
- `same_cell_qos_score_mean`: mean current `Viavi.QoS.Score` among non-robot UEs in the robot's cell.
- `same_cell_throughput_mean`: mean current `DRB.UEThpDl` among non-robot UEs in the robot's cell.
- `same_cell_ue_count`: number of non-robot UEs in the robot's cell.

The future QoS label uses the same-cell aggregates at each future timestamp. It
is positive when, inside the selected horizon, any non-robot UE in the robot's
serving cell reaches QoS score `<= 5` or the aggregate same-cell DL throughput
drops by more than 20% from the current same-cell aggregate value. A predicted positive
is an action opportunity at the 0.5 probability threshold. The predicted
positive count counts decision timestamps; the predicted action-episode count
groups consecutive positive timestamps within a run into one episode.

The final `force_ue_ho` action is more selective: it is counted only when both
the robot-HO prediction and the other-UE QoS-risk prediction are positive.
Therefore, a QoS-risk episode is not automatically a forced handover episode.

## Robot-dog bitrate guarantee

| Metric | Value |
|---|---:|
| Operational guaranteed bitrate | {ROBOT_GUARANTEED_BITRATE_MBPS:.0f} Mbps |
| Simulation configured target | {ROBOT_SIMULATION_TARGET_MBPS:.0f} Mbps |
| Valid robot throughput observations | {len(valid_robot_throughput):,} |
| Time with at least the operational guarantee | {guaranteed_percent:.2f}% |
| Mean achieved robot DL throughput | {valid_robot_throughput.mean():.2f} Mbps |
| Median achieved robot DL throughput | {valid_robot_throughput.median():.2f} Mbps |

## Table 4 KPIs related to this functional model

| KPI ID | Short name | Measurement | Table 4 target |
|---|---|---|---|
{rows}

## Required post-xApp measurements

After an xApp decision, record the prediction timestamp, probabilities,
thresholds, selected UEs and target cells, then measure HO preparation,
execution, success/failure, interruption, packet loss, ping-pong, throughput,
latency, jitter, BLER, QoS score, availability, PRB usage, active UEs, and
cell association. For the robot, verify at least 20 Mbps operational
throughput; the 40 Mbps simulator target must be reported separately.

## Action validation

Compare a baseline run and an xApp run from the same initial state. Accept a
forced UE HO only if robot throughput remains at least 20 Mbps, affected-UE
QoS violations decrease, critical latency/reliability targets remain valid,
and HO interruption, packet loss, failures, and ping-pong remain within the
Table 4 limits. Report mean, median, 95th percentile, confidence intervals,
and the number of scenarios helped or harmed.
"""
	(output_dir / "KPI_REPORT.md").write_text(report)


def generate_plots(
	data: pd.DataFrame,
	results_dir: Path,
	figure_dir: Path,
	horizon_ms: int,
	random_state: int,
) -> None:
	"""Create evaluation figures using the same held-out run split as training."""
	import matplotlib.pyplot as plt

	targets = {
		"robot_ho_next": f"Robot HO within {horizon_ms} ms",
		"other_ue_qos_degraded_next": f"Other-UE QoS degradation within {horizon_ms} ms",
	}
	figure_dir.mkdir(parents=True, exist_ok=True)
	splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
	_, test_index = next(splitter.split(data, groups=data["run_id"]))
	predictions = {}
	for target in targets:
		artifact = joblib.load(results_dir / f"{target}.joblib")
		features = artifact["features"]
		values = data[features].fillna(data[features].median(numeric_only=True)).fillna(0.0)
		predictions[target] = (
			data[target].iloc[test_index].astype(int).to_numpy(),
			artifact["model"].predict_proba(values.iloc[test_index])[:, 1],
		)

	counts = pd.DataFrame(
		{
			"negative": [int((data[target] == 0).sum()) for target in targets],
			"positive": [int((data[target] == 1).sum()) for target in targets],
		},
		index=["Robot HO", "Other-UE QoS degradation"],
	)
	axis = counts.plot.bar(color=["#4c78a8", "#e45756"], figsize=(8, 5))
	axis.set_title(f"Label balance ({horizon_ms} ms horizon)")
	axis.set_ylabel("Observations")
	axis.set_xlabel("")
	axis.tick_params(axis="x", rotation=0)
	axis.legend(title="Class")
	axis.figure.tight_layout()
	axis.figure.savefig(figure_dir / f"01_class_balance_{horizon_ms}ms.png", dpi=180)
	plt.close(axis.figure)

	figure, axes = plt.subplots(2, 2, figsize=(12, 9))
	for target, title in targets.items():
		actual, probabilities = predictions[target]
		false_positive_rate, true_positive_rate, _ = roc_curve(actual, probabilities)
		precision, recall, _ = precision_recall_curve(actual, probabilities)
		axes[0, 0].plot(
			false_positive_rate,
			true_positive_rate,
			label=f"{title} (separation score={roc_auc_score(actual, probabilities):.4f})",
		)
		axes[0, 1].plot(
			recall,
			precision,
			label=f"{title} (positive retrieval={average_precision_score(actual, probabilities):.4f})",
		)
	axes[0, 0].set_title(f"True-positive vs false-positive curves ({horizon_ms} ms horizon)")
	axes[0, 0].set_xlabel("False-positive rate")
	axes[0, 0].set_ylabel("True-positive rate")
	axes[0, 1].set_title(f"Precision-recall curves ({horizon_ms} ms horizon)")
	axes[0, 1].set_xlabel("Recall")
	axes[0, 1].set_ylabel("Precision")
	axes[0, 0].legend(fontsize=8)
	axes[0, 1].legend(fontsize=8)
	for axis, (target, title) in zip(axes[1], targets.items()):
		actual, probabilities = predictions[target]
		axis.hist(probabilities[actual == 0], bins=30, alpha=0.7, label="Actual negative")
		axis.hist(probabilities[actual == 1], bins=30, alpha=0.7, label="Actual positive")
		axis.axvline(0.5, color="black", linestyle="--", label="Decision threshold")
		axis.set_title(f"Predicted probabilities: {title}")
		axis.set_xlabel("Predicted probability")
		axis.set_ylabel("Test observations")
		axis.legend(fontsize=8)
	figure.tight_layout()
	figure.savefig(figure_dir / f"02_model_curves_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)

	figure, axes = plt.subplots(1, 2, figsize=(10, 4))
	for axis, (target, title) in zip(axes, targets.items()):
		actual, probabilities = predictions[target]
		display = ConfusionMatrixDisplay(
			confusion_matrix(actual, probabilities >= 0.5), display_labels=["No", "Yes"]
		)
		display.plot(ax=axis, colorbar=False, cmap="Blues")
		predicted_positive_count = int((probabilities >= 0.5).sum())
		axis.set_title(f"{title}\nPredicted positives: {predicted_positive_count:,}")
	figure.tight_layout()
	figure.savefig(figure_dir / f"03_confusion_matrices_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)

	figure, axes = plt.subplots(1, 2, figsize=(12, 5))
	for axis, (target, title) in zip(axes, targets.items()):
		actual, probabilities = predictions[target]
		true_negative, false_positive, false_negative, true_positive = confusion_matrix(
			actual, probabilities >= 0.5
		).ravel()
		false_positive_rate = false_positive / (false_positive + true_negative) * 100
		false_negative_rate = false_negative / (false_negative + true_positive) * 100
		true_positive_rate = true_positive / (true_positive + false_negative) * 100
		true_negative_rate = true_negative / (true_negative + false_positive) * 100
		accuracy = (true_positive + true_negative) / len(actual) * 100
		values = [false_positive_rate, false_negative_rate, true_positive_rate, true_negative_rate, accuracy]
		labels = ["False\npositive", "False\nnegative", "True\npositive", "True\nnegative", "Overall\naccuracy"]
		bars = axis.bar(labels, values, color=["#e45756", "#f28e2b", "#59a14f", "#4c78a8", "#b07aa1"])
		axis.set_ylim(0, 100)
		axis.set_ylabel("Percentage of test observations (%)")
		axis.set_title(f"{title}\nDecision quality at 0.5 threshold")
		for bar, value in zip(bars, values):
			axis.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}%", ha="center", fontsize=8)
	figure.tight_layout()
	figure.savefig(figure_dir / f"07_prediction_error_percentages_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)

	figure, axes = plt.subplots(1, 2, figsize=(14, 7))
	for axis, target in zip(axes, targets):
		artifact = joblib.load(results_dir / f"{target}.joblib")
		importance = pd.Series(artifact["model"].feature_importances_, index=artifact["features"])
		importance = importance.sort_values().tail(15)
		feature_labels = {
			"same_cell_qos_score_min": "Minimum QoS score among UEs in robot cell",
			"same_cell_qos_score_mean": "Mean QoS score among UEs in robot cell",
			"same_cell_throughput_mean": "Mean DL throughput among UEs in robot cell",
			"same_cell_ue_count": "Number of other UEs in robot cell",
		}
		axis.barh([feature_labels.get(name, name.replace("_", " ")) for name in importance.index], importance.values, color="#59a14f")
		axis.set_title(f"Top features: {targets[target]}")
		axis.set_xlabel("Random Forest importance")
	figure.tight_layout()
	figure.savefig(figure_dir / f"04_feature_importance_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)

	robot_throughput = pd.to_numeric(data.get("robot_DRB.UEThpDl"), errors="coerce").dropna()
	guaranteed_percent = float((robot_throughput >= ROBOT_GUARANTEED_BITRATE_MBPS).mean() * 100)
	figure, axes = plt.subplots(1, 2, figsize=(12, 5))
	axes[0].hist(robot_throughput, bins=35, color="#4c78a8", alpha=0.85)
	axes[0].axvline(ROBOT_GUARANTEED_BITRATE_MBPS, color="#e45756", linestyle="--", linewidth=2, label="Operational guarantee: 20 Mbps")
	axes[0].axvline(ROBOT_SIMULATION_TARGET_MBPS, color="#59a14f", linestyle=":", linewidth=2, label="Simulation target: 40 Mbps")
	axes[0].set_title(f"Robot-dog achieved DL throughput ({horizon_ms} ms horizon)")
	axes[0].set_xlabel("Achieved throughput (Mbps)")
	axes[0].set_ylabel("Observations")
	axes[0].legend(fontsize=8)
	axes[1].bar(["At least\n20 Mbps", "Below\n20 Mbps"], [guaranteed_percent, 100 - guaranteed_percent], color=["#59a14f", "#e45756"])
	axes[1].set_title(f"Guaranteed bitrate coverage: {guaranteed_percent:.2f}%")
	axes[1].set_ylabel("Share of valid observations (%)")
	axes[1].set_ylim(0, 100)
	figure.tight_layout()
	figure.savefig(figure_dir / f"06_robot_bitrate_guarantee_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)

	run_id = "run_0374" if "run_0374" in set(data["run_id"]) else data["run_id"].iloc[0]
	run = data[data["run_id"] == run_id].sort_values(TIME).copy()
	figure, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
	for axis, target in zip(axes, targets):
		artifact = joblib.load(results_dir / f"{target}.joblib")
		values = run[artifact["features"]].fillna(data[artifact["features"]].median(numeric_only=True)).fillna(0.0)
		probability = artifact["model"].predict_proba(values)[:, 1]
		elapsed = run[TIME] - run[TIME].min()
		axis.plot(elapsed, probability, label="Predicted probability")
		axis.plot(elapsed, run[target], drawstyle="steps-post", alpha=0.8, label="Actual future label")
		axis.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
		axis.set_ylabel("Probability / label")
		axis.set_title(f"{run_id}: {targets[target]}")
		axis.legend()
	axes[-1].set_xlabel("Milliseconds since run start")
	figure.tight_layout()
	figure.savefig(figure_dir / f"05_example_run_timeline_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)
	print(f"Figures written to {figure_dir}.")


def generate_qos_scope_plot(
	data_dir: Path,
	figure_dir: Path,
	horizon_ms: int,
	init_ms: int,
) -> None:
	"""Compare future QoS labels for all UEs and robot-cell UEs."""
	import matplotlib.pyplot as plt

	def labels_for_scope(scope: pd.DataFrame, timestamps: np.ndarray) -> np.ndarray:
		if scope.empty:
			return np.zeros(len(timestamps), dtype=np.int8)
		scope = scope.copy()
		scope["qos_score"] = pd.to_numeric(scope.get("Viavi.QoS.Score"), errors="coerce")
		scope["throughput"] = pd.to_numeric(scope.get("DRB.UEThpDl"), errors="coerce")
		aggregated = scope.groupby(TIME).agg(
			same_cell_qos_score_min=("qos_score", "min"),
			same_cell_throughput_mean=("throughput", "mean"),
		).reset_index()
		return future_qos_label(aggregated, timestamps, horizon_ms)

	all_labels = []
	same_cell_labels = []
	for run_dir in run_directories(data_dir):
		ue = read_csv(run_dir, "UEReports.csv")
		ue[TIME] = pd.to_numeric(ue[TIME], errors="coerce")
		ue = ue.dropna(subset=[TIME])
		start_time = ue[TIME].min()
		robot = ue[(ue["Viavi.UE.Name"] == ROBOT_UE) & (ue[TIME] >= start_time + init_ms)].copy()
		if robot.empty:
			continue
		timestamps = robot[TIME].drop_duplicates().to_numpy(dtype=np.int64)
		other = ue[ue["Viavi.UE.Name"] != ROBOT_UE].copy()
		robot_cell_by_time = robot.drop_duplicates(subset=[TIME]).set_index(TIME)["Viavi.Cell.Name"]
		same_cell = other[other[TIME].map(robot_cell_by_time) == other["Viavi.Cell.Name"]]
		all_labels.extend(labels_for_scope(other, timestamps).tolist())
		same_cell_labels.extend(labels_for_scope(same_cell, timestamps).tolist())

	counts = np.array([sum(all_labels), sum(same_cell_labels)], dtype=float)
	observations = max(len(all_labels), 1)
	percentages = counts / observations * 100
	same_cell_share = percentages[1] / percentages[0] * 100 if percentages[0] else 0.0
	figure, axes = plt.subplots(1, 2, figsize=(11, 5))
	labels = ["All non-robot\nUEs", "Same cell as\nrobot dog"]
	bars = axes[0].bar(labels, percentages, color=["#4c78a8", "#59a14f"])
	axes[0].set_title(f"Future QoS degradation labels ({horizon_ms} ms horizon)")
	axes[0].set_ylabel("Positive observations (%)")
	axes[0].set_ylim(0, 100)
	for bar, value in zip(bars, percentages):
		axes[0].text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.2f}%", ha="center")
	axes[1].bar(["Same-cell share of\nall-UE positives"], [same_cell_share], color="#f28e2b")
	axes[1].set_title("How much degradation is same-cell related")
	axes[1].set_ylabel("Same-cell positives / all-UE positives (%)")
	axes[1].set_ylim(0, 100)
	axes[1].text(0, same_cell_share + 1, f"{same_cell_share:.2f}%", ha="center")
	figure.suptitle("Label comparison, not causal intervention benefit", fontsize=12)
	figure.tight_layout()
	figure.savefig(figure_dir / f"08_qos_scope_comparison_{horizon_ms}ms.png", dpi=180)
	plt.close(figure)
	(figure_dir / f"08_qos_scope_comparison_{horizon_ms}ms.txt").write_text(
		f"all_non_robot_positive_percent={percentages[0]:.6f}\n"
		f"same_cell_positive_percent={percentages[1]:.6f}\n"
		f"same_cell_share_of_all_positive_percent={same_cell_share:.6f}\n"
	)


def main() -> None:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("--data-dir", type=Path, default=Path("dataset"))
	parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
	parser.add_argument("--horizon-ms", type=int, default=DEFAULT_HORIZON_MS)
	parser.add_argument("--init-ms", type=int, default=DEFAULT_INIT_MS)
	parser.add_argument("--decompress", action="store_true", help="Expand .csv.gz files before reading.")
	parser.add_argument("--overwrite-uncompressed", action="store_true")
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument("--plot", action="store_true", help="Generate horizon-specific evaluation figures.")
	parser.add_argument("--plot-dir", type=Path, default=None)
	args = parser.parse_args()

	if args.decompress:
		print(f"Expanded {decompress_csv_files(args.data_dir, args.overwrite_uncompressed)} files.")
	data = prepare_dataset(args.data_dir, args.horizon_ms, args.init_ms)
	args.output_dir.mkdir(parents=True, exist_ok=True)
	data.to_parquet(args.output_dir / "training_dataset.parquet", index=False)
	print(f"Prepared {len(data):,} observations from {data['run_id'].nunique()} runs.")
	print(f"Robot HO positives: {int(data['robot_ho_next'].sum()):,}")
	print(f"QoS degradation positives: {int(data['other_ue_qos_degraded_next'].sum()):,}")
	if data["robot_ho_next"].nunique() < 2 or data["other_ue_qos_degraded_next"].nunique() < 2:
		raise RuntimeError(
			"At least one target has one class only. The observed data cadence is "
			"approximately 1000 ms; increase --horizon-ms to at least 1000 ms, or "
			"collect finer-grained measurements for a shorter-horizon model."
		)
	train_classifier(data, "robot_ho_next", args.output_dir, args.random_state)
	train_classifier(data, "other_ue_qos_degraded_next", args.output_dir, args.random_state)
	print(f"Reports and feature rankings written to {args.output_dir}.")
	generate_kpi_report(data, args.output_dir, args.horizon_ms, args.init_ms, args.random_state)
	print(f"KPI report written to {args.output_dir / 'KPI_REPORT.md'}.")
	if args.plot:
		generate_plots(
			data,
			args.output_dir,
			args.plot_dir or args.output_dir / "figures",
			args.horizon_ms,
			args.random_state,
		)
		generate_qos_scope_plot(args.data_dir, args.plot_dir or args.output_dir / "figures", args.horizon_ms, args.init_ms)


if __name__ == "__main__":
	main()
