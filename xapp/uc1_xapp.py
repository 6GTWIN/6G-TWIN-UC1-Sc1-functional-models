#!/usr/bin/env python3
"""UC1 xApp for the bundled ADK closed-loop runner."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import joblib
import numpy as np
import pandas as pd


DEFAULT_HORIZON_MS = 2000
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models" / "horizon_2000ms"
MODEL_FILES = {
    "robot_ho_next": "robot_ho_next.joblib",
    "steady_state_qos_degraded_next": "steady_state_qos_degraded_next.joblib",
    "target_cell_qos_degraded_after_robot_ho": "target_cell_qos_degraded_after_robot_ho.joblib",
}


class XApp:
    """Predict robot HO and protect incumbent UEs in its candidate target cell."""

    def __init__(
        self,
        robot_ue: str = "Robodog-1",
        model_dir: Optional[str] = None,
        ho_threshold: float = 0.5,
        qos_threshold: float = 0.5,
        max_forced_ues: int = 2,
        action_delay_s: float = 1.0,
        ho_backoff_s: float = 30.0,
        min_source_rsrp_dbm: float = -110.0,
        min_source_sinr_db: float = -5.0,
        horizon_ms: Optional[int] = None,
    ) -> None:
        self.robot_ue = robot_ue
        self.horizon_ms = int(
            DEFAULT_HORIZON_MS if horizon_ms is None else horizon_ms
        )
        if self.horizon_ms != DEFAULT_HORIZON_MS:
            raise ValueError("This xApp bundle supports only the 2000 ms horizon")
        self.model_dir = Path(
            model_dir or os.environ.get("UC1_MODEL_DIR", str(DEFAULT_MODEL_DIR))
        )
        self.ho_threshold = ho_threshold
        self.qos_threshold = qos_threshold
        self.max_forced_ues = max_forced_ues
        self.action_delay_s = action_delay_s
        self.ho_backoff_s = ho_backoff_s
        self.min_source_rsrp_dbm = min_source_rsrp_dbm
        self.min_source_sinr_db = min_source_sinr_db
        self._models = self._load_models()
        self._trigger_active = False
        self._forced_in_trigger = 0
        self._next_action_time = 0.0
        self._trigger_source_cell: Optional[str] = None
        self._trigger_target_cell: Optional[str] = None
        self._trigger_mode: Optional[str] = None

    def _load_models(self) -> Dict[str, Dict[str, Any]]:
        models: Dict[str, Dict[str, Any]] = {}
        for model_name, filename in MODEL_FILES.items():
            path = self.model_dir / filename
            if not path.is_file():
                raise FileNotFoundError(
                    f"Required model artifact not found: {path}. "
                    "Copy the models folder with the xApp bundle or set UC1_MODEL_DIR."
                )
            artifact = joblib.load(path)
            if not isinstance(artifact, dict) or not {"model", "features", "medians"}.issubset(artifact):
                raise ValueError(
                    f"{path} must contain model, features, and medians; "
                    "use the artifacts packaged with xapp_runner_updated."
                )
            features = artifact["features"]
            medians = artifact["medians"]
            if not features or any(feature not in medians for feature in features):
                raise ValueError(f"{path} has an incomplete feature-imputation map.")
            if 1 not in list(artifact["model"].classes_):
                raise ValueError(f"{path} model has no positive class (1).")
            models[model_name] = artifact
        return models

    @staticmethod
    def _numeric(frame: pd.DataFrame, column: str) -> pd.Series:
        if frame.empty or column not in frame.columns:
            return pd.Series(dtype="float64")
        return pd.to_numeric(frame[column], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )

    def _aggregate_feature(
        self, frame: pd.DataFrame, feature_name: str, prefix: str
    ) -> float:
        """Recreate aggregate_numeric(...): source column mean/min/max."""
        remainder = feature_name[len(prefix) :]
        source_column, separator, statistic = remainder.rpartition("_")
        if not separator or statistic not in {"mean", "min", "max"}:
            return np.nan
        values = self._numeric(frame, source_column).dropna()
        if values.empty:
            return np.nan
        if statistic == "mean":
            return float(values.mean())
        if statistic == "min":
            return float(values.min())
        return float(values.max())

    def _build_robot_feature_row(
        self, obs: Dict[str, Any], artifact: Dict[str, Any]
    ) -> pd.DataFrame:
        features: Iterable[str] = artifact["features"]
        ue_reports = obs.get("ue_reports", pd.DataFrame())
        neighbours = obs.get("neighbours", pd.DataFrame())
        cell_reports = obs.get("cell_reports", pd.DataFrame())
        if ue_reports.empty or "Viavi.UE.Name" not in ue_reports:
            raise ValueError("Observation has no usable UEReports rows.")

        robot_rows = ue_reports[ue_reports["Viavi.UE.Name"] == self.robot_ue]
        if robot_rows.empty:
            raise ValueError(f"Robot UE {self.robot_ue!r} is absent from ue_reports.")
        robot = robot_rows.iloc[0]
        robot_cell = robot.get("Viavi.Cell.Name")
        # These aggregates are robot-HO model inputs; action candidates are selected separately from the predicted target cell.
        same_cell = ue_reports[
            (ue_reports["Viavi.Cell.Name"] == robot_cell)
            & (ue_reports["Viavi.UE.Name"] != self.robot_ue)
        ]
        robot_neighbours = neighbours
        if not neighbours.empty and "Viavi.UE.Name" in neighbours:
            robot_neighbours = neighbours[
                neighbours["Viavi.UE.Name"] == self.robot_ue
            ]

        values: Dict[str, float] = {}
        for feature in features:
            if feature.startswith("robot_"):
                source_column = feature[len("robot_") :]
                number = pd.to_numeric(robot.get(source_column), errors="coerce")
                values[feature] = float(number) if pd.notna(number) else np.nan
            elif feature == "neighbour_count":
                values[feature] = float(len(robot_neighbours))
            elif feature.startswith("neighbour_"):
                values[feature] = self._aggregate_feature(
                    robot_neighbours, feature, "neighbour_"
                )
            elif feature.startswith("cell_"):
                values[feature] = self._aggregate_feature(
                    cell_reports, feature, "cell_"
                )
            elif feature == "same_cell_qos_score_mean":
                series = self._numeric(same_cell, "Viavi.QoS.Score").dropna()
                values[feature] = float(series.mean()) if not series.empty else np.nan
            elif feature == "same_cell_qos_score_min":
                series = self._numeric(same_cell, "Viavi.QoS.Score").dropna()
                values[feature] = float(series.min()) if not series.empty else np.nan
            elif feature == "same_cell_throughput_mean":
                series = self._numeric(same_cell, "DRB.UEThpDl").dropna()
                values[feature] = float(series.mean()) if not series.empty else np.nan
            elif feature == "same_cell_ue_count":
                values[feature] = float(same_cell["Viavi.UE.Name"].nunique())
            else:
                values[feature] = np.nan

        row = pd.DataFrame([[values[name] for name in features]], columns=list(features))
        medians = pd.Series(artifact["medians"], dtype="float64").reindex(row.columns)
        return row.replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)

    def _build_target_cell_feature_row(
        self, obs: Dict[str, Any], artifact: Dict[str, Any], target_cell: str
    ) -> pd.DataFrame:
        """Build target-cell predictors from the current pre-HO observation."""
        ue_reports = obs.get("ue_reports", pd.DataFrame())
        neighbours = obs.get("neighbours", pd.DataFrame())
        cells = obs.get("cell_reports", pd.DataFrame())
        robot_rows = ue_reports[ue_reports["Viavi.UE.Name"] == self.robot_ue]
        if robot_rows.empty:
            raise ValueError(f"Robot UE {self.robot_ue!r} is absent from ue_reports.")
        robot = robot_rows.iloc[0]
        source_cell = str(robot["Viavi.Cell.Name"])
        target_cell_rows = cells[cells["Viavi.Cell.Name"] == target_cell]
        target_ues = ue_reports[
            (ue_reports["Viavi.Cell.Name"] == target_cell)
            & (ue_reports["Viavi.UE.Name"] != self.robot_ue)
        ]
        target_neighbour = neighbours[
            (neighbours["Viavi.UE.Name"] == self.robot_ue)
            & (neighbours["Viavi.Cell.Name"] == target_cell)
        ]
        cell_row = target_cell_rows.iloc[0] if not target_cell_rows.empty else pd.Series(dtype=float)
        neighbour_row = target_neighbour.iloc[0] if not target_neighbour.empty else pd.Series(dtype=float)

        values: Dict[str, float] = {}
        for feature in artifact["features"]:
            if feature == "target_cell_ue_count":
                values[feature] = float(target_ues["Viavi.UE.Name"].nunique())
            elif feature == "target_cell_projected_ue_count":
                values[feature] = float(target_ues["Viavi.UE.Name"].nunique() + 1)
            elif feature.startswith("target_cell_ue_"):
                suffix = feature[len("target_cell_ue_") :]
                statistic = suffix.rsplit("_", 1)[-1]
                metric = suffix[: -(len(statistic) + 1)] if statistic in {"mean", "min"} else suffix
                source_column = {
                    "qos_score": "Viavi.QoS.Score",
                    "dl_throughput": "DRB.UEThpDl",
                    "dl_latency": "Viavi.DL.Latency",
                    "rsrp": "Viavi.UE.Rsrp",
                    "sinr": "Viavi.UE.RsSinr",
                }.get(metric)
                numbers = self._numeric(target_ues, source_column).dropna() if source_column else pd.Series(dtype=float)
                if numbers.empty:
                    values[feature] = np.nan
                elif statistic == "min":
                    values[feature] = float(numbers.min())
                else:
                    values[feature] = float(numbers.mean())
            elif feature.startswith("target_cell_"):
                source_column = feature[len("target_cell_") :]
                values[feature] = self._safe_number(cell_row.get(source_column, np.nan))
            elif feature == "robot_serving_rsrp":
                values[feature] = self._safe_number(robot.get("Viavi.UE.Rsrp", np.nan))
            elif feature == "robot_dl_throughput":
                values[feature] = self._safe_number(robot.get("DRB.UEThpDl", np.nan))
            elif feature == "robot_target_rsrp":
                values[feature] = self._safe_number(neighbour_row.get("Viavi.UE.Rsrp", np.nan))
            elif feature == "robot_target_rsrp_gain":
                target_rsrp = self._safe_number(neighbour_row.get("Viavi.UE.Rsrp", np.nan))
                serving_rsrp = self._safe_number(robot.get("Viavi.UE.Rsrp", np.nan))
                values[feature] = target_rsrp - serving_rsrp if np.isfinite(target_rsrp) and np.isfinite(serving_rsrp) else np.nan
            else:
                values[feature] = np.nan

        row = pd.DataFrame([[values[name] for name in artifact["features"]]], columns=artifact["features"])
        medians = pd.Series(artifact["medians"], dtype="float64").reindex(row.columns)
        return row.replace([np.inf, -np.inf], np.nan).fillna(medians).fillna(0.0)

    @staticmethod
    def _safe_number(value: Any) -> float:
        number = pd.to_numeric(value, errors="coerce")
        return float(number) if pd.notna(number) and np.isfinite(number) else np.nan

    def _predict_robot_ho_probability(self, obs: Dict[str, Any]) -> float:
        artifact = self._models["robot_ho_next"]
        row = self._build_robot_feature_row(obs, artifact)
        classes = list(artifact["model"].classes_)
        return float(artifact["model"].predict_proba(row)[0, classes.index(1)])

    def _predict_target_qos_probability(
        self, obs: Dict[str, Any], target_cell: str
    ) -> float:
        artifact = self._models["target_cell_qos_degraded_after_robot_ho"]
        row = self._build_target_cell_feature_row(obs, artifact, target_cell)
        classes = list(artifact["model"].classes_)
        return float(artifact["model"].predict_proba(row)[0, classes.index(1)])

    def _predict_steady_state_qos_probability(self, obs: Dict[str, Any]) -> float:
        artifact = self._models["steady_state_qos_degraded_next"]
        row = self._build_robot_feature_row(obs, artifact)
        classes = list(artifact["model"].classes_)
        return float(artifact["model"].predict_proba(row)[0, classes.index(1)])

    def _strongest_robot_neighbour(
        self, neighbours: pd.DataFrame, source_cell: str
    ) -> Optional[str]:
        if neighbours.empty:
            return None
        rows = neighbours[
            (neighbours["Viavi.UE.Name"] == self.robot_ue)
            & (neighbours["Viavi.Cell.Name"] != source_cell)
        ].copy()
        if rows.empty or "Viavi.UE.Rsrp" not in rows:
            return None
        rows["_rsrp"] = pd.to_numeric(rows["Viavi.UE.Rsrp"], errors="coerce")
        rows = rows.dropna(subset=["_rsrp"])
        if rows.empty:
            return None
        return str(rows.loc[rows["_rsrp"].idxmax(), "Viavi.Cell.Name"])

    def _select_incumbent_for_source_cell(
        self, obs: Dict[str, Any], source_cell: str, target_cell: str
    ) -> Optional[Dict[str, Any]]:
        ue_reports = obs["ue_reports"]
        neighbours = obs.get("neighbours", pd.DataFrame())
        incumbents = ue_reports[
            (ue_reports["Viavi.Cell.Name"] == target_cell)
            & (ue_reports["Viavi.UE.Name"] != self.robot_ue)
        ].copy()
        if incumbents.empty or neighbours.empty:
            return None

        now = float(obs["sim_time"])
        history = obs.get("ho_history", {}) or {}
        candidates = []
        for _, incumbent in incumbents.iterrows():
            ue_name = str(incumbent["Viavi.UE.Name"])
            if float(history.get(ue_name, {}).get("backoff_until", 0)) > now:
                continue
            measured = neighbours[
                (neighbours["Viavi.UE.Name"] == ue_name)
                & (neighbours["Viavi.Cell.Name"] == source_cell)
            ]
            if measured.empty:
                continue
            measurement = measured.iloc[0]
            rsrp = self._safe_number(measurement.get("Viavi.UE.Rsrp", np.nan))
            sinr = self._safe_number(measurement.get("Viavi.UE.RsSinr", np.nan))
            if not np.isfinite(rsrp) or not np.isfinite(sinr):
                continue
            if rsrp < self.min_source_rsrp_dbm or sinr < self.min_source_sinr_db:
                continue
            candidates.append({"ue": ue_name, "to_cell": source_cell, "rsrp": rsrp, "sinr": sinr})
        if not candidates:
            return None
        return max(candidates, key=lambda candidate: (candidate["rsrp"], candidate["sinr"], candidate["ue"]))

    def _select_steady_state_ue(
        self, obs: Dict[str, Any], source_cell: str
    ) -> Optional[Dict[str, Any]]:
        ue_reports = obs["ue_reports"]
        neighbours = obs.get("neighbours", pd.DataFrame())
        incumbents = ue_reports[
            (ue_reports["Viavi.Cell.Name"] == source_cell)
            & (ue_reports["Viavi.UE.Name"] != self.robot_ue)
        ].copy()
        if incumbents.empty or neighbours.empty:
            return None

        now = float(obs["sim_time"])
        history = obs.get("ho_history", {}) or {}
        incumbents["_qos"] = pd.to_numeric(
            incumbents.get("Viavi.QoS.Score"), errors="coerce"
        )
        incumbents["_throughput"] = pd.to_numeric(
            incumbents.get("DRB.UEThpDl"), errors="coerce"
        )
        incumbents = incumbents.sort_values(
            ["_qos", "_throughput", "Viavi.UE.Name"],
            ascending=[True, True, True],
            na_position="last",
        )

        for _, incumbent in incumbents.iterrows():
            ue_name = str(incumbent["Viavi.UE.Name"])
            if float(history.get(ue_name, {}).get("backoff_until", 0)) > now:
                continue
            alternatives = neighbours[
                (neighbours["Viavi.UE.Name"] == ue_name)
                & (neighbours["Viavi.Cell.Name"] != source_cell)
            ].copy()
            if alternatives.empty or "Viavi.UE.Rsrp" not in alternatives:
                continue
            alternatives["_rsrp"] = pd.to_numeric(
                alternatives["Viavi.UE.Rsrp"], errors="coerce"
            )
            alternatives["_sinr"] = pd.to_numeric(
                alternatives.get("Viavi.UE.RsSinr"), errors="coerce"
            )
            alternatives = alternatives.dropna(subset=["_rsrp", "_sinr"])
            alternatives = alternatives[
                (alternatives["_rsrp"] >= self.min_source_rsrp_dbm)
                & (alternatives["_sinr"] >= self.min_source_sinr_db)
            ]
            if alternatives.empty:
                continue
            target = alternatives.sort_values(
                ["_rsrp", "_sinr"], ascending=[False, False]
            ).iloc[0]
            return {
                "ue": ue_name,
                "to_cell": str(target["Viavi.Cell.Name"]),
                "rsrp": float(target["_rsrp"]),
                "sinr": float(target["_sinr"]),
            }
        return None

    @staticmethod
    def _best_neighbour(
        neighbours: pd.DataFrame, ue: str, serving_cell: str
    ) -> Optional[str]:
        if neighbours.empty or "Viavi.UE.Name" not in neighbours:
            return None
        rows = neighbours[
            (neighbours["Viavi.UE.Name"] == ue)
            & (neighbours["Viavi.Cell.Name"] != serving_cell)
        ].copy()
        if rows.empty or "Viavi.UE.Rsrp" not in rows:
            return None
        rows["_rsrp"] = pd.to_numeric(rows["Viavi.UE.Rsrp"], errors="coerce")
        rows = rows.dropna(subset=["_rsrp"])
        if rows.empty:
            return None
        return str(rows.loc[rows["_rsrp"].idxmax(), "Viavi.Cell.Name"])

    def decide(self, obs: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return at most one safe incumbent-to-source HO command per step."""
        ue_reports = obs.get("ue_reports", pd.DataFrame())
        if ue_reports.empty or "Viavi.UE.Name" not in ue_reports:
            return []
        robot = ue_reports[ue_reports["Viavi.UE.Name"] == self.robot_ue]
        if robot.empty:
            return []

        source_cell = str(robot.iloc[0]["Viavi.Cell.Name"])
        if self._trigger_active and source_cell != self._trigger_source_cell:
            self._reset_trigger()
            return []

        robot_probability = self._predict_robot_ho_probability(obs)
        if robot_probability < self.ho_threshold:
            if self._trigger_mode == "target_arrival":
                self._reset_trigger()
            qos_probability = self._predict_steady_state_qos_probability(obs)
            if qos_probability < self.qos_threshold:
                if self._trigger_mode == "steady_state":
                    self._reset_trigger()
                return []

            now = float(obs["sim_time"])
            if self._trigger_mode != "steady_state":
                self._reset_trigger()
                self._trigger_active = True
                self._trigger_mode = "steady_state"
                self._trigger_source_cell = source_cell
            if self._forced_in_trigger >= self.max_forced_ues or now < self._next_action_time:
                return []
            candidate = self._select_steady_state_ue(obs, source_cell)
            if candidate is None:
                return []
            self._forced_in_trigger += 1
            self._next_action_time = now + self.action_delay_s
            return [{
                "ue": candidate["ue"],
                "to_cell": candidate["to_cell"],
                "ho_backoff_s": self.ho_backoff_s,
                "reason": (
                    f"UC1 steady state: robot HO risk={robot_probability:.3f}; "
                    f"same-cell QoS risk={qos_probability:.3f}; "
                    f"safe move {source_cell}->{candidate['to_cell']}"
                ),
            }]

        if self._trigger_mode == "steady_state":
            self._reset_trigger()

        target_cell = self._strongest_robot_neighbour(
            obs.get("neighbours", pd.DataFrame()), source_cell
        )
        if target_cell is None:
            self._reset_trigger()
            return []
        cell_reports = obs.get("cell_reports", pd.DataFrame())
        if cell_reports.empty or not (cell_reports["Viavi.Cell.Name"] == target_cell).any():
            return []

        qos_probability = self._predict_target_qos_probability(obs, target_cell)
        if qos_probability < self.qos_threshold:
            self._reset_trigger()
            return []

        now = float(obs["sim_time"])
        if self._trigger_active and target_cell != self._trigger_target_cell:
            self._reset_trigger()
            return []
        if not self._trigger_active:
            self._trigger_active = True
            self._forced_in_trigger = 0
            self._trigger_source_cell = source_cell
            self._trigger_target_cell = target_cell
            self._trigger_mode = "target_arrival"
        if self._forced_in_trigger >= self.max_forced_ues:
            return []
        if now < self._next_action_time:
            return []

        candidate = self._select_incumbent_for_source_cell(
            obs, source_cell, target_cell
        )
        if candidate is None:
            return []

        self._forced_in_trigger += 1
        self._next_action_time = now + self.action_delay_s
        return [{
            "ue": candidate["ue"],
            "to_cell": candidate["to_cell"],
            "ho_backoff_s": self.ho_backoff_s,
            "reason": (
                f"UC1: robot HO risk={robot_probability:.3f}; target-cell QoS risk="
                f"{qos_probability:.3f}; safe incumbent return {target_cell}->{source_cell}"
            ),
        }]

    def _reset_trigger(self) -> None:
        self._trigger_active = False
        self._forced_in_trigger = 0
        self._next_action_time = 0.0
        self._trigger_source_cell = None
        self._trigger_target_cell = None
        self._trigger_mode = None


__all__ = ["XApp"]
