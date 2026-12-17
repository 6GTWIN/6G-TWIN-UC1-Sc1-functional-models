#!/usr/bin/env python3
"""D5.2 UC1 Scenario 1 results: what the xApp (NDT in the loop) changes, around robot handovers and the rest of the time.

Scenarios, each 500 seed-matched pairs with identical UE positions and robot path in both arms:
  * 6 other UEs:  Original topology (dataset_*/original, seeds 2001-2500)
  * 16 other UEs: A5 topology, i.e. the same six plus ten 5 Mbps UEs on the S1/S2 border (dataset_*/a5)
Baseline: dataset_noxapp_exactUEpositions. NDT in the loop: dataset_xapp.

Windows follow the D4.2 lab test plans (HO commanded 5 s into a 20 s run): around every successful
Robodog-1 handover at second t, the HO window is t-3 .. t+14 s (pre 3 s, during 5 s, post 10 s).
All other seconds of the run are "the rest of the time" (steady state).

Results use the pairs where the xApp issued at least one command. Pairs without a command give the
simulator noise band and a placebo check. Paired statistics come from analyze_xapp_results._scorecard.

  .venv/bin/python analyze_d52_uc1_results.py               # reads all 2,000 runs (~20 s)
  .venv/bin/python analyze_d52_uc1_results.py --from-cache  # re-renders from the saved per-run CSVs
  .venv/bin/python analyze_d52_uc1_results.py --ho-window -25 25 \
      --output-dir outputs/d52_uc1_results/sensitivity_ho_window_m25_p25   # window sensitivity check
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import analyze_xapp_results as ax  # noqa: E402
from analyze_xapp_results import (  # noqa: E402
    ALPHA,
    AXIS_COLOR,
    CONTROLLERS,
    DATASETS,
    INK,
    INK_SECONDARY,
    NEUTRAL_COLOR,
    REFERENCE_BOX_COLOR,
    ROBOT,
    TIME,
    TOPOLOGIES,
    _build_ue_panel,
    _paired_p_value,
    _probe_metrics,
    _quiet_axis,
    _read_csv,
    _scorecard,
    _seed_pairs,
)

# _seed_pairs adds one column per KPI; with many window/UE KPIs pandas warns about fragmentation.
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

HO_WINDOW_S = (-3, 14)  # default; --ho-window overrides it (main process and workers)
INCUMBENT_OFFSET_S = -3  # incumbents = UEs on the target cell 3 s before the robot's HO, whatever the window
PROFILE_S = (-45, 55)  # robot handovers are about 100 s apart, so this spans one full cell visit
ROBOT_UL_OUTAGE_MBPS = 1.0  # 5% of the robot's 20 Mbps offered rate: the D4.2 lab outage rule
WINDOWS = {"ho": "Around handover", "ss": "Rest of the time"}
SCENARIOS = {"original": "6 other users", "a5": "16 other users"}
XAPP_COLOR = "#257de0"
BASELINE_COLOR = INK_SECONDARY
SECOND_COLOR = "#f47230"
SIX_UES = ("UE-S1-1", "UE-S1-2", "UE-S2-1", "UE-S2-2", "UE-1", "UE-2")

# (base metric, plain-language name, unit, higher is better). Metrics carry a _ho or _ss suffix.
# Units: "Mbps" and "demand" (% of the UE's DL demand) change in % of the baseline; "time" in points.
BASE_KPIS: Sequence[Tuple[str, str, str, bool]] = (
    ("robot_ul_mean_mbps", "Robot uplink (Mbps)", "Mbps", True),
    ("robot_ul_outage_pct", "Robot time with uplink almost cut (< 1 Mbps)", "time", False),
    ("others_dl_attain_pct", "All other users: throughput, % of what they ask for", "demand", True),
    ("others_qos_le5_pct", "All other users: time with very poor service", "time", False),
    ("legacy_dl_attain_pct", "Six original users: throughput, % of demand", "demand", True),
    ("border_dl_attain_pct", "Ten border users: throughput, % of demand", "demand", True),
    ("incumbent_dl_attain_pct", "Users already in the cell the robot enters: throughput, % of demand", "demand", True),
)
SCORECARD_UNITS = {"Mbps": "Mbps", "demand": "score", "time": "pp"}  # unit codes of analyze_xapp_results


# --------------------------------------------------------------------------- per-run metrics


def _mean(values: pd.Series) -> float:
    values = pd.to_numeric(values, errors="coerce").dropna()
    return float(values.mean()) if not values.empty else np.nan


def _share(condition: pd.Series) -> float:
    return float(condition.mean() * 100) if len(condition) else np.nan


def _nanmean_rows(stack: np.ndarray) -> np.ndarray:
    """Column means ignoring NaN; all-NaN columns stay NaN without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(stack, axis=0)


def _window_profile(series: pd.Series, ho_seconds: Sequence[int]) -> np.ndarray:
    """Mean over handovers of a per-second series, at offsets PROFILE_S[0]..PROFILE_S[1] from each handover."""
    offsets = np.arange(PROFILE_S[0], PROFILE_S[1] + 1)
    if series.empty or not ho_seconds:
        return np.full(len(offsets), np.nan)
    return _nanmean_rows(np.vstack([series.reindex(h + offsets).to_numpy(dtype=float) for h in ho_seconds]))


def _robot_handovers(events: pd.DataFrame) -> List[Tuple[int, str]]:
    """(epoch second, target cell) of every successful Robodog-1 handover."""
    if events.empty or not {"ue", "event_type", "reason", "cell"}.issubset(events.columns):
        return []
    events = events.copy()
    events[TIME] = pd.to_numeric(events[TIME], errors="coerce")
    robot = events[
        (events["ue"] == ROBOT)
        & (events["event_type"].astype(str).str.lower() == "handover")
        & (events["reason"].astype(str).str.lower() == "success")
    ].dropna(subset=[TIME])
    return [(int(np.rint(t / 1000.0)), str(cell)) for t, cell in zip(robot[TIME], robot["cell"])]


def _panel(run_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    connected = _read_csv(run_dir, "UEReports")
    events = _read_csv(run_dir, "Events")
    panel, _, _ = _build_ue_panel(connected, _read_csv(run_dir, "UEReports-idle"))
    panel = panel.dropna(subset=[TIME]).copy()
    panel["_sec"] = np.rint(panel[TIME].to_numpy(dtype=float) / 1000.0).astype(np.int64)
    return panel, connected, events


def _run_metrics(task: Tuple[str, str, int, str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    topology, controller, seed, run_path = task
    run_dir = Path(run_path)
    panel, connected, events = _panel(run_dir)
    first, last = int(panel["_sec"].min()), int(panel["_sec"].max())

    handovers = _robot_handovers(events)
    in_ho = np.zeros(last - first + 1, dtype=bool)
    for second, _ in handovers:
        low, high = max(first, second + HO_WINDOW_S[0]), min(last, second + HO_WINDOW_S[1])
        if low <= high:
            in_ho[low - first:high - first + 1] = True
    panel["_window"] = np.where(in_ho[panel["_sec"].to_numpy() - first], "ho", "ss")

    commands = 0
    if controller == "xapp":
        start_ms = int(pd.to_numeric(connected[TIME], errors="coerce").min())
        commands = int(_probe_metrics(run_dir, start_ms, events).get("xapp_commands", 0))
    metrics: Dict[str, Any] = {
        "topology": topology, "controller": controller, "seed": seed, "run_dir": str(run_dir),
        "xapp_commands": commands, "xapp_intervened": commands > 0, "robot_ho_count": len(handovers),
        "ho_window_seconds": int(in_ho.sum()), "steady_state_seconds": int((~in_ho).sum()),
    }

    robot = panel[panel["Viavi.UE.Name"] == ROBOT]
    others = panel[panel["_cohort"] != "robot"]
    for window in WINDOWS:
        rob = robot[robot["_window"] == window]
        oth = others[others["_window"] == window]
        qos = oth.loc[oth["_connected"] == 1, "_qos"].dropna()
        metrics.update({
            f"robot_ul_mean_mbps_{window}": _mean(rob.loc[rob["_connected"] == 1, "_ul"]),
            # idle seconds carry 0 Mbps and count as outage
            f"robot_ul_outage_pct_{window}": _share(rob["_ul"].dropna() < ROBOT_UL_OUTAGE_MBPS),
            f"others_dl_attain_pct_{window}": _mean(oth["_target_ratio_capped"]) * 100,
            f"others_qos_le5_pct_{window}": _share(qos <= 5),
            f"legacy_dl_attain_pct_{window}": _mean(oth.loc[oth["_cohort"] == "legacy_ue", "_target_ratio_capped"]) * 100,
            f"border_dl_attain_pct_{window}": _mean(oth.loc[oth["_cohort"] == "a5_added", "_target_ratio_capped"]) * 100,
        })
        for name, frame in oth.groupby("Viavi.UE.Name"):
            metrics[f"ue__{name}__dl_attain_pct_{window}"] = _mean(frame["_target_ratio_capped"]) * 100

    ho_seconds = [second for second, _ in handovers]
    robot_ul = robot[robot["_connected"] == 1].groupby("_sec")["_ul"].mean()
    others_attain = others.groupby("_sec")["_target_ratio_capped"].mean() * 100
    series = {
        "robot_ul_mbps": _window_profile(robot_ul, ho_seconds),
        "others_attain_pct": _window_profile(others_attain, ho_seconds),
    }
    profile = [
        {"topology": topology, "controller": controller, "seed": seed, "offset_s": int(offset),
         **{name: float(values[i]) for name, values in series.items()}}
        for i, offset in enumerate(range(PROFILE_S[0], PROFILE_S[1] + 1))
    ]
    return metrics, profile


def _pair_incumbents(task: Tuple[str, int, str, str]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Users already in the robot's target cell, defined once per pair from the baseline run: the other UEs
    on that cell 3 s before the robot arrives (start of the lab pre-HO window). The same UEs are followed by
    name in both arms, so UEs the xApp moved into that cell earlier do not change the group.
    The xApp-arm handover is matched by target cell within +-2 s (both arms share the epoch clock)."""
    topology, seed, off_dir, on_dir = task
    arms: Dict[str, pd.DataFrame] = {}
    handovers: Dict[str, List[Tuple[int, str]]] = {}
    for arm, path in (("noxapp", off_dir), ("xapp", on_dir)):
        panel, _, events = _panel(Path(path))
        arms[arm] = panel[panel["_cohort"] != "robot"]
        handovers[arm] = _robot_handovers(events)
    ratios: Dict[str, List[np.ndarray]] = {arm: [] for arm in arms}
    profiles: Dict[str, List[np.ndarray]] = {arm: [] for arm in arms}
    counts, matched = [], 0
    connected = arms["noxapp"][arms["noxapp"]["_connected"] == 1]
    for second, target in handovers["noxapp"]:
        names = set(connected.loc[
            (connected["_sec"] == second + INCUMBENT_OFFSET_S) & (connected["Viavi.Cell.Name"] == target), "Viavi.UE.Name"
        ])
        counts.append(len(names))
        candidates = [s for s, cell in handovers["xapp"] if cell == target and abs(s - second) <= 2]
        if not names or not candidates:
            continue
        matched += 1
        times = {"noxapp": second, "xapp": min(candidates, key=lambda s: abs(s - second))}
        for arm, others in arms.items():
            theirs = others[others["Viavi.UE.Name"].isin(names)]
            start = times[arm]
            window = theirs[theirs["_sec"].between(start + HO_WINDOW_S[0], start + HO_WINDOW_S[1])]
            ratios[arm].append(window["_target_ratio_capped"].dropna().to_numpy())
            profiles[arm].append(_window_profile(theirs.groupby("_sec")["_target_ratio_capped"].mean() * 100, [start]))
    metrics, profile_rows = [], []
    offsets = range(PROFILE_S[0], PROFILE_S[1] + 1)
    for arm in arms:
        values = np.concatenate(ratios[arm]) if ratios[arm] else np.array([])
        metrics.append({
            "topology": topology, "controller": arm, "seed": seed,
            "incumbent_dl_attain_pct_ho": float(values.mean() * 100) if len(values) else np.nan,
            "incumbent_count_per_ho": float(np.mean(counts)) if counts else np.nan,
            "incumbent_matched_hos": matched,
        })
        mean_profile = _nanmean_rows(np.vstack(profiles[arm])) if profiles[arm] else np.full(len(offsets), np.nan)
        profile_rows.extend(
            {"topology": topology, "controller": arm, "seed": seed, "offset_s": offset,
             "incumbent_attain_pct": float(mean_profile[i])}
            for i, offset in enumerate(offsets)
        )
    return metrics, profile_rows


def _tasks() -> List[Tuple[str, str, int, str]]:
    tasks = []
    for topology in TOPOLOGIES:
        for controller in CONTROLLERS:
            for run_dir in sorted((DATASETS[controller] / topology).glob("seed_*")):
                if (run_dir / "DONE").exists():
                    tasks.append((topology, controller, int(run_dir.name.removeprefix("seed_")), str(run_dir)))
    return tasks


def _pair_tasks(tasks: Sequence[Tuple[str, str, int, str]]) -> List[Tuple[str, int, str, str]]:
    paths = {(topology, controller, seed): path for topology, controller, seed, path in tasks}
    return [
        (topology, seed, path, paths[(topology, "xapp", seed)])
        for (topology, controller, seed), path in sorted(paths.items())
        if controller == "noxapp" and (topology, "xapp", seed) in paths
    ]


def _set_ho_window(window: Tuple[int, int]) -> None:
    global HO_WINDOW_S
    HO_WINDOW_S = (int(window[0]), int(window[1]))


def _collect(output_dir: Path, workers: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    tasks = _tasks()
    pair_tasks = _pair_tasks(tasks)
    print(f"Reading {len(tasks):,} runs ({len(pair_tasks):,} pairs) with {workers} workers, "
          f"HO window {HO_WINDOW_S[0]:+d}..{HO_WINDOW_S[1]:+d} s ...", flush=True)
    records, profiles, incumbents, incumbent_profiles = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=_set_ho_window, initargs=(HO_WINDOW_S,)) as pool:
        for metrics, profile in pool.map(_run_metrics, tasks, chunksize=8):
            records.append(metrics)
            profiles.extend(profile)
        for metrics, profile in pool.map(_pair_incumbents, pair_tasks, chunksize=8):
            incumbents.extend(metrics)
            incumbent_profiles.extend(profile)
    keys = ["topology", "controller", "seed"]
    runs = pd.DataFrame(records).merge(pd.DataFrame(incumbents), on=keys, how="left").sort_values(keys)
    profile_frame = (
        pd.DataFrame(profiles).merge(pd.DataFrame(incumbent_profiles), on=[*keys, "offset_s"], how="left")
        .sort_values([*keys, "offset_s"])
    )
    runs.to_csv(output_dir / "windowed_run_metrics.csv", index=False)
    profile_frame.to_csv(output_dir / "ho_aligned_profiles.csv", index=False)
    return runs, profile_frame


# --------------------------------------------------------------------------- statistics


def _kpi_specs(runs: pd.DataFrame) -> List[Tuple[str, str, str, bool]]:
    """(metric, name, unit, higher is better) for BASE_KPIS and one throughput KPI per named UE."""
    specs = []
    for base, name, unit, higher in BASE_KPIS:
        for window in WINDOWS:
            if f"{base}_{window}" in runs:
                specs.append((f"{base}_{window}", name, unit, higher))
    for base in sorted({column.rsplit("_", 1)[0] for column in runs if column.startswith("ue__")}):
        ue = base.split("__")[1]
        for window in WINDOWS:
            specs.append((f"{base}_{window}", f"{ue}: throughput, % of demand", "demand", True))
    return specs


def _register_directions(specs: Sequence[Tuple[str, str, str, bool]]) -> None:
    """analyze_xapp_results orients gains through these module-level sets."""
    for metric, _, _, higher in specs:
        (ax.HIGHER_IS_BETTER if higher else ax.LOWER_IS_BETTER).add(metric)


def _placebo(runs: pd.DataFrame, specs: Sequence[Tuple[str, str, str, bool]]) -> pd.DataFrame:
    """Paired test on the pairs without any xApp command: the two arms should not differ there."""
    rows = []
    for topology in TOPOLOGIES:
        pairs = _seed_pairs(runs, topology, [metric for metric, *_ in specs])
        quiet = ~pairs["intervened"].to_numpy()
        for metric, name, unit, _ in specs:
            if f"{metric}_on" not in pairs:
                continue
            on = pairs[f"{metric}_on"].to_numpy()[quiet]
            off = pairs[f"{metric}_off"].to_numpy()[quiet]
            valid = np.isfinite(on) & np.isfinite(off)
            if valid.sum() < 2:
                continue
            rows.append({
                "topology": topology, "metric": metric, "kpi": name, "unit": unit, "n_pairs": int(valid.sum()),
                "mean_difference": float((on[valid] - off[valid]).mean()),
                "p_value": _paired_p_value(on[valid], off[valid]),
            })
    return pd.DataFrame(rows)


def _effects(runs: pd.DataFrame, specs: Sequence[Tuple[str, str, str, bool]], placebo: pd.DataFrame,
             iterations: int, seed: int) -> pd.DataFrame:
    """Paired change per KPI (analyze_xapp_results._scorecard), with a stricter verdict: a change counts as a
    benefit or a cost only if the Wilcoxon test is significant, the 95% CI excludes 0, and the change is more
    than twice the arm bias (mean difference between the arms in the pairs without any xApp command)."""
    kpis = [(name, metric, name, SCORECARD_UNITS[unit]) for metric, name, unit, _ in specs]
    effects = pd.concat(
        [_scorecard(runs, kpis, population, iterations, np.random.default_rng(seed))
         for population in ("runs_with_commands", "all_runs")],
        ignore_index=True,
    )
    effects["base_metric"] = effects["metric"].str.rsplit("_", n=1).str[0]
    effects["window"] = effects["metric"].str.rsplit("_", n=1).str[1]
    effects = effects.merge(
        placebo[["topology", "metric", "mean_difference"]].rename(columns={"mean_difference": "arm_bias"}),
        on=["topology", "metric"], how="left",
    )
    change = effects["mean_xapp"] - effects["mean_no_xapp"]
    significant = (
        (effects["p_value"] < ALPHA)
        & ((effects["change_ci95_low"] > 0) | (effects["change_ci95_high"] < 0))
        & (effects["arm_bias"].isna() | (change.abs() > 2 * effects["arm_bias"].abs()))
    )
    oriented = change * effects["metric"].map(ax._direction)
    effects["verdict_wilcoxon_only"] = effects["verdict"]
    effects["verdict"] = np.where(significant, np.where(oriented > 0, "benefit", "cost"), "no clear change")
    return effects


# --------------------------------------------------------------------------- tables


SYMBOLS = {"benefit": "▲", "cost": "▼", "no clear change": "≈"}


def _value(value: float, unit: str) -> str:
    if not np.isfinite(value):
        return "-"
    return f"{value:.1f}" if unit == "Mbps" else f"{value:.1f}%"


def _change(row: Any) -> str:
    if row.change_unit == "pp":
        return f"{row.change:+.1f} pts {SYMBOLS[row.verdict]}"
    return f"{row.change:+.1f}% {SYMBOLS[row.verdict]}"


def _table_rows(topology: str) -> List[str]:
    rows = ["robot_ul_mean_mbps", "robot_ul_outage_pct"]
    if topology == "original":
        rows += [f"ue__{name}__dl_attain_pct" for name in SIX_UES]
    else:
        rows += ["legacy_dl_attain_pct", "border_dl_attain_pct"]
    return rows + ["others_dl_attain_pct", "others_qos_le5_pct", "incumbent_dl_attain_pct"]


def _results_table(effects: pd.DataFrame, topology: str) -> pd.DataFrame:
    card = effects[(effects.topology == topology) & (effects.population == "runs_with_commands")]
    units = {base: unit for base, _, unit, _ in BASE_KPIS}
    rows = []
    for base in _table_rows(topology):
        match = card[card.base_metric == base]
        if match.empty:
            continue
        unit = units.get(base, "demand")
        row = {"kpi": match.iloc[0].kpi, "n_pairs": int(match.iloc[0].n_pairs)}
        for window in WINDOWS:
            cell = match[match.window == window]
            if cell.empty:
                row.update({f"{window}_without_to_with": "-", f"{window}_change": "-"})
                continue
            cell = cell.iloc[0]
            row.update({
                f"{window}_without_xapp": cell.mean_no_xapp,
                f"{window}_with_xapp": cell.mean_xapp,
                f"{window}_without_to_with": f"{_value(cell.mean_no_xapp, unit)} → {_value(cell.mean_xapp, unit)}",
                f"{window}_change": _change(cell),
                f"{window}_change_ci95": f"[{cell.change_ci95_low:+.1f}, {cell.change_ci95_high:+.1f}]",
                f"{window}_p_value": cell.p_value,
            })
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown(table: pd.DataFrame) -> str:
    lines = [
        "| What | Around handover: without → with xApp | Change | Rest of the time: without → with xApp | Change |",
        "|---|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r.kpi} | {r.ho_without_to_with} | {r.ho_change} | {r.ss_without_to_with} | {r.ss_change} |"
        for r in table.itertuples(index=False)
    ]
    return "\n".join(lines)


def _actions(run_metrics: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """xApp activity and safety per scenario, from the earlier run_metrics.csv (all 500 runs)."""
    result = {}
    for topology in TOPOLOGIES:
        on = run_metrics[(run_metrics.topology == topology) & (run_metrics.controller == "xapp")]
        off = run_metrics[(run_metrics.topology == topology) & (run_metrics.controller == "noxapp")]
        acted = on["xapp_intervened"].astype(str).str.lower().isin(("true", "1"))
        result[topology] = {
            "runs": len(on),
            "acted": int(acted.sum()),
            "commands": int(on["xapp_commands"].sum()),
            "steady": int(on["steady_state_commands"].sum()),
            "arrival": int(on["target_arrival_commands"].sum()),
            "executed": int(on["xapp_action_success_matched"].sum()),
            "sent": int(on["action_log_sent_commands"].sum()),
            "rlf_off": float(off["radio_link_failure_count"].mean()),
            "rlf_on": float(on["radio_link_failure_count"].mean()),
            "pingpong_off": float(off["ping_pong_30s_count"].mean()),
            "pingpong_on": float(on["ping_pong_30s_count"].mean()),
            "robot_ho_off": float(off["robot_ho_success_count"].mean()),
            "robot_ho_on": float(on["robot_ho_success_count"].mean()),
            "ho_alerted": float(on["robot_ho_events_with_alert_pct"].mean()),
            "alert_lead": float(on["robot_ho_alert_lead_median_s"].median()),
        }
    return result


def _model_performance(model_dir: Path) -> pd.DataFrame:
    rows = []
    for name, metrics_file, csv_file, label, predicted in (
        ("Robot handover in the next 2 s", "robot_ho_metrics.json", "heldout_robot_ho_predictions.csv",
         "robot_ho_next", "robot_ho_predicted"),
        ("Users in the robot's cell will degrade (no handover coming)", "steady_state_qos_metrics.json",
         "heldout_steady_state_predictions.csv", "steady_state_qos_degraded_next", "steady_state_qos_risk_predicted"),
        ("Users in the robot's next cell will degrade when it arrives", "target_cell_qos_metrics.json",
         "heldout_target_cell_event_predictions.csv", "target_cell_qos_degraded_after_robot_ho", "target_cell_qos_risk_predicted"),
    ):
        summary = json.loads((model_dir / metrics_file).read_text())
        heldout = pd.read_csv(model_dir / csv_file, usecols=[label, predicted])
        actual = heldout[label].astype(int).to_numpy() == 1
        guess = heldout[predicted].astype(str).str.lower().isin(("true", "1")).to_numpy()
        rows.append({
            "model": name,
            "held_out_samples": int(summary["test_observations"]),
            "positive_rate_pct": float(summary["test_positive_rate_percent"]),
            "roc_auc": float(summary["separation_score"]),
            "average_precision": float(summary["positive_case_retrieval_score"]),
            "precision_pct": (guess & actual).sum() / guess.sum() * 100 if guess.sum() else np.nan,
            "recall_pct": (guess & actual).sum() / actual.sum() * 100 if actual.sum() else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures


def _style(axis: plt.Axes) -> None:
    _quiet_axis(axis)
    axis.tick_params(labelsize=11)


def _plot_interventions(actions: Dict[str, Dict[str, Any]], path: Path) -> None:
    """How often the xApp acted, and what it did when it acted."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"wspace": 0.35})
    names = [SCENARIOS[t] for t in TOPOLOGIES]
    y = np.arange(len(TOPOLOGIES))[::-1]
    for row, topology in zip(y, TOPOLOGIES):
        a = actions[topology]
        acted_pct = a["acted"] / a["runs"] * 100
        left.barh(row, acted_pct, color=XAPP_COLOR, height=0.55)
        left.barh(row, 100 - acted_pct, left=acted_pct, color=NEUTRAL_COLOR, height=0.55)
        left.text(acted_pct / 2, row, f"acted\n{a['acted']} trips ({acted_pct:.0f}%)", ha="center", va="center",
                  color="white", fontsize=11, fontweight="bold")
        left.text(acted_pct + (100 - acted_pct) / 2, row, f"did nothing\n{a['runs'] - a['acted']} trips",
                  ha="center", va="center", color=INK, fontsize=11)
        steady, arrival = a["steady"] / a["acted"], a["arrival"] / a["acted"]
        right.barh(row, steady, color=XAPP_COLOR, height=0.55)
        right.barh(row, arrival, left=steady, color=SECOND_COLOR, height=0.55)
        right.text(steady + arrival + 0.1, row,
                   f"{a['commands'] / a['acted']:.1f} users moved per trip\n{a['executed']} of {a['sent']} moves carried out",
                   ha="left", va="center", color=INK, fontsize=11)
    left.set_xlim(0, 100)
    left.set_yticks(y, names, fontsize=12)
    left.set_xlabel("% of the 500 simulated trips", color=INK_SECONDARY, fontsize=11)
    left.set_title("In how many trips did the xApp act?", loc="left", fontsize=13, color=INK)
    right.set_yticks(y, names, fontsize=12)
    right.set_xlim(0, 8.5)
    right.set_xlabel("Users moved to another cell, per trip where the xApp acted", color=INK_SECONDARY, fontsize=11)
    right.set_title("What did it do when it acted?", loc="left", fontsize=13, color=INK)
    right.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=XAPP_COLOR), plt.Rectangle((0, 0), 1, 1, color=SECOND_COLOR)],
        labels=["moved a user out of the robot's cell", "made room in the cell the robot enters next"],
        loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, frameon=False, fontsize=10.5,
    )
    for axis in (left, right):
        _style(axis)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="y", visible=False)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _profile_means(profiles: pd.DataFrame, runs: pd.DataFrame, series: str) -> Dict[Tuple[str, str], pd.Series]:
    acted = runs[(runs.controller == "xapp") & runs.xapp_intervened][["topology", "seed"]]
    data = profiles.merge(acted, on=["topology", "seed"])
    return {
        (topology, controller): group.groupby("offset_s")[series].mean()
        for (topology, controller), group in data.groupby(["topology", "controller"])
    }


def _before_after_notes(profiles: pd.DataFrame, runs: pd.DataFrame, series: str) -> Dict[str, str]:
    """Plain averages of the two curves before the robot arrives and after the handover window."""
    means = _profile_means(profiles, runs, series)
    notes = {}
    for topology in TOPOLOGIES:
        off, on = means.get((topology, "noxapp")), means.get((topology, "xapp"))
        if off is None or on is None:
            continue
        before = slice(PROFILE_S[0], HO_WINDOW_S[0] - 1)
        after = slice(HO_WINDOW_S[1] + 1, PROFILE_S[1])
        notes[topology] = (
            f"Before it arrives: {off.loc[before].mean():.0f}% → {on.loc[before].mean():.0f}%\n"
            f"After the window: {off.loc[after].mean():.0f}% → {on.loc[after].mean():.0f}%"
        )
    return notes


def _effect_text(effects: pd.DataFrame, topology: str, base: str) -> List[str]:
    card = effects[(effects.topology == topology) & (effects.population == "runs_with_commands") & (effects.base_metric == base)]
    lines = []
    for window, label in WINDOWS.items():
        cell = card[card.window == window]
        if not cell.empty:
            lines.append(f"{label}: {_change(cell.iloc[0])}")
    return lines


def _plot_curves(
    profiles: pd.DataFrame, runs: pd.DataFrame, effects: pd.DataFrame, series: str, base: str,
    title: str, ylabel: str, path: Path, notes: Dict[str, str] | None = None, from_zero: bool = True,
) -> None:
    """One panel per scenario: mean curve around the robot's handover, without vs. with the xApp."""
    means = _profile_means(profiles, runs, series)
    fig, axes = plt.subplots(1, len(TOPOLOGIES), figsize=(14, 4.9), sharey=False)
    for axis, topology in zip(axes, TOPOLOGIES):
        _style(axis)
        axis.axvspan(*HO_WINDOW_S, color=REFERENCE_BOX_COLOR, zorder=0)
        axis.axvline(0, color=AXIS_COLOR, linewidth=1, linestyle=":", zorder=1)
        top = 0.0
        for controller, color, width in (("noxapp", BASELINE_COLOR, 2.0), ("xapp", XAPP_COLOR, 2.6)):
            curve = means.get((topology, controller))
            if curve is not None:
                axis.plot(curve.index, curve.to_numpy(), color=color, linewidth=width, zorder=3)
                top = max(top, float(np.nanmax(curve.to_numpy())))
        axis.set_ylim(0 if from_zero else None, top * 1.45)
        axis.set_xlim(*PROFILE_S)
        axis.text((HO_WINDOW_S[0] + HO_WINDOW_S[1]) / 2, top * 1.42, "handover\nwindow", ha="center", va="top",
                  fontsize=10, color=INK_SECONDARY)
        lines = _effect_text(effects, topology, base)
        if notes and topology in notes:
            lines.append(notes[topology])
        axis.text(0.02, 0.97, "\n".join(lines), transform=axis.transAxes, ha="left", va="top", fontsize=11.5,
                  color=INK, linespacing=1.5)
        name = SCENARIOS[topology]
        axis.set_title(name[:1].upper() + name[1:], loc="left", fontsize=13, color=INK)
        axis.set_xlabel("Seconds before (−) and after (+) the robot's handover", color=INK_SECONDARY, fontsize=11)
        axis.set_ylabel(ylabel, color=INK_SECONDARY, fontsize=11)
    fig.legend(
        handles=[Line2D([], [], color=BASELINE_COLOR, linewidth=2.0), Line2D([], [], color=XAPP_COLOR, linewidth=2.6)],
        labels=["Without xApp", "With xApp (NDT in the loop)"],
        loc="upper right", ncol=2, frameon=False, fontsize=11.5, bbox_to_anchor=(0.99, 1.0),
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=14.5, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=180)
    plt.close(fig)


# --------------------------------------------------------------------------- report


def _write_report(
    output_dir: Path, tables: Dict[str, pd.DataFrame], effects: pd.DataFrame, placebo: pd.DataFrame,
    actions: Dict[str, Dict[str, Any]], models: pd.DataFrame, figures: Dict[str, Path],
) -> Path:
    def cell(topology: str, base: str, window: str) -> Any:
        match = effects[(effects.topology == topology) & (effects.population == "runs_with_commands")
                        & (effects.base_metric == base) & (effects.window == window)]
        return match.iloc[0]

    def pct(topology: str, base: str, window: str) -> str:
        """Relative change in % of the baseline mean, unsigned."""
        row = cell(topology, base, window)
        return f"{abs(row.mean_xapp - row.mean_no_xapp) / abs(row.mean_no_xapp) * 100:.0f}%"

    def signed(topology: str, base: str, window: str) -> str:
        return _change(cell(topology, base, window)).rsplit(" ", 1)[0]

    o, a = actions["original"], actions["a5"]
    outage = cell("original", "robot_ul_outage_pct", "ho")
    baseline_attain = cell("original", "others_dl_attain_pct", "ss").mean_no_xapp
    summary = [
        f"- **The xApp acts in about 1 trip out of 3** ({o['acted']} of {o['runs']} with 6 other users, "
        f"{a['acted']} of {a['runs']} with 16). When it acts, it moves {o['commands'] / o['acted']:.1f} "
        f"(6 users) or {a['commands'] / a['acted']:.1f} (16 users) users to the other cell per trip.",
        f"- **The robot gets more uplink**: {signed('original', 'robot_ul_mean_mbps', 'ho')} around its handovers and "
        f"{signed('original', 'robot_ul_mean_mbps', 'ss')} the rest of the time (6 other users); "
        f"{signed('a5', 'robot_ul_mean_mbps', 'ho')} / {signed('a5', 'robot_ul_mean_mbps', 'ss')} with 16. "
        "The robot's uplink (its video) is what the GBR did not protect.",
        f"- **The robot's uplink is cut less often**: with 6 other users, around handovers it is almost cut "
        f"{outage.mean_no_xapp:.1f}% of the time without the xApp and {outage.mean_xapp:.1f}% with it "
        f"({pct('original', 'robot_ul_outage_pct', 'ho')} less).",
        f"- **Other users pay a small price**: their throughput is {pct('original', 'others_dl_attain_pct', 'ss')} "
        f"lower (6 users) and {pct('a5', 'others_dl_attain_pct', 'ss')} lower (16 users). Even without the xApp they "
        f"get only about {baseline_attain:.0f}% of what they ask for: the network is full, and moving users can only "
        "share the shortage differently, not remove it.",
        "- **The users already in the cell the robot enters pay first, then recover faster**: before the robot "
        "arrives they get less (only two cells are switched on, so every user the xApp moves away from the robot "
        "lands in the cell the robot enters next); around and after the robot's arrival they do better "
        f"({signed('original', 'incumbent_dl_attain_pct', 'ho')} with 6 users, "
        f"{signed('a5', 'incumbent_dl_attain_pct', 'ho')} with 16). On balance the early loss is larger (figure 4).",
        f"- **It is safe**: {o['executed'] + a['executed']:,} of {o['sent'] + a['sent']:,} moves were carried out; "
        "no extra radio-link failures, no ping-pong handovers, and the robot's own handovers are unchanged.",
    ]

    sections = []
    for number, topology in enumerate(TOPOLOGIES, start=1):
        act = actions[topology]
        sections.append(
            f"### Table {number}: {SCENARIOS[topology]} "
            f"({act['acted']} trips where the xApp acted, each compared with the same trip without it)\n\n"
            f"{_markdown(tables[topology])}\n"
        )

    model_lines = "\n".join(
        f"| {r.model} | {r.held_out_samples:,} | {r.roc_auc:.3f} | {r.precision_pct:.0f}% | {r.recall_pct:.0f}% |"
        for r in models.itertuples(index=False)
    )
    flagged = {t: int((placebo[placebo.topology == t].p_value < ALPHA).sum()) for t in TOPOLOGIES}
    tested = {t: int((placebo.topology == t).sum()) for t in TOPOLOGIES}
    report = output_dir / "D52_UC1_RESULTS.md"
    report.write_text(
        "# UC1 Scenario 1: what the xApp changes (D5.2 numbers)\n\n"
        "## In short\n\n" + "\n".join(summary) + "\n\n"
        "## What was compared\n\n"
        "- **Same trip twice**: each simulated robot trip (500 per scenario, different user positions and robot "
        "path jitter) was run once without and once with the xApp. Everything else is the same, so the "
        "differences come from the xApp (apart from small simulator noise, see the fine print).\n"
        "- **Two scenarios**: 6 other users (each asking for 50 Mbps), and 16 other users (the same six plus ten "
        "asking for 5 Mbps, on the border between the two cells).\n"
        f"- **Two moments**: *around handover* = {-HO_WINDOW_S[0]} s before to {HO_WINDOW_S[1]} s after each robot "
        f"handover{' (the same windows as the D4.2 lab tests)' if HO_WINDOW_S == (-3, 14) else ''}; "
        "*rest of the time* = everything else.\n"
        "- The tables use the trips where the xApp acted. In the other trips it did nothing, and the two runs "
        "show no real difference.\n\n"
        "## Figures\n\n"
        f"1. `{figures['interventions'].relative_to(output_dir)}`: how often the xApp acted and what it did.\n"
        f"2. `{figures['robot'].relative_to(output_dir)}`: the robot's uplink before, during and after a handover. "
        "The blue line (with xApp) is above the grey one almost everywhere.\n"
        f"3. `{figures['others'].relative_to(output_dir)}`: all other users. The blue line is slightly below: a small, "
        "steady cost.\n"
        f"4. `{figures['incumbents'].relative_to(output_dir)}`: users already in the cell the robot enters. With the "
        "xApp they start lower (users were moved into their cell earlier) and recover faster after the robot arrives. "
        "The numbers in the panels are plain averages of the curves before and after the handover window.\n\n"
        "## Results\n\n"
        "▲ better with the xApp, ▼ worse, ≈ no clear change. Throughput changes are in % of the value without the "
        "xApp; time shares change in percentage points (pts).\n\n"
        + "\n".join(sections) + "\n"
        "## Is it safe?\n\n"
        "| | 6 other users | 16 other users |\n|---|---|---|\n"
        f"| Trips where the xApp acted | {o['acted']} / {o['runs']} | {a['acted']} / {a['runs']} |\n"
        f"| Users moved per trip where it acted | {o['commands'] / o['acted']:.1f} | {a['commands'] / a['acted']:.1f} |\n"
        f"| Moves carried out | {o['executed']} / {o['sent']} | {a['executed']} / {a['sent']} |\n"
        f"| Radio-link failures per trip, without → with | {o['rlf_off']:.3f} → {o['rlf_on']:.3f} | "
        f"{a['rlf_off']:.3f} → {a['rlf_on']:.3f} |\n"
        f"| Ping-pong handovers (back within 30 s) per trip | {o['pingpong_off']:.0f} → {o['pingpong_on']:.0f} | "
        f"{a['pingpong_off']:.0f} → {a['pingpong_on']:.0f} |\n"
        f"| Robot handovers per trip | {o['robot_ho_off']:.2f} → {o['robot_ho_on']:.2f} | "
        f"{a['robot_ho_off']:.2f} → {a['robot_ho_on']:.2f} |\n\n"
        "## How good are the predictions?\n\n"
        f"- **Live, inside the xApp**: {o['ho_alerted']:.1f}% (6 users) and {a['ho_alerted']:.1f}% (16 users) of robot "
        f"handovers were announced in advance, typically {o['alert_lead']:.0f} s ahead (the model looks 2 s ahead).\n"
        "- **Offline, on test trips the models never saw** (training campaign, split by trip):\n\n"
        "| The model predicts | Test samples | ROC AUC | Precision | Recall |\n|---|---:|---:|---:|---:|\n"
        f"{model_lines}\n\n"
        "## Terms\n\n"
        "- **Robot uplink**: the robot's video/telemetry towards the operator (offered 20 Mbps).\n"
        f"- **Uplink almost cut**: a second with robot uplink below {ROBOT_UL_OUTAGE_MBPS:g} Mbps (5% of 20 Mbps, the "
        "D4.2 lab outage rule). The simulator's own handover gap (71 ms) is too short to see at 1 s resolution.\n"
        "- **% of demand**: the throughput a user receives divided by what it asks for (capped at 100%).\n"
        "- **Very poor service**: simulator QoS score ≤ 5.\n"
        "- **Users already in the cell the robot enters**: the other users in that cell 3 s before the robot "
        "arrives, taken from the trip without the xApp and followed in both trips.\n\n"
        "## Fine print\n\n"
        f"- ▲/▼ requires all three: paired Wilcoxon test p < {ALPHA}; the 95% bootstrap interval of the change "
        "excludes zero; the change is more than twice the difference between the two campaigns in trips where "
        "the xApp did nothing (that difference comes from simulator noise: paired trips drift apart from the first "
        f"seconds even without any command; {flagged['original']} of {tested['original']} KPIs (6 users) and "
        f"{flagged['a5']} of {tested['a5']} (16 users) show a small but detectable drift). Intervals and p-values "
        "are in `d52_results_*_users.csv` and `d52_effects.csv`.\n"
        "- Files: `windowed_run_metrics.csv` (one row per trip), `ho_aligned_profiles.csv` (curves), "
        "`d52_effects.csv` (all KPIs, incl. all 500 trips), `placebo_check.csv`, `model_heldout_performance.csv`.\n"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/d52_uc1_results"))
    parser.add_argument("--run-metrics", type=Path, default=Path("outputs/xapp_simulator_evaluation/run_metrics.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/decision_policy_target_cell_2000ms"))
    parser.add_argument("--from-cache", action="store_true", help="Reuse windowed_run_metrics.csv and ho_aligned_profiles.csv.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--ho-window", type=int, nargs=2, default=list(HO_WINDOW_S), metavar=("START", "END"),
                        help="HO window in s around each robot HO (default -3 14, the D4.2 lab windows).")
    args = parser.parse_args()
    _set_ho_window(tuple(args.ho_window))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    figure_dir = args.output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    if args.from_cache:
        runs = pd.read_csv(args.output_dir / "windowed_run_metrics.csv")
        profiles = pd.read_csv(args.output_dir / "ho_aligned_profiles.csv")
    else:
        runs, profiles = _collect(args.output_dir, args.workers)
    runs["xapp_intervened"] = runs["xapp_intervened"].astype(str).str.lower().isin(("true", "1"))

    specs = _kpi_specs(runs)
    _register_directions(specs)
    placebo = _placebo(runs, specs)
    placebo.to_csv(args.output_dir / "placebo_check.csv", index=False)
    effects = _effects(runs, specs, placebo, args.bootstrap_iterations, args.random_state)
    effects.to_csv(args.output_dir / "d52_effects.csv", index=False)
    tables = {}
    for topology in TOPOLOGIES:
        tables[topology] = _results_table(effects, topology)
        tables[topology].to_csv(args.output_dir / f"d52_results_{SCENARIOS[topology].split()[0]}_users.csv", index=False)
    actions = _actions(pd.read_csv(args.run_metrics))
    models = _model_performance(args.model_dir)
    models.to_csv(args.output_dir / "model_heldout_performance.csv", index=False)

    for stale in ("01_scorecard_6_other_UEs.png", "02_scorecard_16_other_UEs.png", "03_ho_aligned_profiles.png"):
        (figure_dir / stale).unlink(missing_ok=True)
    for stale in ("d52_scorecard.csv", "d52_table_6_ues.csv", "d52_table_16_ues.csv", "xapp_actions_safety.csv"):
        (args.output_dir / stale).unlink(missing_ok=True)

    figures = {
        "interventions": figure_dir / "01_how_often_the_xapp_acts.png",
        "robot": figure_dir / "02_robot_uplink.png",
        "others": figure_dir / "03_other_users.png",
        "incumbents": figure_dir / "04_users_in_the_cell_the_robot_enters.png",
    }
    _plot_interventions(actions, figures["interventions"])
    _plot_curves(
        profiles, runs, effects, "robot_ul_mbps", "robot_ul_mean_mbps",
        "The robot gets more uplink with the xApp, most of all right after its handover",
        "Robot uplink [Mbps]", figures["robot"],
    )
    _plot_curves(
        profiles, runs, effects, "others_attain_pct", "others_dl_attain_pct",
        "Other users pay a small, steady price",
        "Throughput, % of what they ask for", figures["others"],
    )
    _plot_curves(
        profiles, runs, effects, "incumbent_attain_pct", "incumbent_dl_attain_pct",
        "Users in the cell the robot enters: lower before it arrives, better after",
        "Throughput, % of what they ask for", figures["incumbents"],
        notes=_before_after_notes(profiles, runs, "incumbent_attain_pct"),
    )
    report = _write_report(args.output_dir, tables, effects, placebo, actions, models, figures)
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
