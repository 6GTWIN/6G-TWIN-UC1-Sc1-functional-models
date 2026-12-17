# Robot Handover and UE QoS Policy Methodology

The workflow in `HO_prediction_and_decision.py` evaluates two mutually exclusive operating modes for the two-cell robot-dog scenario:

1. **Steady state:** if robot-HO probability is below threshold, predict QoS degradation for UEs sharing the robot's current cell. If risk is high, an eligible degraded UE may be moved to the other cell.
2. **Robot arrival:** if robot-HO probability reaches threshold, evaluate QoS degradation for incumbent UEs in the robot's candidate target cell. If risk is high, an eligible incumbent may be moved back to the robot's current/source cell.

The offline workflow trains and evaluates these predictors; it does not execute handovers or prove that forcing a UE improves outcomes.

## 1. Robot handover prediction

- Input rows are built from robot, neighbor, cell, and same-serving-cell measurements in the per-run dataset.
- The target is whether a successful robot handover occurs in `(t, t + horizon]`.
- The default lead horizon is 2000 ms; compare 1000 ms and 2000 ms runs rather than assuming the shorter horizon is better.
- Training and held-out evaluation are split by complete run. Imputation medians are learned from training runs only.

## 2. Candidate target-cell selection

For each successful historical robot handover, the offline builder takes the robot's strongest measured neighbor at the pre-HO decision timestamp. The sample is retained only when that candidate matches the actual event destination. The model inputs are available before the HO: candidate-cell load and capacity, incumbent UE count and QoS/throughput/radio aggregates, robot link measurements, and the projected connected-UE count after adding the robot.

The dataset's `RRU.PrbUsedDl` values can exceed `RRU.PrbTotDl` (for example, 133 versus 100), so the workflow does not add UE-level PRB readings or present a projected PRB-utilization percentage. Cell PRB KPIs remain available as raw model inputs and are plotted in their reported units. The projected UE count is a simple estimate, not a simulator-grade resource allocation model.

## 3. Target-cell QoS outcome and model

Target-cell training samples are event-aligned. Incumbent UEs are those served by the destination cell 1000 ms before the robot HO and still present there 1000 ms after the HO. The label is positive when their mean QoS score decreases by at least 10 points across those snapshots. The post-HO measurements are labels only; they are never model inputs. Mean incumbent DL-throughput change is also exported as a diagnostic, but it is not part of the label.

The QoS model is trained only on successful robot-HO event samples, with the same run-level holdout as the robot-HO model. In a live decision workflow, the robot-HO probability must pass its threshold before the target-cell risk probability is considered. A proposed action opportunity is recorded when both probabilities pass their configured thresholds.

## 4. Steady-state same-cell QoS model

The steady-state model reuses the future same-cell QoS label from `HO_prediction.py`: within the selected horizon, the label is positive when a same-cell UE QoS score reaches `<= 5` or mean same-cell DL throughput falls by more than 20% relative to the current mean. Samples are restricted to `robot_ho_next == 0`, meaning no successful robot HO occurs within that same horizon. This keeps an impending change of robot serving cell from contaminating the steady-state target.

The model uses the robot/current-serving-cell and same-cell UE aggregate features available at decision time. It is trained and tested on the same run-level split as robot-HO prediction, with imputation medians learned only from training runs. In the xApp, this branch is selected only while robot-HO probability is below threshold. Candidate UEs are currently connected in the robot's serving cell and are ranked by low current QoS score, then throughput. They are moved to a measured alternative cell only if source-link RSRP is at least -110 dBm and SINR at least -5 dB.

## 5. Shared action safeguards

Both modes issue at most one command per decision and wait one second before reconsidering. The current cap is two attempted UE handovers per active trigger. The target-cell arrival mode moves incumbents from the candidate destination back to the robot's source cell; the steady-state mode moves a low-QoS UE from the robot's current cell to an alternative neighbor. Both use the same conservative radio thresholds. The runner may still reject commands or the radio link may fail; a backoff is not a guarantee against RLF.

## 6. Outputs for later ADK comparison

Each run writes horizon-specific artifacts under `outputs/decision_policy_target_cell_<horizon>ms/` by default:

- `robot_ho_next.joblib` and `target_cell_qos_degraded_after_robot_ho.joblib`, including training-only feature medians.
- `steady_state_qos_degraded_next.joblib`: current-cell QoS-risk model trained only on no-robot-HO windows.
- `heldout_robot_ho_predictions.csv`: per-observation held-out robot-HO probability and actual future-event label.
- `heldout_steady_state_predictions.csv`: held-out actual no-HO windows, steady-state risk scores, actual same-cell QoS labels, and prediction-only action opportunities.
- `heldout_target_cell_event_predictions.csv`: event-aligned successful arrivals with candidate cell, pre-HO load features, both probabilities, observed post-HO QoS outcome, and a prediction-only action opportunity. This table is conditional on an actual arrival and is not a count of every live-time alert. `sim_time_s` is relative to the dataset run's first KPI timestamp for alignment with ADK logs.
- `robot_ho_metrics.json`, `steady_state_qos_metrics.json`, `target_cell_qos_metrics.json`, `prediction_summary.json`, and `PREDICTION_REPORT.md`.
- `figures/`: robot-HO timeline, steady-state same-cell QoS trace, target-cell QoS probability versus observed score change, and reported target-cell PRB usage versus observed QoS change.

Run, for example:

```bash
python HO_prediction_and_decision.py --data-dir dataset --horizon-ms 2000 --init-ms 200 --post-ho-window-ms 1000
```

Use a different output directory for each horizon when comparing 1 s and 2 s forecasts.

## 7. Interpretation and limitations

The data show association around historical robot handovers, not causal effects of a forced UE handover. A QoS drop after robot arrival may also reflect changing radio conditions, traffic, or unrelated events. The event-aligned QoS test set contains only arrivals whose strongest measured candidate matches the actual destination; results should not be generalized to target-cell guesses that differ from that candidate.

The steady-state label is observational and may reflect traffic or radio changes unrelated to robot loading. Target-arrival labels likewise do not establish causality. The figures and CSVs are prediction-only baselines for later ADK comparisons. Validate decisions with paired baseline/intervention simulator runs, aligning by scenario/seed and `sim_time_s`, then compare UE QoS, robot KPIs, cell load, handover success/failure, interruption, packet loss, and ping-pong. Do not interpret predicted action opportunities as measured intervention benefit.
