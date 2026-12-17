# 6G-TWIN UC1 Scenario 1: functional models for robot handover and QoS-aware decisions

This repository contains the AI-based functional models developed by LIST for **Use Case 1, Scenario 1** (NDT-assisted teleoperated driving) of the [6G-TWIN](https://6g-twin.eu/) project.

A teleoperated robot (`Robodog-1`) moves between the cells of a private 5G network. Three Random Forest models predict:

| Model | Question it answers |
|---|---|
| `robot_ho_next` | Will the robot perform a handover within the next 2 s? |
| `steady_state_qos_degraded_next` | If no robot handover is coming, will the other UEs in the robot's cell suffer QoS degradation? |
| `target_cell_qos_degraded_after_robot_ho` | If a robot handover is coming, will the UEs already in the target cell suffer QoS degradation after the robot arrives? |

An xApp uses these predictions to hand over *other* UEs ahead of time to protect their QoS. In steady state, it moves the lowest-QoS UE out of the robot's cell. Before a robot handover, it moves an incumbent UE out of the target cell. Safeguards: the destination must have RSRP ≥ −110 dBm and SINR ≥ −5 dB; at most 2 UEs are moved per trigger, 1 s apart; then a 30 s back-off applies.

The models were trained on synthetic data from the VIAVI AI RAN Scenario Generator (AI RSG), in a scenario representative of the LIST lab: two co-channel cells, a robot UE that moves between them and static UEs. The method, labels and limitations are described in [METHODOLOGY_HO_prediction_and_decision.md](METHODOLOGY_HO_prediction_and_decision.md).

## Contents

| File | Purpose |
|---|---|
| `HO_prediction_and_decision.py` | Trains and evaluates the three models; writes the model files, held-out predictions, metrics and figures |
| `HO_prediction.py` | Shared data loading, labelling and training functions (imported by the script above) |
| `xapp/uc1_xapp.py` | Model-based xApp decision logic (`XApp.decide(obs)` returns handover commands) |
| `METHODOLOGY_HO_prediction_and_decision.md` | Methodology of the functional models |
| `evaluation/analyze_xapp_results.py` | Per-run KPIs of the xApp-on and xApp-off runs and the paired statistics |
| `evaluation/analyze_d52_uc1_results.py` | Results reported in 6G-TWIN D5.2 §4.2.1: around robot handovers and the rest of the time |
| `evaluation/EVALUATION_METHODOLOGY_XAPP.md` | Evaluation protocol |
| `requirements.txt` | Python dependencies |

## Data

The datasets are published on Zenodo: https://doi.org/10.5281/zenodo.25328035. Only the training dataset (505 AI RSG runs) is needed to retrain the models. The training script expects one folder per simulation run, each containing the AI RSG exports at 1 s resolution (`.csv` or `.csv.gz`):

```
dataset/
  run_0001/
    UEReports.csv.gz
    UEReports-neighbour.csv.gz
    CellReports.csv.gz
    Events.csv.gz
  run_0002/
  ...
```

## Usage

```bash
pip install -r requirements.txt
python HO_prediction_and_decision.py --data-dir dataset --horizon-ms 2000 --init-ms 200 --post-ho-window-ms 1000
```

Outputs go to `outputs/decision_policy_target_cell_2000ms/` (`--output-dir` changes this). The training/test split is done by run, not by row. Each model file is a `joblib` dictionary `{model, features, medians}`; the medians fill in missing live measurements.

To use the trained models in the xApp, copy the three `.joblib` files to `xapp/models/horizon_2000ms/` or set `UC1_MODEL_DIR` to their folder.

The xApp has no simulator dependency: `XApp.decide(obs)` takes one report interval of UE, neighbour, cell and event measurements and returns handover commands. In 6G-TWIN it was run in closed loop against the **VIAVI AI RSG**, through a runner built on the VIAVI ADK (Application Development Kit). That runner is specific to the AI RSG and is not included here. Using the xApp with another simulator or a real RIC requires an equivalent runner that feeds the same measurements and applies the returned handover commands.

## Evaluation

The xApp was evaluated in closed loop in the AI RSG on 2,000 runs: 500 seeds (2001–2500) for each of two scenarios, Original (6 other UEs) and A5 (16 other UEs, adding 10 static 5 Mbps UEs at the S1/S2 border). Each seed was simulated once with the xApp and once without it, with identical UE positions and robot path. The run is the unit of analysis; xApp effects are paired by seed. The protocol is in [evaluation/EVALUATION_METHODOLOGY_XAPP.md](evaluation/EVALUATION_METHODOLOGY_XAPP.md).

Place the evaluation datasets from Zenodo at the repository root:

```
dataset_xapp/                      # xApp on
  original/seed_2001/ ... seed_2500/
  a5/seed_2001/ ... seed_2500/
dataset_noxapp_exactUEpositions/   # xApp off (control)
  original/ ...
  a5/ ...
```

Each `seed_NNNN/` folder contains `DONE`, `rsg_data/` (`UEReports`, `UEReports-neighbour`, `UEReports-flow`, `CellReports`, `Events` as `.csv.gz`, plus `metadata.json` and `rsg.conf`), `*_actions.csv` and `*_variation.json`; xApp-on runs also contain `probe.jsonl` (model probabilities and returned commands).

Run from the repository root, after training the models (step 2 reads their held-out results from `outputs/decision_policy_target_cell_2000ms/`):

```bash
python evaluation/analyze_xapp_results.py      # -> outputs/xapp_simulator_evaluation/ (run_metrics.csv, report)
python evaluation/analyze_d52_uc1_results.py   # -> outputs/d52_uc1_results/ (D52_UC1_RESULTS.md, tables, figures)
```

`analyze_d52_uc1_results.py --ho-window -25 25 --output-dir outputs/d52_uc1_results_window_m25_p25` repeats the analysis with a ±25 s handover window as a sensitivity check. By default, the window is the lab-derived [−3, +14] s.

## Acknowledgement

This work is part of the 6G-TWIN project, which has received funding from the European Union's Horizon Europe Framework Programme through the Smart Networks and Services Joint Undertaking, under Grant Agreement No. 101136314.
