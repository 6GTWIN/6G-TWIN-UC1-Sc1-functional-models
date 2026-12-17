# xApp Simulator Evaluation Methodology

## Purpose

Evaluate whether the deployed xApp improves robot and UE service performance, whether it preserves network performance under the added A5 load, and whether its two decision modes behave as intended. The exact-position no-xApp dataset now provides matched controls for the xApp runs; the analyzer checks run/seed, position, trajectory, and RSG-build consistency before calculating paired effects.

## Dataset audit

The current folders contain:

| Set | Runs | UEs/run | RSG build | Pairing |
|---|---:|---:|---|---|
| `dataset_noxapp_exactUEpositions/original/` | 500 | 7 | Read from per-run metadata | Seeds 2001-2500; paired with xApp-on Original |
| `dataset_xapp/original/` | 500 | 7 | `main-dev-2026.09.30-0ce0d13d1` | Seeds 2001-2500 |
| `dataset_noxapp_exactUEpositions/a5/` | 500 | 17 configured | Read from per-run metadata | Seeds 2001-2500; paired with xApp-on A5 |
| `dataset_xapp/a5/` | 500 | 17 configured | `main-dev-2026.09.30-0ce0d13d1` | Same seeds and identical variation files as Original |
| `dataset/` model-training baseline | 505 | 7 | `main-dev-2026.09.16-35c9eacbd` | Older, unpaired historical reference only |

All 1,000 xApp runs have a `DONE` marker, one action log, one variation log, all four required compressed KPI tables, and 420 probe samples (one per simulated second). The probe wrapper delegates to `uc1_xapp.XApp`; it logs probabilities and returned commands, and sends those commands unless `UC1_DRY` is enabled. The batch runner does not set `UC1_DRY`.

Probe/action-log audit totals:

| Arm | Commands logged | Steady-state commands | Target-arrival commands | Sent commands in action log |
|---|---:|---:|---:|---:|
| Original+xApp | 685 | 488 | 197 | 685 |
| A5+xApp | 915 | 889 | 26 | 915 |

These counts establish that interventions occurred, not that they succeeded or improved QoS. Match each command to its subsequent simulator event before reporting success. In particular, the action log's `sent` status means the runner submitted the command; it is not a successful radio handover.

## Evaluation questions

1. **Original+xApp versus historical baseline:** How do robot, UE, and cell KPIs differ from `dataset/`?
2. **A5+xApp versus Original+xApp:** What changes when ten 5 Mbps non-GBR UEs are added, with the xApp active in both arms?
3. **xApp action quality:** Which actions were sent, accepted, executed, failed, or followed by RLF/ping-pong, and what happened to the affected UE and its cell?
4. **Mode-specific behavior:** Do steady-state actions improve QoS for UEs in the robot's current cell? Do target-arrival actions affect incumbent UEs in the destination cell as predicted?

## Critical interpretation limits

- Exact-position no-xApp and xApp-on runs make the primary comparison a paired xApp on/off design within each topology. Verify RSG build, seed, static UE positions, and robot coordinates; the analyzer reports shared-timestamp position equality separately from missing robot samples and cell-association changes.
- Original and A5 runs share 500 seeds and variation files, so the paired A5-minus-Original contrast measures added-topology/load effects under each controller.
- The training dataset remains useful for historical model/training context, but it is unpaired and from an older RSG build. Do not use it as the primary xApp control now that exact-position no-xApp runs exist.
- Verify the exact deployed xApp source, model files, thresholds, and safety settings before attributing outcomes to the xApp. In the xApp-on runs, a probe wrapper around `uc1_xapp.XApp` logs its probabilities and returned commands to `probe.jsonl`; the exported run metadata do not record source/model hashes or all runtime settings.
- This is a 2x2 paired design: topology (Original/A5) by controller (xApp off/on), paired by seed. Before making a causal claim, verify that no-xApp and xApp-on RSG builds match for each seed and that all logged actions are the intended deployed xApp/model version.
- Do not treat per-second UE samples as independent statistical replicates. The run/seed is the unit of inference; time samples are nested within a run.

## Run validation and alignment

1. Include only runs with `DONE`, all required KPI files, a complete action log, a variation log, and probe data. Report exclusions and reasons; never silently discard partial runs.
2. Confirm 420 seconds of coverage, timestamps, UE identity, and cell membership. Use each run's own first KPI timestamp as time zero. Check for duplicated/missing seconds and summarize deviations before KPI calculation.
3. Verify Original/A5 seed pairs and compare their variation JSON. The audit currently finds 500 exact matching pairs.
4. Join probe rows and action rows on run and `sim_time`. Match sent commands to `Events.csv` outcomes using UE, destination cell, and the documented next-step delay. Classify command received (ADK), successful execution (RIC), failure, radio-link failure, and subsequent return/ping-pong separately. Do not infer action success from a command row alone.
5. Identify the ten A5 UEs from stable UE names/configuration and verify their reported target throughput is 5 Mbps. Keep this cohort distinct from the original static UEs and the robot. Confirm the cohort is consistent across seeds.

## KPI definitions

### Primary service outcomes

- **UE demand attainment:** for each UE-second with a valid positive `Viavi.UE.targetThroughputDl`, calculate `min(DRB.UEThpDl / targetThroughputDl, 1)`. Summarize the mean and distribution per run, plus the share of UE-seconds meeting demand. Report A5-added UEs separately.
- **QoS degradation:** report the distribution of `Viavi.QoS.Score`, the fraction of UE-seconds at score `<= 5` (the model's severe-QoS threshold), and per-UE affected duration. Do not let the 10 added A5 UEs hide harms to the original UE cohort; report original UEs, A5 UEs, and all UEs separately.
- **Robot service guardrail:** report robot DL throughput, QoS score, latency, and the fraction of time at or above the 20 Mbps operational throughput guarantee. Show the 40 Mbps simulation target separately.
- **Latency/reliability:** report `Viavi.DL.Latency` and flow-level latency/establishment/duration fields where populated. Use p50/p95 and the percentage of intervals violating the applicable target.

### Network and action outcomes

- **Cell load/capacity:** report raw per-cell DL/UL PRB used/available/total, throughput, connected-UE counts, and spectral efficiency. Do not derive PRB utilization ratios unless the counters' units/ranges are validated; prior traces contained `RRU.PrbUsedDl` greater than `RRU.PrbTotDl`.
- **Handover safety:** count xApp commands by mode and UE cohort; then report ADK receipt, RIC success, failures, RLF, return to source, and ping-pong. Also report robot HOs and outcomes independently.
- **Decision coverage:** report model probabilities/threshold crossings, candidates rejected for missing or weak neighbor measurements, commands per run, and commands by steady-state versus target-arrival mode. This explains why a risk score did or did not cause an action.

The KPI sources are `UEReports.csv.gz`, `UEReports-flow.csv.gz`, `CellReports.csv.gz`, `Events.csv.gz`, `UEReports-neighbour.csv.gz`, `*_actions.csv`, and `probe.jsonl` under each completed run.

## Statistical comparison

1. Reduce each run to the pre-specified KPI summaries above. Publish sample counts, mean, median, p05/p95, and per-run distributions.
2. For A5+xApp versus Original+xApp, calculate paired per-seed differences for each KPI. Report mean and median paired differences with 95% confidence intervals from a bootstrap that resamples the 500 seeds as pairs.
3. For historical `dataset/` versus Original+xApp, compare run-level distributions with an unpaired bootstrap and clearly mark the result as descriptive because the RSG build and seeds differ.
4. For command outcomes, report both the full-run intention-to-treat view (all runs, including those with no eligible action) and the action-conditional view (runs/UEs that received commands). The latter is diagnostic and subject to selection bias.
5. Declare benefit only when the relevant QoS/demand metrics improve without unacceptable robot KPI degradation, cell overload, handover failures, RLF, interruption, or ping-pong. A rise in average QoS alone is not sufficient if a subset of UEs is harmed.

## Recommended execution order

1. Run `python analyze_xapp_results.py` to create the run-integrity manifest, KPI tables, paired estimates, intervention-conditioned diagnostics, and plots.
2. Review the exclusion list, RSG builds, exact static positions, robot coordinates at shared timestamps, and missing report samples before interpreting effects.
3. Use the paired xApp-on/off estimates within Original and within A5 as the main controller-effect results; use A5-minus-Original comparisons to quantify added-load effects.
4. Review intervention frequency and match commands to simulator outcomes; compare intervention-conditioned runs only as secondary descriptive evidence.
5. Use the older `dataset/` only as contextual model-training baseline, not as the no-xApp control for this experiment.

This document is the analysis protocol, not a claim that the xApp has already improved overall performance. Commands and KPI outcomes must be compared at run level to determine benefit or harm.
