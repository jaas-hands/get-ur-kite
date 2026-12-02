# New candidate decoders under the CF-3e report protocol (predeclared, 2026-12-02)

Owner: Simon (evals). Branch `eval/new-models`, cut from `eval/live-candidates` 9801c2a. Written and pushed before any result
below exists; changes go in the Amendment log only.

## Question

How do the new candidate decoders compare with CF-3e s0 and with KITE when they are scored with **exactly the protocol our
report already uses for CF-3e** (offline kite_code test splits, and the 100-episode Barrett closed loop)? The goal is that
every candidate has the same two rows in the report as CF-3e. This is a **descriptive** readout, not a delivery decision.

## Rows

Weights from `checkpoints/manifest.tsv` (`bash scripts/fetch_checkpoints.sh 'eval/*'`, SHA256-verified 2026-12-02):

| row | run_dir | sha256 | notes |
|---|---|---|---|
| bnew_tail_s0 | eval/bnew_tail_s0 | cf363c695908e5a0fee343791b9ff8489af1b4e1309cdd314c97f58a7c895bf9 | B-new + tail, step 20000 |
| bnew_tail_s1 | eval/bnew_tail_s1 | 033b1eca24bd55bc802be4ae5899571cf55c33a18c9535885bcfaf2420c79457 | seed spread |
| bnew_tail_s2 | eval/bnew_tail_s2 | 156451f47d5a6d008fba82f0d2e15dcc74a95cab382ba4e723ce35cda2d2c50a | seed spread |
| bw1_s0 | eval/bw1_s0 | 4052eb330b63e10b4026792c1393f427c2cdd29268276588ecb161db13460db7 | BW-1, 100k raw |
| bw1_s1 | eval/bw1_s1 | d047cf0d7e7e8bccb3c432f98b69d0b62657a6b83bc87dcc0be1e27c3377cf19 | BW-1 |
| bw1_s2 | eval/bw1_s2 | 026c571c2986b4253cec48d3ed92f0fdfb4c8b6c20dc9b575453f274dca51747 | BW-1, predeclared candidate |
| bw1_s3 | eval/bw1_s3 | be29e3dfa55f84aa786b11d793124a55f25eb5b1790007e4db23f90a078165d8 | BW-1 |

Reference rows, already measured on Dec 1 with the same tools (not rerun, except the identity checks below):
CF-3e s0-s2 offline (`outputs/cf3e_s{0,1,2}_kite_code`), CF-3e s0 and KITE closed loop (`outputs/barrett_mjlab100`,
CF-3e 282f36ff…, KITE 73/100, CF-3e 1/100). Offline KITE baselines (B1/B3/B4, cluster numbers) as in `docs/training_plan.md`.

Each row is evaluated with every setting from its own checkpoint config (all: canonical_frame true, canonical_origin false).
No run-time options (no wrist alpha, 1 call per step): the CF-3e protocol has none. Wrist alpha 1.5 rows are out of scope here.

## Part A: offline, kite_code test splits

- Data: get-ur-kite-dataset 6c6fc1b, `data/examples/kite_code/{val, test_finger_subset, test_joint_count, test_geometry,
  test_combined}` on the laptop (SHA256-identical to the cluster copy, 670/670 files).
- Prediction: `scripts/decoder/predict_j1.py` unchanged, from the START POSE STORED IN EACH FILE, one call, via
  `scripts/eval_new_models/run_predict_j1.py` (maps the checkpoint's stored KITE root, `/home/asv48/...` or `/opt/gk/kite`,
  to the local KITE 1361595 checkout; ψ = release.pt, sha256_16 a8c7deb740681863, recorded in each summary.json).
- Scoring: `scripts/eval_new_models/score_ours.py` (the script that scored CF-3e; our `eval_kite_head.contact_metrics`,
  success = 10 mm / 15°). Primary metric: mean contact mm per test split; secondary: success rate, predict_j1's own corr_mm
  (must agree with ours to ~0.01 mm, as for CF-3e), val mm (predict_j1's metric).
- Identity check before reading any new row: CF-3e s0 rerun on val with this branch's code must reproduce 8.6178 mm (predict_j1 metric)
  (Dec 1) to < 0.01 mm.

## Part B: Barrett closed loop (Objects Placing)

- Episodes: KITE's shipped Barrett test episodes 0-99 (recorded oracle intents), all 100, seed offset = position.
  **Caveat:** in the evals handoff the shipped set is "seen many times; checks only". It is used here only because the report's
  CF-3e and KITE rows are on it; these numbers are descriptive and **must not be used to select or deliver a model**. Any
  selection needs a fresh set (s10000000 onward) under its own plan.
- Runner: Janice's `scripts/run_barrett_comparison.py` / `demo_task.py` at cf3e-evaluation e1bb7a8 (read-only checkout), with
  `scripts/eval_new_models/patch_janice_runner.py` (episode list / backend / device from env, and `BARRETT_DECODERS=cf3e` so
  only the J1 row runs). Backend mjlab, device cuda (laptop RTX 5050), 1 decoder call per step, 120 steps, --record 960x640.
  Identical commands to the CF-3e s0 row except the checkpoint path and output folder.
- KITE row: reused from `outputs/barrett_mjlab100/kite` (symlinked as `<out>/kite`); her analysis checks each episode's
  config and initial state against it.
- Success: KITE's own placing rule as scored by the runner (`scores_placing_barrett.json`).
- Statistics: successes / 100 and Wilson 95 % per row; paired exact McNemar (two-sided) of each row vs KITE and vs CF-3e s0;
  BW-1 s2 vs B-new + tail s0 as the one named comparison. All exploratory (no primary, no pass/fail line). Seeds reported
  separately, never pooled.
- Context, not a check: Aryan's side reported B-new + tail s0 51/99 on the shipped Barrett episodes (raw backend, CPU,
  J1 adapter). Our number may differ (backend, 100 vs 99 episodes); report both.

## Order, budget, stop points

1. Push this plan; launch only from the pushed commit (recorded in each run log).
2. Part A identity check, then Part A for the 7 rows (laptop GPU, minutes per row).
3. Part B, one row at a time (~25 min per row, ~3 h total; 15 GB RAM laptop, never two rollout processes for the same row).
4. `scripts/eval_new_models/readout.py` -> `outputs/new_models/readout.{md,json}`; results summarised in the "Simon's Tab" of
   the Evals handoff doc and on the shared page.

Stop and ask Simon if: the CF-3e identity check fails; a checkpoint fails its FK check or loads with missing/unexpected keys;
her analysis reports a config or initial-state mismatch against the KITE runs; an episode crashes (reported, never rerun or
dropped).

## Amendment log

- 2026-12-02 01:40 (Simon's Claude, no results read yet; only the CF-3e identity check, which passed: 8.6178 mm): Part A takes
  ~17-20 min per row (1.34M test examples, 6.15M-parameter model), not minutes. Part B starts now, in parallel with Part A, on
  the same GPU. Order only; no setting, row, episode or test changes.
