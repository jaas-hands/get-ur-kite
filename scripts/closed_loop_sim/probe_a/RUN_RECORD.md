# Probe A: step-gain wrapper on held-out s3000000. RUN RECORD (fixed before any arm is read)

Evaluation only. No training. No delivery or adoption of alpha. Nothing from the shipped set or s2000000 enters A's readout;
s2000000 KITE runs are used below ONLY to calibrate flag thresholds, and this happens before any s3000000 rollout.

Gate (Aryan, relayed 2026-11-30 23:31 UTC). On identical inputs near contact, B-new+tail under-steps vs KITE (gain_t 0.52–0.69 at/after contact,
gain_flex 0.48–0.80). The finger gain and the wrist-position gap are worse in failed episodes (Barrett s2000000 replay).

## Data and runs
- Episodes: kite_fresh_s3000000 (100 episodes, 0–99; seeds 3.0–3.5e6), generated with the s2000000 pipeline. Nobody looks at
  these episodes before the arms run.
- Hands: Barrett, Wuji, Allegro. All rows go through our adapter path (`run_episode.sh --adapter ours`: demo_task_j1.py,
  ExecutionTrace, contact_lag). Rollout: KITE 1361595, cpu/raw/raw, 1 decoder call per step.
- Rows (100 episodes × 3 hands each; 2,100 runs):

| row | decoder | alpha_wrist (transl.+rot.) | alpha_fingers |
|---|---|---|---|
| A0 (control; through the wrapper, J1_STEP_GAIN_FORCE=1) | B-new+tail s0 (669553ced044d7f7) | 1 | 1 |
| A1 | B-new+tail s0 | 1.25 | 1.25 |
| A2 (PRIMARY) | B-new+tail s0 | 1.5 | 1.5 |
| A3 | B-new+tail s0 | 1 | 1.5 |
| A4 | B-new+tail s0 | 1.5 | 1 |
| context | KITE release.pt | – | – |
| context | CF-3e s0 (282f36ffc6945b69) | 1 | 1 (unwrapped) |

- Wrapper: `StepGain` in src/getkite/closed_loop/j1_rollout_adapter.py.
  - Translation and fingers: q_in + alpha (q_pred − q_in).
  - Wrist: R_in exp(alpha log(R_in^T R_pred)).
  - Finger joints are clamped to KITE's joint limits, widened to include q_pred. Clamps are counted.
- Validity: alpha = 1 through the wrapper reproduces the unwrapped run bit-for-bit on shipped episodes: Barrett 0 20 40 60 80,
  Wuji 10 90, Allegro 30 70 (check_step_gain_identity.py; result: gaincheck/check.json). No arm starts before this passes.
- No reruns and no exclusions after results. Crashed runs are reported as crashes, by row.

## Readout (per hand; each arm vs A0 on the same episodes)
- Success: exact two-sided McNemar. The primary test is A2 vs A0 at p < 0.05, separately per hand; there is no correction
  across hands. A1, A3 and A4 are secondary; Holm-adjusted p is reported across A1–A4 within each hand (A2 included in the
  family). Also reported: success with Wilson 95 %, staged score, failure stages (failure_stages.py; reference = the KITE row
  of the same hand and episode), lag (contact_before_mm, steps 5–35), touch-to-close timing, max flexion. The KITE and CF-3e
  rows are context and are not tested.
- Hand joint sets (action order = j1_adapter.json joint_order; + = more flexed):
  - Barrett: FLEX [6,7,9,10,12,13]; SPREAD [8,11] (Anushka's).
  - Wuji (URDF): FLEX = right_finger{2..5}_joint{1,3,4} + right_finger1_joint{3,4} = [10,12,13,14,16,17,18,20,21,22,24,25,8,9];
    SPREAD = right_finger{2..5}_joint2 = [11,15,19,23].
  - Allegro (URDF): FLEX = joint_{1,2,3,5,6,7,9,10,11,14,15} = [7,8,9,11,12,13,15,16,17,20,21];
    SPREAD = joint_{0,4,8} = [6,10,14]; thumb joint_12/13 (rotation/opposition) are in neither set.
- Touch = first control step with hand–object contact (execution_trace object_contacts_at_step_end > 0).
  Close = first step ≥ touch where mean FLEX ≥ its value at touch + 5 deg (Barrett) / + 3 deg (Wuji, Allegro), else "never".
  Max flexion = max over steps ≥ touch of mean FLEX.

## Overshoot flags (fixed now). Each is a per-run boolean, reported as a rate per arm vs A0 with exact McNemar on the flag.

Calibration: KITE's own s2000000 runs, plus the shipped Allegro KITE runs (34 episodes) for (c) on Allegro;
calibrate_flags_s2000000.py, run 2026-11-30.

| flag | definition | threshold | KITE base rate (calibration) |
|---|---|---|---|
| (a) push before close | object position change (mm) from its pose at first touch to its pose at the end of KITE's scripted closing phase (control step max(touch, last phase-2 step = 47)) | > 30 mm | Barrett 5 %, Wuji 9 % |
| (b) tipped before lift | max over steps 8 … end of closing phase (47) of the angle between the object's body z-axis and its settled z-axis at step 8 | > 30 deg | Barrett 6 %, Wuji 20 % |
| (c) penetration | scores file max.agent_penetration (GETyourKITE ContactWatch: max over control steps of −MuJoCo contact.dist for hand-vs-task-body contacts) | (c1) > 5 mm (the starting value, as predeclared) **and** (c2) > Barrett 26 mm / Wuji 16 mm / Allegro 5 mm (KITE's p95 per hand, rounded up; Allegro keeps 5 mm, KITE p95 there 0.5 mm) | c1: Barrett 93 %, Wuji 95 %, Allegro 0 %; c2: ≤ 5 % by construction |
| (d) clamp | any finger joint clamped by the wrapper in the run; also the rate = clamped coords / (steps × finger coords) | ≥ 1 clamp | A0: 0 by construction |

Notes:
- (a) No touch → not applicable (counted as not flagged; n applicable reported).
- The starting definition "between first touch and close" was replaced for (a). With close = the hand-flexion rule, KITE's
  median displacement on Barrett was 62 mm (close falls after lift starts), so it would flag most KITE runs.
- (b) Through lift completion, the tilt flag fires on 36–40 % of KITE runs (normal tilting while lifting). That version
  is reported, descriptive only.
- (c) c1 is uninformative for Barrett and Wuji because KITE's hands normally sink 2–2.6 cm into objects (GETyourKITE
  tasks/common.py). Both c1 and c2 are reported; c2 is the informative one. Also recorded, descriptive:
  execution_trace hand_object_min_dist_at_step_end (hand vs object only, step end).

## Commands
Exact launch commands, the runner and progress logs are uploaded with the outputs (checks/probeA-s3000000/).
