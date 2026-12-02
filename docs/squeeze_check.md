# Squeeze check (analysis only, 2026-12-02)

Requested by Aryan (relayed by the coordinator, ~03:20 UTC). **Analysis only. It is NOT part of any predeclared readout**
(BW-1, NH, exp-6 or FS). It is read-only on existing s7000000 traces: no new sim, and nothing on s8000000 / s9100000.

**Question.** At and after first touch, does KITE command its fingers PAST the contact pose (into the object, which makes
grip force), while our J1 decoders command roughly the contact pose itself?

**Prediction tested.** KITE shows a clearly positive gap and positive commanded penetration after touch on Wuji, and our rows
are near 0.

## Data

- **Traces.** The s7000000 traces of BW-1 part 2 (checks/bw1-part2-s7000000/runs) and part 3
  (checks/bw1-part3-s7000000/runs): Wuji and Barrett, 100 episodes each.
  - Rows: kite, bnew_tail_s0, bw1_s2_100k_raw, bw1_s3_100k_raw, bw1pf_s2, bw1pf_s3 (part 3), bw1cl_s2, bw1cl_s3.
  - Files read: execution_trace.npz, rollout_trace.npz, scores_placing_<hand>.json, done.
- **Same controller for every row.** One KITE runtime, one prediction per control step (controller_steps_per_prediction 1,
  frame_skip 25, dt 0.05 s).
  - Controller settings are identical between the KITE and J1 rows (checked field by field): fingers kp / kv / max effort
    150 / 10 / 4 (Wuji) and 25 / 2 / 8 (Barrett).
  - grasp_hold, phase_finger_effort and phase_finger_gains are all disabled.
  - So a squeeze difference can only come from the commanded targets.

## Method (scripts/closed_loop_sim/squeeze_check.py)

- **Commanded target, q_cmd[t].**
  - Field: `execution_trace.requested_native[t]`, the action (`arm_q` + `hand_q`) passed to `env.step` at control step t.
  - Asserted per episode to equal `rollout_trace.low_level_q_target_world[t]` exactly, for KITE and J1 rows alike.
  - Joint order and space are KITE's native ones. `qpos_indices` maps them 1:1 onto qpos for these hands.
- **Executed pose, q_exec[t].**
  - Field: `execution_trace.q_after_world[t]`, the robot q at the END of step t, i.e. what that command reached in its 25
    physics substeps (50 ms).
  - Checks: `q_before_world[t+1] == q_after_world[t]`, and `rollout_trace.executed_qpos[t][qpos_indices] ==
    q_after_world[t]`.
- **Time alignment.** The command and its executed result share the step index t: command issued at the start of step t,
  state at the end of step t. There is no extra controller lag (one command per control step, no action repeat).
- **Clamp caveat (KITE only).** `executed_ctrl_native` (actuator ctrl after the step) differs from `requested_native` by
  ≤ 0.003 rad on KITE rows and by 0 on J1 rows, consistent with a ctrl-range clamp. gap_ctrl uses it instead of
  requested_native and gives the same medians to 2 decimals.
- **First touch, t0.** Probe A's definition (probe_a/readout.py run_metrics, reused): the first control step with
  `execution_trace.object_contacts_at_step_end > 0`, i.e. hand-object MuJoCo contacts with dist ≤ 0 at the step's end.
  - Window: steps t0 .. t0+15 (16 steps, cut at the last completed step).
  - Context: step t0−1, the last step before touch.
  - Episodes without a touch are counted and left out.
- **Closing direction.** Probe A's FLEX joint sets, which define its touch→close metric. On every one of them, closing =
  increasing angle (positive = more flexion):
  - Wuji: the flexion joints, i.e. thumb joints 3–4 and joints 1, 3, 4 of fingers 2–5 (14 joints; limits about
    [−0.16…−0.48, +1.56]). The abduction joints (joint 2 of fingers 2–5) and the thumb's joints 1–2 have no closing
    direction and are left out.
  - Barrett: bh_j12/j13, j22/j23, j32/j33 (6 joints; limits [0, 2.44] / [0, 0.84]). The spread joints j11 / j21 are left out.
- **gap** (deg) = mean over the FLEX joints of (q_cmd − q_exec), averaged over the window. Positive means the command is
  further closed than where the finger got.
  - gap_max is the same but takes the MAX over the FLEX joints (the most-blocked joint) instead of the mean.
- **Commanded penetration, pen** (mm).
  - Scene: the run's own MuJoCo scene, rebuilt from the hand's KITE config (`build_env_from_config`, the episode's object,
    the same config the runner uses).
  - Pose: robot qpos = q_cmd[t] (commanded wrist + fingers); object free joint = `rollout_trace.object_pose_after[t]`;
    then mj_kinematics.
  - Distance: min `mj_geomDistance` over the hand–object geom pairs that MuJoCo's collision pipeline can collide
    (contype / conaffinity bitmasks; no body excludes in these scenes), distmax 50 mm.
  - pen = −(that distance) in mm: positive = inside the object; −50 = nothing within 50 mm.
  - pen_exec: the same at q_exec[t].
  - pen_fing: executed wrist + commanded fingers, i.e. the fingers' own share.
- **Validation.**
  - On every contact step in the window, pen_exec equals the simulator's own `hand_object_min_dist_at_step_end` (min
    MuJoCo contact.dist):
    - Wuji: median 0.10 mm, p99 0.79 mm, max 1.57 mm;
    - Barrett: median 0.10 mm, p99 0.43 mm, max 1.15 mm.
  - One fix was needed: five Wuji hand geoms (one per finger) cannot collide with the object (bitmask). A first pass that
    included them over-stated penetration by up to 16 mm on some steps; they are excluded now.
- **Summary statistics.** Per episode, the window mean of each quantity; per hand × row × outcome (all / success /
  failure), the median and IQR over episodes. Success is the score file's `success`.

## Results

Run: all 8 rows x Wuji / Barrett x 100 s7000000 episodes, local, from this commit (outputs: per_episode.csv, summary.json).

**Short answer: the prediction is only half supported.**
- **(a) KITE presses its most-blocked finger joint harder.** The per-episode window mean of the MOST-blocked flexion joint's
  closing gap (q_cmd − q_exec) is clearly larger for KITE:
  - Wuji: KITE median +1.33° (successes +1.51°) vs +0.10…+0.39° for our 7 rows. Our rows are near 0, as predicted.
  - Barrett: KITE +5.39° vs +2.94…+4.46°.
  - Static PD reading (fingers kp × gap, damping ignored):
    - Wuji: KITE ≈ 150 × 0.023 rad ≈ 3.5, against a finger max effort of 4.0, i.e. close to saturation. Our rows ≈ 0.3–1.0.
    - Barrett: KITE ≈ 25 × 0.094 ≈ 2.4 (max 8) vs our rows ≈ 1.3–1.9.
  - The MEAN gap over all flexion joints is small for everyone: Wuji KITE +0.09° vs ours −0.27…−0.05°; Barrett KITE +1.37° vs
    ours +0.64…+1.09°. Most joints reach their targets within the 50 ms step.
- **(b) Commanded penetration is NOT a KITE-only effect.** After touch, EVERY row commands the hand well inside the object:
  - Wuji: median 8.6 mm for KITE vs 6.2…10.8 mm for ours.
  - Barrett: 13.5 mm vs 11.4…14.6 mm.
  - The fingers' own share (executed wrist + commanded fingers) is also similar: Wuji 7.0 vs 3.8…7.8 mm; Barrett 10.2 vs
    6.6…11.4 mm.
  - So "our rows command about the contact pose" does not hold geometrically: our decoders also aim into the object. What
    differs is how hard KITE keeps pushing the joints that are blocked (a).
- **Before touch (t0−1)** on Wuji: KITE's commanded pose is already at the surface (pen median 0.0 mm). Its most-blocked
  joint gap is +0.83° vs ≤ +0.18° for ours.
- **By outcome.**
  - Wuji: KITE's blocked-joint gap and commanded penetration are both larger in successes than in failures (gap_max +1.51°
    vs +1.00°; pen 9.9 vs 5.2 mm). Our rows' gap_max stays ≈ 0.1–0.4° in both.
  - Barrett: KITE successes +1.95° mean gap / 15.9 mm, vs failures +0.02° / 11.8 mm.

Validation (wuji): pen_exec vs the sim's contact.dist on window contact steps, per-episode max |diff|: median 0.10 mm, p99 0.79 mm, max 1.57 mm (795 episodes).

gap vs gap_ctrl (wuji): max |diff| 0.000 deg

Validation (barrett): pen_exec vs the sim's contact.dist on window contact steps, per-episode max |diff|: median 0.10 mm, p99 0.43 mm, max 1.15 mm (791 episodes).

gap vs gap_ctrl (barrett): max |diff| 0.010 deg


### all episodes (median [IQR] of per-episode window means)

| hand / row | n | gap deg | gap_max deg | gap deg @ t0-1 | gap_max deg @ t0-1 | pen cmd mm | pen cmd mm @ t0-1 | pen exec mm | pen fingers-only mm |
|---|---|---|---|---|---|---|---|---|---|
| wuji/kite | 100 | +0.09 [-0.10, +0.22] | +1.33 [+0.82, +1.87] | +0.08 [-0.03, +0.26] | +0.83 [+0.23, +1.79] | +8.57 [+5.11, +10.86] | +0.00 [-0.00, +0.00] | +5.36 [+2.72, +7.69] | +7.00 [+3.55, +8.67] |
| wuji/bnew_tail_s0 | 99 | -0.05 [-0.13, +0.03] | +0.39 [+0.27, +0.53] | -0.02 [-0.08, +0.07] | +0.18 [+0.08, +0.73] | +6.17 [+2.45, +9.99] | +0.00 [-2.03, -0.00] | +2.49 [+0.80, +7.95] | +3.82 [+0.99, +8.11] |
| wuji/bw1_s2_100k_raw | 99 | -0.19 [-0.26, -0.04] | +0.23 [+0.14, +0.33] | -0.09 [-0.13, +0.01] | +0.05 [+0.02, +0.21] | +9.33 [+2.79, +11.72] | +0.00 [-0.87, -0.00] | +6.88 [+1.33, +8.52] | +7.14 [+1.41, +8.68] |
| wuji/bw1_s3_100k_raw | 100 | -0.27 [-0.32, -0.20] | +0.10 [+0.08, +0.15] | -0.13 [-0.21, -0.07] | +0.02 [+0.02, +0.04] | +9.75 [+6.92, +11.52] | +0.00 [-1.72, +0.00] | +6.74 [+3.80, +8.57] | +6.99 [+4.49, +8.93] |
| wuji/bw1pf_s2 | 100 | -0.18 [-0.30, -0.03] | +0.23 [+0.12, +0.36] | -0.06 [-0.20, +0.02] | +0.09 [+0.03, +0.31] | +8.03 [+3.61, +11.32] | +0.00 [-1.38, +0.00] | +5.53 [+1.21, +8.01] | +5.90 [+1.64, +8.31] |
| wuji/bw1pf_s3 | 99 | -0.21 [-0.30, -0.13] | +0.16 [+0.09, +0.28] | -0.19 [-0.26, -0.09] | +0.02 [+0.01, +0.11] | +10.04 [+5.90, +11.15] | +0.00 [-2.98, -0.00] | +6.39 [+3.59, +8.57] | +6.63 [+3.96, +8.76] |
| wuji/bw1cl_s2 | 99 | -0.11 [-0.19, -0.02] | +0.24 [+0.17, +0.32] | -0.01 [-0.10, +0.03] | +0.18 [+0.04, +0.30] | +8.83 [+3.80, +12.40] | +0.00 [-2.64, -0.00] | +6.27 [+1.20, +8.71] | +7.18 [+1.38, +9.44] |
| wuji/bw1cl_s3 | 99 | -0.21 [-0.28, -0.16] | +0.11 [+0.08, +0.14] | -0.11 [-0.14, -0.05] | +0.02 [+0.02, +0.13] | +10.79 [+7.77, +12.27] | +0.00 [-3.47, -0.00] | +7.57 [+5.02, +9.30] | +7.76 [+5.60, +9.35] |
| barrett/kite | 100 | +1.37 [+0.21, +2.28] | +5.39 [+2.11, +7.51] | +0.84 [-0.01, +1.48] | +2.96 [+1.02, +5.05] | +13.52 [+10.81, +17.37] | +4.06 [+0.70, +6.03] | +5.10 [+3.18, +10.83] | +10.20 [+6.54, +17.21] |
| barrett/bnew_tail_s0 | 91 | +0.67 [+0.07, +1.20] | +2.94 [+1.73, +4.92] | +0.74 [+0.17, +1.28] | +3.06 [+1.65, +4.23] | +13.17 [+10.64, +16.14] | +2.09 [-0.23, +4.14] | +4.36 [+2.24, +6.24] | +10.78 [+4.91, +17.54] |
| barrett/bw1_s2_100k_raw | 100 | +0.76 [+0.12, +1.15] | +3.71 [+2.50, +5.31] | +0.91 [-0.17, +1.38] | +4.20 [+0.98, +5.42] | +13.19 [+7.85, +16.49] | +3.04 [+0.26, +6.24] | +4.57 [+2.26, +8.62] | +11.41 [+5.00, +16.77] |
| barrett/bw1_s3_100k_raw | 100 | +1.09 [+0.77, +1.41] | +4.46 [+3.49, +6.45] | +1.07 [+0.29, +1.42] | +4.20 [+2.29, +5.52] | +14.60 [+9.69, +17.31] | +4.70 [+0.94, +9.43] | +3.36 [+1.61, +6.15] | +10.30 [+4.74, +15.35] |
| barrett/bw1pf_s2 | 100 | +0.95 [+0.65, +1.33] | +4.32 [+3.28, +5.46] | +0.84 [+0.31, +1.24] | +4.02 [+2.55, +4.89] | +11.94 [+9.97, +13.97] | +3.34 [+1.25, +5.96] | +4.11 [+2.11, +6.28] | +10.82 [+5.96, +15.44] |
| barrett/bw1pf_s3 | 100 | +1.02 [+0.79, +1.27] | +4.19 [+3.47, +5.09] | +0.98 [+0.33, +1.27] | +3.72 [+2.18, +4.69] | +11.59 [+8.40, +15.20] | +2.74 [+0.56, +6.31] | +2.95 [+1.53, +7.04] | +7.89 [+3.67, +16.07] |
| barrett/bw1cl_s2 | 100 | +0.64 [+0.26, +1.21] | +3.78 [+2.35, +5.19] | +0.90 [+0.08, +1.38] | +3.69 [+1.53, +5.14] | +11.84 [+8.47, +15.87] | +3.31 [+0.38, +8.15] | +3.57 [+1.67, +6.74] | +8.90 [+4.37, +16.38] |
| barrett/bw1cl_s3 | 100 | +1.00 [+0.75, +1.30] | +4.23 [+3.11, +5.09] | +0.90 [+0.29, +1.30] | +3.68 [+2.56, +4.56] | +11.44 [+8.60, +15.54] | +4.55 [+1.64, +7.31] | +2.71 [+1.51, +5.35] | +6.58 [+3.19, +14.22] |

### success episodes (median [IQR] of per-episode window means)

| hand / row | n | gap deg | gap_max deg | gap deg @ t0-1 | gap_max deg @ t0-1 | pen cmd mm | pen cmd mm @ t0-1 | pen exec mm | pen fingers-only mm |
|---|---|---|---|---|---|---|---|---|---|
| wuji/kite | 62 | +0.17 [-0.06, +0.32] | +1.51 [+0.97, +2.39] | +0.07 [-0.03, +0.32] | +0.83 [+0.24, +2.12] | +9.95 [+8.06, +12.06] | +0.00 [+0.00, +0.20] | +6.91 [+5.05, +8.40] | +8.06 [+6.63, +10.20] |
| wuji/bnew_tail_s0 | 24 | -0.14 [-0.19, -0.11] | +0.37 [+0.22, +0.53] | -0.07 [-0.09, -0.03] | +0.09 [+0.07, +0.16] | +10.63 [+8.60, +11.35] | +0.00 [-2.54, +0.00] | +8.05 [+5.88, +8.62] | +7.95 [+6.06, +8.67] |
| wuji/bw1_s2_100k_raw | 26 | -0.24 [-0.28, -0.15] | +0.20 [+0.13, +0.24] | -0.10 [-0.15, -0.04] | +0.04 [+0.02, +0.07] | +11.01 [+8.10, +12.44] | +0.00 [-1.95, -0.00] | +8.19 [+6.48, +9.08] | +8.32 [+6.89, +9.09] |
| wuji/bw1_s3_100k_raw | 36 | -0.31 [-0.35, -0.26] | +0.11 [+0.06, +0.17] | -0.16 [-0.22, -0.10] | +0.02 [+0.01, +0.03] | +11.32 [+9.58, +12.40] | +0.00 [-0.91, +0.00] | +8.17 [+6.58, +9.26] | +8.16 [+6.79, +9.53] |
| wuji/bw1pf_s2 | 19 | -0.32 [-0.53, -0.19] | +0.21 [+0.10, +0.24] | -0.15 [-0.22, -0.07] | +0.18 [+0.03, +0.25] | +10.71 [+6.75, +11.89] | +0.00 [-1.02, -0.00] | +7.61 [+4.18, +8.94] | +8.25 [+4.45, +9.43] |
| wuji/bw1pf_s3 | 22 | -0.29 [-0.33, -0.22] | +0.12 [+0.08, +0.20] | -0.25 [-0.33, -0.18] | +0.01 [+0.01, +0.03] | +11.17 [+10.49, +12.02] | +0.00 [-3.63, -0.00] | +8.26 [+7.51, +9.14] | +8.46 [+7.56, +9.51] |
| wuji/bw1cl_s2 | 33 | -0.15 [-0.21, -0.09] | +0.25 [+0.22, +0.32] | -0.08 [-0.12, -0.01] | +0.04 [+0.02, +0.19] | +11.45 [+8.79, +12.53] | +0.00 [-3.35, +0.00] | +8.35 [+6.38, +9.20] | +8.83 [+7.18, +9.49] |
| wuji/bw1cl_s3 | 43 | -0.25 [-0.30, -0.21] | +0.10 [+0.08, +0.14] | -0.12 [-0.17, -0.09] | +0.02 [+0.02, +0.03] | +11.82 [+9.59, +12.39] | +0.00 [-3.37, -0.00] | +8.29 [+7.47, +9.65] | +8.57 [+7.61, +9.84] |
| barrett/kite | 69 | +1.95 [+0.92, +2.39] | +7.09 [+3.57, +7.66] | +1.19 [+0.41, +1.60] | +4.10 [+1.88, +5.52] | +15.88 [+11.89, +17.68] | +4.83 [+1.32, +6.36] | +6.67 [+3.57, +11.66] | +15.39 [+7.41, +18.31] |
| barrett/bnew_tail_s0 | 46 | +1.02 [+0.65, +1.56] | +4.40 [+2.74, +6.18] | +1.02 [+0.42, +1.41] | +3.80 [+2.18, +5.69] | +13.01 [+10.96, +15.06] | +1.82 [+0.00, +4.02] | +4.92 [+2.89, +5.91] | +12.41 [+6.67, +17.17] |
| barrett/bw1_s2_100k_raw | 71 | +0.77 [+0.02, +1.16] | +3.83 [+2.55, +5.19] | +0.91 [-0.28, +1.44] | +4.42 [+0.87, +5.51] | +13.49 [+7.82, +16.36] | +3.45 [+1.05, +6.27] | +4.64 [+2.27, +8.33] | +11.05 [+5.68, +16.88] |
| barrett/bw1_s3_100k_raw | 68 | +1.09 [+0.88, +1.33] | +4.51 [+3.62, +6.40] | +1.22 [+0.60, +1.45] | +4.78 [+3.03, +5.59] | +15.87 [+12.07, +17.33] | +5.67 [+2.98, +10.60] | +4.13 [+1.83, +7.09] | +11.33 [+6.20, +15.62] |
| barrett/bw1pf_s2 | 71 | +0.99 [+0.70, +1.34] | +4.44 [+3.29, +5.77] | +0.91 [+0.45, +1.24] | +4.14 [+3.20, +4.94] | +11.72 [+10.24, +14.10] | +3.35 [+1.43, +6.11] | +4.29 [+2.13, +5.97] | +11.20 [+6.28, +15.56] |
| barrett/bw1pf_s3 | 66 | +1.06 [+0.80, +1.42] | +4.64 [+3.55, +5.46] | +1.02 [+0.36, +1.28] | +4.10 [+2.64, +5.00] | +11.46 [+8.46, +14.90] | +3.30 [+1.02, +6.85] | +3.07 [+1.49, +6.74] | +8.24 [+3.77, +15.69] |
| barrett/bw1cl_s2 | 70 | +0.68 [+0.35, +1.30] | +3.83 [+2.56, +5.22] | +1.05 [+0.29, +1.45] | +4.29 [+2.22, +5.19] | +12.28 [+8.60, +16.84] | +4.11 [+1.68, +8.58] | +3.96 [+2.09, +8.21] | +12.57 [+5.67, +16.75] |
| barrett/bw1cl_s3 | 63 | +1.08 [+0.82, +1.49] | +4.52 [+3.35, +5.33] | +1.16 [+0.44, +1.38] | +3.91 [+3.08, +4.75] | +12.51 [+9.36, +15.60] | +5.36 [+2.56, +7.60] | +4.14 [+1.96, +6.22] | +9.39 [+3.85, +14.86] |

### failure episodes (median [IQR] of per-episode window means)

| hand / row | n | gap deg | gap_max deg | gap deg @ t0-1 | gap_max deg @ t0-1 | pen cmd mm | pen cmd mm @ t0-1 | pen exec mm | pen fingers-only mm |
|---|---|---|---|---|---|---|---|---|---|
| wuji/kite | 38 | +0.05 [-0.14, +0.14] | +1.00 [+0.68, +1.37] | +0.08 [-0.04, +0.21] | +0.84 [+0.23, +1.50] | +5.23 [+2.84, +7.49] | +0.00 [-0.92, -0.00] | +2.32 [+1.20, +3.91] | +2.85 [+1.51, +5.10] |
| wuji/bnew_tail_s0 | 75 | -0.02 [-0.07, +0.03] | +0.40 [+0.29, +0.54] | -0.00 [-0.07, +0.09] | +0.28 [+0.09, +0.85] | +4.78 [+2.03, +6.99] | +0.00 [-0.00, -0.00] | +1.94 [+0.66, +4.56] | +2.55 [+0.79, +4.86] |
| wuji/bw1_s2_100k_raw | 73 | -0.16 [-0.26, +0.00] | +0.26 [+0.14, +0.34] | -0.08 [-0.13, +0.02] | +0.08 [+0.02, +0.25] | +7.88 [+1.91, +11.10] | +0.00 [-0.48, +0.00] | +4.53 [+0.59, +7.98] | +5.86 [+0.73, +8.43] |
| wuji/bw1_s3_100k_raw | 64 | -0.26 [-0.30, -0.19] | +0.10 [+0.08, +0.13] | -0.10 [-0.21, -0.05] | +0.02 [+0.02, +0.06] | +8.24 [+6.32, +10.71] | +0.00 [-2.11, +0.00] | +6.21 [+2.94, +7.90] | +6.51 [+3.59, +8.09] |
| wuji/bw1pf_s2 | 81 | -0.17 [-0.24, -0.00] | +0.24 [+0.13, +0.40] | -0.03 [-0.20, +0.05] | +0.06 [+0.03, +0.32] | +7.54 [+3.32, +11.13] | +0.00 [-1.74, +0.00] | +4.68 [+1.00, +7.75] | +4.95 [+1.36, +8.03] |
| wuji/bw1pf_s3 | 77 | -0.18 [-0.27, -0.12] | +0.17 [+0.09, +0.32] | -0.16 [-0.23, -0.08] | +0.02 [+0.01, +0.13] | +7.62 [+5.63, +10.76] | +0.00 [-2.86, +0.00] | +5.08 [+2.48, +8.12] | +5.30 [+3.55, +8.20] |
| wuji/bw1cl_s2 | 66 | -0.09 [-0.18, +0.01] | +0.24 [+0.17, +0.33] | +0.02 [-0.06, +0.04] | +0.20 [+0.10, +0.36] | +7.08 [+2.38, +12.17] | +0.00 [-1.53, -0.00] | +3.26 [+0.35, +8.20] | +4.60 [+0.53, +9.26] |
| wuji/bw1cl_s3 | 56 | -0.19 [-0.26, -0.14] | +0.11 [+0.07, +0.14] | -0.09 [-0.13, -0.01] | +0.02 [+0.02, +0.14] | +8.78 [+7.45, +11.99] | +0.00 [-3.44, +0.00] | +6.47 [+3.58, +8.75] | +6.76 [+4.16, +9.08] |
| barrett/kite | 31 | +0.02 [-0.76, +1.19] | +2.17 [+0.19, +4.67] | -0.13 [-0.54, +0.53] | +0.26 [+0.12, +2.48] | +11.81 [+8.33, +14.12] | +2.91 [-0.05, +4.26] | +3.61 [+2.53, +6.74] | +6.75 [+4.96, +8.58] |
| barrett/bnew_tail_s0 | 45 | +0.24 [-0.07, +0.86] | +2.00 [+1.40, +3.11] | +0.31 [+0.01, +0.78] | +2.31 [+1.21, +3.61] | +13.89 [+8.02, +17.08] | +2.67 [-0.54, +4.37] | +3.89 [+1.88, +6.62] | +8.15 [+4.04, +18.46] |
| barrett/bw1_s2_100k_raw | 29 | +0.74 [+0.45, +1.13] | +3.60 [+2.52, +5.59] | +0.86 [-0.08, +1.14] | +3.68 [+1.12, +5.15] | +12.88 [+9.28, +16.78] | +2.45 [+0.00, +4.28] | +3.66 [+2.29, +8.99] | +11.73 [+3.43, +16.59] |
| barrett/bw1_s3_100k_raw | 32 | +1.08 [+0.48, +1.54] | +4.40 [+3.13, +7.19] | +0.74 [-0.12, +1.21] | +3.40 [+1.05, +4.80] | +9.76 [+7.54, +17.29] | +1.34 [-0.02, +6.70] | +1.84 [+1.24, +3.88] | +5.41 [+2.57, +12.27] |
| barrett/bw1pf_s2 | 29 | +0.81 [+0.61, +1.32] | +3.63 [+3.16, +4.98] | +0.54 [+0.03, +1.00] | +2.76 [+1.13, +4.45] | +12.40 [+9.19, +13.69] | +2.84 [+0.88, +5.13] | +3.23 [+2.12, +6.44] | +9.20 [+4.06, +14.88] |
| barrett/bw1pf_s3 | 34 | +0.96 [+0.78, +1.12] | +4.00 [+3.28, +4.31] | +0.74 [+0.21, +1.27] | +3.01 [+1.65, +4.17] | +12.37 [+7.84, +15.32] | +2.12 [+0.23, +5.44] | +2.82 [+1.79, +8.32] | +6.87 [+3.56, +16.77] |
| barrett/bw1cl_s2 | 30 | +0.49 [-0.22, +1.09] | +3.10 [+1.86, +4.48] | +0.64 [-0.24, +1.14] | +2.74 [+0.67, +4.30] | +10.86 [+8.51, +12.93] | +0.68 [-0.32, +6.67] | +2.69 [+1.11, +4.70] | +5.95 [+2.32, +13.43] |
| barrett/bw1cl_s3 | 37 | +0.88 [+0.55, +1.21] | +3.64 [+2.83, +4.49] | +0.38 [-0.06, +1.17] | +3.31 [+0.93, +4.35] | +9.91 [+6.96, +14.90] | +2.90 [+0.43, +4.91] | +2.08 [+1.07, +2.89] | +3.98 [+2.35, +8.10] |

Touched / no touch / crashed (of 100): wuji/kite 100/0/0; wuji/bnew_tail_s0 99/1/0; wuji/bw1_s2_100k_raw 99/1/0; wuji/bw1_s3_100k_raw 100/0/0; wuji/bw1pf_s2 100/0/0; wuji/bw1pf_s3 99/1/0; wuji/bw1cl_s2 99/1/0; wuji/bw1cl_s3 99/1/0; barrett/kite 100/0/0; barrett/bnew_tail_s0 91/9/0; barrett/bw1_s2_100k_raw 100/0/0; barrett/bw1_s3_100k_raw 100/0/0; barrett/bw1pf_s2 100/0/0; barrett/bw1pf_s3 100/0/0; barrett/bw1cl_s2 100/0/0; barrett/bw1cl_s3 100/0/0


## Caveats

- The window is fixed (16 steps = 0.8 s) from the first contact. It mixes the close / grasp phase with what follows. Rows
  that touch earlier or later relative to the phase schedule are compared at different phases.
- The gap uses the end-of-step state. A joint that reaches its target within the 50 ms step shows 0 even if it was blocked
  earlier in the step.
- Commanded penetration includes the wrist. pen_fing isolates the fingers (executed wrist), but the commanded wrist also
  pushes into the object on every row.
- **Executed penetration is large** in MuJoCo's soft contacts: about 2–8 mm medians on every row. So the commanded pose
  being a few mm inside the object is what makes contact force here, for every decoder.
- Distances are MuJoCo's convex-geometry distances (the objects use convex decompositions). They are exact for that
  geometry, not for the visual meshes.
- **Episode sets differ by rows.** KITE's kite row and our rows ran the same s7000000 episodes, but success differs by row,
  so the success / failure splits contain different episodes per row.
