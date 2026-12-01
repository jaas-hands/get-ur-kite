# BW-1: B-new size, ground truth only, wide starts (proposal, fixed before launch)

Approved by Aryan (2026-12-01, relayed). Written and committed before any BW-1 training step. Branch `bw1-train`, from
Anushka's db0677e (getting-kite-universal). Nothing below changes after launch; deviations are reported, not absorbed.

## Recipe
Source config: `configs/decoder/scratch/s2_bnew_x3200_hf.json` at db0677e (B-new). `scripts/decoder/dlevels/make_bw1.py` writes
`bw1_hf{,_s1,_s2,_s3}.json` and asserts that only these keys differ from the source:

| key | B-new (source) | BW-1 |
|---|---|---|
| distill_teachers, distill_alpha | s1_x3200 x3 + cf2_long x3, 0.5 | removed (ground-truth targets only) |
| start_wide_frac, start_wide_scale | absent (0, 1) | 0.5, 3.0 (half the starts at x3 KITE start noise: 15 mm / 15 deg / 15 % joint range) |
| snapshot_steps | absent | [60000, 80000, 100000], raw and EMA weights kept |
| monitor_wide | absent | true (evaluation-only logging, below) |
| out_dir | s2_bnew_x3200_hf | `${GETKITE_RUNS}/bw1_hf{,_s1,_s2,_s3}` |
| seed (the code's `seed` key; absent = 0) | 0 | 0, 1, 2, 3 |

Everything else is B-new's: 256 d_model x 6 layers x 8 heads; the same robots (3354) and train (3252: 800 prim + 2400 prim_x
x 25 records + 48 LEAP + multifamily), val (64) and extra_eval pools; lr 3e-4, warmup 500, batch 256, wd 1e-4, 100k steps,
eval_every 2500, ema_decay 0.999, canonical_frame, set_config_from set_bridge_zworld_c3_20k_b, hand_frame surface sampling,
no init_ckpt (from scratch). Without teachers every example, near or wide, has the ground-truth target.

Code additions (`src/getkite/decoder/train_joint.py`), all default off, so every existing config trains as before:
- `snapshot_steps`: at each listed step writes `snap_<step>_raw.pt` (the `last.pt` format) and `snap_<step>_ema.pt`
  (the `ema_best.pt` format).
- `monitor_wide`: at every eval, the val and extra_eval pools re-scored with the same records and start seed but the start
  noise x start_wide_scale (raw and EMA), logged as `eval_wide` / `eval_ema_wide`; each logged training row adds
  `train/motion_near_ex`, `train/motion_wide_ex` (mean per-example motion loss of the near / wide starts in the batch) and
  `train/wide_frac`. It reads only; no training input, loss or RNG changes (smoke (a') and (b)).
- `infra/aws/train.sh`, `train_userdata.sh`, `aws.sh`: our Spot launcher (copied unchanged from infra/aws-spot 6371d70).

## Smoke (all must pass before launch)
(a') Her unmodified db0677e and bw1-train, same config with distillation off and wide off: the first 200 steps of logged
losses identical within float tolerance (the original (a), equality with her s2_bnew_x3200 log, cannot be run: the s1_x3200
teachers and her log are not available). Also logged: the loss with only the 3 CF2 teachers (sanity).
(b) Wide on: wide examples get exactly the GT targets; wide fraction about 0.5; wide start noise x3 KITE's.
(c) Snapshot files written (tiny snapshot_steps), raw and EMA.
(d) Every data path in the BW-1 configs resolves from our S3 (prim_x, prim, LEAP, multifamily, set bridge, robots).

## Launch
4 seeds, one g6e.xlarge (L40S) Spot machine each, from the pushed bw1-train commit, self-terminating after DONE and upload
(hard cap 14 h). Run dirs (snapshots, logs, DONE) in `s3://.../runs/bw1_hf*`.

## Monitoring and alerts
Every 2.5k steps (the training eval): near-goal val (x1), x3-noise val, held-out bodies (prim_heldout, primx_heldout,
leap_heldout, new_hands_fresh), near vs wide training loss.
Alerts, checked at 10k / 25k / 50k, any of:
- NaN or divergence: a non-finite logged loss, or val all/model/contact_mm more than 50 % above its best so far;
- x3 val worse than CF-3S wide's; near-goal val more than 1 mm worse than CF-3S wide's.
Comparison basis (there is no CF-3S training log): CF-3S wide s0-s2 FINAL checkpoints (runs/cf3s_wide_hf*/best.pt, the
checkpoints read in checks/cf3s-wide-readout), scored once with this same evaluator on BW-1's val pool at x1 and x3 (same
records, val_start_seed), mean over the 3 seeds, on all/model/contact_mm. This is a final-vs-in-progress comparison, so it is
stricter than same-step, and early alerts (10k, 25k) are likely; every alert is reported with the step and both numbers.
An alert = a message to the coordinator. No automatic change, stop or restart.

## After training (fixed now)
Offline guards (reported per seed): held-out bodies (training-log pools) and the 7 external (new-family) hands near-goal,
median corr_mm <= +2.0 mm vs B-new. B-new reference = bnew_tail_s0 (B-new + tail, seed 0), because s2_bnew_x3200_hf is not
available; scored with the same evaluator and records.
Selection on s4000000: Barrett + Wuji, 1 call, 6 candidates per seed (60k / 80k / 100k x raw / EMA). Per seed the most
successes (Barrett + Wuji) wins; ties -> later step, then raw. Of the 4 chosen, the seed with the most successes is the
candidate (same tie rule, then lower seed).
Report on s5000000 (not inspected by anyone before this readout): Barrett / Wuji / Allegro, 100 episodes each. Systems:
4 BW-1 seeds (chosen snapshots), B-new + tail s0, CF-3S wide s0-s2, CF-3e s0, KITE. Exact McNemar, Wilson intervals, failure
stages, lag, finger closing.
SUCCESS = the candidate is better than B-new + tail s0 on Wuji or Barrett (exact McNemar p < 0.05), not significantly worse on
either, and Allegro success not below B-new + tail s0's.
No reruns or exclusions after results; crashes are reported as crashes.
