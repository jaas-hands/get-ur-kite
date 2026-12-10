# RT-CL: closed-loop fine-tune of rt1_s0 (plan, pushed before any training)

Owner: Simon (session getyourkite-92). Branch `train/clft-rt1` (from `bw1-train` 43cf9a9). Spec: "Training spec:
closed-loop robustness on unseen hands" (Dec 8, for Anushka and Aryan). Written Dec 9 before any RT-CL training or
result. Changes after this point go in an amendment log at the end, with time and reason.

## Why

rt1 reaches KITE's decoder on Barrett and Allegro under KITE's task policy, the hands its DAgger tuples came from, and
falls behind the earlier decoders on every hand without them: Wuji (61 of 300 vs 111-139) and the 7 NH hands
(`docs/task_policy_nh_plan.md` readout, Dec 9). On Wuji the R3 probe shows rt1 moving away from the target when fed its
own output (fingers 25 % open: -42 %; wrist 1 cm: -59 % after 5 calls; KITE +17 % / +30 %). Three calls per step help
on several hands (MetaHand 14 -> 136 of 300). The fine-tune trains the closed loop on every training hand with the
record's own grasp as the label, so it needs no KITE labels.

## Training (one run, seed 0)

- Code: `src/getkite/decoder/train_joint.py` on this branch, new keys off by default (`near_*`, `cl_on_near`,
  `cl_weights`, `fp_*`); the existing CL-FT unroll (BW-1 part 2, `closed_loop_ft.py`) does the iteration.
- Config: `configs/decoder/scratch/rtcl_s0.json` from `scripts/decoder/dlevels/make_rtcl.py` = `bw1_hf.json`
  (sha256 2c91f4b4...) plus the overrides listed there. `bw1_hf.json` is rt1's recipe without the trajectory tuples
  (rt1_s0's stored config differs from it only in `traj_pool`/`traj_frac`/`traj_val`, `out_dir` and defaults).
- Init: rt1_s0 raw weights, step 100k (`eval/rt1_s0/best.pt`, sha256 d6b9eade... on the cluster). Optimiser and EMA fresh.
- Steps and rates: 20k steps, batch 256, lr 1e-4 (contacts 3.3e-4, rt1's ratio), 500 warmup, cosine, EMA 0.999;
  snapshots (raw) at 10k, 15k, 20k.
- Starts: half of each batch keeps rt1's starts (KITE noise, 50 % at 3x). The other half starts near the grasp, from
  the goal: 40 % fingers only, 30 % wrist only, 30 % both. Fingers: each active joint moves u ~ U(0, 0.5) of the way
  from the goal toward its farther joint limit. Wrist: U(0, 2 cm) in a random direction and U(0, 5 deg) about a random
  axis.
- Unroll: on exactly the near-grasp half, K = 4 calls, each fed the previous call's full output (no partial execution,
  no goal motion), loss on every call against the record's grasp, weights 1 : 2 : 3 : 4 (call 1 is the ordinary loss).
- Fixed point: on a random quarter of each batch, started exactly at the grasp, the decoder's step is penalised
  (weight 0.5).
- Data: rt1's training hands and records (Allegro and Barrett: KITE's sampler, seeds 101 / 202 / 303, regenerated on the
  cluster Dec 9 with KITE 1361595 and get-ur-kite-dataset 6c6fc1b, SHA256s in the run log; LEAP: the dataset's
  kite_code train examples, as rt1). Wuji, the NH hands, Shadow and the LEAP test hands are not in training.

Deviations from the spec, all for time (report due Dec 11): no on-policy buffer (spec item 4, allowed by the spec for
the first run); no KITE-labelled tuples (spec item 5: Aryan's tuple data and loader are not in our repo); the loss is
the existing CL-FT residual loss with no gradient between calls (spec: gradients through all iterates, detaching early
ones allowed); finger starts open toward the farther joint limit, as the training records carry no closing direction
(the probe below uses each hand's closing sign from KITE episodes); one seed, no second seed from rt1_s2.

## Gate (offline; decides which snapshot, if any, goes to policy runs)

Run on the 10k, 15k and 20k snapshots and on rt1_s0 in the same jobs. Probe = the R3 gain probe
(`run_decoder_variant.py probe` on `policy/interaction`, KITE's decoder in control, policy seed 2, the same 40 episodes
per hand as R3), on cluster CPU nodes instead of the laptop; rt1_s0 is rerun in the same jobs, so the comparison is
paired and machine-matched.

1. **Wuji:** after 5 calls, the median share of the way back to the target is positive for fingers opened 25 % and
   for the wrist moved 1 cm.
2. **Barrett and Allegro:** fingers opened 25 %, after 5 calls, not more than 5 points below rt1_s0 in the same run.
3. **Offline accuracy:** kite_code test splits (`run_offline.sh`, as the RT-1 eval plan), mean contact position error
   no more than 0.2 mm above rt1_s0.

A snapshot passes if 1-3 all hold. Among passing snapshots, the one with the highest Wuji value (mean of the two
item-1 medians) goes on; policy runs never select. If none passes, training stops here and the result is reported as
such.

The NH hands are not in the gate: the probe needs KITE's decoder in control, which has no head for them (spec: Wuji and
the NH2 hands).

## Policy runs (only for the snapshot that passed)

KITE's task policy, Objects Placing, the 100 shipped episodes, policy seeds 1-3, plain decoding (one call per step):
Wuji (raw MuJoCo, cluster CPU) and the 7 NH hands (`docs/task_policy_nh_plan.md` path, same sim root); Barrett (mjlab,
A6000) and Allegro if time allows. Readout per hand and seed: successes of 100, errors, paired exact McNemar against
rt1_s0 and against B-new + tail s1 from the existing runs on the same episodes. The shipped episodes have been looked at
many times, so this is descriptive; a claim needs the fresh recorded-intent set (s13000000, eval/new-models session).

## Amendments

- Dec 9, 20:30 EST, before any training: rt1's LEAP-family training data is mostly generated bodies (800 `prim` and
  2,400 `prim_x` hands x 25 records; 48 dataset hands), held only in the team's S3. Regenerated on the cluster with the
  documented, deterministic recipes: `prim` P0000-P0899 (`kite_data.build_prim hands --n 900 --seed 20261119`,
  `repair_prim_fps.py`, records by `configs/decoder/dlevels/record_plan.json`) and `prim_x` X0000-X2499
  (`build_prim hands --variant prim_x --start 0 --n 2500`, records by `configs/decoder/primx/record_plan_prim_x.json`),
  with get-ur-kite-dataset `prim-x` eb37adb (`~/GRILL/gkd_primx`, `GETKITE_DATASET` there; the 48 dataset hands linked
  from the main copy). Script `~/GRILL/clft/gen_prim.sbatch` (jobs 754661/754662). If the regenerated records cannot be
  matched to the hand names in the config, training waits; it does not run on a reduced data mix without a new
  amendment.
- Same time: the smoke run (300 steps, code check and speed only, not a result) runs on the hands already present
  (Allegro, Barrett, 48 dataset hands; no generated bodies). Its output is discarded.
- Dec 9, 20:35 EST, before any training: the smoke run showed two monitoring-only eval sets with no files on the cluster
  (`extra_eval.leap_heldout`: the LEAP val split was never generated there; `extra_eval.train_goals_new`: the
  multifamily_10x LEAP pool). Both dropped from the config (`make_rtcl.py`); they never enter the loss, the snapshot
  choice or the gate. Training jobs request RTX A6000s (`--gres=gpu:nvidia_rtx_a6000:1`): the first smoke landed on a
  TITAN X, which this torch build does not support.
- Dec 9, 20:45 EST (training job 755258 launched 20:43 from 46c53fb, config sha256 6c9d78c9...; no result seen yet):
  the regenerated data is not byte-identical to the originals. Against CF-3e's recorded data hashes
  (`checkpoints/cf3e/s*/provenance.json`), all 850 checked `prim` record files, the 4 `multifamily_pilot` and the 2
  `multifamily_10x` Allegro/Barrett files differ (no recorded hashes exist for `prim_x`). The documented byte-identical
  environment is Python 3.12.7 / torch 2.15.0 / numpy 2.4.6; the cluster has Python 3.10.19 / torch 2.9.1 / numpy 2.2.6.
  So the fine-tune sees records from the same generators, seeds and plans, but not rt1's exact records, and possibly
  not the same generated bodies. No held-out hand is involved. Training continues on this data; the gate's offline
  accuracy check (item 3) uses the kite_code test splits, which are unaffected.
- Dec 9, 21:20 EST, before any snapshot exists: gate item 3 made exact: on each of the 4 kite_code test splits
  separately (finger_subset, joint_count, geometry, combined), our metric's mean contact error (`ours_mm`,
  `score_ours.py`) at most rt1_s0's + 0.2 mm. rt1_s0 rescored on the cluster with the gate pipeline reproduces
  `docs/rt1_readout.json` (eval/new-models) exactly: 10.803 / 10.057 / 10.104 / 10.512 mm. Items 1-2 read
  `readout_grasp_tests.py probe` (policy/interaction), median of `after5` for `fingers:0.25` and `wrist:0.01`.

## Result (Dec 10, 02:40 EST)

No snapshot passes the gate, so training stops here and there are no policy runs (rule above). Gate probe: after-5
median share of the way back to KITE's target, policy seed 2, 40 episodes per hand, rt1_s0 rerun in the same jobs.
Offline: `ours_mm` on the kite_code test splits (finger_subset / joint_count / geometry / combined).

| item | rt1_s0 | rtcl 10k | rtcl 15k | rtcl 20k |
|---|---|---|---|---|
| 1. Wuji fingers:0.25 (> 0) | -0.42 | -0.00 fail | +0.03 | +0.03 |
| 1. Wuji wrist:0.01 (> 0) | -0.59 | +0.27 | +0.25 | +0.28 |
| 2. Barrett fingers:0.25 (>= rt1 - 0.05) | 0.61 | 0.40 fail | 0.44 fail | 0.43 fail |
| 2. Allegro fingers:0.25 (>= rt1 - 0.05) | 0.20 | 0.33 | 0.33 | 0.33 |
| 3. finger_subset mm (<= rt1 + 0.2) | 10.803 | 11.246 fail | 11.170 fail | 11.090 fail |
| 3. joint_count mm | 10.057 | 10.784 fail | 10.684 fail | 10.615 fail |
| 3. geometry mm | 10.104 | 10.760 fail | 10.666 fail | 10.608 fail |
| 3. combined mm | 10.512 | 11.044 fail | 10.965 fail | 10.884 fail |

Reading: the fine-tune removes rt1's Wuji divergence under small perturbations (now close to KITE's decoder for the
wrist) and improves Allegro, but costs 0.3-0.7 mm offline contact error (success at 1 cm about 25 % -> 18-20 %) and
Barrett's recovery from small finger openings. Snapshot sha256 (raw): 10k 42a47564..., 15k c0d1deb2..., 20k
bf03ccd9.... Readouts: cluster `~/GRILL/clft/gate_read/rtcl_*`, `~/GRILL/clft/offline/rtcl_*`. Training job 755258
completed (requeued once at 00:40, resumed from `last.pt`).
