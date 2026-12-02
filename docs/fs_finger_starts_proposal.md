# FS: from-scratch BW-1 with finger starts (predeclared, 2026-12-02)

Written before any FS code, test or run exists. Anushka gave her go for the port, the tests and the runs; Aryan approved
the plan ("send the from-scratch reply as drafted"). NO training run is launched until BOTH (i) Aryan's own OK for the
compute and (ii) the wide-share decision from the NH stage-2 readout (below). Until then: port and tests only.
Amendments are appended at the end with time and reason.

## Question

BW-1 (docs/bw1_proposal.md) trains wide wrist + finger starts around the goal. Exp 6 (Anushka) and the CTL mechanism
readouts point at finger starts that are far from the goal (open hand, or more closed than the goal) as a separate
ingredient. FS asks whether BW-1 trained from scratch with such finger starts closes better live, at no cost elsewhere.

## Base (unchanged)

BW-1 at bw1-train `23a5b00`: `src/getkite/decoder/train_joint.py` and `configs/decoder/scratch/bw1_hf{,_s1,_s2,_s3}.json`
(made by `scripts/decoder/dlevels/make_bw1.py`): B-new size and data, from scratch, distillation off,
`start_wide_frac` 0.5, `start_wide_scale` 3.0, `ema_decay` 0.999, `monitor_wide` true, 100k steps, batch 256, lr 3e-4,
warmup 500. Every FS config = the BW-1 config of the same seed, changed only by the keys below.

## Finger starts (the only change)

On a fraction of training examples the start's FINGER coordinates `qc1` are replaced; the wrist start (`R1`, `t1`) and the
goal (`qcg`, `Rg`, `tg`) are unchanged. As in Anushka's implementation the finger start is applied AFTER the tail / wide
blocks, from the start as drawn so far, with its own draws: a finger start can sit on top of a wide (3x) wrist start
("independent of the wide starts" means exactly that).

- One finger-start mask at 30 % (`start_open_frac` 0.30, her key: her `open_fingers` draws it), split 50 / 50 by a
  further per-example draw (`start_open_sym_share` 0.5): one half keeps her opened start, the other half gets the
  symmetric start instead. Never both on one example.
- Her rule (`open_fingers`, Anushka's commit `4f74016`, ported verbatim with her keys and defaults: `start_open_frac`,
  `start_open_max` 0.5, `start_open_flat_prob` 0.5, `start_open_weight` "inv_mult"): per example opened ~ U < frac,
  f ~ U[0, `start_open_max`], flat ~ U < `start_open_flat_prob`; target = the flat hand (q = 0 clamped to the limits) if
  flat, else a uniform-random configuration within the limits; q1 <- clamp(q1 + f (target - q1)) on the active joints
  (`rec.active` & valid coordinates) of opened examples; everything else unchanged.
- Symmetric rule (ours), on the other half of the mask: per active joint j, independently, d_j ~ U[`start_open_sym_lo`,
  `start_open_sym_hi`] = U[-0.10, +0.25]; s_j = sign(q_flat_j - q1_j), q_flat = 0 clamped to [lower_j, upper_j]
  (s_j = 0 when |q_flat_j - q1_j| < 1e-6: that joint is not displaced); q1_j <- clamp(q1_j + s_j d_j (upper_j - lower_j)).
  d > 0 moves toward the flat (open) hand, d < 0 away from it (the closed side, up to 10 % of the range). q1 = the start
  as drawn before the finger start, as in her rule.
- m = HER definition, for both halves (main session, 2026-12-01): the RMS over the active joints of the start offset from
  the goal in units of KITE's joint noise x range, m = max(1, sqrt(mean_j ((q1_j - qg_j) / (joint_frac x range_j))^2)),
  computed on the final finger start (opened or symmetric). The exact expression is copied from `4f74016`
  (`dj`, `mj` in her loop) and logged in the Amendment log before any run.
- Weight 1/m (her "inv_mult") on the finger-joint term only, for finger-start examples (her `weight_j` argument of
  `residual_loss`: per = lr + lj x weight_j, times the tail weight if any); the root term keeps weight 1; examples without
  a finger start have weight 1.
- Random draws: her function and the split / symmetric draws use their own CPU generator, seeded seed + 3000 + step,
  instead of her `sgen` (so arm F keeps exactly the wrist / wide draw sequence of its BW-1 control, which helps the
  pairing). Her function itself is unchanged; test (b) checks it draw for draw against `4f74016` on a fixed generator.
- Default off: `start_open_frac` 0 -> no draw at all, so flag-off training is bit-identical to `23a5b00` (test a).
- Her setup assert uses the key `unroll_k`; ours is `cl_unroll_k` (BW-1 part 2): adapted to `cl_unroll_k == 1`.
- As in her loop, opened examples are added to the `wide` mask that selects ground-truth targets in the teacher term
  (no effect here: no teachers) and that splits the `monitor_wide` near / wide training-loss logs (logging only).
- Logging: the finger-start examples' weighted loss is logged separately (`train/fs`, `train/fs_n`, `train/fs_open_n`).

## Arms, seeds, wide share

- Arm F: finger starts as above + BW-1's wide share (50 % at 3x). Seeds s0-s3; seed k paired with BW-1 seed k.
- Wide-share rule (fixed now): if the NH stage-2 primary P1 (docs/newhand_live_proposal.md, extender) shows BW-1
  significantly WORSE than bnew_tail_s0 on the new hands (Holm-adjusted p < 0.05, BW-1 lower), a third arm F30 is added:
  finger starts + 30 % of starts at 3x (`start_wide_frac` 0.3), same seeds s0-s3. Otherwise only arm F runs.
- Controls: the existing BW-1 100k raw checkpoints (`runs/bw1_hf{,_s1,_s2,_s3}/snap_100000_raw.pt`) IF test (f) passes;
  otherwise fresh controls (flag-off configs, same seeds) are trained with the arms.
- Checkpoint fixed in advance: final 100k raw. 25k / 50k / 60k / 80k raw and EMA are report-only
  (`snapshot_steps` [25000, 50000, 60000, 80000, 100000]).
- Configs: `configs/decoder/scratch/fs_hf{,_s1,_s2,_s3}.json` (`start_open_frac` 0.30, `start_open_sym_share` 0.5;
  `fs30_hf*` for F30), made by
  `scripts/decoder/dlevels/make_fs.py` from the BW-1 configs; `out_dir` `${GETKITE_RUNS}/fs_hf{,_s1,...}`.
- Compute: 4 (or 8) runs on g6e.xlarge only (as BW-1); cost estimated and sent with the launch request.

## Tests (CPU box unless stated; any failure = stop and report, nothing tuned to pass)

- (a) Flag-off: training losses equal to `23a5b00` over 200 steps (same config, same seed, CPU).
- (b) Her rule: opened-start draws equal to `4f74016` on a fixed generator; reference = her function as given in the diff,
  copied into the test file.
- (c) The weight applies to the finger-joint term only: root term and examples without a finger start unchanged; joint term
  scaled by 1/m per example.
- (d) Resume equality: N steps straight = N/2 steps, save, resume, N/2 steps (checkpoints and losses identical).
- (e) Symmetric rule: displacements within [-0.10, +0.25] x range, sign convention (toward / away from flat), clamping at
  the limits, joints at the flat value and inactive joints untouched, wrist and goal untouched, finger-start share ~0.30
  split ~0.15 / 0.15 on 100k draws, never both rules on one example, m as specified.
- (f) Control validity: flag-off port, first 1k steps vs BW-1's own logged losses (`runs/bw1_hf*/log.jsonl`, steps
  100-1000: train/loss, train/root, train/joint): max relative difference <= 1e-3. BW-1 trained on L40S, so (f) runs on
  one g6e.xlarge (a test, not a training run; ~10 min). Pass -> the BW-1 100k raw checkpoints are the controls;
  fail -> fresh controls (reported).

## Readout (REPORT ONLY: no pass / fail line; Anushka decides)

- Fresh episode sets, unseen by both projects, made with the fresh-set pipeline after the FS finals exist, validated and
  uploaded uninspected:
  s12000000 (100 placing episodes; Barrett, Wuji, Allegro) and s12100000 (Wuji's second 100: Wuji 200 per seed).
  Never touched before the FS readout; runner guard `BW1_JOB=fs` -> s12000000 (B / W / A) and s12100000 (Wuji) only.
  s10000000 / s10100000 are not FS sets (s10000000 is reserved for the exp-6 confirmation set). The final-claim set
  (Anushka's rule) is not part of FS: unnamed and ungenerated here.
- Each arm vs its paired control: exact McNemar, paired by (set, episode); pooled over seeds as the main view, per seed
  alongside. Wilson intervals. CTL.md mechanism table (touch -> close, never-close, max flex after touch, failure stages,
  overshoot flags); Allegro broken down by failure stage.
- Reference rows: bnew_tail_s0, bnew_tail_s0_wrist15 (wrist-only alpha 1.5), KITE, CF-3e s0.
- Finals (100k raw) of every arm on the NH stage-2 hands (s8000000), report only.
- Offline, report only: Anushka's exp-5 close-from-open and hold-at-goal evaluations at 25k / 50k / final (her code, as
  forwarded); a closed-side check (starts more closed than the goal: does the prediction open back toward the goal?);
  the finger-start loss curve (`train/fs`).
- Finals to Anushka as before: weights + config + sha256 (slim copies with original and slim sha256).

## Operations

- Order: plan doc (this file) pushed first; then port + tests; report the tests and a launch-ready config set; WAIT for
  Aryan's compute OK and the NH stage-2 wide-share decision. Lower priority than NH stages 1 / 2 / 2b and s9100000.
- Rules as for BW-1: launch only from pushed commits; g6e.xlarge only; watcher with credentials checked; auto-resume;
  no reruns / exclusions after results; crashes reported.

## Amendment log

- 2026-12-02 ~00:20 UTC, port details, logged before any FS test or run (no FS code has run yet).
  - m, copied from 4f74016 (her loop): `crng = bank.coords_of(rb.r, bank.range[rb.r]).clamp_min(1e-6)`;
    `dj = ((sg.qc1 - sg.qcg) / (noise["joint_frac"] * crng)) * act`;
    `mj = (dj.pow(2).sum(1) / act.sum(1).clamp_min(1)).sqrt().clamp_min(1.0)`; `w_j = 1 / mj` ("inv_mult") on the finger-start
    mask, 1 elsewhere. Applied once, after the split, so the same m holds for both halves.
  - Symmetric rule, clarified (no change of intent): only the joint limits clamp, so a large d > 0 may carry a joint past the
    flat value; "toward / away from the flat hand" is the direction of the displacement.
  - Code (train_joint.py): `open_fingers` verbatim; `draw_finger_sym`; `fs_finger_starts(bank, rb, sg, cfg, noise, step, dev)`
    = her call on the per-step generator (seed + 3000 + step), the 50 / 50 split draw, the symmetric draw, then her m and w_j;
    called after the tail / wide blocks only when `start_open_frac` > 0. Setup asserts as hers, with `cl_unroll_k` for her
    `unroll_k`. As in her diff, both residual_loss calls (ground truth and teacher term) pass `w_ex, w_j` (the teacher call
    had no `w_ex` before; inert in every existing config: teachers and tail starts are never combined). residual_loss's new
    argument is her `weight_j` with her formula. Logged: `train/fs`, `train/fs_n`, `train/fs_open_n`, `train/fs_sym_n`.
  - Configs: make_fs.py -> fs_hf{,_s1,_s2,_s3}.json and fs30_hf*.json (only the FS keys, snapshot_steps, out_dir, _note and,
    for F30, start_wide_frac differ from bw1_hf*; asserted).
  - Tests: fs_smoke.sh ((a), (d), info run, and fs_tests.py for (b), (c), (e)) on a CPU box; fs_control_check.sh for (f) on one
    g6e.xlarge: BW-1's real schedule (total_steps 100000), stopped after step 1000, compared at steps 100-1000.

- 2026-12-02 ~02:20 UTC, test (f) result and DECISION, logged before any FS training. Test (f) (job fs_ctl_4f432d5, one
  g6e.xlarge, from 4f432d5): FAILED on all 4 seeds. Max relative difference vs BW-1's own logs at steps 100-1000:
  train/loss 0.357 / 0.429 / 0.217 / 0.376 (s0-s3), root 0.018-0.029, joint 0.011-0.025 (limit 1e-3). At step 100 every
  logged value (loss, motion, root, joint, contact, lr) equals BW-1's to the 5 logged digits; the runs then drift apart
  (mostly the contact loss), with an identical lr schedule - consistent with GPU floating-point nondeterminism (BW-1 ran from
  a2d1998 on another L40S box). Outputs: checks/fs-tests/4f432d5.../f/.
  Aryan's words (relayed by the main session and the coordinator): "A, and go with fresh controls" (A is about the NH plan).
  As relayed, per this plan's (f)-failure rule:
  - Controls = the same FS configs with the finger-start flag off (start_open_frac 0: no finger-start draw), same seeds
    s0-s3, same code commit, trained alongside the arms: configs fsctl_hf{,_s1,_s2,_s3}.json (and fs30ctl_hf* if F30 is
    triggered), made by make_fs.py --ctl. 8 runs, or 12 with F30.
  - Pairing: arm s_k vs fresh control s_k. The BW-1 100k raw checkpoints become report-only reference rows.
  - Still gated: tests (a)-(e) must pass; the wide-share decision from the NH stage-2 P1; then Aryan's explicit compute OK on
    the final run count. No FS training before all three.

- 2026-12-02 ~02:32 UTC, DECISION by Aryan (relayed by the main session and the coordinator), logged before any FS training.
  It REPLACES the fresh-controls decision of the ~02:20 entry above (kept as history, SUPERSEDED). Aryan's words:
  "make all training only 3 seeds, remove control runs because we have everything". As relayed:
  - Seeds: s0, s1, s2 only (arm F; and F30 if triggered). s3 is dropped everywhere.
  - Controls: the EXISTING BW-1 100k raw checkpoints for s0-s2 (runs/bw1_hf, bw1_hf_s1, bw1_hf_s2, snap_100000_raw.pt),
    paired by seed. No fresh controls, no fs30ctl runs.
  - Rationale recorded: test (f) matched exactly at step 100 and diverged later, consistent with GPU nondeterminism, which
    decorrelates any two GPU runs anyway, so fresh controls would not be more tightly paired.
  - Conditions: test (a) (flag-off bit-identical to 23a5b00 on CPU over 200 steps) must PASS before any launch. Also, as
    evidence for this log: the old-vs-old noise-floor test (a2d1998, bw1_hf_s2, twice on the same g6e.xlarge, first 1k
    steps; scripts/decoder/dlevels/bw1_smoke/fs_noise_floor.sh), reported with the same max-relative-difference table as (f).
  - F30, only if the NH stage-2 P1 shows BW-1 significantly worse: fs30_hf s0-s2 vs F s0-s2 (the wide-share question);
    F30's finger effect is also read against BW-1, report only.
  - Run count: 3 (F), or 6 with F30 (waves of 2 on g6e.xlarge: ~13-14 h, or ~20 h).
  - Queue: FS CPU tests (a)-(e) right after NH stage 2, ahead of NH 2b and s9100000.
  - Still no training launch until Aryan's explicit compute OK.
  Changes: the fsctl_hf* / fs30ctl_hf* configs and fs_hf_s3 / fs30_hf_s3 are REMOVED from the tree (so they cannot be
  launched); make_fs.py makes s0-s2 only (--ctl kept, marked unused); fs_hf{,_s1,_s2} and fs30_hf{,_s1,_s2} regenerate
  byte-identical. The readout's pairing is arm s_k vs BW-1 s_k (k = 0-2), as in the plan's (f)-pass branch.

- 2026-12-02 ~02:35 UTC, COMPUTE OK by Aryan (relayed by the main session and the coordinator), logged before any FS
  training. Aryan's words: "yes OK 3 runs". As relayed: arm F only (fs_hf, fs_hf_s1, fs_hf_s2; 3 runs) from a pushed commit,
  2 g6e.xlarge boxes then 1, BW-1's watcher / auto-resume / budget rules; gate = CPU tests (a)-(e) all PASS (the noise floor
  is evidence, not a gate); not waiting for the NH readout. F30 is NOT covered (if the NH P1 triggers it: report and wait).
  After the finals: s12000000 / s12100000, offline checks, readout (guard BW1_JOB=fs), finals to Anushka.

- 2026-12-02 ~02:36 UTC, HOLD (Anushka's request, relayed by the main session and the coordinator), logged before any FS
  training. Do NOT launch any FS training run, even if tests (a)-(e) pass: Anushka asked to wait for her exp-6 offline checks
  (tonight); she then decides whether the full-scale run goes ahead. Aryan's compute OK above stays recorded but is SUSPENDED
  until her go AND Aryan's reconfirmation. Continuing (she said porting and tests are fine): the port tests (a)-(e) and the
  noise-floor test. No chain or watcher is armed to launch FS training (checked: process list and chain scripts; the FS test
  box runs only the test scripts).

- 2026-12-02 ~02:37 UTC, DESIGN ACCEPTANCE by Anushka (relayed by the coordinator). Her words: "Accept the change". It covers
  the ~02:32 design change: 3 seeds s0-s2 with the existing BW-1 100k raw checkpoints as the seed-paired controls. It is the
  design only: the HOLD above stays (no FS launch until her exp-6 checks are in AND her explicit go, then Aryan reconfirms
  compute).

- 2026-12-02 ~02:55 UTC, noise-floor result (evidence for the ~02:32 entry; not a gate; FS stays on HOLD). Job
  fs_nf_08d9b00, one g6e.xlarge (i-0e58af2042fe652b7), code a2d1998 (BW-1's own), config bw1_hf_s2, run twice on the same
  box, steps 100-1000 (outputs: checks/fs-tests/08d9b00.../noise_floor/). Max relative difference (as test (f)):
  | comparison | train/loss | train/root | train/joint |
  |---|---|---|---|
  | run 1 vs run 2 (same code, same box) | 0.287 | 0.0138 | 0.0082 |
  | run 1 vs BW-1's log | 0.330 | 0.0226 | 0.0103 |
  | run 2 vs BW-1's log | 0.204 | 0.0215 | 0.0105 |
  | test (f), port flag-off vs BW-1's log, s2 (s0-s3) | 0.217 (0.217-0.429) | 0.018-0.029 | 0.011-0.025 |
  At step 100, run 2 matches BW-1's log to ~2e-7 on loss / root / joint while run 1 already differs (loss 47.658 vs 47.724,
  rel 1.4e-3); the largest gaps are at step 200 (run 1 vs run 2: 0.58 on some logged train/* term). BW-1's own code on one
  GPU does not reproduce itself, by the same order as test (f)'s port-vs-BW-1 gap: consistent with GPU nondeterminism.

- 2026-12-02 ~03:51 UTC, QUEUE (Aryan, relayed): "Cancel the press probe and remove the port tests from the [queue] only for
  now". The FS CPU port tests (a)-(e) are REMOVED from the queue for now, NOT cancelled: they are rerun on the final FS code
  before any FS launch. FS stays on HOLD.

- 2026-12-02 ~04:00 UTC, FS v2 (relayed by the coordinator), logged before any FS v2 code or run. Anushka: "Accept with
  changes" (FS v2 with her changes, included below). Aryan: "yes start coding v2 now". Port and tests only; NO training: FS
  stays on HOLD until the exp-6 live readout, Anushka's go AND Aryan's compute reconfirmation.
  FS v2 SUPERSEDES v1's finger-start rule (Anushka's open_fingers + our symmetric half) and its 1/m joint weighting; the v1
  configs (fs_hf*, fs30_hf*) are removed. v1 code stays in train_joint.py as history (off by default).
  - Base: BW-1 at 23a5b00 unchanged (256 x 6, same data, no teachers, 100k, 50 % wide 3x wrist starts). F30 (30 % wide)
    only if the NH stage-2 P1 triggers it (configs made only then).
  - Finger starts: 40 % of examples (one per-example mask), drawn independently of the wide wrist starts. For those examples
    the start pose of the ACTIVE finger joints = KITE's RobotModel.sample_random_q mixture, finger joints only. Code evidence:
    third_party/KITE @ 136159544aea68f5e8b6cc64f17d221e825e3eee, robot_model/robot_model.py, `def sample_random_q` at line
    2896 (RobotModel). Per call: u ~ U[0,1] (B x dof), mode ~ U[0,1] (B x 1), correlated = 0.75 x U[0,1] (B x 1) + 0.25 u,
    extreme_choice ~ randint(0, 2) (B x 1); extreme = u^2.5 if extreme_choice else 1 - u^2.5; center = 0.5 + 0.5 (2u - 1)^3;
    t = u (mode < 0.25) / correlated (< 0.55) / extreme (< 0.80) / center, clamped to [0, 1]; q = lower + t (upper - lower);
    non-finite limits -> U[-pi, pi] (a trailing draw). Draw order kept (u, mode, correlated draw, extreme_choice).
    Differences from the relayed summary, from the source: (1) u is drawn over KITE's full dof, i.e. the 6 virtual root joints
    first, then the finger joints, so the port draws width 6 + n_fingers and keeps the finger part; (2) the "correlated"
    shared draw is one value per example; (3) all limits of KITE's Barrett / Wuji / Allegro models are finite (virtual joints
    +-2 / +-10 m and +-pi / +-2pi), so KITE makes no trailing draw for them; (4) KITE then applies
    _apply_fixed_zero_joint_constraints (empty for these hands) and zeroes the base translation (virtual joints only).
    Robots without a KITE model (the LEAP hands in the training pool) get the same mixture with dof = 6 + their joint count.
    A batch is processed per robot (ascending robot id), each robot's examples in batch order, so a single-robot call
    reproduces KITE's draws on a fixed generator.
  - Own RNG stream (as v1: seed + 3000 + step); finger starts off = bit-identical to BW-1's code.
  - FULL weight: no 1/m or any finger-start down-weighting. Targets unchanged (the goal for every joint). Wrist and goal are
    untouched by finger starts.
  - Seeds s0-s2. Controls = the existing BW-1 100k raw s0-s2. Fixed checkpoint: final 100k raw; snapshots at 25k / 50k /
    60k / 80k are report-only. Logged: the finger-start share and the loss on those examples (train/fs, train/fs_n).
  - OFFLINE CHECKS:
    - HEADLINE: Anushka's settle check on the real s7000000 touch states, run by HER side on the 25k / 50k / final slim
      checkpoints (sha256) that we send; it goes to Anushka before anything goes live.
    - Plus: close-from-open at f 0.25 / 0.5 / 1.0; hold at goal; the blocked-joint gap (as the squeeze check); near-goal
      <= +0.5 mm vs the BW-1 control on the 7 external hands; source validation <= 3 %.
  - LIVE READOUT (report only): fresh s12000000 + s12100000 (Wuji 200); main result pooled over seeds and paired by episode,
    per seed alongside. Rows: FS v2 s0-s2, BW-1 s0-s2, bnew_tail_s0 and bnew_tail_s0_wrist15, CF-3e s0, KITE, and the best
    exp-6 seed as a reference row only. The runner guard `fs` is extended to these rows in the same port (extender).
  - PORT TESTS (CPU; any failure = STOP and report): (a) finger starts off: losses bit-identical to 23a5b00 over 200 steps;
    (b) on a fixed generator our finger-start draws equal KITE's sample_random_q on the active finger joints (KITE's function
    imported from the checkout as the reference); (c) full weight: all loss weights 1; (d) resume equality; (e) only active
    finger joints change, within limits; wrist / goal / inactive joints unchanged; masked share ~ 0.40.
  - Configs: fs2_hf, fs2_hf_s1, fs2_hf_s2 (differ from bw1_hf* only in the FS v2 keys, out_dir, snapshot_steps, _note).

- 2026-12-02 ~04:05 UTC, FS v2 COMPUTE OK by Aryan (relayed by the coordinator), logged before any FS v2 run. Aryan's words:
  "compute OK for 3 runs" (fs2_hf, fs2_hf_s1, fs2_hf_s2; NOT the 30 % arm). Aryan wants v2 launched as soon as the code is
  ready, without waiting for the exp-6 readout or the port tests.
  - HOLD: nothing launches until Anushka's go, relayed by the coordinator. The launcher is staged but not armed; it fires only
    on the coordinator's explicit relay.
  - GPU order: s0 + s1 first (2 x g6e.xlarge), then s2. Watcher with credentials verified, auto-resume and budget rules as BW-1.
  - Slim 25k / 50k / final snapshots, with sha256, go to Anushka's side (dropbox, as before) for her settle check as each lands.
  - Port tests (a)-(e) now run on CPU IN PARALLEL with training, NOT as a gate (changes the earlier rule):
    - (b), (d) or (e) fails -> STOP the FS v2 runs immediately and report;
    - (c) fails (any loss weight not 1) -> also STOP and report: it breaks the full-weight design (not in the relayed list;
      treated as (b) / (d) / (e));
    - (a) fails -> the runs CONTINUE and it is reported: fresh controls would then be needed (a separate decision).
    - (b) already PASSED (local, 8b0bd9d's code; Allegro / Barrett bit-equal to KITE's sample_random_q).

- 2026-12-02 ~04:07-04:13 UTC, FS v2 GO (relayed by the coordinator), logged before any FS v2 run. THE HOLD IS LIFTED for
  fs2_hf, fs2_hf_s1, fs2_hf_s2 ONLY.
  - Anushka: "Go, but stop the runs if the KITE-draw test fails as well". Her full conditions, her words "Yes, with
    conditions", as relayed:
    1. KITE-draw test = (b) is a STOP test, with (d) and (e). (b) already passed locally (bit-equal) - recorded above.
    2. (a) failing -> runs continue, and fresh controls are ADDED (a separate step).
    3. Report as soon as available: pass / fail per port test, the launch commit, config sha256 per run, and each run's start
       time (UTC). It all goes to her side.
    4. Slim 25k snapshot (sha256) to her side as soon as it exists, then 50k and final 100k raw.
    5. Nothing goes live without her OK after her settle check on the finals. Live is report-only, pooled main plus per seed
       (episode sets: see the readout change below).
    6. Everything else as accepted. F30 only if the NH P1 triggers it + Aryan's OK.
  - Aryan: "compute OK for 3 runs" (above).
  - STOP LIST (runs in parallel with training): (b) KITE draw, (c) weights (ours, as logged ~04:05), (d) resume, (e) joints /
    limits / share -> STOP ALL FS runs immediately and report. (a) -> runs continue, reported; fresh controls added separately.
  - Aryan's stop-rule addition, his words: "the stop tests add a condition to fix the setup and run again until the setup is
    fixed". Procedure, as relayed: (1) stop all FS runs immediately; (2) diagnose, then fix the setup or code with the
    smallest change, the design fixed (no change to the share, weights, targets or recipe; a fix may only make the code do
    what the plan says); (3) rerun ALL port tests (a)-(e) on the fixed commit; (4) if all stop tests pass, relaunch the FS runs
    FROM SCRATCH (step 0) from the pushed fixed commit, never resuming from checkpoints trained on the buggy code (kept as
    history only); (5) report each round: failure, fix diff, new commit, test results, relaunch time (to Aryan and Anushka's
    side); every fix is a bundle verified and pushed by the coordinator before the relaunch; (6) repeat until the setup
    passes, cap 3 fix rounds, then stop and wait for Aryan; (7) a failure that cannot be fixed without changing the design:
    stop and ask, no fix. (a) failing is unchanged.
  - Anushka accepts the fix-and-relaunch rule with no pre-review, her words: "No, relaunch and report". Per round, at the
    relaunch: the fix diff, the new commit and the per-test (a)-(e) results go to her side, which reviews the diff at once; if
    they flag it as more than a bug fix, that round stops and comes to both sides. A design change always stops and comes to
    both sides. Cap of 3 rounds unchanged.
  - NH stage-2 P1 (reported ~04:20; extender docs/newhand_live_proposal.md): BW-1 not significantly worse (p 0.254) -> F30 is
    NOT triggered.

- 2026-12-02 ~04:13 UTC, FS v2 LIVE READOUT CHANGE (Aryan's proposal; Anushka: "Accept, with the flag"), logged before any FS
  live run; training is unaffected. It replaces the s12000000 / s12100000 readout above:
  1. The live readout uses s8000000 (+ s9100000 for Wuji: 200) on ALL hands: Barrett / Wuji / Allegro + the 5 NH hands
     (inspire, aero, sharpa, metahand, schunk). s12000000 / s12100000 are NOT generated.
  2. Guard (extender bw1/one.sh): fs -> s8000000 (barrett / wuji / allegro + inspire / aero / sharpa / metahand / schunk) and
     s9100000 (wuji only); the fs -> s12 cases removed; the fs row restriction kept, updated to the rows below.
  3. Rows run: FS v2 s0-s2 on all 8 hands; BW-1 100k raw s0-s2 wherever missing on s8000000 (paired controls; NH stage 2 has
     bw1_s2 / s3 on the NH hands); CF-3e s0 on B / W / A if missing. Everything else is REUSED from the exp-6 and NH stage-2
     runs (same episodes, same checkpoint sha256, verified when assembling).
  4. Readout: pooled main, paired by episode, per seed alongside; mechanism table; report only.
  5. Live only after Anushka's OK following her settle check on the finals.
  6. FLAG (hers): if the 30 % wide arm ever runs, its design depends on the NH readout on s8000000; its s8000000 rows are marked
     "design informed by this set" and no claim about it is based on s8000000.
  7. Final-claim rule unchanged: one never-generated set, scored once at the end.

- 2026-12-02 ~04:29 UTC, FS v2 GPU FALLBACK (Aryan, relayed by the coordinator; the runs do not wait for this commit). Aryan's
  words: "yes to all three, fallback after 60 min". Launched 04:20 UTC from 002d150; no g6e.xlarge Spot capacity at first try.
  - If there is still no g6e.xlarge Spot capacity at ~05:20 UTC (60 min after the go), g6e.2xlarge Spot (same L40S GPU) is
    allowed. It takes the whole 8-vCPU G quota, so runs go ONE AT A TIME: s0, then s1, then s2.
  - If g6e.xlarge capacity returns, it is used, two at a time, only when the G quota allows (never above 8 vCPU).
  - No other GPU families. Same code, configs, commit 002d150, watcher and auto-resume; the instance type does not change the
    recipe; each run's instance type is recorded in the launch report. Mixed types across seeds are OK (same GPU model).

- 2026-12-02 ~04:50 UTC, FS v2 CAPACITY + WATCHER LOG (Aryan, relayed by the coordinator; amendment only, no runs touched).
  - Aryan's words: "keep retrying for L40s only". s1 (and s2 when a G slot frees) keep retrying g6e.xlarge Spot in every AZ,
    every 5 min. No other GPU families. The g6e.2xlarge fallback (after ~05:20 UTC) applies only when the whole 8-vCPU G quota
    is free, unchanged.
  - Status at 04:50: s0 (fs2_hf) on i-0e905b2d02167f2cf g6e.xlarge, training since 04:33:15 UTC. s1 launch at 04:44:45 failed
    (InsufficientInstanceCapacity for g6e.xlarge in all AZs); retrying.
  - Training watcher (scratchpad tooling, not in this repo) crashed at ~04:38 UTC parsing an S3 timestamp (RFC-1123 date, not
    ISO). Fixed to parse both formats, with each watch round wrapped so one error cannot stop it; restarted 04:43:40 UTC. No
    runs, configs or code were touched; s0 trained throughout. Gap in watching: ~5 min (no milestone or alert was due).

- 2026-12-02 ~07:45 UTC, FS v2 LIVE READOUT FIXED (prep only, NO runs; requested by the coordinator after the exp-6 results;
  logged before any FS live run and before any FS final exists). Implements the ~04:13 change. Code: extender 437608e
  (on f6ecc33): bw1/one.sh, bw1/sim_userdata.sh, bw1/fs2_assemble.py, bw1/readout.py mode fs2. Live runs start only after
  Anushka's OK following her settle check on the finals (relayed by the coordinator).
  - Guard: fs -> s8000000 on barrett / wuji / allegro + inspire / aero / sharpa / metahand / schunk, s9100000 on wuji only;
    fs -> s12000000 / s12100000 removed. Under fs ONLY the rows that do not exist yet run: fs2_s0-s2_100k_raw and
    bw1_s0 / s1_100k_raw on all 8 hands; bw1_s2_100k_raw, cf3e_s0, bnew_tail_s0_wrist15 on B / W / A only. Everything else
    is refused under fs (reused rows are never rerun). Tested (accept / refuse over all 8 hands, 12 row names, 6 sets).
  - fs boxes apply the NH env (inputs v2 + 10 artifacts + KITE patch v2), as newhand. Checked locally before any fs run:
    under this code + v2, bnew_tail_s0 and KITE ep 0 on Barrett / Wuji / Allegro (s8000000) and Wuji (s9100000) are
    byte-identical (rollout / execution traces, j1_actions, kite_results) to the exp-6 runs: 8 / 8. (The 5 NH hands under v2
    = NH stage 2's v1 runs: 5 / 5, ~05:45.)
  - Rows of the readout (sources):
    | row | B / W / A (Wuji: s8000000 + s9100000) | 5 NH hands (s8000000) |
    |---|---|---|
    | fs2_s0-s2_100k_raw | NEW | NEW |
    | bw1_s0 / s1_100k_raw | NEW | NEW |
    | bw1_s2_100k_raw | NEW | reused: NH stage 2 |
    | cf3e_s0 | NEW | reused: NH stage 2 |
    | bnew_tail_s0_wrist15 | NEW (no exp-6 run exists) | reused: NH stage 2 |
    | bnew_tail_s0 | reused: exp-6 | reused: NH stage 2 |
    | KITE | reused: exp-6 | - (no KITE model) |
    | exp-6 reference: e6_open_s1 | reused: exp-6 | reused: exp-6 addendum |
    New runs: 5700 = fs2 3 x 900 + bw1_s0 / s1 2 x 900 + (bw1_s2, cf3e_s0, wrist15) 3 x 400 (900 per row on 8 hands = B 100,
    A 100, Wuji 200, NH 5 x 100; 400 on B / W / A).
  - Exp-6 reference row, by a rule fixed now: the exp-6 OPEN seed with the most successes over all exp-6 live runs (main +
    addendum, 900 episodes each): s0 237, s1 256, s2 220 -> e6_open_s1 (readout default; reference only).
  - Checkpoints (sha256 of the 100k raw files): bw1_s0 9e263f6e..., bw1_s1 7c38ad63..., bw1_s2 3bc906fb... (= NH stage 2's);
    bnew_tail_s0 669553ce..., cf3e_s0 282f36ff..., e6_open_s1 2cbc0714...; fs2_s0-s2 = the finals' sha256 as uploaded. Boxes
    check every sha before any run (env/ckpt_sha_expected.txt).
  - Assembly (fs2_assemble.py): every (set, hand, row, episode) from exactly one source (duplicate = error), one checkpoint
    sha256 per row over all hands / sets / sources (= expected), episodes 0-99 everywhere; provenance.json written. Run now on
    the reused sources: the only gaps are exactly the 5700 new runs above; reused rows' shas as listed.
  - Readout (mode fs2, report only): MAIN = FS v2 s<k> vs BW-1 100k raw s<k>, exact McNemar paired by (set, episode),
    discordant pairs summed over seeds s0-s2: per hand, then pooled over B / W / A, over the 5 NH hands and over all 8 hands.
    Alongside: per seed (per hand and all 8). Reference: each FS v2 seed vs bnew_tail_s0, wrist15, cf3e_s0, e6_open_s1 and
    KITE (B / W / A), per hand. Mechanism: per-hand table (failure stages c/g/l/ca/s incl. Allegro's breakdown, touch->close
    + never, max flex after touch, max wrist step, c2_pen, d_clamp) + overshoot flags. B / W / A use probe A metrics with
    the same set's KITE as lag reference; the NH hands use nh_metrics. 30 % flag: n/a (F30 not triggered). Checked on
    stand-in data (rows symlinked under the FS names): MAIN B / W / A reproduce the exp-6 open-vs-control pooled counts
    exactly; existing readout modes unchanged (exp6, e6nh byte-identical).
- 2026-12-02 ~15:25 UTC, FS v2 LIVE RUNS GO (Aryan, ~15:1x UTC, relayed by the coordinator; logged before any FS live run).
  His decision supersedes condition 5 of Anushka's "Yes, with conditions" ("nothing goes live without her OK" after her
  settle check on the finals; ~04:13 change item 5). Text, verbatim: "Live runs started on Aryan's go before Anushka's settle
  check on the finals. Her settle check still applies. If it flags a final, the readout marks that seed's rows and that is
  reported with the results. Design, guard, readout and defaults are unchanged: (a) wrist15 kept on B/W/A; (b) e6_open_s1
  as the exp 6 reference."
  - Runs as staged (~07:45 amendment), from extender 437608e, BW1_JOB=fs: checks/fs2-live-s8000000 (4900 runs) then
    checks/fs2-live-s9100000 (800 runs, Wuji); two tasks because a box loads one episode set and its output path has no set.
    One CPU Spot box at a time; every checkpoint sha256 checked on the box before any run (fs2_s0-s2 = the finals' original
    sha256 b2da40f6... / fe69462c... / 7b2efe14...); auto-resume on box loss, max 3; a failed run is reported, never rerun.
    Then fs2_assemble.py with --expect for every row, readout fs2, report only.
- 2026-12-02 ~15:30 UTC, INTERIM COUNTS (Aryan, relayed by the coordinator): during the FS v2 live runs, raw interim success
  counts (successes / completed episodes per row and hand, plus paired FS v2 s<k> / BW-1 s<k> counts on shared episodes; no
  p-values, no verdicts; labelled "INTERIM - not the readout") are reported to Aryan about every 1000 runs or 30 min, from
  synced S3 results, read-only. They do not affect the run or the readout: no stop, rerun, exclusion or plan change follows.
- 2026-12-02 ~16:05 UTC, SPOT RECLAIMS / ON-DEMAND (coordinator decision ~15:58; infra only, no result looked at or changed):
  the s8000000 Spot box was reclaimed by AWS twice (15:40 and 15:50, instance-terminated-no-capacity; 554 runs synced and
  kept), then no Spot capacity on any type / AZ. s9100000 (800 Wuji runs, its own task) now runs on ONE On-Demand box
  (m6i.4xlarge, 16 vCPU, same commit 437608e, env and sha check); this is s91's launch, not an s8 resume. s8000000 stays on
  Spot (retry ~1 h; resume after the 3rd loss; the 4th loss stops Spot). If Spot stops, s8000000 continues On-Demand for the
  remaining runs (done files kept, unsynced runs redone as a crash resume) once the s91 box is gone (16-vCPU On-Demand
  quota). Never two boxes on one task. On-Demand launcher: a copy of bw1/launch_sims.sh without the Spot market option.
- 2026-12-02 ~16:10 UTC (Aryan, relayed by the coordinator): exploratory per-episode look + example videos for Aryan from synced runs; no effect on the run or readout.
- 2026-12-02 ~16:15 UTC (Aryan's OK, relayed by the coordinator): example videos rendered by replaying saved j1_actions offline on a separate box, Aryan's OK; no effect on the run or readout.
- 2026-12-02 ~16:20 UTC, correction to the ~16:15 line: no replay mode for saved j1_actions exists, so the example videos are
  deterministic offline re-runs (437608e + NH env v2, the same sha-checked checkpoint files, --video), each verified by exact
  equality of j1_actions / rollout_trace arrays and success / failed_at / score with the synced scored run (a mismatch is
  reported and not used; --video checked not to change the arrays on one episode). Video-only: outputs only in a separate
  local root and checks/fs2-explore/; nothing from them is scored or read by fs2_assemble / the readout.
- 2026-12-02 ~16:22 UTC (coordinator decision ~16:20; infra only, no result looked at or changed): 3rd Spot reclaim of the
  s8000000 box at 16:16 (instance-terminated-no-capacity, ~10 min after start; 778 runs synced and kept). New s8 rule: once
  the s91 On-Demand box is DONE and gone, no more Spot for s8: with no Spot s8 box running, s8 moves to On-Demand at once; a
  running Spot s8 box continues and any further loss goes On-Demand. Never two boxes on the s8 task; done files kept,
  unsynced runs redone as a crash resume, sha check first.
- 2026-12-02 ~20:15 UTC, FS v2 LIVE READOUT RESULT (report only; extender 30639d7 checks/fs2-live-readout/). All 5700 new runs
  done (s8000000 4900, s9100000 800); fs2_assemble.py: 0 errors, 9400 runs, one checkpoint sha256 per row = expected for all 9
  rows; readout.py fs2 at 437608e. MAIN, FS v2 vs BW-1 100k raw, seed-paired, pooled s0-s2 (exact McNemar; FS ok / BW-1 ok /
  FS only / BW-1 only / p): Barrett 167/209/31/73/4.7e-05; Wuji 184/187/104/107/0.89 (599 pairs); Allegro 35/30/27/22/0.57;
  Inspire 82/158/45/121/3.1e-09; Aero 46/74/35/63/0.0061; Sharpa 43/74/17/48/1.5e-04; MetaHand 34/39/28/33/0.61; Schunk
  42/104/17/79/9.9e-11; pooled B/W/A 386/426/162/202/0.041; pooled 5 NH 247/449/142/344/2.2e-20; pooled all 8
  633/875/304/546/8.6e-17. Crashes (listed by the readout, left out, nothing rerun): (1) Wuji fs2_s0 s8000000 ep57 "no
  score file": infra loss, not a sim crash - Spot box i-04caa2b7294dbf727 was reclaimed (15:50:20) mid-sync, only 5 files
  incl. done (rc=0) reached S3, later boxes restored that done file and skipped the run; it is NOT rerun unless Aryan asks.
  (2) MetaHand bnew_tail_s0_wrist15 ep15 (reused NH stage-2 run, already a crash in the NH stage-2 readout; reference only).
