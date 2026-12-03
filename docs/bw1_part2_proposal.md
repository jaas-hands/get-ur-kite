# BW-1 part 2: closed-loop, wrist-focused fine-tune (CL-FT) (predeclared, 2026-12-01)

Approved by Aryan on 2026-12-01 (~05:30 UTC), as the second part of `docs/bw1_proposal.md`. Written before any part-2
code or run. Adapted from Anushka's draft part B (`docs/step_gain_closedloop_proposal.md`, gk-lag, local) using probe A's
result; run on our compute. Amendments are appended at the end with time and reason.

## Question

Does training in a short synthetic closed loop (moving goal, controller model) make the decoder take full WRIST steps on
its own, beyond what BW-1's wide starts give, without run-time scaling?

Evidence: probe A (s3000000, B-new + tail s0, run-time step scaling) passed its primary (alpha 1.5 on all: Barrett 48 ->
70, Wuji 29 -> 47) and showed the lever is the wrist: wrist-only alpha 1.5 gave Barrett 64, Wuji 42, Allegro 19 (KITE 20);
fingers-only did nothing and clamped fingers.

## When and what

- Starts after BW-1's final report (s5000000). Fully automatic; no extra approval needed.
- Base model, by this rule:
  - if BW-1's candidate is not significantly worse than B-new + tail s0 on Barrett or Wuji on s5000000: base = the
    top 2 BW-1 seeds by s4000000 selection success, each at its selected snapshot;
  - otherwise: base = B-new + tail s0 (runs/bnew_tail_s0), fine-tuned with 2 fine-tune seeds.
- Arm: CL only (no control arm, Aryan's decision): 2 runs, one per GPU Spot box.
- Caveat, accepted: without a control, a gain over the base can't be fully separated from the extra low-LR training.

## Recipe (fixed)

- Fine-tune: 20k steps from the base weights, lr 3e-5 (1/10 of BW-1), warmup 500, batch 256, EMA 0.999 restarted from
  the base weights, final checkpoint, raw weights. No teachers.
- Call 1 of every example: BW-1's starts (50 % at 3x, ground truth), so nothing is forgotten.
- Unroll K = 3 calls on 50 % of each batch; the rest are single calls. Gradients are cut between calls.
- Controller model after each call, randomised per example from our fitted tracking:
  - wrist position: executes U[0.50, 0.75] of the commanded move;
  - wrist rotation: U[0.15, 0.35], capped at 5 degrees per step;
  - finger joints: U[0.20, 0.45].
- Goal motion (wrist only; fingers' goal unchanged): a rigid motion applied to the goal pose and its contacts together,
  translation N(0, 9 mm) per axis per call (~16 mm/step), rotation N(0, 3 deg); z recomputed from the moved contacts
  with the frozen KITE encoder.
- Stopping phases, per unrolled example: 30 % goal still throughout; 20 % moving then still (half speed on call 2,
  still on call 3); 50 % moving on every call.
- Loss: call 1 as BW-1; calls 2-3 ground truth against the current (moved) goal, weight 1 each; no extra wrist weight.
- All new options default off on `bw1-train`, in commits after BW-1's launch commit (BW-1's runs are unaffected).

## Tests before any run (any failure = no run; report)

1. Unroll off: losses equal a plain fine-tune from the same base and seed (first 200 steps, float tolerance).
2. Moved contacts exactly equal the rigidly moved goal's contacts.
3. Controller fractions and the 5-degree rotation cap behave as specified.
4. No gradient flows between calls.
5. Resume equality, as for BW-1.

## Readout (fixed)

- New episode set s6000000, same pipeline and checks as s3000000, generated now. Untouched until the readout.
- Rows, 1 call per step, no run-time scaling unless stated:
  - CL x2;
  - their 2 base models;
  - B-new + tail s0;
  - B-new + tail s0 with wrist-only alpha 1.5 (probe A's A4, as a reference);
  - KITE.
  Barrett, Wuji, Allegro, 100 episodes each.
- Primary: CL vs its base, paired by episode and base, pooled over the 2 runs, exact McNemar. Better on Barrett or Wuji
  (p < 0.05) and not significantly worse on any hand.
- Secondary:
  - CL vs B-new + tail s0 with wrist alpha 1.5: did training reach what the scaling trick gets?
  - failure stages, lag, max wrist step;
  - wrist / finger step gain vs KITE on identical inputs (Anushka's replay script, vendored);
  - probe A's overshoot flags and thresholds.
- Offline, report-only: near-goal val, a 3-call synthetic moving-target lag metric, held-out bodies, new families.
- Reading:
  - CL clearly beats its base: build the loop into the next from-scratch run (as a curriculum from ~30k steps);
  - CL ~ base: wide starts already captured it; drop the loop;
  - CL wins but raises overshoot flags: tune the stopping phases before going further;
  - borderline: add a control arm before drawing conclusions.
- No reruns, exclusions or changes after results.

## Operations

- Code, tests and s6000000 generation start now, in parallel with BW-1. The fine-tunes start automatically after
  BW-1's report.
- 2 GPU Spot boxes, one run each; auto-resume as in BW-1; AWS cap $400, message at ~$340.
- Estimated: fine-tune ~1.2 h; readout ~1.5 h; ~$15-20.
- Stop points (Aryan is told): any test fails; a training alert (BW-1's 4 breakage checks); budget; anything that would
  change this plan. Informational: base chosen, launch, done, report.

## Amendment log
- 2026-12-01 ~05:55 UTC: implementation details fixed in `scripts/decoder/dlevels/make_bw1_cl.py` / `closed_loop_ft.py`
  before any run: (i) contacts_lr scaled with lr to 1/10 (1e-4, as bnew_tail); (ii) calls 2-3 add the ground-truth motion
  residual loss against the moved goal; the contact-set loss stays on call 1 (its labels are the recorded contacts);
  (iii) goal rotation = a rotation vector with N(0, 3 deg) per axis, applied about the goal wrist position; (iv) the
  fine-tune configs start from bw1_hf.json (BW-1's call-1 recipe) whichever base is chosen. Tests 1-5 run on a CPU Spot
  box (the GPU quota is held by BW-1; tests only, no training). (Subsession; no plan change.)
- 2026-12-01 ~05:50 UTC: (i) contacts_lr 1e-4 and (ii) calls 2-3 GT motion-residual loss only (contact-set loss on call 1
  only) accepted by Aryan's main session: gap-fill, not a plan change.
- 2026-12-01 ~08:10 UTC: tests run 1 (6a662ef): 1, 2, 4, 5 PASS; 3 FAILED: executed wrist rotation differed from
  min(a_r x commanded, 5 deg) by up to 0.031 deg (threshold 0.001 deg) and tiny commands measured a fraction of 0, from
  float32 acos precision near angle 0 in so3_log (used by the controller and the test). Fix: so3_log angle via
  atan2(|w|/2, (tr-1)/2) (max error 1e-5 deg); thresholds unchanged; all five tests rerun. No run until they pass.
- 2026-12-01 ~09:40 UTC: deviation (subsession error): one s6000000 episode was run before the readout, by mistake, as a
  loader check (Wuji ep 0, BW-1 seed 0 snap_60000_raw, not a readout row; its one-line result was seen: no success, staged
  score 23.4 %); output deleted, nothing else in s6000000 read. Whether to keep s6000000 or regenerate a readout set is
  Aryan's decision.
- 2026-12-01 ~09:45 UTC: hedge for the s6000000 exposure: s7000000 generated with the same pipeline (no inspection); s6000000
  kept untouched, exposure recorded in data/getkite_data/kite_fresh_s6000000/EXPOSURE.md; (a) keep s6000000 or (b) use
  s7000000 is Aryan's choice on return. Episode-set rules (Aryan): BW-1 snapshots only on s4000000 before the report
  (selection); s5000000 only for the final BW-1 report; s6000000 / s7000000 only for the part-2 readout; loader or adapter
  checks only on s3000000 or the shipped episodes. Enforced by the sim runner guard (bw1/one.sh: BW1_JOB).
- 2026-12-01 ~10:15 UTC: tests rerun from 345a6d2 (after Spot reclaims at 08:5x and a second relaunch): all five PASS
  (checks/bw1cl-tests/345a6d2.../). The fine-tune waits for Aryan's explicit go (test 3 failed once).
- 2026-12-01 ~12:56 UTC (Aryan's decision): (1) GO for the part-2 fine-tune (tests from 345a6d2 all pass). (2) The readout
  set is s7000000; s6000000 is retired (its EXPOSURE.md kept). s7000000 was generated 09:41-11:37 UTC with the same
  pipeline, validated and uploaded uninspected; the sim runner guard is narrowed to part2 -> s7000000 only. (3) Base model
  by the plan's fixed rule, applied right after BW-1's s5000000 readout (not overridden). If the BW-1 branch applies, the
  between-seed tie for the second seed (s2 and s3, 107 each on s4000000) is broken by a rule to be relayed by Aryan's main
  session before launch.
- 2026-12-01 ~12:57 UTC: between-seed tie-break, Aryan's decision, fixed before any s5000000/s7000000 result: if the BW-1
  branch applies, the second base is the tied seed with the higher Wuji success on s4000000, i.e. seed 3 (45 vs 36). Bases
  would then be seed 1 (60k EMA) and seed 3 (80k raw).
- 2026-12-01 ~13:03 UTC: Aryan's decision: 100k raw for every seed, replacing snapshot selection; made after the s4000000
  selection results, before any s5000000 BW-1 result was seen; previously chosen snapshots kept as report-only rows if run.
  The s5000000 report gets BW-1 s0-s3 at 100k raw (Barrett / Wuji / Allegro x 100); primary candidate = the best seed at
  100k raw by s4000000 selection success (Barrett + Wuji): seed 2 (106; s3 102, s0 96, s1 94); the primary test and
  success rule are unchanged. The chosen-snapshot rows (s0 100k EMA, s1 60k EMA, s2 80k raw, s3 80k raw) were in flight
  on the report box (~230 of 300 per row synced at 13:03) and finish as report-only rows. Part 2: the base rule stays,
  within 100k raw; the BW-1 branch bases are seeds 2 and 3 at 100k raw (supersedes the seed 1 / seed 3 tie-break).
- 2026-12-01 ~13:25 UTC: fine-tune configs for both branches written before the s5000000 readout (make_bw1_cl.py):
  BW-1 branch bw1cl_s2 / bw1cl_s3 (init bw1_hf_s2 / _s3 snap_100000_raw, fine-tune seed = base seed 2 / 3); B-new branch
  bnewcl_ft0 / bnewcl_ft1 (init bnew_tail_s0/best.pt, fine-tune seeds 0 / 1). Only the branch the rule picks is launched.
  Gap-fill (not a plan change): in the BW-1 branch the fine-tune seed is the base's seed.
- 2026-12-01 ~13:08 UTC: Aryan's decision: always BW-1 base; the base rule removed; made before any s5000000 BW-1 result
  was seen. Bases: bw1_hf_s2 and bw1_hf_s3 at snap_100000_raw (configs bw1cl_s2 / bw1cl_s3, fine-tune seed = base seed);
  the bnewcl_ft0/ft1 branch is dropped. Launched ~13:10 UTC from pushed 121db54: bw1cl_s2 on i-0a218aecae1925c80, bw1cl_s3
  on i-00d639e3fa94416d6 (g6e.xlarge Spot, one run each).
- 2026-12-01 ~13:18 UTC: Aryan's decision: add B-new + tail arm, queued after the BW-1 arm; made before any s7000000
  result. Runs bnewcl_ft0 / bnewcl_ft1 (configs at 121db54; init bnew_tail_s0, sha16 669553ced044d7f7; fine-tune seeds 0 / 1;
  same loop and settings), launched from 121db54 when the 2 GPU slots free. Readout on s7000000: rows bnewcl_ft0/ft1 x
  Barrett / Wuji / Allegro x 100, reusing the bnew_tail_s0 and wrist alpha 1.5 rows; primary = bnewcl pooled over ft0/ft1
  vs bnew_tail_s0, paired by episode, exact McNemar per hand; success = better on Barrett or Wuji (p < 0.05) and not
  significantly worse on any hand. Secondary: vs wrist alpha 1.5, failure stages, lag, max wrist step, overshoot flags, the
  offline new-family guard (both arms). The BW-1 arm may be reported first.
- 2026-12-01 13:40 UTC (run log): bw1cl_s2's Spot box i-0a218aecae1925c80 got a Spot interruption notice at step ~7100;
  graceful stop, last.pt synced (13:40:30). Auto-resume: no g6e.xlarge Spot capacity in any AZ from 13:4x on (retries every
  2-5 min); reported at 14:15 (>30 min without capacity). Kept on g6e.xlarge only unless Aryan decides otherwise. Alert 2 on
  bw1cl_s3 (train loss 9-10k 7.51 vs first 1k 7.31; fine-tune from a converged base, evals improving): reported, left running.
- 2026-12-01 ~14:17 UTC: B-new + tail arm on hold pending Anushka's OK (her checkpoint was shared for evaluation). Its
  queued launch was cancelled before anything started (no bnewcl instance or job ever existed). GPU queue: finish bw1cl_s2 /
  bw1cl_s3, then part 3 (bw1pf_s2 / _s3) once its tests pass and the bundles are pushed, then bnewcl only after the relayed
  OK. (Aryan.)
- 2026-12-01 ~14:19 UTC (Aryan's decisions): bw1cl_s2 keeps retrying g6e.xlarge Spot until bw1cl_s3 is DONE and its box is
  gone; then the same-GPU fallback g6e.2xlarge (L40S) is allowed for bw1cl_s2's resume from its last.pt; no other GPU
  families. Alert 2 on bw1cl_s3 reviewed by Aryan; continue. B-new + tail arm stays on hold. Part 3 may use freed G/VT slots
  after its tests pass and bundles are pushed, after bw1cl_s2 (a 2xlarge takes the whole 8-vCPU quota).
- 2026-12-01 14:23:52 UTC (run log): bw1cl_s2 resumed at step 7130 on i-031488320524e88ae (g6e.xlarge Spot, us-east-1d),
  last.pt sha16 4f140faf47c06d41, commit 121db54 (relaunch 1 of the run; recorded in runs/bw1cl_s2/RESUMES.txt). Same
  instance type, so no fallback was needed.
- 2026-12-01 ~16:35 UTC: control arm added (borderline Wuji p .065), Aryan's decision, predeclared before any control
  result. Runs bw1ctl_s2 / bw1ctl_s3 = bw1cl_s2 / _s3 with the unroll off (cl_unroll_k 1; make_bw1_ctl.py asserts only
  cl_unroll_k and out_dir differ; the 5-test suite's test 1 showed K=1 is bit-identical to a plain fine-tune). Launched from a
  pushed bw1-train commit when part 3's PF boxes free the 2 GPU slots, one g6e.xlarge each; same watcher, auto-resume, budget.
  Readout on s7000000 (BW1_JOB=part2), Barrett / Wuji / Allegro x 100, reusing the base, reference and CL rows (same
  episodes, no reruns). PRIMARY: CL vs control, paired by episode and seed, pooled over s2 + s3, exact McNemar per hand.
  Secondary: control vs base (extra training alone); Wuji finger closing (never-close count, touch->close); max wrist step.
- 2026-12-01 ~17:13 UTC: bnewcl: Anushka's decision (2026-12-01 ~17:13 UTC): stays on hold, not to be launched. (Every local
  launcher copy now refuses any job or run named bnewcl*; no bnewcl watcher entry, job spec or instance exists.)
- 2026-12-01 run log, control arm (commit d560614, g6e.xlarge Spot): bw1ctl_s2 launched 16:34:50 (i-04a9c0e75894d5125).
  bw1ctl_s3 first launch 17:01:09 (i-092cc88239ced5125); Spot interruption 17:07:34 two minutes into training (synced after
  stop); auto-resume by the watcher. 17:16:04 the watcher wrongly relaunched bw1ctl-a while its box was alive (an EC2 query
  error read as "no instance"); the duplicate (i-067355e75c617ecda) was terminated at 17:17:07 during boot, before data sync
  or training, and wrote nothing to runs/bw1ctl_s2. Watcher fixed: a query error counts as alive; a lost box needs two misses.
- 2026-12-01 run log, control arm (continued): bw1ctl_s2 DONE 17:19:32 (one box, no resumes; watcher alerts re-checked offline:
  none). bw1ctl_s3 resumed 17:44:26 at step 281 (i-04c5865dac22ad413; RESUMES.txt) after waiting on g6e.xlarge Spot capacity
  (17:28-17:40; Aryan: no fallback); alert 2 at 10k (train loss 2.631 -> 2.654, val flat) reported, no action; DONE 18:34:46.
  Live sims s7000000 (BW1_JOB=part2, extender 9afc62f): c2 17:20-17:30, c3 18:35-18:45, 600/600 rc=0; checkpoint sha256
  bw1ctl_s2 51cc23d3..., bw1ctl_s3 7366f719... Readout 18:48 (checks/bw1-ctl-s7000000/CTL.md): PRIMARY CL vs control, pooled
  s2+s3, exact McNemar: Barrett 133 vs 141 (p .30), Wuji 76 vs 67 (p .27), Allegro 17 vs 13 (p .52): no significant difference
  on any hand. Secondary: control vs base Barrett 141 vs 139 (p .88), Wuji 67 vs 62 (p .36), Allegro 13 vs 13 (p 1); Wuji
  touch->close median CL 44.5 / 40.0 vs control 75.0 / 61.0 steps (s2 / s3); max wrist step CL <= control on every hand.
- 2026-12-03 ~18:15 UTC, D1-BV LIVE CHECK ON s7000000 (Aryan's go, relayed by the coordinator; REPORT ONLY, nothing decided on
  it; design fixed before any run). New rows d1bv_s0 / s1 / s2 = d1_bv_long_hf{,_s1,_s2} best.pt (sha256 b81a21a6... /
  6761a20a... / 62b162ca...; steps 92500 / 97500 / 87500): best-on-SOURCE-VALIDATION picks ("val macro success, then macro
  contact_mm"), whereas BW-1 rows are fixed 100k raw snapshots and B-new+tail s0 its predeclared final step (marked in the
  readout). Native wrist frame (canonical_frame false): the live J1 adapter loads them unchanged (model built from the
  checkpoint's model_config / set_config, all state-dict keys match; CanonicalFrame only when canonical_frame is true).
  - Hands Barrett / Wuji / Allegro, s7000000 eps 0-99: 900 new runs. Code and settings identical to the scored part-2 rows
    (9afc62f, --adapter ours, no scaling). Launch commit extender c9632da (branch d1bv-live, on 9afc62f): diff to 9afc62f is
    ONLY scripts/closed_loop_sim/bw1/{one.sh (guard), sim_userdata.sh (expected-sha check, lines as 437608e), readout.py
    (mode d1bv), d1bv_assemble.py (new)}; empty on the sim / adapter path (src/, run_episode.sh, demo_task_j1.py and the other
    closed_loop_sim/*.py, probe_a/, launch_sims.sh). Checked before any run: the D1-bv s0 smoke (Barrett, s3000000 ep 0) at
    9afc62f is identical to the 437608e smoke (j1_actions / rollout_trace / execution_trace / kite_results / scores).
  - Guard: BW1_JOB=d1bv -> s7000000, B / W / A, rows d1bv_s0-s2 only; d1bv rows refused for every other job (25 / 25 accept /
    refuse tests). The box checks env/ckpt_sha_expected.txt before any run.
  - References REUSED, not rerun: part-2 rows kite, bnew_tail_s0 (669553ce...), bw1_s2_100k_raw (3bc906fb...),
    bw1_s3_100k_raw (dcae3e90...), each sha-checked by d1bv_assemble.py (one source per run, one sha per row, eps 0-99).
  - Readout (readout.py d1bv, report only): per hand the per-row table (success, Wilson, failure stages, touch->close, flex
    after touch, wrist step, c2_pen, d_clamp) and the D1-bv 3-seed mean; exact McNemar paired by episode vs bw1_s2_100k_raw,
    bnew_tail_s0 and KITE, for each D1-bv seed and D1-bv pooled over seeds (discordant pairs summed over seeds), per hand and
    pooled over B / W / A. Crashes listed, nothing rerun after results. Checked on stand-in data (part-2 rows symlinked as
    d1bv rows): the McNemar counts reproduce the part-2 readout exactly (9 / 9).
  - Infra as before: Spot box, auto-resume (max 3), On-Demand fallback, never two boxes on one task, $340 alert unchanged.
