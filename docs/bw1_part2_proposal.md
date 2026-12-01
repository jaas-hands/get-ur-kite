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
