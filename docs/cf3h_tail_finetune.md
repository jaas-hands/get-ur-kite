# CF-3h: tail-start fine-tune of CF-3e (predeclared 2026-11-29, before any training)

Run on Aryan's compute, from branch `extender-getting-kite-universal`. Configs made by `scripts/decoder/dlevels/make_cf3h_tail.py`.

## Why

In Janice's closed-loop Oracle-Intent rollout (Barrett, episode 55; `cf3e-evaluation` 00341fe), CF-3e falls behind during the
pre-grasp phase and misses the grasp that KITE's decoder makes. Its largest per-step wrist command is 16.1 mm against KITE's
24.8 mm. The offline step-saturation check (`scripts/decoder/benchmark/step_saturation.py`, 67fd667, starts at 0.5-8x KITE noise)
explains it:

- **Low gain.** CF-3e covers about 60 % of the start-to-goal distance per call (median along/d0, Barrett, d0 < 10 mm); KITE
  covers about 77 %.
- **Early cap.** CF-3e's median step flattens at about 15-18 mm from d0 = 45 mm on, while KITE's keeps growing to about 24 mm.
  CF-3e's largest step is 28-30 mm / 25-28 deg on every pool, against KITE's 66-74 mm / 41-44 deg.
- All three seeds show the same pattern.

The output has no clamp (`get_scratch.decode` is linear in the residual), so the cap is learned from the training starts, which
never leave the goal's 5 mm / 5 deg / 5 % neighbourhood. In closed loop a lower gain means more lag each step, and the cap
means the lag can't be recovered.

**Why not the wide-start arm again.** That arm (`docs/wide_start_proposal.md`; Anushka's run, seeds 0-2) put half of each
batch at 3x noise, trained from scratch, and failed: +1.8 mm near the goal and +3-4 mm on new families, for about 7 mm gained
at 3x. Two causes are addressed here:

1. **Loss imbalance.** The residuals are in KITE units and the loss is squared, so a start m times further away weighs about
   m^2 times more. At 3x and 50 %, the wide half carried about 90 % of the gradient.
2. **Lost teacher signal.** Half of the examples dropped the six-teacher term, which is what gives CF-3e its new-family
   transfer, and the model was trained from scratch.

## The change

Two arms, each run on CF-3e seeds 0, 1, 2 and initialised from CF-3e of the same seed (`cf3e_long_hf{,_s1,_s2}/best.pt`,
step 95k):

| | tail arm (`cf3h_tail_hf*`) | control (`cf3h_ctrl_hf*`) |
|---|---|---|
| Init | CF-3e, same seed | CF-3e, same seed |
| Steps | 20k, fresh AdamW, 500 warmup, cosine | same |
| Learning rate | decoder 3e-5, contacts 1e-4 (1/10 of CF-3e's peak) | same |
| Starts | 80 % KITE noise; 20 % at KITE noise x m, m ~ log-uniform[1, 8] per example | 100 % KITE noise |
| Teacher term | KITE-noise examples: CF-3e's six teachers, alpha 0.5; tail examples: ground truth (the teachers never saw such starts) | CF-3e's six teachers on every example |
| Loss weight | 1/m^2 per example (equal weight on relative error) | 1 |
| Checkpoint | final (step 20k), predeclared | final (step 20k) |

Everything else as CF-3e: data, teachers, model, canonical frame, batch, seeds. The control separates the tail from the extra
low-learning-rate steps (big300k showed extra steps alone overfit). Validation stays at KITE noise and is reported. The final
checkpoint is used because validation at KITE noise would favour checkpoints that have not yet moved.

Code (`src/getkite/decoder/train_joint.py`): `init_ckpt` (weights only; the init's model, set config, frame and surface sampling
are asserted equal), `select_final`, `start_tail_frac` / `start_tail_max_mult` / `start_tail_weight`, `draw_start_tail`
(with frac 0 it reproduces `draw_start` exactly), and the optional per-example `weight` in `train_scratch.residual_loss`.
All default off, so every existing config is unchanged. Tests: `tests/decoder/test_tail_finetune.py`.

## Readout (one job: `scripts/decoder/benchmark/run_cf3h_eval.sh`)

Both arms and frozen CF-3e of the same seed are scored in the same run, on the same records and starts:

- near-goal starts (KITE noise): standard pools + Shadow, and the 105 held-out LEAP pool;
- starts at 3x KITE noise: the same pools and records;
- the step-saturation check: Barrett validation (primary), LEAP 105 and Wuji, starts at 0.5-8x, plus KITE's decoder;
- the 7 external hands, near-goal (reported only).

Paired over records within seed; seeds never pooled.

**Pass (tail arm) = all of** (`cf3h_gate.py`):

- Q1, Q3, Q4, Q5 as every CF-3f arm (no loss on source pools; Wuji not significantly worse; held-out generated bodies within
  +0.10 mm; Shadow soft guard);
- Q2 as non-inferiority: 105 held-out LEAP at near-goal starts, corr_mm not significantly higher than CF-3e in any seed;
- W1: at 3x starts, 105 pool corr_mm lower than CF-3e in 3/3 seeds, significantly lower in >= 2/3, higher in none;
- W2: at 3x starts, Wuji and Shadow corr_mm not significantly higher than CF-3e in any seed;
- S1 (gain): Barrett validation, median along/d0 over 15 <= d0 < 30 mm higher than CF-3e in 3/3 seeds (paired bootstrap CI
  above 0 in >= 2/3), and higher than the control in 3/3 seeds;
- S2 (cap): Barrett validation, median wrist step over d0 >= 45 mm higher than CF-3e in 3/3 seeds (CI above 0 in >= 2/3).

Reported, not gating: the control arm on every row; near-goal gain (d0 < 10 mm); LEAP 105 and Wuji step tables; success,
median and 90th percentile; the external hands.

**Delivery** stays CF-3e seed 0 unless the tail arm passes AND completes the grasp in Janice's episode 55 (same recorded intents,
one decoder call per control step, as KITE).

## Launch condition

Launch waits for the distillation follow-up of the step-saturation check (CF2, D1-bv, D1-long, CF-3d, CF-3e's teachers,
big300k, and the paused wide-start checkpoints). If it shows that distillation causes the low gain, the teacher term is amended
here before launch, with the amendment dated, and no run starts before that.

## Launch condition outcome, 2026-11-29 ~17:10 UTC (before any CF-3h training)

The distillation follow-up (5740a4c; `checks/step-saturation-distill/` in S3) found no difference between distilled and
non-distilled models, in any seed:

- **Non-distilled** (CF2, D1-bv, D1-long): along/d0 at 0-5 mm on Barrett is .56-.61, and the median step at d0 45-70 mm is
  13.9-15.7 mm.
- **Distilled** (CF-3d, CF-3e, big300k): .56-.65 and 14.0-15.9 mm.
- **Wuji and LEAP 105:** the same pattern.
- **KITE:** .77 and 18.7 mm on Barrett, above every model here.

Distillation is not the cause, so the teacher term is unchanged. The partial wide-start checkpoints (~59k) raise the cap a lot
(step at 45-70 mm about 30 mm; along/d0 at 20-30 mm .61) but lower the near-goal gain (along/d0 at 0-5 mm .32-.38). That is
consistent with the far half of the batch dominating the squared loss, which the 1/m^2 weight and the 20 % tail here are meant
to avoid. The design and gate above stand as committed in ba7bafe.

## Amendment, 2026-11-29 (evaluation only, before any CF-3h result; at Anushka's suggestion)

No training change: the runs use ba7bafe's code and configs. Changes to the readout:

- **Q2 margin as a number.** Q2 now also needs the arm minus CF-3e on the 105 pool at near-goal starts to be at most +0.20 mm
  in every seed, as well as not significantly higher in any seed.
- **Reported, not gating:**
  - the best-on-source-validation step of each run (from log.jsonl; the final checkpoint stays the one scored);
  - a repeated-call check (`scripts/decoder/benchmark/multicall_check.py`, run in `run_cf3h_eval.sh`): 8 calls from 1x and 3x
    starts, each from the previous prediction toward a fixed goal, on Barrett val, LEAP 105 and Wuji, for both arms, CF-3e
    and KITE. It reports corr_mm and wrist distance per call, the overshoot fraction (past the goal by > 2 mm) and the drift
    from call 4 to call 8. A higher gain per call could overshoot or oscillate in closed loop.
  - the tail's share of the motion loss at initialisation, for 1/m^2 against the wide-start setting (estimated from CF-3e's
    own errors in the step-saturation per-example data).

## Amendment 2, 2026-11-29 (before any CF-3h result; after Anushka's review of the tail share and of Janice's ep55 traces)

**Fallback arm, predeclared.** `cf3h_tailm_hf{,_s1,_s2}` is the tail arm with loss weight 1/m instead of 1/m^2. Everything
else is identical, including its init, steps, LR and frac 0.2. Code: `start_tail_weight: "inv_mult"`, default off; runs already
launched are unaffected.

- **When it runs:** only if the tail arm passes Q1 and Q2 (near-goal) but fails S1 or S2 (step size). It is scored with the same
  readout and gate as the tail arm, against CF-3e and the existing control.
- **Its tail share** of the wrist loss at init is about 0.61, against 0.28 for 1/m^2 and 0.94 for the wide-start arm
  (CF-3e's own errors, Barrett val).
- **Why it isn't run now:** it moves back toward the imbalance that hurt the wide-start arm near the goal, and running it in
  parallel would compare two changes at once.

**Reported, not gating,** on every pool and system of the step-saturation run (`cf3h_gate.keepup_runaway`):

- **keep-up:** median along/d0 over 30 <= d0 < 45 mm, against about 0.6. Janice's ep55 needs about 24 mm per step during
  pregrasp, which at a 40 mm lag means about 60 % per call.
- **no-runaway:** the median wrist step per d0 bin (30-45, 45-70, 70-100, 100-150 mm) never drops by more than 0.5 mm from one
  bin to the next. In ep55, CF-3e's requested step shrank from about 16 to 5 mm as its lag grew from 50 to 160 mm. Offline random
  starts are milder than a real closed-loop lag, so this is weaker evidence than a replay.

## Amendment 3, 2026-11-29 (evaluation only, before any CF-3h result)

**Reported, not gating:** an offline closed-loop replay of Janice's episode 55
(`scripts/decoder/closed_loop/replay_ep55.py`, run in `run_cf3h_eval.sh`; her traces are in `data/janice_ep55/`).

- **What it does:** each decoder is called once per step on the recorded intents, from KITE's logged first state. A
  first-order tracking model moves the hand toward each target. Its gains are fitted on both logged runs' pre-contact steps:
  wrist position 0.63, rotation 0.19, joints 0.30 per step. Fed the logged targets, it reproduces the logged states within
  about 1-2 mm over steps 0-35.
- **What it reports:** the lag, i.e. the mean distance from the requested contacts to the hand surface, over steps 5-35,
  against a 40 mm line.
- **Built-in checks:**
  - V1: each logged decoder reproduces its logged targets from the logged states;
  - V2: the lag metric matches her `per_step.csv`;
  - V3: the replayed KITE and CF-3e s0 follow their logged lag.

  The replay is trusted only if these hold. Janice's simulator run remains the final closed-loop check.

Amendment 3a, 2026-11-29, before any CF-3h result: the replay also runs with perfect tracking (alpha = 1) as a sensitivity
row. Fitted tracking stays the primary number. In validation, CF-3e s2 holds under perfect tracking (max 25.9 mm) but runs
away under fitted tracking, so a borderline model's result depends on the tracking model.
