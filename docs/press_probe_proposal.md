# Press probe (probe B): run-time post-contact finger press (DRAFT, not yet approved)

Draft 2026-12-02 ~03:45 UTC for Aryan's approval. Nothing runs until it is approved and pushed. Amendments are appended at
the end with time and reason.

## Question

Is the missing post-contact press on blocked finger joints what keeps our decoders from lifting, especially on Wuji? Run-time
only: no training, no new model.

Evidence:
- Squeeze check (docs/squeeze_check.md, s7000000 traces). After first touch, KITE commands its most-blocked flex joint
  +1.33 deg past the executed pose on Wuji, near the finger's force limit; ours command +0.10 to +0.39. On Barrett: KITE +5.4,
  ours +2.9 to +4.5. KITE presses harder in its successes.
- Anushka's fixed-point check (same states): KITE settles ~3.4 deg (4.4% of range) past the real Wuji touch state; our
  decoders reach 0.18-0.75 of that.

## Change (adapter, default off)

A run-time option in getkite.closed_loop.j1_rollout_adapter, `--press-frac P` (default 0 = off, byte-identical to today):
- From the first step with object contact (t0, as in the touch-to-close metric) onward, at every step: for each active FLEX
  joint (probe A's flex list: Wuji 14 joints; Barrett j12/13/22/23/32/33) on a finger whose links touch the object at that
  step, add P x (that joint's range) in the closing direction to the decoder's commanded target, clamped to the joint limits.
- Nothing else changes: wrist, non-contacting fingers, steps before t0, 1 decoder call per step, no alpha.
- Tests before any run:
  - P = 0 is byte-identical to the pushed adapter (actions, traces, score) on 3 shipped episodes per hand;
  - P > 0 changes only the targeted joints after t0, by the stated amount, within limits.

## Design (fixed)

- Rows: bnew_tail_s0 and bw1_s2_100k_raw, each at P = 0, 0.02 and 0.04 (6 rows). P = 0.02 / 0.04 is about 1.5 / 3 deg on
  Wuji, which brackets KITE's gap and fixed-point margin. KITE's existing s3000000 rows are a reference only, not rerun.
- Hands: Wuji and Barrett. Episodes: s3000000 (probe A's diagnostic set, already used) eps 0-99. This is a mechanism probe,
  not a claim. Runner guard: new job `probe_b` → s3000000, wuji / barrett, these 6 rows only.
- Checkpoints: the same files and sha256 as the s7000000 runs.

## Readout (report-only)

- Per model: P = 0.02 and P = 0.04 vs P = 0 on the same episodes, paired exact McNemar per hand.
- Also: failure stages; touch-to-close (median, never count); max flex after touch; max blocked-joint commanded-minus-executed
  gap (as in the squeeze check); overshoot flags (push, penetration, force); object drop / slip after lift.
- Reading:
  - Wuji success rises with P without new overshoot: the press is a lever. The training target should include a post-contact
    margin (an FS design input for Anushka).
  - No change: the press isn't the bottleneck; look elsewhere (intent-to-flex mapping, thumb) before redesigning training.
  - Success falls or overshoot flags rise: too much press, or the press needs to be selective.
- No reruns, exclusions or changes after results.

## Operations

- After the exp-6 readout, on the CPU queue (1200 runs ≈ 45-60 min), or in parallel if quota allows. About $2.
- Launch only from a pushed commit. Results go to Aryan, then to Anushka's side.

## Amendment log
