# CF-3i: next fine-tune round (DRAFT, 2026-11-29; not predeclared, nothing launched)

Status: draft for Aryan and Anushka. The design is finalised and dated as predeclared only after the self-restart drift
diagnostic (`scripts/decoder/benchmark/drift_diagnostic.py`, 739b4c8) has reported. That result decides whether the
self-start arm below is the right fix.

## What CF-3h showed (docs/cf3h_tail_finetune.md; readout in S3 checks/cf3h-eval/)

- **The far-start tail fixes the range effect.** Gain at 15-30 mm went from ~.34 to ~.49, and the step at 45-70 mm from ~15 to
  ~30 mm. Keep-up at 30-45 mm reaches KITE's own value (Barrett .42-.45 vs .37). corr_mm at 3x starts is ~3 mm better on every
  pool, with no runaway. On the ep55 replay with fitted tracking, s0 holds like KITE, s2 nearly does, and s1 reaches a max of
  61 mm (CF-3e: 225).
- **It costs near-goal accuracy on new families,** single call: Wuji +.17-.24 mm, Shadow +.15-.29, MetaHand +0.7-1.7, all
  significant in 3/3. That fails Q1, Q2, Q3 and Q5. The ctrl arm (same fine-tune, no tail) is also slightly worse on Wuji and
  Shadow (+.02-.05), so part of the cost is the fine-tune itself.
- **Self-restart drift is common to every learned decoder.** Called repeatedly from its own prediction toward a fixed goal,
  each one walks away: Wuji corr_mm 6.6 -> ~9 mm and wrist 6.3 -> ~10.5 mm over 8 calls. KITE barely does (2.7 -> 2.9).
  Under perfect tracking (start = previous target), the tail runs away in 3/3 seeds. Hedging doesn't predict this, since
  iterated shrinkage converges. The likely cause is a train/test mismatch: training starts are goal + isotropic noise, while the
  model's own predictions carry structured errors it never trained on (Anushka's reading).

## Arms (each one change, CF-3e seeds 0-2, each initialised from CF-3e of the same seed, as CF-3h)

Shared: 20k steps, fresh AdamW, 500 warmup, cosine, decoder LR 3e-5 / contacts 1e-4, final checkpoint, everything else as
CF-3e. The CF-3h ctrl arm (same fine-tune, no change) is the control and is re-scored in the same readout.

| arm | change vs the CF-3h ctrl arm | targets |
|---|---|---|
| `cf3i_self` | DAgger-style self starts: with prob 0.3 a training start is replaced by the model's own stop-gradient prediction after 1 or 2 self-restarts (uniform) from its KITE-noise start, toward the same goal; ground truth in the teacher term on those (`start_self_frac` 0.3, `start_self_max_iters` 2; `train_joint.self_starts`) | self-restart drift |
| `cf3i_taillo` | the CF-3h tail (frac 0.2, m log-uniform [1, 8], 1/m^2), at a third of the LR (decoder 1e-5, contacts 3e-5) | the tail's new-family near-goal cost |

Deliberately not in this round, each a later arm of its own:
- the teacher term kept on mild tail starts (m < 2), once the tail cost is understood;
- tail + self combined;
- moving-target unrolled training (goals advancing between calls);
- EMA, after Anushka's Stage-2 raw-vs-EMA comparison;
- the 1/m tail, which goes the wrong way for the near-goal cost.

Open, depending on the diagnostic:
- If **random-direction restarts at the same distance also drift**, distance alone is the cause and self starts add little.
  The self arm would then be replaced, for example by denser near-goal starts.
- If **only the model's own restarts drift**, the self arm stands as written.
- If the **fingers-only or wrist-only** restart carries the drift, the self start may restart only that part.

## Gate (to be predeclared; vs CF-3e of the same seed; paired over records; seeds never pooled)

Lessons from CF-3h: (1) non-inferiority as CI upper bound <= margin, not "not significantly worse", which a +0.02 mm
difference fails; (2) near-goal accuracy judged after 3 calls (Anushka's option c), with a single-call guard.

Both arms:
- **N1:** near-goal corr_mm after 3 calls (each prediction fed back as the next start, fixed goal), on Allegro / Barrett / LEAP
  val, 105, Wuji and Shadow. Arm minus CF-3e (also 3 calls), CI upper <= +0.20 mm in every seed.
- **N2:** single-call guard, near-goal corr_mm on the same pools, CI upper <= +0.50 mm in every seed.
- **N3:** held-out generated bodies (training log, final step), arm minus CF-3e <= +0.10 mm in every seed.

`cf3i_self`:
- **D1:** self-restart drift (multicall, own restarts, 1x, corr_mm median call 8 minus call 1) lower than CF-3e on Barrett, LEAP
  105 and Wuji in 3/3 seeds, and lower than the ctrl arm in 3/3.
- **D2:** ep55 replay under perfect tracking, max lag (steps 5-35) not above CF-3e's in any seed.

`cf3i_taillo`:
- **S1/S2** as CF-3h (gain at 15-30 mm and cap at >= 45 mm above CF-3e in 3/3, CI above 0 in >= 2/3).
- **T1:** Wuji and Shadow single-call corr_mm cost vs CF-3e lower than the CF-3h tail's, in 3/3 seeds.

Reported for both: the ep55 replay under fitted and perfect tracking; keep-up (along/d0 at 30-45 mm vs KITE's own value);
no-runaway; Anushka's hedging gain at k = 1 and 3; 3x-start benchmarks; external hands; single-call numbers on every pool.
Delivery stays CF-3e s0 unless an arm passes and completes ep55 in Janice's simulator. ep55 is never used for design or
selection.

## Code (done, tested; default off)

- `train_joint.self_starts` and the `start_self_frac` / `start_self_max_iters` config keys. Self-start examples use the
  ground-truth target in the teacher term. Test: `tests/decoder/test_tail_finetune.py::test_self_starts_mask_and_iterations`.
- Still to write once the design is final: the config generator (`make_cf3i.py`), the 3-call near-goal benchmark pass (N1),
  and `cf3i_gate.py`.
