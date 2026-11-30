# CF-3i: next fine-tune round (2026-11-29; arm (A) predeclared below; arm (B) still DRAFT)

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

## Arm (A) `cf3i_taillo`: PREDECLARED 2026-11-29, before launch (Aryan approved; Anushka's side sees this doc first)

The one change vs the CF-3h tail arm (`cf3h_tail_hf*`) is a third of its learning rates: decoder 3e-5 -> 1e-5, contacts
1e-4 -> 3e-5. Everything else is the CF-3h tail config byte for byte (`scripts/decoder/dlevels/make_cf3i.py` asserts this):
init from CF-3e of the same seed, 20k steps, 500 warmup, cosine, tail f 0.2 with m log-uniform [1, 8] and weight 1/m^2,
ground truth on tail examples, final checkpoint. Configs: `configs/decoder/scratch/cf3i_taillo_hf{,_s1,_s2}.json`.
Training code: `train_joint.py` as in this commit. Self starts stay off; the tail and fine-tune paths are unchanged since
ba7bafe.

**Why:** the CF-3h tail fixed gain, cap and keep-up but cost near-goal accuracy on new families (Wuji +.17-.24, Shadow
+.15-.29 mm single-call). The ctrl arm alone also lost a little there (+.02-.05), so a smaller step size from CF-3e may keep
more of CF-3e's transfer.

**Pass (A) = all of,** vs frozen CF-3e of the same seed, paired over the same records, seeds never pooled:
- **N1:** near-goal corr_mm after 3 calls (KITE-noise first start at val_start_seed; each prediction fed back as the next start;
  fixed goal; both systems get 3 calls) on Allegro / Barrett / LEAP val, 105 held-out LEAP, Wuji and Shadow. Arm minus CF-3e,
  paired-bootstrap 95 % CI upper bound <= +0.20 mm, in every pool and seed.
- **N2:** single-call near-goal corr_mm on the same pools, CI upper bound <= +0.50 mm, every pool and seed.
- **N3:** held-out generated bodies (training log at the final step), arm minus CF-3e <= +0.10 mm in every seed.
- **W1 / W2** as CF-3h: at 3x starts, 105 corr_mm lower in 3/3 (significant in >= 2/3, higher in none); Wuji and Shadow
  not significantly higher in any seed.
- **S1 / S2** as CF-3h, on Barrett val: gain at 15-30 mm above CF-3e in 3/3 seeds (CI above 0 in >= 2/3) and above the CF-3h
  ctrl arm in 3/3; cap (median step at d0 >= 45 mm) above CF-3e in 3/3 (CI above 0 in >= 2/3).
- **T1:** single-call near-goal corr_mm cost vs CF-3e on Wuji and on Shadow lower than the CF-3h tail arm's in 3/3 seeds,
  for each pool.

**Reported, not gating:** hedging gain g and contacts-only accuracy sz at k = 1 and 3 (`hedging_gain.py`, added 2026-11-29 before any result at Anushka's request: does the tail change contact reading or only the gain?); the CF-3h tail and ctrl arms re-scored in the same run; the ep55 replay (fitted and perfect
tracking); keep-up (along/d0 at 30-45 mm vs KITE's own value); no-runaway; multicall (8 calls); Anushka's hedging gain at
k = 1 and 3; external hands; every single-call row.

Delivery stays CF-3e s0 unless (A) passes AND completes ep55 in a simulator run. The readout code (the 3-call N1 pass and
`cf3i_gate.py`) is written and committed while (A) trains, before any result, and implements exactly the rules above.

Readout code (committed 2026-11-29 while (A) trains, before any result): `scripts/decoder/benchmark/run_cf3i_eval.sh`,
`nearcall_benchmark.py` (N1), `cf3i_gate.py`, and benchmark configs `transfer_v1_cf3i{,_leapval105}{,_wide3x}.json` (made by
`make_cf3i.py`; (A), CF-3e and the CF-3h tail / ctrl scored in the same run).

## Arm (D) `cf3i_combo`: PREDECLARED 2026-11-30, before launch (Aryan approved)

**Recipe:** (B)'s recipe (CF-3h tail; teacher term on tail starts with m < 2) plus (C)'s extra source-hand training records (the
50 src10x train entries: Allegro/Barrett +180k each at seed 404 from the s303-reproducing env, and 48 LEAP hands +3750 each at
kite_code seed 2). Everything else as (B)/CF-3h: init from CF-3e of the same seed, 20k steps, LR 3e-5 / 1e-4, final checkpoint.
Configs: `cf3i_combo_hf{,_s1,_s2}.json` (`make_cf3i.py` asserts only `start_tail_teacher_below` and `train` differ from
`cf3h_tail_hf*`, with train = the tail config's entries + the 50 src10x entries). Readout: `run_cf3ic_eval.sh` (benchmarks
`transfer_v1_cf3ic*`, `cf3i_gate.py combo`).

**Why:**
- The tail is the only lever that moves live success where lag dominates: Barrett 99 episodes, 8/11/23 vs CF-3e 1/2/5 (McNemar
  p < 0.05 in each seed); Allegro pooled 12/3, p 0.035. It doesn't help on Wuji, where every decoder keeps up but fails on the grasp.
- (C)'s data improves near-goal accuracy on every pool (17/18 pool-seeds significant, Wuji and Shadow included) but leaves live
  Barrett unchanged.
- (D) combines the two, so it is the fine-tune version of the delivery plan's full-run recipe.
- It is launched before (B)'s readout to fit the Tuesday timeline; (B) tracks the CF-3h tail within 0.015 mm at 10k.

**Verdict:** the agreed delivery plan v2 gate, per seed vs CF-3e of the same seed, decides (D) as a delivery candidate:
- **primary:** Barrett live on the 99 non-ep55 episodes, significant paired improvement (exact McNemar p < 0.05) in >= 2/3 seeds;
- **guards:**
  - Wuji and Allegro live (34 episodes each) not significantly below CF-3e in any seed;
  - 3-call near-goal CI upper <= +0.20 mm on source val, LEAP 105, Wuji and Shadow, or, for Wuji/Shadow, Wuji live not
    significantly below CF-3e (Anushka's decision);
  - single-call CI upper <= +0.50 mm;
  - held-out bodies <= +0.10 mm.

**Reported:** the `cf3i_gate.py combo` rows (N1-N3, W, S, T1 vs the CF-3h tail), hedging g / sz, multicall, the ep55 replay,
external hands, and KITE's live rows. ep55 is never used.

## Arm (B) `cf3i_tailteach`: PREDECLARED 2026-11-29, before launch (replaces the earlier (B) draft below)

The one change vs the CF-3h tail arm (`cf3h_tail_hf*`): tail starts with m < 2 keep the normal teacher term (CF-3e's six
teachers, alpha 0.5); tail starts with m >= 2 keep the ground-truth target, as in CF-3h (`start_tail_teacher_below: 2.0`).
Everything else is the CF-3h tail config byte for byte (`make_cf3i.py` asserts it): init from CF-3e of the same seed, 20k steps,
LR 3e-5 / 1e-4, tail f 0.2 with m log-uniform [1, 8] and weight 1/m^2, final checkpoint. Configs:
`configs/decoder/scratch/cf3i_tailteach_hf{,_s1,_s2}.json`. Readout: `scripts/decoder/benchmark/run_cf3ib_eval.sh` (benchmarks
`transfer_v1_cf3ib*`, `cf3i_gate.py tailteach`).

**Why:** (A) showed that a lower LR keeps the CF-3h tail's Wuji/Shadow near-goal cost and only weakens the far-start gain, so the
cost most likely comes from tail examples dropping the teacher term, which carries CF-3e's new-family transfer. Meanwhile the
CF-3h tail significantly beats CF-3e in the live Barrett sim (99 episodes: 8/11/23 vs 1/2/5, McNemar p < 0.05 in each seed).

**Why m < 2:**
- The teachers trained on KITE-noise starts, so starts up to about 2x that noise are within their training range.
- Under log-uniform m in [1, 8], m < 2 covers a third of the tail (ln 2 / ln 8).
- Beyond 2x, the teachers carry the same range cap as CF-3e (their step saturates; step-saturation distillation check, 5740a4c),
  so ground truth stays there. This cut is a judgement, not tuned.

**Pass (B)** = the same rules as (A): N1, N2, N3, W1/W2, S1/S2 and T1 (Wuji and Shadow single-call cost vs CF-3e lower than the
CF-3h tail's in 3/3 seeds each). T1 is the key row. Reported, not gating: live sim on the 34 Barrett episodes (and Wuji/Allegro once
available); hedging g / sz; multicall; the ep55 replay; external hands. Delivery is decided by the Tuesday delivery plan's rule.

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
