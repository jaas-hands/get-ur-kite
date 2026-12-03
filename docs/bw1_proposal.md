# BW-1: B-new-size decoder with wide training starts, no teachers (predeclared, 2026-12-01)

Approved by Aryan on 2026-12-01 (~03:50 UTC). Written before any BW-1 training step. Amendments are appended at the end
with time and reason; nothing above the amendment log is edited after launch.

## Why

The evidence up to 2026-12-01 (live sim, Janice's Oracle-Intent rollout, 1 decoder call per control step):

1. Closed-loop failure was mostly lag from hedging: decoders trained from near-goal starts take partial steps. Far-start
   training fixes it. CF-3S wide (CF-3e recipe from scratch, 50 % of starts at 3x KITE noise, ground truth on those) goes
   from CF-3e's 1-5 to 46-64 / 100 on Barrett (fresh s2000000) and beats B-new + tail s0 on Wuji in all 3 seeds
   (34-46 vs 22).
2. Near-goal single-call accuracy ranks models in the wrong order for the closed loop. CF-3S wide failed that gate by
   1.6-4.2 mm (and much more on some new families, e.g. MetaHand 20.8 vs 10.4 mm) yet matches or beats B-new + tail live.
3. Capacity plus body variety removes the near-goal cost of far-start training. B-new (256x6) passed Stage 2 where the
   small S-new failed; the tail fine-tune cost nothing near the goal at B-new's size.
4. Teachers add nothing measurable live: they are weaker than the students on Wuji (8.2-8.7 vs 7.3-7.8 mm), and with wide
   starts they would only touch near-goal examples.

Bet: at B-new's size and data, wide starts give CF-3S wide's live strength without its near-goal / new-family cost.

## Recipe (fixed)

- Code: branch `bw1-train`, created from Anushka's pushed `db0677e` (origin/getting-kite-universal; has
  start_wide_frac / start_wide_scale and ema_decay). Additions, all default off: `snapshot_steps`,
  `scripts/decoder/dlevels/make_bw1.py`, the AWS launcher, auto-resume.
- Config: `s2_bnew_x3200_hf.json` with exactly these changes (make_bw1.py asserts no other key differs):
  1. distillation OFF: no `distill_teachers` (ground truth only). No teachers are used anywhere in BW-1 or its tests.
  2. `start_wide_frac` 0.5, `start_wide_scale` 3.0 (CF-3S wide's starts; ground-truth targets on all examples).
  3. snapshots kept at 60k / 80k / 100k, raw and EMA.
  4. `out_dir` runs/bw1_hf{,_s1,_s2,_s3}; seeds 0-3.
- Unchanged from B-new: J1, 256x6, 8 heads; data = 800 prim + 2400 prim_x x 25 records + 48 LEAP + multifamily
  pilot/10x; lr 3e-4, warmup 500, batch 256, weight decay 1e-4, 100k steps, ema_decay 0.999, canonical frame,
  set_config_from as in her config.
- Deliberately left out: teachers, src10x, the tail's log-uniform 1-8x with 1/m^2 weighting, the finger / step-gain
  fine-tune (part B: stage 2 on the winner if probe A supports it), inference-time multi-call or alpha.

## Smoke gate (all must pass before launch; any failure = stop and report, no launch)

- (a') Unmodified `db0677e` vs `bw1-train` on the same config (distillation off, wide off): identical first 200-step
  losses within float tolerance. (Substitute for matching B-new's own log, which we don't have.)
- (b) Wide on: wide fraction ~0.5, start noise x3 on wrist and fingers, ground-truth targets on wide examples.
- (c) Snapshot files written (tiny snapshot_steps in the smoke).
- (d) All data paths resolve from our S3 (prim_x, prim, LEAP, multifamily, set bridge).
- (e) Auto-resume: an interrupted tiny run resumes with step, optimizer, LR schedule, EMA and RNG state carried over.

## Launch and operations

- 4 seeds, one GPU Spot box each (g6e.xlarge or similar), launched only from the pushed `bw1-train` commit.
  Self-terminate after DONE and upload of snapshots, logs and DONE to S3.
- Auto-resume: on reclaim or death, relaunch from the same commit, config and seed, from the latest last.pt
  (checkpoint every 1000 steps). Each resume is logged (time, step, instance, sha16). Message Aryan if no capacity for
  30 min or 3 interruptions of one seed.
- Budget: total AWS spend stays under the $300 cap (about $125 at launch). Message Aryan if the projection crosses ~$250.
- Concurrency: at most 6 training runs; probe A keeps priority on local CPU.

## Monitoring (alerts = message Aryan; never automatic changes or restarts)

Alerts, breakage only:
1. NaN, or loss blowing up (>10x its 1k-step running median).
2. Training loss not decreasing by 10k steps vs the first 1k steps.
3. 3x-noise validation not improving between 10k and 25k steps.
4. A machine stalled or dead: no new log line for 20 min.

Information only, every 2.5k steps and at 10k / 25k / 50k: near-goal val, 3x val, held-out bodies, wide vs near loss.

## Selection and readout (fixed before launch)

1. Episode sets: new placing sets s4000000 (selection) and s5000000 (report), same pipeline and checks as s3000000.
   Nobody inspects s5000000 before the final readout.
2. Offline guards (safety, reported; never a reason to discard; a failed guard means delivery needs Anushka's OK):
   held-out generated bodies; 7 new families near-goal median no more than +2.0 mm vs the B-new-size reference
   (bnew_tail_s0 if B-new itself is unavailable; state which).
3. Selection on s4000000, Barrett + Wuji, 1 call per step: 6 candidates per seed (60k / 80k / 100k x raw / EMA). Per seed
   pick the most successes (tie: later step, then raw). The best seed overall is the candidate.
4. Report on s5000000, Barrett / Wuji / Allegro, 100 episodes each: 4 BW-1 seeds at their chosen snapshot,
   B-new + tail s0, CF-3S wide s0-s2, CF-3e s0, KITE. Exact McNemar (paired, same episodes), Wilson intervals, failure
   stages, lag, finger closing after touch.
5. Success: the candidate is better than B-new + tail s0 on Wuji or Barrett (McNemar p < 0.05), not significantly worse
   on either, and Allegro not below.
6. Reading:
   - wins live and passes guards: new delivery candidate (Anushka decides);
   - wins live but fails the new-family guard: wide starts still cost new-hand precision at this size; next try the
     gentler log-uniform 1-8x with 1/m^2 weighting;
   - does not beat B-new + tail: the fine-tune route is better at this size; continue with stage-2 fine-tunes of
     B-new + tail.
7. No reruns, exclusions or changes after results; crashes are reported, not dropped.

## Stop points (Aryan is told; items marked * need his decision)

- * smoke gate fails;
- * a training alert fires;
- * GitHub push fails persistently (launch only from a pushed commit);
- * no Spot capacity for 30 min, or 3 interruptions of one seed;
- * spend projection above ~$250;
- * anything that would change the recipe, the episode sets or these rules;
- informational: launch, probe A results, training done + guards, selection, final report.

## Amendment log

- 2026-12-01 ~04:20 UTC: smoke (a) replaced by (a') (no B-new log or S1 teachers available to us). The CF2-teachers
  sanity run was dropped: no teachers anywhere. (Aryan.)
- 2026-12-01 ~04:25 UTC: alerts comparing against CF-3S wide / CF-3e curves replaced by the 4 breakage alerts above.
  (Aryan.)
- 2026-12-01 ~04:30 UTC: auto-resume added, with smoke check (e). (Aryan; (e) proposed by the subsession.)
- 2026-12-01 ~04:45 UTC: packing. Our "All G and VT Spot Instance Requests" quota is 8 vCPU (at most 2 g6e.xlarge at
  once) and "Running On-Demand G and VT instances" is 0, so option D (2 Spot + 2 on-demand) is not possible; option B is
  used: 2 seeds per box on 2 Spot g6e.xlarge, all 4 seeds at once (seeds 0+1 on one box, 2+3 on the other). This
  replaces "4 seeds, one GPU Spot box each"; nothing else changes. Quota increase not requested (Aryan's decision,
  2026-12-01). (Aryan; packing forced by quota.)
- 2026-12-01 ~04:45 UTC: `monitor_wide: true` in the 4 configs, the one extra key make_bw1.py allows besides the recipe's 4
  changes. Evaluation only (default off in code): at every 2.5k eval it re-scores val and the held-out pools at x3 start
  noise (raw and EMA) and logs near vs wide training loss. Smoke B0/B1 show it leaves the training trajectory unchanged.
  Reason: required to implement alert 3 as approved; no recipe change. (Accepted by Aryan's main session.)
- 2026-12-01 ~04:45 UTC: auto-resume keeps the full RNG state in last.pt (batch sampler, start-noise generator, torch, numpy,
  CUDA) and restores it on resume, so a resumed run continues the same data order; smoke (e) requires the resumed run to
  equal the uninterrupted one. Each resume is logged in runs/<run>/RESUMES.txt and in a run-log amendment here. Reason:
  required to implement auto-resume as approved; no recipe change. (Accepted by Aryan's main session.)
- 2026-12-01 ~05:10 UTC: smoke run 1 (fdb18e2): (a'), (b), (c), (d) passed; (e) FAILED: the resume crashed restoring the
  RNG state ("RNG state must be a torch.ByteTensor": last.pt is loaded with map_location=cuda, which moved the saved RNG
  tensors to the GPU). Fix in 6fccbb8 (2 lines: RNG states moved back to CPU before restoring); nothing else changed. Full
  smoke rerun from 6fccbb8. Per the stop rule, no launch until Aryan's explicit go. Reason: smoke gate failure and fix.
- 2026-12-01 ~05:15 UTC: AWS cap raised to $400 (was $300); message Aryan if the spend projection crosses ~$340 (replaces
  ~$250). Aryan away for a few hours: auto-launch if the 6fccbb8 smoke rerun passes all five checks ((e): resumed run equals
  the uninterrupted one), from the pushed commit only; then follow this document exactly (packing B, auto-resume, alerts
  to the coordinator, a seed with NaN/divergence is left as is with its files kept; guards -> selection -> report
  automatically as predeclared; a Spot CPU fleet for the live runs within the cap). (Aryan.)
- 2026-12-01 ~05:25 UTC: reference logs received from Anushka; information only (cf3s_wide_hf{,_s1,_s2}/log.jsonl,
  s2_bnew_x3200_hf/log_first1000.jsonl; verified against her SHA256SUMS, copied to checks/bw1-reference-logs/). Their curves
  are shown next to BW-1's in the 10k / 25k / 50k info lines; the alert rules and everything else are unchanged.
- 2026-12-01 ~05:40 UTC: smoke rerun from 6fccbb8 (checks/bw1-smoke/6fccbb8/): all five checks PASS. (e): stopped at step 32,
  resumed to 60; losses after resume equal the uninterrupted run's to 6.1e-5 abs (rel 6e-8; GPU floor from (a'): her code
  vs itself 3.1e-5), LR identical, final raw weights 1.3e-5 and EMA 8.3e-7 max abs apart. Launch per the auto-launch rule.
- 2026-12-01 ~09:45 UTC: episode-set rules (Aryan): BW-1 snapshots only on s4000000 before the report (selection);
  s5000000 only for the final BW-1 report; s6000000 / s7000000 only for the part-2 readout; loader or adapter checks only
  on s3000000 or the shipped episodes. Enforced by the sim runner guard (scripts/closed_loop_sim/bw1/one.sh, BW1_JOB).
  Prompted by a one-episode s6000000 exposure (part-2 Amendment log).
- 2026-12-01 ~13:03 UTC: Aryan's decision: 100k raw for every seed, replacing snapshot selection; made after the s4000000
  selection results, before any s5000000 BW-1 result was seen; previously chosen snapshots kept as report-only rows if run.
  The s5000000 report gets BW-1 s0-s3 at 100k raw (Barrett / Wuji / Allegro x 100); primary candidate = the best seed at
  100k raw by s4000000 selection success (Barrett + Wuji): seed 2 (106; s3 102, s0 96, s1 94); the primary test and
  success rule are unchanged. The chosen-snapshot rows (s0 100k EMA, s1 60k EMA, s2 80k raw, s3 80k raw) were in flight
  on the report box (~230 of 300 per row synced at 13:03) and finish as report-only rows. Part 2: the base rule stays,
  within 100k raw; the BW-1 branch bases are seeds 2 and 3 at 100k raw (supersedes the seed 1 / seed 3 tie-break).
- 2026-12-03 ~19:55 UTC: larger-decoder capacity probe for Anushka, Step 1A/1B, one seed, report only (approved by Aryan;
  launch only after Anushka's OK of the config sha256s). Configs made from configs/decoder/scratch/bw1_hf.json (sha256
  2c91f4b427f12fd416a55df20c65a523cc5590c5726793f52677441b9216a874) by plain text substitution only, nothing else changed
  (seed 0, snapshots 60k / 80k / 100k raw + EMA, EMA 0.999, no FS starts, data / schedule / wide starts as BW-1):
  - A big_a384x8_hf.json: d_model 256 -> 384, n_layers 6 -> 8, out_dir big_a384x8_hf; sha256
    c8b27ab30a690597adf831f5f780028c05a45cb96267a2c0313081bfb424632d; 16,319,668 params (decoder 15,559,818).
  - B big_b512x12_hf.json: d_model 256 -> 512, n_layers 6 -> 12, out_dir big_b512x12_hf; sha256
    ab33e91d2676089a2d715bbf54863b2ee863cedc63f4104d6d8b91e160f5bcd1; 40,932,020 params (decoder 40,172,170).
  n_heads 8 divides both (head dim 48 / 64). BW-1 bw1_hf for reference: 6,145,908 params (decoder 5,386,058).
