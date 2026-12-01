# BW-1 part 3: precision fine-tune of BW-1 (PF) (predeclared, 2026-12-01)

Approved by Aryan on 2026-12-01 (~13:35 UTC). Written before any part-3 code or run, and before any s5000000 or
s7000000 result was seen. Amendments are appended at the end with time and reason.

## Question

Can BW-1 keep its far-start reach while recovering near-goal precision on new hands? Part 1's offline guard found BW-1
+2.7 to +4.4 mm worse than bnew_tail_s0 near the goal on the 7 external hand families (CF-3S wide: +3.5), while its x3
val is the best we have (~13.9 vs 17.2). Working explanation: with 50 % of starts at 3x and no reweighting, far examples
dominate the loss, so near-goal fitting on unfamiliar hands gets little weight. The CF-3h tail recipe (20 % far starts,
log-uniform 1-8x, 1/m^2 weighting) cost nothing near the goal when used as a fine-tune.

## Recipe (fixed)

- Bases: bw1_hf_s2 and bw1_hf_s3 at snap_100000_raw (the same bases as part 2's BW-1 arm). Fine-tune seed = base seed.
- Fine-tune: 20k steps, lr 3e-5, contacts_lr 1e-4, warmup 500, batch 256, EMA 0.999 restarted from the base, final
  checkpoint, raw weights.
- Starts: wide starts OFF. The CF-3h tail recipe ON: start_tail_frac 0.2, log-uniform [1, 8]x KITE noise,
  start_tail_weight inv_mult2 (1/m^2). The other 80 % are KITE-noise (near-goal) starts. Ground-truth targets.
- No teachers (consistent with BW-1; the optional teacher term is not used).
- No closed-loop unroll (that's part 2).

## Code

- bw1-train is based on Anushka's db0677e, which doesn't have our tail options. Port start_tail_frac /
  start_tail_max_mult / start_tail_weight (draw_start_tail and the inv_mult2 / inv_mult weighting) from
  extender-getting-kite-universal (ba7bafe, 07952d5) as default-off options, without changing other behaviour.
- Tests before any run (any failure = no run; report):
  1. Tail off: losses equal a plain fine-tune from the same base and seed (200 steps, float tolerance).
  2. The ported draw_start_tail gives the same start multipliers and starts as the extender implementation, for the
     same generator state, on a fixed batch.
  3. Weighting: per-example loss weights equal 1/m^2 for tail examples (normalised as in the extender code) and 1 for
     near examples.
  4. Resume equality, as for BW-1.

## Operations

- Queued after part 2's B-new + tail arm, on the same 2 GPU Spot slots, one run per box. Same watcher (breakage
  alerts; alert 3 replaced by 10k vs 20k x3-val info), auto-resume, budget (cap $400, message at ~$340).
- Estimated: fine-tune ~1.2 h; offline guard ~30 min; live readout ~1 h; ~$10.

## Readout (fixed)

1. Offline new-family guard, same evaluator as part 1's guards: median over the 7 external hands of near-goal corr_mm
   diff vs bnew_tail_s0, per run. Also x3 val and held-out bodies.
2. Live on s7000000 (same set as part 2, untouched until part 2's readout; no selection on it): PF x2 x
   Barrett/Wuji/Allegro x 100, alongside part 2's rows (bases bw1 s2/s3 100k raw, bnew_tail_s0, bnew_tail_s0 + wrist
   alpha 1.5, KITE), the same episodes.
3. Success (both required):
   - PRECISION: new-family guard median <= +2.0 mm vs bnew_tail_s0, in both runs;
   - REACH KEPT: PF (pooled over the 2 runs) not significantly worse than its BW-1 base on any hand (paired exact
     McNemar, p < 0.05 counts as worse).
4. Secondary: PF vs bnew_tail_s0 live (paired), x3 val vs base, failure stages, lag, finger closing.
5. Reading:
   - both pass: BW-1 + PF is a candidate that combines reach and precision; next is a fresh-set confirmation and
     Anushka's review;
   - precision passes but live drops: the trade-off is real at this size; prefer gentler starts from scratch;
   - precision still fails: the near-goal deficit isn't just loss balance; try teachers on near starts, or more data.
6. No reruns, exclusions or changes after results.

## Amendment log
- 2026-12-01 ~13:45 UTC: implementation (subsession; gap-fills, not plan changes): draw_start_tail copied verbatim from
  extender 373f97e; residual_loss gets the optional per-example weight (as extender); the 1/m^2 weight is unnormalised, as
  in the extender code. Unlike the extender (which also routes init_ckpt runs through draw_start_tail), tail draws are used
  only when start_tail_frac > 0, so part 2's fine-tunes and every other config are unchanged. PF configs bw1pf_s2 / _s3 by
  make_bw1_pf.py from bw1_hf.json (wide off via start_wide_frac 0; monitor_wide kept for the x3 val log). Tests 1-4 run on a
  CPU Spot box (GPU slots held by part 2), tests only.
- 2026-12-01 ~13:30 UTC: gap-fill clarified (not a plan change): with start_tail_frac > 0 the tail is drawn exactly as in
  the extender, init_ckpt or not (bw1pf_s2 / _s3 are init_ckpt runs and draw it). The one intentional difference: the
  extender also sends tail-OFF init_ckpt runs (its CF-3h control arm) through draw_start_tail with frac 0, which consumes one
  extra uniform draw per example (the tail mask) and so changes their RNG stream; here tail-off runs keep draw_start, so
  part 2's fine-tunes are unchanged. It does not affect the PF recipe. Added check: a 200-step run of the actual bw1pf_s2
  config must log tail_frac ~0.2, a tail-only mean multiplier ~3.37 (log-uniform [1, 8]) and a batch weight mean consistent
  with 1/m^2 (~0.847 = 0.8 + 0.2 x 0.2367).
- 2026-12-01 run log: bw1pf_s2 (i-02cfca59828fe85c9, launched 15:33:05) DONE 16:28; bw1pf_s3 (i-04e470fe71c14d799, launched
  16:05:41) DONE 16:51; launched from pushed bw1-train 022436b, g6e.xlarge Spot, no interruptions, no watcher alerts (train
  loss mean first 1k -> 9-10k: 1.08 -> 1.03 and 1.03 -> 1.02; x3 val flat ~15.0). Live sims s7000000 (BW1_JOB=part3, extender
  9afc62f): 900/900 rc=0. Readout 17:04: REACH KEPT = False (Wuji pooled 41 vs 62 of 200, exact McNemar p = 0.014).
  Offline guard queued (bw1-guards2, d560614).
- 2026-12-01 run log: offline guard bw1-guards2 (d560614, g6e.xlarge, 17:44-17:54 UTC, rc=0; checkpoints = the live-sim files):
  new-family median diff vs bnew_tail_s0: bw1pf_s2 +2.006 mm, bw1pf_s3 +2.273 mm (bases +4.40 / +4.32; bw1cl_s2/s3 +4.55 /
  +4.61, report-only). Files: checks/bw1-guards-p23/.
- Part 3 verdict: precision FAIL (new-family median +2.006 / +2.273 > +2.0); live FAIL (Wuji pooled p .014, worse than base). Per the predeclared reading: 'precision still fails' branch.
