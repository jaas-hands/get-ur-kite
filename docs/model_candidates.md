# Decoder candidates for live-sim evaluation (2026-12-01)

This page is the starting point for evaluating our current decoders in KITE's live simulator. It covers the four candidates, what we already know about each, and what we need measured. It is written for Simon (and his Claude) and anyone else running these evaluations.

- **Branch:** `eval/live-candidates`, cut from `main`. Branch off it for your own work and PR back into it.
- **Weights:** Google Drive, folder [`get-kite-model-pts`](https://drive.google.com/drive/folders/1Qqa8gqtpcQxto_cuS5Pb3khcqYTLst8z) (weights and SHA256SUMS only). `bash scripts/fetch_checkpoints.sh '<run_dir>'` downloads and verifies them (`checkpoints/manifest.tsv`).
- **Results so far:** Drive folder [`get-kite-live-results`](https://drive.google.com/drive/folders/1Or7bRSF5r11RMbUbpJjH5Qfb_uSlhfrP) (folder id `1Or7bRSF5r11RMbUbpJjH5Qfb_uSlhfrP`) in the team folder [CS 6758 DL Project](https://drive.google.com/drive/folders/1KVTWFgzDljdvTinnz2hiuj0GtIRSOahE). It holds Aryan's side's per-episode table of every live run (`D_live_results/live_results_all.csv`), the closed-loop fine-tune vs control readout (`E2_ctl_readout/CTL.md`) and the offline new-hand guard (`E1_guard_p23/`). Use it to compare new runs with existing ones.
- **Tools from Aryan's side (on this branch):** live readouts (`scripts/closed_loop_sim/bw1/readout.py`), how to make a fresh episode set (`scripts/closed_loop_sim/fresh_set/README.md`), replay and divergence scripts (`scripts/closed_loop_sim/vendor_gklag_bbda2de/`), the offline new-hand guard (`scripts/decoder/benchmark/bw1_guards.py`) and the new-hand live study plan ([newhand_live_proposal.md](newhand_live_proposal.md)).
- **List of things to run:** `checkpoints/candidates.tsv`, one row per model and run-time setting.
- **How to run the live sim:** [closed_loop_sim.md](closed_loop_sim.md).
- **Model architecture:** [HANDOVER_decoder_project.md](HANDOVER_decoder_project.md) §4.

## Models to evaluate

| Model | Drive file (`get-kite-model-pts`) | `run_dir` (manifest) | Run-time setting |
|---|---|---|---|
| CF-3e s0 (delivered) | [`cf3e_long_hf_best.pt`](https://drive.google.com/file/d/1K5jxdkRelC0OSyc-QuLbj6RFwHOvJ--K/view) | `cf3e_long_hf` | none |
| B-new + tail s0 | [`bnew_tail_s0.pt`](https://drive.google.com/file/d/1-ps_l9f0yuUgX2so65OgMb_kg2yOJU7L/view) | `eval/bnew_tail_s0` | none |
| B-new + tail s0, wrist 1.5x | [`bnew_tail_s0.pt`](https://drive.google.com/file/d/1-ps_l9f0yuUgX2so65OgMb_kg2yOJU7L/view) (same file) | `eval/bnew_tail_s0` | `--alpha-wrist 1.5` |
| B-new + tail s1, s2 (seed spread, with and without wrist 1.5x) | [`bnew_tail_s1.pt`](https://drive.google.com/file/d/1QzXme9muFpr5gje2Cp47cQlOyEFYgWck/view), [`bnew_tail_s2.pt`](https://drive.google.com/file/d/13nrjfxHVeemEr6mZDHM_tTtVvD1ZlJq9/view) | `eval/bnew_tail_s1`, `eval/bnew_tail_s2` | none / `--alpha-wrist 1.5` |
| BW-1 s0-s3 | [`bw1_s0.pt`](https://drive.google.com/file/d/1QPgKzEDotaOPT4bMoFXYbEj2VifwP3u_/view), [`bw1_s1.pt`](https://drive.google.com/file/d/1dEUOihrSMzB8sLWUNiTrSmanPInJUU1i/view), [`bw1_s2.pt`](https://drive.google.com/file/d/11dDQngoYKo_Nl32NLEIOt7YCYtjWKXTD/view), [`bw1_s3.pt`](https://drive.google.com/file/d/1y5z9Y-m4qzKd-juG7vMRd5wc6w4M4dfO/view) | `eval/bw1_s0` ... `eval/bw1_s3` | none |
| KITE (reference) | KITE's release, nothing to download | - | `run_episode.sh ... kite` |

The main comparison is **CF-3e s0, B-new + tail s0, B-new + tail s0 with wrist 1.5x, and BW-1** (all seeds, reported
separately), with KITE as reference. The other B-new + tail seeds show how much of a difference is seed noise.

**BW-1 seeds (Aryan's side, 2026-12-01):** all four are fine to evaluate. **s2 is BW-1's predeclared candidate**, and s2 / s3
are the BW-1 rows in all of Aryan's readouts (s5000000, s7000000, new-hand stage 2), so include at least those two for
comparability. BW-1's precision fine-tune (PF) is not a candidate (it failed both its tests).

The new files are weights-only copies: model tensors identical to the training checkpoints, optimizer state removed.
`bash scripts/fetch_checkpoints.sh 'eval/*'` downloads them by Drive id into `${GETKITE_RUNS}/<run_dir>/best.pt` and checks
each SHA256 (the Drive file name doesn't matter to the script).

## The four candidates

All four are the same architecture, the J1 joint model (`getkite.decoder.joint_contact_get.JointContactGET`):

```
KITE's frozen ψ → contact-set predictor → GET decoder → next pose
```

- The GET decoder sees the hand's URDF as joint tokens, with attention biased by the kinematic tree.
- Everything runs in each hand's canonical palm frame.
- They differ only in size, training data, training starts and distillation.
- The model code is identical on `main`, this branch and Aryan's branch, so any of them loads with `main`'s code.

| Name | What it is | Size (width × layers, heads) | Trained by | Weights (`run_dir`) |
|---|---|---|---|---|
| **CF-3e s0** | **Delivered model** (2026-11-27). Distilled from 6 teachers (α = 0.5), 800 generated bodies, 100k steps | 128 × 4, 4 | us | `cf3e_long_hf` |
| **B-new + tail** (s0–s2) | Delivery candidate. Stage-2 B-new student (+2,400 generated bodies, Stage-1 ×3200 teachers, 100k), then a 20k "tail" fine-tune: 20% of training starts 1–8× further from the goal | 256 × 6, 8 | us | `eval/bnew_tail_s{0,1,2}` |
| **B-new + tail, wrist 1.5×** | The same weights, with every wrist command scaled 1.5× toward the predicted pose at run time (`--alpha-wrist 1.5`). An inference-time setting, not a separate model | 256 × 6, 8 | us | `eval/bnew_tail_s{0,1,2}` |
| **BW-1** (s0–s3) | B-new size and data, **no teachers**, 50% of training starts at 3× KITE's start noise, 100k steps | 256 × 6, 8 | Aryan's side | `eval/bw1_s{0..3}` |

KITE's own released per-hand decoder is the reference row (`run_episode.sh ... kite`).

Scope labels:
- KITE's ψ is frozen in every model.
- Wuji is unseen by our decoders but seen by KITE's encoder and by KITE's own decoder.
- Barrett and Allegro are training hands for all four.

## What we know so far

### Offline (synthetic, single decoder call, task-free)

Contact error in mm; lower is better. The start is the goal plus KITE's start noise (k1) or 3× that noise (k3).

| Model | 7 external hands, k1 | Wuji, k1 | Barrett / Allegro, k1 | 7 external hands, k3 | Barrett / Allegro, k3 |
|---|---|---|---|---|---|
| CF-3e s0 | 9.4 | 7.3 | 5.8 / 5.7 | 24.5 | 22.2 / 22.5 |
| B-new + tail s0–s2 | 9.8 – 9.9 | 7.2 – 7.3 | 5.4 – 5.5 / 5.4 | 20.9 – 21.3 | 17.5 – 18.0 / 17.5 – 17.6 |
| BW-1 s0–s3 | 13.9 – 14.9 | 9.7 – 10.3 | 6.8 – 6.9 / 6.9 – 7.0 | 22.1 – 22.9 | 13.6 – 13.8 / 13.9 – 14.2 |

The 7 external hands are Ability, Inspire, XHand, Schunk, MetaHand, Sharpa and Aero. Source: `newhand_breakdown.py`, 500 examples per hand.

Other offline findings (on our development branch `getting-kite-universal`):
- **BW-1's extra near-goal error on new hands is direction/noise, not overshoot.** Steps stay short (gain < 1), and another wide-start model shows the same cost, so it comes from the wide starts.
- **BW-1's far-start advantage (k3) holds only on training hands.** On the external hands B-new + tail is slightly better.
- **No decoder closes its fingers from an open start**, even on training hands. Finger gain from a 25% opening is about 0.1 on new hands and Wuji, and 0.2–0.5 on Barrett and Allegro. This is a training-coverage gap; experiment 6 (finger-opened starts) is testing a fix.
- **Offline scores don't predict live success well.**
  - BW-1's seeds are nearly identical offline but differ by up to 18 points live on Barrett and 22 on Wuji.
  - A precision fine-tune of BW-1 cut the offline error but did worse live on Wuji.
  - This is why we want the live comparison below.

### Live (KITE Objects-Placing, Aryan's runs, 100 episodes per hand, 1 decoder call per step)

Successes out of 100, on fresh episode sets made with KITE's generator. Sets: s5000000 / s7000000.

| Model | Barrett | Wuji | Allegro |
|---|---|---|---|
| KITE (reference) | 77 / 69 | 63 / 62 | 20 / 19 |
| CF-3e s0 | 2 / – | 13 / – | 1 / – |
| B-new + tail s0 | 53 / 46 | 24 / 24 | 9 / 9 |
| B-new + tail s0, wrist 1.5× | – / 60 | – / 31 | – / 15 |
| BW-1 s0 / s1 / s2 / s3 (s5000000) | 77 / 59 / 69 / 69 | 17 / 35 / 33 / 39 | 9 / 13 / 10 / 16 |
| BW-1 s2 / s3 (s7000000) | 71 / 68 | 26 / 36 | 5 / 8 |

Notes on these numbers:
- CF-3e is also very low on the other sets: Barrett 0–5 of ~100, Wuji 11–26, Allegro 0–3 of 34.

### Strengths and weaknesses

| Model | Strengths | Weaknesses / open questions |
|---|---|---|
| CF-3e s0 | Best offline near-goal precision on new hands (with B-new + tail); smallest and fastest | Nearly fails live on Barrett and Allegro. The cause is closed-loop lag: steps that are too short compound while the target moves |
| B-new + tail | Fixes most of CF-3e's live failure on Barrett; passes the new-family offline guard; wrist 1.5× adds Barrett 46 → 60 (p .0125 on s7000000) | Wuji and Allegro well below KITE; fingers don't close after touch (Wuji: no close in 99/100 episodes vs KITE 37); most failures at lift |
| B-new + tail, wrist 1.5× | Cheap run-time gain on Barrett; Wuji and Allegro up, but not significantly | Not trained this way; overshoot risk on other hands is untested |
| BW-1 | Best on Barrett, around KITE's level; strong from far starts on training hands | ~4 mm worse offline on new hands; large seed spread live; Allegro low; its offline new-hand cost is untested live (no sim for those hands yet) |

## What we need from the live evaluation

1. **All candidates on the same fresh episode set,** per hand (Barrett, Wuji, Allegro), with KITE as reference:
   - success, and failure stage (approach / contact / grasp / lift / carry);
   - each model vs B-new + tail s0 and vs CF-3e s0, paired by episode (exact McNemar);
   - seeds reported separately, never pooled for a decision.
2. **Mechanism readouts,** as in Aryan's `CTL.md`: steps from touch to finger close (and episodes that never close), maximum finger flexion after touch, and overshoot flags (object pushed, penetration, force).
3. **New hands:** the live sim now supports 5 of the 7 external hands (Inspire, Aero, Sharpa, MetaHand, Schunk). See
   [newhand_live.md](newhand_live.md) for how to run them and the first results (s8000000).
4. **Offline vs live:** for each hand, does the offline ranking (table above) match the live ranking? This is what tells us which offline test to trust.

**Selection data.** If these live results decide which model we deliver, the episode sets used become selection data. Any final reported number then needs one more fresh episode set that nobody has looked at, scored once at the end.

**Coordination.** Aryan's side is running an overlapping comparison (new-hand study, s8000000; experiment 6, s9000000 / s9100000). Simon and Aryan coordinate what each covers.
