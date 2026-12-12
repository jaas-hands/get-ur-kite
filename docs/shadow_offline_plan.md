# Shadow, a hand family new to both KITE and our decoders: offline plan (predeclared, 2026-12-02)

Owner: Simon (evals). Branch `eval/new-models`. Written and pushed before any Shadow result in this plan exists; changes go in
the Amendment log only.

## Why Shadow

| hand | new for KITE's decoder? | new for KITE's encoder ψ? | new for our decoders? |
|---|---|---|---|
| LEAP variants (test splits) | yes (no released LEAP head) | yes | no: LEAP variants are 25 % of training (held-out variants only) |
| Wuji | no: KITE ships a trained Wuji head | no | yes |
| **Shadow (E3M5)** | **yes** | **yes** | **yes** |

Shadow is the only one of these where both sides start from nothing, so it tests the project's claim directly: a new hand's
URDF should be enough, with no per-hand data or training. KITE's decoder cannot run on a hand it has no head for, so on Shadow
the honest comparison is **GET zero-shot vs the cost of giving KITE a head** (data + training), as B0-B4 did for LEAP.

**Status of Shadow (caveat for the report).** Shadow has been the team's "reserved final target" since Nov 19 and was never
trained on, but its 500 evaluation records were scored many times and used in recipe decisions (CF vs D1 primaries,
docs/HANDOVER_decoder_project.md §57-§63; docs/cf3e_delivery.md: "new-family validation, not untouched test data"). So the
existing records are **validation**. Stage 2 adds a fresh, never-inspected Shadow record set for the reported number.

## Assets (stage 0, no results)

- Menagerie `shadow_hand/right_hand.xml` at 370c439 (`scripts/decoder/external_hands/fetch_assets.sh`), adapter URDF by
  `scripts/decoder/shadow/make_shadow_urdf.py`, template + 500 records by `scripts/decoder/shadow/make_shadow_records.py`
  (kite_code regime: KITE's mixture sampler, J1 = J2 coupling, self-collision rejection; 18 independent coordinates).
- Identity: the rebuilt files must match the SHA256s recorded in `checkpoints/cf3e/benchmark/transfer_benchmark_v1_cf3e/manifest.json`:
  URDF 68601abd…, template 02b40c19…, `shadow_eval.npz` 28851a06…. A mismatch is a stop point.
- The 7 external hands (Ability, Inspire, XHand, Schunk, MetaHand, Sharpa Wave, Tetheria Aero) are built the same way
  (`slurm/external_hands.sbatch` steps) as a secondary pool; same validation status as Shadow.

## Stage 1: all candidate decoders on the existing Shadow records (validation)

- Rows: CF-3e s0-s2, B-new + tail s0-s2, BW-1 s0-s3 (sha256 as in docs/new_models_eval_plan.md), plus no movement.
- Evaluator: `scripts/eval_new_models/new_family_eval.py`, the team's transfer-benchmark protocol for pool 4
  (`fixed_start` with `val_start_seed`, KITE start noise, near goal = x1; secondary x3), `external_hands_eval` loading and
  scoring (corr_mm, corr success 10 mm / 15°, wrist error). Same code path for every row, one run.
- Identity check before reading new rows: CF-3e s0 must reproduce the benchmark's Shadow corr_mm 7.92 (s1 8.35, s2 8.74) to
  < 0.01 mm.
- Readout: per row corr_mm / success on Shadow (x1, x3) and on each external hand; paired bootstrap over records vs CF-3e s0
  and vs B-new + tail s0. Exploratory (validation data, no selection).

## Stage 2: fresh Shadow test records (the reported number)

- 2,000 new Shadow records from the same generator, seed 20261202 (the existing set uses 20261120), written to `shadow_test_s20261202_n2000.npz`. Only the generator's own check file (rejection rate, FK,
  contact reproduction) is read before scoring.
- Scored once, after stage 1 is complete, with every row of stage 1 and the stage-3 KITE rows that exist by then; no row is
  added, dropped or changed after this readout. Report: corr_mm / success per row, x1 primary.

## Stage 3: KITE on Shadow (feasibility first)

KITE's robot registry already lists `shadowhand_right` (DRO-Grasp files `dro/shadowhand/shadow_hand_right_extended`, not
shipped), exactly as it listed LEAP. Our LEAP pipeline (`scripts/install_kite_leap.py`, `getkite/kite_head.py`,
`scripts/train_kite_head_dataset.py`) installed DRO-Grasp's LEAP and trained KITE heads on it. The same path for Shadow:

- **3a feasibility (no result):** fetch DRO-Grasp's shadowhand files (MIT); check KITE's FK and our Menagerie adapter agree
  after a fixed joint-name map (both are expected to use Shadow's FFJ1-4 / MFJ / RFJ / LFJ1-5 / THJ1-5 names, to be checked; base offset
  fitted once on the zero pose). Gate: per-link agreement <= 3 mm (the LEAP template difference we accepted) and the coupled
  J1 / J2 handled identically. If it fails, KITE heads are trained and scored on the DRO model's own records only, and the
  report says the two Shadow models differ.
- **3b "KITE, head trained for Shadow" (B4-Shadow):** KITE's loss, ψ frozen, trunk trained (as B4), on 200k Shadow records
  from the same generator with a disjoint seed (20261203). One run, cluster (~30-40 A6000-min as B4 on LEAP). Upper bound:
  what per-hand data and training buy.
- **3c "KITE, fine-tuned on Shadow" (B3-Shadow), 1k / 4k / 16k records:** the data-efficiency curve, as Fig. 2 for LEAP.
- **3d "KITE zero-shot with a borrowed head" (B1-Shadow), optional:** KITE's Wuji head (5 fingers, 20 joints) with rows
  mapped by finger and joint role (Wuji index/middle/ring/little/thumb -> Shadow FF/MF/RF/LF/TH; abduction, MCP, PIP, DIP
  in order; Shadow's coupled J1 takes the DIP row; LFJ5 and THJ5 get no row and stay at the start). Rule fixed here, before
  any result. Only if KITE's runtime accepts a foreign head on the DRO Shadow model without code changes beyond the row map.

## What could come after (not part of this plan)

- **Live Shadow:** closed-loop Objects Placing on Shadow needs the KITE runtime patch and generic hand builder from Aryan's
  side's new-hand study (stage 1 there builds Menagerie hands with fixed rules). Shadow is not on their list; it could be
  added with the same rules. Rows: our candidates; a KITE row only if 3b exists and KITE's runtime can drive it.
- **One untouched family:** a hand nobody has evaluated (chosen from Menagerie before looking), records generated once,
  scored once, for the final claim.

## Order, budget, stop points

1. Push this plan. 2. Stage 0 on the laptop (CPU; asset fetch + builds, ~1-2 h for the records). 3. Stage 1 (GPU, minutes).
4. Stage 2 generation (CPU), then the single readout. 5. Stage 3a on the laptop; 3b/3c on the cluster when 3a passes.

Stop and ask Simon if: a rebuilt asset's SHA256 differs from the recorded one; the CF-3e identity check fails; stage 3a's gate
fails; anything would require looking at stage-2 records before the readout.

## Amendment log

- 2026-12-02 02:30 (Simon decided; no Shadow result read): stage 0 rebuilt URDF (68601abd…) and template (02b40c19…) match;
  `shadow_eval.npz` does not (rebuilt 9e29d672…, recorded 28851a06…). Rebuilds are byte-identical to each other; the generator
  script changed after the CF-3e benchmark (07ef0fe2… now vs 83aa8083… recorded; that version is in no branch). New gate for
  the records: CF-3e s0 / s1 / s2 reproduce the benchmark's Shadow corr_mm 7.92 / 8.35 / 8.74 (metrics.json, 4 decimals) to
  < 0.01 mm. If not, stop again. Stage 1 runs the three CF-3e rows first and reads only them before the other rows.
- 2026-12-02 02:45 (record of facts, no plan change): identity check passed (CF-3e 7.9166 / 8.3491 / 8.7358, no movement
  13.9735). Stage 1 done (outputs/new_models/shadow/stage1_all.json). External hands: rebuilt records reproduce the team's
  CF-3e numbers on Schunk, Aero (exact) and Inspire (0.003 mm) but not on Ability, XHand, Sharpa, MetaHand (0.13-1.09 mm), so
  those four are compared only within this run. Stage-2 records generated: shadow_test_s20261202_n2000.npz, SHA256
  48de0be11b4c6ebd40daa39e59e876f6ae4e0cc46954e09f495a1b6244580ca3, generator check passed; not scored. The stage-2 readout
  waits until stage 3 has produced its KITE rows or Simon decides to read out without them.
- 2026-12-02 02:55 (record of facts): stage 3a gate passed. DRO-Grasp shadowhand installed into KITE's assets
  (scripts/eval_new_models/install_kite_dro_hand.py, 89 files). Same joint names, order and limits as the Menagerie adapter;
  DRO adds WRJ2 / WRJ1 (held at 0) and keeps FF/MF/RF/LF J1 independent (set J1 := J2 to match the adapter's coupling).
  64 random poses, link origins in each model's palm frame, one fitted rigid transform (0.02 mm, 0.01 deg): every link within
  0.08 mm (gate 3 mm). Remaining for 3b/3c: KITE's surface template for shadowhand_right (~10 GB RAM build, run after the
  closed-loop jobs), the palm <- KITE base transform at WRJ = 0, a Shadow version of getkite/kite_head.py's adapter, and
  200k training records (generator, seed 20261203).
- 2026-12-02 03:05 (Simon: "train B4-Shadow on the cluster"; no stage-3 result exists): 3b is done in two steps, mirroring
  how LEAP's B4 heads were made (KITE-data head b0-trunk -> B0-ds -> B4):
  3b-1 KITE's own trainer and data generator for `shadowhand_right` (scripts/train_leap_head.py with GETKITE_B0_HAND,
  GETKITE_B0_INIT=source, GETKITE_B0_UNFREEZE=trunk: ψ frozen, trunk and per-hand parameters trained), 200k KITE-generated
  examples (synthetic_data.train_samples=200000), KITE's settings otherwise, epoch cap 100; a 2k-example smoke job first.
  3b-2 = B4-Shadow: continue the 3b-1 head with KITE's loss on 200k records of our Shadow generator (seed 20261203),
  trunk trained, epoch chosen on a held-out 5 % of those records (never on stage-1 or stage-2 records).
  Both are scored with the same adapter on the stage-1 records (validation) and once on the stage-2 records.
- 2026-12-02 03:45 (record of facts): cluster runs on A6000 nodes only (`-p fang,gpu`, Simon; Blackwell nodes lack pytorch3d
  kernels). Cluster assets SHA-identical to the laptop (validation records 9e29d672…, stage-2 48de0be1…); training records
  shadow_train_s20261203_n200000.npz 9dd41ca7…. 3b-1 smoke (2k examples, 1 epoch) ran; 3b-1 full = job 432777
  (shadow-b0-trunk-200k). Adapter check (kite_shadow.py check, job 433218): round trip exact (0.0004 mm, 2e-6, joints 0),
  no movement through the adapter 13.9735 = the evaluator's, recorded contacts vs KITE's own Shadow surface at the goal median
  1.9 / q90 3.5 / max 9.3 mm. The smoke head (28.2 mm on stage-1 records) is undertrained, not a mapping error.
- 2026-12-02 05:55 (record of facts): 3b-1 finished (job 432777, 100 epochs, KITE test action MSE 0.0191; checkpoint
  leap_head/shadow-b0-trunk-200k/last.pt, sha256_16 c1bdbe6350c0b912). On the stage-1 Shadow records it scores 30.80 mm
  (x1; wrist 30.3 mm) and 56.38 mm (x3), worse than no movement, as LEAP's KITE-data head did at gate G4. B4-Shadow (job
  440020) starts from it at 31.03 mm on its own held-out 5 % and reaches 6.55 mm / 73.8 % after one epoch, so the adapter
  is not the cause.
- 2026-12-02 06:20 (record of facts): B4-Shadow (job 440020) finished 20 epochs, best = epoch 20, 4.80 mm / 89.3 % on its
  held-out 5 %. On the stage-1 Shadow records (job 441469): x1 4.75 mm / 90.6 %, x3 20.56 mm.
- 2026-12-02 (Simon decided, before any stage-2 score): 3c B3-Shadow is added before the single stage-2 readout. Recipe =
  LEAP's B3 (scripts/finetune_kite_head.py as run by slurm/kite_baselines.sbatch b3): per-hand parameters only (KITE's
  SHARED modules frozen), AdamW lr 1e-5, batch 128, one fixed KITE-noise start per training record, N = 1k / 4k / 16k
  records (the first N of the B4 training part), evaluated at 0, 15, 30, 60, 120, 300, 600, 1200, 2400 s of training, up to
  40 min, checkpoint chosen on 500 records of the B4 held-out part. Start head: 3b-1 (the KITE-data Shadow head; B4-Shadow
  has seen 190k records). The chosen head is saved and scored on the stage-1 records, then once on stage 2 with all rows.
- 2026-12-02 13:30 (record of facts): stage 1 complete (B3-Shadow on the stage-1 records: 1k 20.68, 4k 16.28, 16k 13.25 mm).
  Stage 2 read out once (job 467078, snapshot f255a84, records 48de0be1…, 2,000 records), every row of stages 1 and 3:
  results in docs/shadow_stage2/. No row is added or rerun on these records.
- 2026-12-11 16:55 EST (Simon decided; no result of this row exists): **B3-Shadow at N = 190,000** (`docs/training_plan.md`,
  amendment "B3 on 200k examples"): 3c's recipe unchanged with `--train 190000`, i.e. every record of the B4-Shadow training
  part, so B3-Shadow and B4-Shadow differ only in what is trained (per-hand parameters vs. trunk too). Only code change:
  the training tensors are built in chunks into preallocated tensors (same values). Scored on the stage-1 records like the
  other B3 rows, then on the stage-2 records as one added row `kite_b3_190000`. This reverses "no row is added on these
  records" for this one KITE baseline row only: it is a KITE row, no GET decoder is scored, chosen or rerun, and without it
  Fig. 2's Shadow panel would mix record sets. Job: `slurm/shadow_kite.sbatch b3big`, from a snapshot of the pushed commit.
- 2026-12-11 19:50 EST (record of facts; readout in `docs/training_plan.md`, amendment "B3 on 200k examples"): job 847106
  finished. B3-Shadow at N = 190,000: stage-2 x1 contact error 12.71 mm (success 0.257), stage-1 12.32 mm; it selected its
  last checkpoint (2400 s), validation error still falling. For reference on the same stage-2 records: B3-16k 13.56 mm,
  B4-Shadow 4.81 mm, GETyourKITE (B-new + tail, mean of 3 seeds) 8.18 mm.
- 2026-12-11 20:34 EST (Simon decided, after that readout; pushed as ceeef52 before launch): **B3-Shadow at N = 190,000 with a 60 min budget**
  (`docs/training_plan.md`, amendment "B3-200k with a 60 min budget"): the same run with `--minutes 60` and a checkpoint
  added at 3600 s, trained anew into `b3_60min/`, scored on the stage-1 records and once on the stage-2 records as one more
  added KITE row `kite_b3_190000_60min` (same reasoning as the 16:55 entry: a KITE row, no GET decoder scored, chosen or
  rerun). The 60 min row replaces the 40 min row in the report figures whatever it shows; both are reported.
- 2026-12-11 20:42 EST (Simon decided; no 60 min result exists yet): the sentence "replaces the 40 min row ... whatever it
  shows" is withdrawn. The figures use the 60 min row only if B3-Shadow-60min selects a checkpoint before 3600 s;
  otherwise they keep the 40 min row (same budget as the other B3 rows) and the 60 min row is reported in the text
  (`docs/training_plan.md`, amendment "which budget goes into the figures").
- 2026-12-11 22:59 EST (record of facts): job 851006 finished. B3-Shadow-60min selected its last checkpoint (3600 s), so the
  figures keep the 40 min row. Stage-2 x1 12.00 mm (success 0.279), stage-1 11.5 mm (40 min: 12.71 and 12.32 mm).
