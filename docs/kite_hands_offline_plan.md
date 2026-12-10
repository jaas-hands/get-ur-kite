# KITE's own hands offline (Barrett, Allegro, Wuji): GET rows vs KITE's released decoder (predeclared, 2026-12-10)

Written and pushed before the fresh records below exist. Changes only by dated amendment at the end.

## Question

On the three hands KITE ships decoder heads for, how far are GET's decoders from KITE's released decoder in contact error,
on records nobody has seen? This is the B0 row of the claims table ("KITE on its own hands") for test type (a), offline.

| hand | KITE's released decoder | GET rows |
|---|---|---|
| Barrett, Allegro | own head, trained on them | in training (all rows; RT-1 also saw KITE-labelled task tuples on these two) |
| Wuji | own head, trained on it | never in training (no row; RT-1's extra data is Barrett / Allegro only) |

So Barrett / Allegro are a reference (both systems know the hand). Wuji is the one family new to GET where KITE has a native
decoder. ψ (KITE's intent encoder) was trained on all three.

## Records (fresh)

KITE's own sampler, `get-ur-kite-dataset scripts/kite_family/gen_kite_family.py` (KITE 1361595, released conf/kite.yaml),
seed **20261210**, n = **2000** per hand, robots `barrett`, `allegro_right`, `wujihand_right`. Seeds used before for these
hands: 101, 202, 303 (and Wuji's diagnostic pools); 20261210 is new. Generated on the laptop (CPU). Before scoring, only the
generator's own summary line (n, sha256, active fraction) is read.

## Rows

- `kite_released`: KITE's released decoder bank (checkpoints/decoder/release.pt, EMA weights), each hand's own head, through
  KITE's predict_action (`getkite.decoder.kite_reference.kite_predict`, the path that gave Allegro 4.09 / Barrett 3.70 mm).
- GET: `cf3e_s0` (delivered), `bnew_tail_s1`, `bw1_s2`, `rt1_s0` (the rows of docs/leap_live_plan.md).
- `no_movement` (the start pose).

## Protocol (the team's transfer benchmark, unchanged)

Start = `fixed_start` with `val_start_seed` and KITE's start noise (near goal, x1); frozen ψ; scored by
`transfer_benchmark.score` (corr_mm, corr_success, compat_success, wrist_mm, wrist_deg). Same records and starts for every
row. Seeds are not pooled; each row is one checkpoint.

## Identity gate (before any fresh record is scored)

On the existing (already used) pools, the scorer must reproduce the recorded numbers to 0.01 mm:
- KITE released: Allegro val 4.09, Barrett val 3.70 (seed-202 pools, docs/decoder_audit.md §11/§47), Wuji eval 3.16 (§47).
- CF-3e s0: Wuji eval 7.34 (docs/cf3_distillation_proposal.md, CF-3e result).
The Wuji eval pool is regenerated locally (seed 202, n 500) and must match its recorded SHA256 prefix c45f1eb507739eb0; the
Allegro / Barrett val pools are copied from the cluster (sha256 prefixes 77a93467c65c94c6 / 0241585944deef6a).
If the gate fails: stop, report, no fresh scoring.

## Readout (fixed now)

Per hand and row: mean corr_mm, corr_success, compat_success, wrist_mm with 95 % intervals; per hand and GET row the paired
difference to `kite_released` (paired bootstrap over records, 95 %, as transfer_benchmark). Scored once.

## Named test

Wuji, CF-3e s0 vs KITE released: the paired difference in corr_mm with its 95 % interval (no margin; same form as Simon's
choice for LEAP live, 2026-12-10). The other rows and hands are reported descriptively with the same intervals.

## Amendments
- 2026-12-10 04:30 (before any fresh record exists): identity gate result and a correction of the gate's Allegro / Barrett
  references. Scorer `scripts/eval_new_models/kite_hands_offline.py` on the old pools (laptop, RTX 5050):
  Wuji eval: KITE released 3.1598, CF-3e s0 7.3386, no movement 14.1914 (recorded 3.16 / 7.34 / 14.19): **passes**, end to
  end under the benchmark protocol. Allegro / Barrett val: KITE released 4.0744 / 3.8437 vs the listed 4.09 / 3.70. The
  listed values are from `kite_reference.py` with configs/decoder/scratch/c3_small.json (legacy link-local surface
  sampling and its pose_metrics contact_mm), not from the benchmark protocol: rerun here unchanged, that script gives
  4.0865 / 3.7042, so the KITE path is reproduced and the gap is the protocol, as written in this plan, not the scorer.
  The gate's Allegro / Barrett references were mis-specified; the readout uses the benchmark protocol for every hand as
  planned. Records: the Allegro / Barrett val pools are the cluster originals (hashes as listed); Barrett val regenerated
  on the laptop is byte-identical. The Wuji eval pool regenerated on the laptop has SHA256 prefix 145189b55ca29d0a (not
  c45f1eb507739eb0; the original file was not found), but reproduces all three recorded Wuji numbers to 4 decimals.
  Fresh records are generated on the laptop with the same generator (dataset main 6c6fc1b, KITE 1361595, torch 2.9.1).
- 2026-12-10 04:40 (before scoring): fresh records generated (outputs/kite_hands_offline/fresh, read-only), SHA256 prefixes
  barrett c2e86af83a411366, allegro_right 7e360300c21946a3, wujihand_right 30fbe129bbfaebae (n 2000 each, seed 20261210).
  Only the generator summary lines were read.
