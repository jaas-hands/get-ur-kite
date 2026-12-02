# KITE's task policy with the new decoders, and on Wuji (plan, written before results)

Simon, Dec 2 2026. Branch `policy/interaction`. Pushed before any full run was scored; the only results seen
before writing this are the smoke tests listed at the end.

## Question

KITE's interaction policy (iDP3, from KITE's authors; private bundle, never in the repo) places objects well with KITE's
Barrett decoder and not at all with CF-3e (numbers on the team-only results page; policy results stay out of the repo
until we know whether they may be shared). Two questions:

1. **Step 2, Barrett:** do the newer decoders (B-new + tail, BW-1), which reach 51–83/100 with recorded intents, also work
   when the intents come from the policy?
2. **Step 1, Wuji:** a hand none of our decoders were trained on (KITE has a Wuji head, whose policy runs are the
   reference). How do the GET decoders do zero-shot on it with the policy?

## Rows

Decoder swap through `scripts/run_task_policy.py --decoder j1`, i.e. `J1RolloutAdapter` (copied unchanged from
`eval/new-models` @ 4f81bda, the adapter behind the new-models closed-loop table), one decoder call per control step,
no run-time scaling. Checkpoints, SHA256 prefix (identical on laptop and cluster):

| row | checkpoint | sha256 |
|---|---|---|
| cf3e_s0 | outputs/runs/cf3e_long_hf/best.pt | 282f36ffc6945b69 |
| bnew_tail_s0 / s1 / s2 | outputs/runs/eval/bnew_tail_s{0,1,2}/best.pt | cf363c695908e5a0 / 033b1eca24bd55bc / 156451f47d5a6d00 |
| bw1_s0 / s1 / s2 / s3 | outputs/runs/eval/bw1_s{0,1,2,3}/best.pt | 4052eb330b63e10b / d047cf0d7e7e8bcc / 026c571c2986b425 / be29e3dfa55f84aa |

- Barrett placing: all 8 rows plus KITE's decoder, all on cluster GPUs (mjlab backend). KITE's and CF-3e's earlier
  Barrett runs were on the laptop GPU, and GPU type changes episodes by a few steps, so they are rerun next to the new
  rows; the paired tests use the cluster runs only. The laptop runs stay as a reference.
- Wuji placing: all 8 rows (CF-3e included); KITE's rows exist already (raw MuJoCo backend, CPU).
- Policy seeds 1, 2, 3; the bundle's 100 placing test episodes per hand. 17 rows x 3 seeds x 100 = 5,100 episodes, on the
  cluster (`GETKITE_J1_ROWS=... bash slurm/submit_task_policy.sh j1`).

Results are written to the cluster's run folder and the team-only page, not to the repo.

## Analysis

- Success by KITE's own rule, per row and policy seed, with Wilson 95 % intervals. Decoder seeds and policy seeds are
  reported separately, never averaged (team rule); the sum over the 3 policy seeds is given as a total only.
- Paired exact McNemar on the same episodes, per policy seed: each row vs KITE's decoder; the one named comparison from
  the new-models plan, BW-1 s2 vs B-new + tail s0.
- **Descriptive only.** These are KITE's shipped test episodes (Barrett's are the ones the team has looked at many times).
  Nothing here selects which decoder we deliver.
- Same machine type per pair: Barrett rows on cluster GPUs, Wuji rows on cluster CPU nodes (OSMesa), as KITE's Wuji rows.

## Checks done before the runs (smoke, episode 0, policy seed 1, laptop)

- J1RolloutAdapter vs Janice's CF3eAdapter with CF-3e on Barrett: all 120 actions identical (max difference 0.0), same
  outcome. FK guard: 5e-8 m.
- B-new + tail s0 loads in the adapter on Barrett (FK guard passes) and runs 120 steps.
- Wuji: KITE's decoder and CF-3e both run episode 0 through the policy; the adapter's FK guard passes against KITE's
  Wuji model (7e-8 m), 120 decoder calls.

## Amendment, Dec 2 18:40 (during the runs, before any row was complete)

One Wuji chunk stopped when KITE's evaluator found the object's live point cloud empty at step ~90 of an episode (the
hand's own points are removed, so this happens when the object leaves the camera's view or is fully covered by the
hand). By default KITE's evaluator aborts the whole chunk. From now on every run passes KITE's own option
`policy_eval.continue_on_error=true`: such an episode counts as a failure and is listed in `error_indices`. This applies
to all rows (KITE's included) and changes no finished chunk (the option only acts when an episode raises). Each run's
summary reports the number of error episodes and their messages, and the readout lists them per row; an error other
than this point-cloud check is treated as an infrastructure fault and rerun, not counted.
