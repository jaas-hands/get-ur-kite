# Aryan's rt1 decoders under KITE's task policy (plan, before results)

Simon, Dec 8 2026. Branch `policy/interaction`. Same tests and tooling as docs/task_policy_new_decoders_plan.md and
docs/task_policy_grasp_tests_plan.md; results go on the team-only page, never into the repo. The non-policy evaluation
of the same checkpoints (CF-3e protocol) is done by the eval/new-models session, not here.

## Rows

`rt1_s0`, `rt1_s2`: Aryan's handover snapshots `snap_100000_raw_slim.pt` (raw weights, step 100000), sha256
d6b9eade3b2fd3f8e113362e68721e30f752ed9aa7fca0b80e36996cedf527af (s0) and
40a531e948110f39f9fd2a3b2e399067fb321418d34ee1bcf6759bfd41bac7dd (s2), verified on every machine before use. Loaded
with the unchanged `j1` decoder (J1RolloutAdapter). Comparison rows from the earlier runs: KITE's decoder (Allegro: its
rerun) and B-new + tail s1, BW-1 s3, same seeds and machines.

## Tests

- **R1, plain:** placing, the 100 shipped episodes, policy seeds 1, 2, 3; Barrett (cluster A6000s, mjlab, excluding
  marschner-compute-01/02), Wuji and Allegro (cluster CPU nodes, raw MuJoCo).
- **R2, three calls per step:** `calls3` (refine_prediction, unchanged), same hands and seeds.
- **R3, gain probe (T1 of the grasp-tests plan):** laptop, KITE drives the same 40 episodes per hand (policy seed 2),
  rows rt1_s0 and rt1_s2 alongside KITE's decoder; same perturbations and readout.

## Readout

Success by KITE's rule, Wilson 95 % intervals, seeds reported separately. Paired exact McNemar per seed: each rt1 row
against KITE's decoder and against B-new + tail s1; R2 against the same rt1 row plain. Failure stages as before. R3:
median share of the way back to KITE's target after 1 and 5 calls. Descriptive only: shipped episodes, looked at before;
nothing here selects a delivered model.

## Order and stop points

Plan pushed first; one-episode smoke per hand; then R3 on the laptop and R1/R2 on the cluster. Stop and ask if a smoke
fails the FK guard, if a checksum does not match, or if > 2 % of episodes error for a reason other than KITE's
point-cloud check.
