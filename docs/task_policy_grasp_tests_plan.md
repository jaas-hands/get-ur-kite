# Which part of our decoders loses the grasp under the task policy, and which training change to make (plan, before results)

Simon, Dec 4 2026. Branch `policy/interaction`. Follows docs/task_policy_diagnostics_plan.md (results on the team-only
page). Policy results stay out of the repo; this file has none. Goal: pick the training change for the next round within
about two days.

Known going in (from earlier, non-policy work in docs/model_candidates.md on `eval/new-models`): offline, none of our
decoders closes the fingers from an open start (per-call finger gain well below 1), which the decoder team traces to
near-goal training starts; Anushka's experiment 6 (finger-opened training starts) tests a fix.

## Tests

Policy seed 2, the 100 shipped placing test episodes, Barrett (cluster A6000s, mjlab), Wuji and Allegro (cluster CPU
nodes, raw MuJoCo), the same machines as the unmodified runs of the earlier plans. Rows: B-new + tail s1 and BW-1 s3
(the same checkpoints and SHA256s as before). Code: `getkite.decoder_variants`, `scripts/run_decoder_variant.py`,
Slurm stages `variant` and `probe` in `slurm/task_policy.sbatch`.

**T1, gain from perturbed task states (KITE's decoder drives; no effect on the episode).** Every 10th control step of
KITE-driven policy episodes, the hand state given to the decoders is replaced by a perturbed one: fingers opened 25 %,
50 % or 100 % of the way to their open joint limit (the limit opposite to the closing direction of the D1 readout), or
the wrist translated 1, 2 or 5 cm in a random direction. KITE's decoder and ours (CF-3e s0, B-new + tail s1, BW-1 s3)
are each iterated 5 times from it with the same intent. Measured: the fraction of the distance to the reference target
(KITE's prediction from the unperturbed state) that is closed after 1 and after 5 calls; fingers as mean |joint error| /
range, wrist as translation error. 40 episodes per hand: 0-9, 30-39, 60-69, 90-99 (all six objects).

**T2, swap (our decoder in control).** `kfingers`: finger joints from KITE's decoder, wrist from ours.
`kwrist`: wrist from KITE's decoder, fingers from ours. Same intent and previous command for both decoders each step.

**T3, step size (our decoder in control).** `af2`, `af3`: our finger step multiplied by 2 or 3 (StepGain, probe A's
wrapper, unchanged; clamped to the joint limits); `aw15_af2`: wrist step 1.5x and finger step 2x; `calls3`: three decoder
calls per control step, each from the previous prediction (refine_prediction, unchanged).

**T4, experiment-6 checkpoints** (finger-opened training starts) as rows with the plain `j1` decoder, if Anushka's side
provides them with SHA256s; added here by amendment before any of their policy results exist.

## Readout

- Success by KITE's rule per hand, variant and row, Wilson 95 % intervals. Paired exact McNemar against (a) the same row
  unmodified and (b) KITE's decoder, both from the earlier seed-2 runs on the same machines.
- Failure stage per episode (never lifted > 2 cm / lifted but not placed / success), as in the earlier readout.
- T1: per hand, decoder and perturbation, the median closed fraction after 1 and 5 calls (with quartiles).
- Descriptive only (shipped test episodes, looked at before); nothing here selects a delivered model. Training changes
  chosen from it are confirmed later on fresh episodes with recorded intents (the decoder team's protocol).

## How the results will be read

- `kfingers` recovers most of the gap to KITE and `kwrist` does not: our fingers lose the grasp -> finger-start coverage
  (experiment 6) is the training change; T1's finger gains say how far starts must open.
- `kwrist` recovers it and `kfingers` does not: wrist placement -> wider wrist starts / wrist precision.
- Both partly: both parts matter; T3 says whether the issue is step size.
- `af2` / `af3` / `calls3` raise success significantly: steps that are too short are causal -> training on far starts or
  with a multi-step (unrolled) loss; the best of them is also a run-time stopgap for the report.
- Neither swap nor step size helps: the problem is in the decoder's targets, not their size; revisit before training.

## Order and stop points

Code and this plan pushed first. Smoke (one episode per test and hand), then T1 on the laptop (tonight; the cluster's
fang partition is full until tomorrow) and T2/T3 on the cluster (gpu partition with fang where free). Stop and ask if a
smoke shows a KITE-driven episode changed by the probe, if an FK guard fails, or if > 2 % of episodes error for a reason
other than KITE's point-cloud check.

## Amendment log

- Dec 4 18:10 (smoke, before any T1-T3 result): the probe smoke changed KITE's Wuji episode 0 by one step (92 vs 91 in
  the unprobed runs): the probe's extra calls of KITE's decoder advance the global random-number generators that the
  policy's diffusion sampling also uses. Fix: the probe now saves and restores the torch (CPU, CUDA), numpy and random
  generator states around its calls (`_rng_isolated`, tested). The smoke is repeated before T1 starts.
- Dec 4 18:40 (before any T1 result): after the RNG fix the probed Wuji episode 0 still differs from KITE's unprobed run
  at float level on the same machine (laptop, CPU): same steps (92) and success, final object position ~2 mm apart, while
  two unprobed runs are bit-identical. So the probe's extra calls of KITE's decoder touch some state of KITE's runtime
  beyond the RNGs. T1 continues: it measures decoder responses at the states of KITE-driven episodes, which this does
  not change in kind; T1 is not used to compare episode outcomes. Noted in the readout. (Cluster smoke: 92 vs 91 steps
  was across different nodes; cluster CPU nodes are not bit-identical to each other either.)
- Dec 4 22:00 (T5, added after the T2/T3 readout, before any T5 run): `calls3`, the T3 variant that needs no
  second decoder at run time, with both rows (B-new + tail s1, BW-1 s3) on policy seeds 1 and 3, all three hands, same
  machines (Barrett on fang/gpu A6000s excluding marschner-compute-01/02, which do not mount /home; Wuji and Allegro on
  CPU nodes). Same readout (`readout_grasp_tests.py variants --seed 1|3`), paired against the same row unmodified on
  that seed; seeds reported separately. Purpose: check a T3 variant on policy seeds that were not used to look at it.
  Descriptive; a training change is still confirmed with recorded intents on fresh episodes.
