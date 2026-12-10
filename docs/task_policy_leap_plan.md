# Plan: our decoders under KITE's task policy on the LEAP variants

Follows `docs/task_policy_nh_plan.md` (same task, episodes and readout) for the five LEAP hands of eval/new-models'
`docs/leap_live_plan.md` (that plan: "The same registered hands under KITE's task policy, shipped episodes, 3 seeds
(descriptive), planned and run by the task-policy session in its own sim root from the files built here"). Written and
pushed on 2026-12-10, 04:30 EST, before any LEAP task-policy run and before the LEAP hands' KITE surface artifacts or
LEAP check results exist. Results are descriptive; nothing here selects a delivered model. Changes only by dated
amendment at the end.

## Hands

The five hands registered by eval/new-models (registry `nh_hands_registry.json` sha256 97f1df2b...f970, built from the
dataset hands per `docs/leap_live_plan.md`):

| embodiment | dataset id | what is new |
|---|---|---|
| nh_leapnom | I4-M4-R4-T4_g0 | nominal LEAP (reference) |
| nh_leapfs | I4-M0-R4-T4_g0 | middle finger removed |
| nh_leapjc | I3-M0-R0-T2_g0 | 3-joint index, 2-joint thumb, middle and ring removed |
| nh_leapgeo | I0-M2-R2-T0_g7 | unseen link lengths; no index, no thumb |
| nh_leapcomb | I0-M0-R2-T2_g1 | only ring and thumb, new geometry |

A hand is run if it passes the LEAP live checks F1-F4 (eval/new-models job 768982 or its rerun). The live entry rule
(lift in 1 of 5 recorded-intent episodes) does not gate the task-policy runs; its outcome is reported next to the
numbers. A hand that fails F1-F4 is reported as not run, with the reason. No KITE row: KITE's decoder has no LEAP head in
its runtime.

## Setup

- Sim root `~/GRILL/tp_leap_sim/kite`: a copy of the NH task-policy root `~/GRILL/tp_nh_sim/kite` (task-policy bundle
  installed, evaluator and runtime patched by `setup_nh_task_policy_root.py`), with the NH registry replaced by the LEAP
  registry above and the LEAP hand files copied byte for byte from `~/GRILL/leap_sim/kite` (assets/nh_sim/leap*,
  assets/spider_robots/nh_leap*, start poses), then `setup_nh_task_policy_root.py` for the LEAP configs. KITE's surface
  artifacts for the LEAP hands are copied from eval/new-models' build (job 768980, `leap_kite_artifacts.json` sha256s),
  not rebuilt. Every copied file is checked against the source's sha256 before any run.
- Code: this branch with the J1 adapter from 6249a15 (eval/new-models): for hands with `leap_hand_dir` the bank is
  `leap_desc` (the description the decoders were trained on). For all other hands the code path is unchanged; checked
  before any LEAP run by rerunning one NH chunk (Inspire, rt1_s0, policy seed 1, episodes 0-9) with the new code and
  requiring the same per-episode results as the existing run.
- Runs launched from a frozen copy of the commit that adds this plan. Raw MuJoCo, cluster CPU nodes.

## Rows

The four rows of `docs/leap_live_plan.md`, plus rt1_s0 with 3 decoder calls per step (the NH plan's extra row).

| row | checkpoint | sha256 |
|---|---|---|
| cf3e_s0 | `cf3e_long_hf/best.pt` | 282f36ffc6945b692af0b9116c7d6534e03b04e4402cf67acc9adb4b5890060b |
| bnew_tail_s1 | `eval/bnew_tail_s1/best.pt` | 033b1eca24bd55bc802be4ae5899571cf55c33a18c9535885bcfaf2420c79457 |
| bw1_s2 | `eval/bw1_s2/best.pt` | 026c571c2986b4253cec48d3ed92f0fdfb4c8b6c20dc9b575453f274dca51747 |
| rt1_s0 | `eval/rt1_s0/best.pt` (slim; same weights as eval/new-models' 7703640a... file) | d6b9eade3b2fd3f8e113362e68721e30f752ed9aa7fca0b80e36996cedf527af |
| rt1_s0_calls3 | rt1_s0, 3 decoder calls per step | as rt1_s0 |

Task Objects Placing, the 100 shipped test episodes, policy seeds 1-3. Order: seed 1 for every hand and row first,
then seeds 2 and 3. Full size 5 hands x 5 rows x 3 seeds x 100 = 7,500 episodes.

## Readout

Per hand, row and seed: successes of 100 (KITE's success rule; episodes that raise count as failures and are listed,
with error counts), Wilson 95 %. Paired exact McNemar per hand and seed: rt1_s0 vs cf3e_s0, rt1_s0 vs bw1_s2,
rt1_s0_calls3 vs rt1_s0. Per variant and row, the paired difference to the nominal hand (same row, seed and episodes).
Seeds reported separately; pooled counts only as a summary. Numbers go to eval/new-models for the results table.

## Amendments
- 2026-12-10 05:00 (no LEAP task-policy run yet): NH-unchanged check passed. Job 770147, frozen copy of 36f932d, NH root
  `~/GRILL/tp_nh_sim/kite`, Inspire, rt1_s0, policy seed 1, episodes 0-9: success, failed and error indices, error
  messages, completed steps and policy-call counts identical to the existing run (job 733xxx expansion); final object
  poses differ by float noise only (max object height 4e-5 m). LEAP root `~/GRILL/tp_leap_sim/kite` staged (hand files
  byte-identical to `~/GRILL/leap_sim/kite`, registry 97f1df2b...); patched evaluator / pipeline sha256 as in the NH plan.
- 2026-12-10 11:50 (launch log): all 5 LEAP hands passed F1-F4 (eval/new-models job 770230, 06:51; entry rule also
  passed on all 5: lifts 3 / 1 / 10 / 17 / 1 of 40 for nom / fs / jc / geo / comb). KITE surface artifacts copied from
  `~/GRILL/leap_sim/kite` into the task-policy root, all 5 sha256 equal to `leap_kite_artifacts.json` (merge job 770229).
  rt1_s0 slim (d6b9eade) and eval/new-models' 7703640a file: identical `model` weights (max difference 0.0; job 770432).
  Seed 1 launched from the frozen copy of 36f932d: jobs 783356-783461 (25 arrays x 10 chunks).
- 2026-12-10 13:10 (result, descriptive): all 750 chunks completed (7,500 episodes; 0 crashed chunks). Readout
  `scripts/readout_leap.py` (d3c8e11), JSON on the cluster `~/GRILL/tp-snap/leap_readout.json`. Successes of 300
  (seeds 1 / 2 / 3 summed; per-seed numbers, McNemar and vs-nominal intervals in the JSON):

  | hand | cf3e_s0 | bnew_tail_s1 | bw1_s2 | rt1_s0 | rt1_s0_calls3 |
  |---|---|---|---|---|---|
  | leapnom | 3 | 91 | 42 | 45 | 71 |
  | leapfs | 42 | 114 | 70 | 52 | 188 |
  | leapjc | 41 | 140 | 98 | 55 | 71 |
  | leapgeo | 0 | 83 | 20 | 45 | 31 |
  | leapcomb | 4 | 34 | 50 | 19 | 146 |

  Errored episodes (KITE's point-cloud check; counted as failures): leapcomb calls3 17, leapfs calls3 6, 1 each in
  leapfs cf3e, leapcomb bw1, leapcomb rt1_s0; all others 0.
