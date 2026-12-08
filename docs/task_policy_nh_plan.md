# Plan: our decoders under KITE's task policy on the NH hands (pilot, then all 7)

Requested by Aryan (via Simon, Dec 8): run the task (interaction) policy evaluation on the other hand families.
Pushed before any pilot run. Results are descriptive; nothing here selects a delivered model.

## Hands

The 7 NH hands registered in the NH2 sim root (`nh_hands_registry.json`): ability, aero, inspire, metahand, schunk,
sharpa, xhand. Ability and XHand did not pass NH stage 1 (NH2 plan); they are run anyway at Simon's request, and
their numbers are reported with that note.

- **Pilot:** Inspire and Aero.
- **Expansion:** the other 5 NH hands. Expansion happens if the pilot runs without errors (no episode in
  `error_indices` from a setup fault, every chunk `status: ok`), whatever the success counts are. Then
  seeds 2 and 3 are added for the pilot hands too.

There is no KITE row: KITE's decoder has no head for these hands. The NH runtime loads KITE's Wuji head for its
metadata only; our decoder replaces every call.

## Setup

- Sim root `~/GRILL/tp_nh_sim/kite`: a copy of the NH2 sim root's `kite/`, plus the private task-policy bundle
  (`scripts/install_kite_task_policies.py`, 26 files, 0 problems), plus `scripts/setup_nh_task_policy_root.py`.
  The setup script writes `task_policies/object_suite_nh_<hand>.yaml` from the Wuji placing config (embodiment,
  start pose and output paths swapped) and lets the evaluator and runtime loader take NH embodiments down the
  floating robot-model path used for Allegro and Barrett. The bundle and the patched files stay on the cluster.
- Patched-file SHA256: `evaluate_archived_placing_policy.py` 70bb6556080313c6…, `pipeline_high_low_policy.py`
  b8af56764eea6d73…; NH configs as printed by `setup_nh_task_policy_root.py --check`.
- Code: branch `policy/interaction`, runs launched from a frozen worktree of the commit that adds this plan.
- Physics: KITE's Wuji-style floating-hand settings, unchanged (the NH configs inherit them).
- Placing (Task Objects Placing), the 100 shipped test episodes, 1 decoder call per step unless stated,
  raw MuJoCo backend on cluster CPU nodes, `--mem=32G` (the first run of a hand builds its surface artifact).

## Rows

| row | checkpoint | sha256 |
|---|---|---|
| rt1_s0 | `eval/rt1_s0/best.pt` | d6b9eade3b2fd3f8e113362e68721e30f752ed9aa7fca0b80e36996cedf527af |
| rt1_s2 | `eval/rt1_s2/best.pt` | 40a531e948110f39f9fd2a3b2e399067fb321418d34ee1bcf6759bfd41bac7dd |
| bnew_tail_s1 | `eval/bnew_tail_s1/best.pt` | 033b1eca24bd55bc802be4ae5899571cf55c33a18c9535885bcfaf2420c79457 |
| bw1_s3 | `eval/bw1_s3/best.pt` | be29e3dfa55f84aa786b11d793124a55f25eb5b1790007e4db23f90a078165d8 |
| rt1_s0 calls3 | rt1_s0, 3 decoder calls per step (`run_decoder_variant.py variant --calls 3`) | as rt1_s0 |

Pilot size: 2 hands x 5 rows x 100 episodes, policy seed 1 = 1,000 episodes. Full size: 7 hands x 5 rows x
3 seeds x 100 = 10,500 episodes.

## Readout

Successes out of 100 per hand, row and seed (KITE's success rule; episodes that raise count as failures and are
listed). Paired exact McNemar per hand and seed for: rt1_s0 vs bnew_tail_s1, rt1_s0 vs bw1_s3, rt1_s0 calls3 vs
rt1_s0. Seeds reported separately; pooled counts only as a summary.

## Before this plan

Pipeline checks on episode 0, policy seed 1, rt1_s0, Inspire and Aero, one episode each (jobs 724408, 724410):
both ran 120 steps with 120 decoder calls and no errors. These two episodes are rerun as part of the pilot.
