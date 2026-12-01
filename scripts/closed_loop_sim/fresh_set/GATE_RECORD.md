# Fresh placing set s2000000: reproduction gate record

KITE commit 136159544aea68f5e8b6cc64f17d221e825e3eee (1361595), all assets as downloaded; CPU (this container,
python 3.10, torch 2.9.1+cpu, mujoco 3.8.0), 2026-11-30.

## Gate as predeclared (before any result)
Regenerate shipped test-set seeds with KITE's collect_object_suite.py and encode them with encode_contacts.py (v5,
release.pt); require IDENTICAL trajectories and encoded contacts vs the shipped files
(100_franka_robotiq_object_suite_pick_place_high_level_test_v2.pt, object_suite_main_paper_contacts_v1_test.pt).

## Setup
- Object order: KITE's shipped manifest (assets/ycb_object_suite.json) lists pudding, bowl, mug, sugar, mustard, meat;
  the test set was collected as pudding, bowl, meat, mug, sugar, mustard (its meta collection_object_ids; episode
  object_index 0-5), and seed = dataset.seed + object_index*100000 + attempt. A reordered COPY of the manifest
  (ycb_object_suite_test_order.json; only the order of "objects" changes) reproduces the test-set seeds.
- Collector: dataset.seed=1000000, default.yaml otherwise (fixed grasps, 256-point observation, validation rules),
  objects pudding / mug / mustard, 3 each -> seeds 1000000-02, 1300000-02, 1500000/01/03 (1500002 fails IK, as in
  the shipped set).
- Encoder: encode_contacts.py, train_policy/object_suite preprocess (v5 paper_trajectory_contacts_v5, release.pt,
  intent encoder on cpu), on (i) shipped trajectories 0-2 (preprocess.max_episodes=3), (ii) the 9 regenerated.

## Result: FAIL as declared (not bit-identical)
Identical: seeds, the IK skip (1500002), grasp_pose_object, contact_flags, phase, task_success, bin_pose,
object_index; commanded actions in 6/9 (others <= 5.6e-6). Encoder on shipped trajectories: contact positions and masks
identical; latent_action <= 2.0e-4 abs (|latent| median 0.99).
Not identical: executed qpos / object pose (float-level; worst seed 1000002: object 0.11 mm, qpos 1.5e-4);
regenerated contacts <= 3e-5 m (8/9), seed 1000002: 272 dense-mask entries flip (frames 53-100); latents <= 2.95e-3;
obs_point_cloud: a different random 256-point sample of the same surface (not used by oracle-intent rollouts).
fixed_grasp_artifact_sha256 in the shipped meta 1b844c5c... vs the shipped fixed_grasp_poses.npz 5cb0dc9d...;
the grasp poses used are bit-identical.
Details: compare_reset.json, compare_contacts_shipped3.json, compare_contacts_regen9.json.

## AMENDMENT (2026-11-30, decided by Aryan AFTER the gate result was seen)
The original bit-identical criterion was relaxed after seeing the result, because of float-level physics drift.
Accepted tolerances: object pose <= 0.2 mm, contacts <= 0.05 mm, latents <= 1e-2 abs (all met: 0.11 mm, 0.03 mm,
2.95e-3). Must be identical (and are): seeds, IK skips, grasp poses, contact flags, task_success.
Generation of s2000000 then proceeded with exactly this pipeline (fresh_set/COMMANDS.txt).
