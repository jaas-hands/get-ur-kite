# Fresh Objects-Placing episodes (seed 2,000,000)

100 new held-out placing episodes, the same objects and per-object counts as KITE's shipped test set
(pudding 17, bowl 17, potted meat can 17, mug 17, sugar box 16, mustard bottle 16), made with KITE's own generator
and encoder at KITE 1361595. They are for confirmations that must not reuse the shipped episodes 0-99.

| file | what |
|---|---|
| `100_franka_robotiq_object_suite_pick_place_high_level_fresh_s2000000.pt` | trajectories / object resets (the shipped `..._test_v2.pt` counterpart) |
| `object_suite_main_paper_contacts_v1_fresh_s2000000.pt` | contacts and oracle latents (the shipped `object_suite_main_paper_contacts_v1_test.pt` counterpart) |

SHA256:

    c61190c9ccf09c3fb6ea6ec1cae82d03044758646f1425d33f3429f4279a8356  100_franka_robotiq_object_suite_pick_place_high_level_fresh_s2000000.pt
    cb922f365f820a821708c5f75e10d349fc39d0fe156a3d5a2fdeda6830eb1de0  object_suite_main_paper_contacts_v1_fresh_s2000000.pt

`validate_contacts.py` checks the contacts file against the shipped one (same keys, shapes and dtypes; 100
episodes; episode_ends equal to the reset file's; all finite). The contacts file's `meta.source_pt_path` holds the
absolute path it was encoded from on the generating machine; rollouts do not use it (pass both files explicitly as
below).

S3: `s3://getkite-943436166711-us-east-1/data/getkite_data/kite_fresh_s2000000/` (the two files, `SHA256SUMS`,
`COMMANDS.txt`, the logs, and `gate/` with the reproduction gate). Put both files in KITE's
`experiment/data/high_level_policy/` next to the shipped test files; nothing shipped is replaced.

## How it was made

`COMMANDS.txt` has the exact commands. In short: `experiment/collect_object_suite.py` with the test set's settings
(`collect_object_suite/default.yaml`: fixed grasps, 256-point observation, the same validation) at
`dataset.seed=2000000`, one process per object, merged in the test set's object order by `merge_collect.py`; then
`experiment/encode_contacts.py` (train_policy/object_suite preprocess: v5 contacts, `checkpoints/decoder/release.pt`
intent encoder, CPU).

Object order matters: the seed of an attempt is `dataset.seed + object_index * 100000 + attempt`, and KITE's
shipped manifest (`assets/ycb_object_suite.json`) does not list the objects in the order the test set was collected
(pudding, bowl, potted meat can, mug, sugar box, mustard bottle; the test set's `meta.collection_object_ids`).
`ycb_object_suite_test_order.json` is that manifest with only the order of `objects` changed; it reproduces the test
set's seeds (1000000+, 1100000+, ...). Here the seeds are 2000000-2000016, 2100000-16, 2200000-16, 2300000-16,
2400000-15 and 2500000-2500021 (mustard: 6 attempts unreachable by the Franka IK, skipped by KITE's rule), with no
overlap with the test seeds (1.0-1.5e6) or the training seeds (`dataset.seed=0`, below 0.52e6).

## Reproduction gate

Before generating, seeds 1000000-02, 1300000-02 and 1500000/01/03 of the shipped test set were regenerated and
re-encoded with this pipeline (`gate/GATE_RECORD.md`, `GATE_COMMANDS.txt`, `gate_compare.py`). Seeds, the IK skip,
grasp poses, contact flags, phases and task success were identical; simulated states differed at float level (object
pose up to 0.11 mm), regenerated contacts by <= 0.03 mm (one episode flips 272 dense contact-mask entries), latents by
<= 3e-3, and the observation point cloud is a different random sample (not used by oracle-intent rollouts). The gate
was predeclared as bit-identical and so FAILED as declared; Aryan then accepted float-level tolerances (object pose
<= 0.2 mm, contacts <= 0.05 mm, latents <= 1e-2) AFTER seeing the result. This is recorded as an amendment in
`GATE_RECORD.md`. As a check, KITE and CF-3e s0 on the 9 regenerated episodes gave the same success on 36/36
(Barrett and Wuji) as on the shipped ones (`gate/REGEN9_CHECK.md`).

## Loading the set by index

Episode indices are 0-99 within the fresh set, as for the shipped set. KITE reads the two files from
`online_rollout.contact_source_pt` and `online_rollout.object_reset_source_pt`, so no code changes are needed:

- Janice's clone (cf3e-evaluation, unmodified): `scripts/demo_task.py` passes everything after `--` to KITE:

      python scripts/demo_task.py --hand barrett --indices 7 --record --trace --out OUT [--decoder cf3e --decoder-checkpoint best.pt] -- \
          online_rollout.device=cpu online_rollout.backend=raw env.backend=raw \
          online_rollout.contact_source_pt=/abs/path/object_suite_main_paper_contacts_v1_fresh_s2000000.pt \
          online_rollout.object_reset_source_pt=/abs/path/100_franka_robotiq_object_suite_pick_place_high_level_fresh_s2000000.pt

  (`--indices` must be 0-99, which the fresh set satisfies. `--object` without `--indices` still lists the shipped
  set's episodes; use `--indices` with the fresh set. The per-episode objects are in the table below.)
- This repo: `scripts/closed_loop_sim/run_episode.sh ROOT EP OUT [ckpt|kite] --hand H --contacts C.pt --reset R.pt`.

Episode -> object: 0-16 pudding box, 17-33 bowl, 34-50 potted meat can, 51-67 mug, 68-83 sugar box, 84-99 mustard
bottle (the same layout as the shipped set).
