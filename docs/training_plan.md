# Training plan: the LEAP head and the GETyourKITE decoder

Status on Nov 19, 2026. Spotlight talk Nov 28 – Dec 3, report Dec 4–11.

## What exists

| Piece | Where | State |
|---|---|---|
| LEAP hand family: 1,741 hands, hand-level splits, 2.4M KITE-recipe examples | `third_party/get-ur-kite-dataset` (submodule) | done, regenerates in ~3 min |
| KITE's frozen intent encoder ψ | `getkite.leap.intent.IntentEncoder` | done; reproduces KITE's stored latents to 4e-5 relative error |
| Batches: z, contacts, start/goal poses, joint features, joint frames, 32 hand tokens, graph | `getkite.leap.data.LeapSplit` | done; ~16k examples/s on the laptop GPU |
| Batched forward kinematics over the family | `getkite.leap.hands.HandBank` | done; reproduces the dataset's contacts to 5e-8 m |
| Floating, actuated LEAP MJCF in KITE's format, for any hand | `assets/leap/`, `scripts/make_leap_mjcf.py` | done; matches the FK to 1e-6 |
| KITE's decoder trunk (scene encoder, action decoder), 4 other hands' heads | `third_party/KITE/checkpoints/decoder/release.pt` | released |
| LEAP in KITE's robot model, data generator and trainer | `scripts/install_kite_leap.py`, `scripts/train_leap_head.py` | done (pilot); full B0 run next |
| LEAP in KITE's simulator, tasks, start poses | – | missing (section 1, step 8) |
| Trained interaction policy π | – | not released |

## Shared pieces (needed by both)

**M. Open-loop metrics** (`getkite/leap/metrics.py`), computed on any split:
- *contact error:* FK of the prediction at the contacts' template points vs. the target contacts
  (position in mm, normal angle in degrees). This is what the decoder is for.
- *success rate:* all contacts within a tolerance (start with 1 cm; the dataset's open question).
- *joint error* on the masked joints, and *drift* of the unmasked ones (should stay at q_init).
- reported per test split: `test_finger_subset`, `test_joint_count`, `test_geometry`, `test_combined`.

**S. LEAP in KITE's simulator** (for Oracle-Intent rollouts; not needed for open-loop results):
1. An `EmbodimentSpec` for `leap_right` (as `allegro_right` in `experiment/tabletop_sim/robot.py`),
   using `assets/leap/<hand>_floating.xml`, and a scene hook like `_build_floating_allegro_spec`.
   KITE stays unmodified: register it from `getkite` at import time (as `ScoringSession` patches the env).
2. Start poses per task, in the format of `allegro_right_keyboard_press_start_pose.pt`: put LEAP's
   palm where Allegro's is.
3. A rollout runtime that calls our decoder instead of KITE's head (the rollout script's
   low-level predict call), with q in KITE's layout: wrist as `virtual_joint_*` (x, y, z and
   intrinsic x-y-z Euler angles, `getkite.leap.mjcf.wrist_to_virtual`), then fingers in URDF order.
4. Contact settings (friction, collision model): start from Allegro's, then check grasps with
   the demo viewer and the scores.

Estimate: 2–3 days. Without it, everything below is evaluated open-loop only.

## 1. The LEAP head and the KITE baselines (owner: Simon)

KITE's release has no LEAP decoder. We train one with KITE's own training script, on KITE's
released trunk, and derive every baseline of the evaluation matrix from it:

| Baseline | What | Training |
|---|---|---|
| KITE / B0 | the LEAP head on the nominal hand; on a jammed joint, run unchanged with that joint clamped | once, cluster |
| B1 sliced | drop the rows of missing or locked joints (matched by joint name) | none |
| B2 rows reassigned | a missing finger's neighbours take over its rows (middle missing: ring ← middle; thumb keeps its own) | none |
| B3 head fine-tuned | B0's per-hand parameters fine-tuned on the test hand; error against minutes / examples | minutes per hand, laptop |
| B4 head retrained | B0's recipe from scratch on the test hand, a few hands only (upper bound) | one cluster job per hand |

### Go / no-go gates

Each gate either passes or tells us to switch to the Allegro hand. KITE ships Allegro's head, so the
Allegro fallback skips gates G1–G4 and starts at the baselines.

| Gate | Question | Status | If it fails |
|---|---|---|---|
| G1 | Does KITE load LEAP (URDF, surface template, 22 DoF)? | **passed** Nov 19 | – |
| G2 | Do KITE's data generator and training script run on LEAP, with the trunk frozen? | **passed** Nov 19 (pilot) | – |
| G3 | Is the LEAP head as good on LEAP as KITE's Allegro head is on Allegro (KITE's own test metrics)? | pilots: frozen trunk no (1.4× vs 8×), trunk trained promising (3.7×, still improving); cluster run Nov 20–21 | if the full trunk-trained run stays far off by Nov 22: Allegro |
| G4 | Does the head work on the team dataset's nominal hand as on KITE's own test data? | **failed** Nov 24 (5.2× vs 1.4×); B0-ds trained on dataset data instead | train B0 on the dataset's nominal-hand examples instead; no switch needed |
| G5 | Does LEAP grasp/press in KITE's simulator with Oracle intents? | Nov 25 | closed loop on Allegro; the open-loop matrix stays on LEAP |

**Decision date for the team: Nov 22** (G3, G4). G5 only affects the closed-loop part.

### What the pilot showed (Nov 19)

- **KITE already knows LEAP.** Its robot registry has `leaphand_right` (`dro/leaphand/leap_hand_right`)
  and ships LEAP's fitted collision primitives; only the URDF and meshes are missing from the release.
  They are DRO-Grasp's (MIT), the same source as KITE's Barrett, and `scripts/install_kite_leap.py`
  installs them (40 MB read from DRO-Grasp's 1 GB archive).
- **Same robot as the team dataset.** DRO's LEAP and the dataset's nominal hand have the same joints
  (names `0`–`15`, LEAP motor IDs), the same order, parents, axes and limits; origins agree to 0.1 mm
  (DRO rounds). Two differences: the thumb's base link is `thumb_temp_base` (dataset: `pip_4`), and
  DRO mounts the palm under the virtual wrist joints with a fixed offset
  (`xyz 0 0.038 0.098`, `rpy 0 −π/2 0`), so wrist poses convert with that transform.
- **Surface template:** built once (5 min). KITE's builder needs more than 14 GB of RAM for LEAP's
  meshes; our scripts run its closest-point query in chunks (identical result, 9.7 GB peak).
- **Training:** `scripts/train_leap_head.py` runs KITE's `train_kinematic_decoder.py` unchanged, except
  that the modules KITE shares across hands (ψ, `hand_proj`, `cls_unpacker`, `bottleneck_scene_encoder`,
  `action_decoder`, ...) are loaded from `release.pt` and frozen. Trainable: 141,834 parameters (joint
  table, joint and pose projections and heads, action queries, action-token norm), the same as each
  released head. After training, all 331 shared tensors are bit-identical to the release; the checkpoint
  has KITE's format, so KITE's visualisers and rollout scripts load it.
- **Pilot numbers** (20k examples, 3 epochs, laptop, 2 min 47 s in total): train loss 21.2 → 0.74,
  KITE's test action MSE 0.41 → 0.081. Not converged; it shows the pipeline works.
- **Laptop pilots, 100k examples, 12 epochs** (Nov 19). Metric: KITE's `contact_point_mse` on its own
  test set (1,000 examples; mean squared contact position error per coordinate), with the start pose as
  the "no movement" floor. KITE's `action_mse_valid` is not usable as a yardstick: it does not wrap the
  wrist's Euler angles, and even the released Allegro head scores worse than no movement on it.

  | Run | contact_point_mse | vs. no movement | Dataset nominal hand: contact / success |
  |---|---|---|---|
  | Allegro, released head (reference) | 8.0e-6 (RMS 4.9 mm) | 8× better than 6.3e-5 | – |
  | LEAP, trunk frozen, random init | 9.4e-5 | 1.1× | – |
  | LEAP, trunk frozen, Allegro init | 7.1e-5 | 1.4× | 14.7 mm / 6 % (no movement 14.5 mm / 8 %) |
  | LEAP, **trunk trained, ψ frozen**, Allegro init | **2.7e-5** (RMS 9.0 mm) | **3.7×** (floor 1.01e-4) | 12.2 mm / 17 % |

  With the trunk frozen the LEAP head barely learns (train loss flat from epoch 4). Training the trunk
  too, with ψ frozen so z stays KITE's, works and was still improving at the end. **So B0 trains the
  trunk** (`GETKITE_B0_UNFREEZE=trunk`), like Anushka's decoder (trunk fine-tuned at 0.1× lr); this
  changes the trunk for KITE's other hands, which does not matter for a LEAP-only baseline. The
  frozen-trunk head stays as an ablation. For comparison, the GET decoder reaches ~7.6 mm / 48 %.
- **KITE's contact regions were wrong for LEAP** (fixed in our wrapper). KITE labels regions by matching
  Shadow/Wuji-style names; for LEAP only the thumb matched, so 51 % of contacts fell on the thumb and
  index, middle and ring got ~26 % together (Allegro: everything is "palm"). `scripts/train_leap_head.py`
  now gives LEAP five regions, sampled uniformly (20 % each), the team dataset's recipe. The pilots above
  ran before this fix.
- **Hand tokens:** on the dataset's nominal hand the head needs KITE's own template points (12.2 mm);
  the dataset's points make it worse than no movement (15.4 mm). For B1/B2 the tokens of a variant hand
  should be KITE's template moved by the variant's FK (its links are kept), not the dataset's template.
- **Laptop runs, Nov 24** (cluster down; 300k examples, 60 epochs, corrected regions):
  - `b0-trunk` (trunk trained, ψ frozen, Allegro init): KITE's LEAP test set `contact_point_mse`
    2.25e-5 against a no-movement floor of 1.17e-4, **5.2× better** (Allegro's released head: 8× on its
    own test set). Flat over the last 15 epochs; 2.7 h, 9.1 GB RAM.
  - **G4 fails:** the same head on the team dataset's nominal hand is only **1.4×** better than no movement
    (11.4 mm / 25 % success against 14.5 mm / 8 %). The adapter is not the cause: run on KITE's own test
    examples, our inference path gives 2.35e-5 (trainer: 2.25e-5). So KITE's and the dataset's LEAP data
    differ in ways that matter (contacts on DRO's visual meshes vs. Menagerie's collision geometry, ~3 mm;
    KITE's contact/start-pose sampler vs. the dataset's).
  - Per the plan, **B0-ds**: the head continued on 300k nominal-hand examples generated with the dataset's
    own code (`scripts/train_kite_head_dataset.py`, KITE's loss and normal noise). B0-ds is the B0 for the
    matrix; B1, B2 and B3 start from it, so all baselines and GET use the same data recipe.
  - New tools: `getkite.kite_baselines` (clamped, B1, B2; KITE-style hand tokens for any variant from
    KITE's template + the dataset's link deformations, identical to KITE's for the nominal hand),
    `scripts/eval_kite_baselines.py` (matrix over the test splits), `scripts/finetune_kite_head.py` (B3),
    `scripts/kite_test_floor.py`.
- **B0-ds result (Nov 24).** Supervising only KITE's masked joints let the other joints drift (0.016 rad):
  loss fell while the contact error rose (`b0-ds-masked`). Supervising all joints (the label keeps the
  others at their start value) fixed it. 10 epochs on 300k dataset examples of the nominal hand, 27 min:

  | Head, on 1,000 of the dataset's nominal-hand examples | Contact | Success | Normal |
  |---|---|---|---|
  | no movement | 14.47 mm | 7.6 % | 9.1° |
  | b0-frozen (KITE's data, trunk frozen) | 14.39 mm | 5.8 % | 8.8° |
  | b0-trunk (KITE's data, trunk trained) | 11.44 mm | 25.3 % | 5.9° |
  | b0-ds-masked (dataset data, KITE's mask) | 10.07 mm | 25.2 % | 5.9° |
  | **B0-ds** (dataset data, all joints) | **7.36 mm** | **49.3 %** | **4.9°** |

  B0-ds is the B0 of the matrix: on the nominal hand as good as the GET decoder on the test splits.
- **Zero-shot baselines from B0-ds** (`b0-ds.baselines.json`, all hands, 200 examples each; contact / success):

  | Split | No movement | Clamped | B1 sliced | B2 reassigned | GET (Anushka, docs/decoder.md) |
  |---|---|---|---|---|---|
  | test_finger_subset (36) | 14.74 / 7.3 % | n/a | 13.50 / 11.8 % | 13.63 / 11.1 % | 7.54 / 49.7 % |
  | test_joint_count (378) | 14.29 / 7.6 % | 12.84 / 16.1 % (189 hands) | 13.52 / 13.5 % | 13.51 / 13.5 % | 7.48 / 50.6 % |
  | test_geometry (40) | 14.22 / 7.6 % | 13.30 / 12.6 % (12 hands) | 13.82 / 11.6 % | 13.99 / 10.9 % | 7.53 / 50.0 % |
  | test_combined (216) | 14.74 / 6.9 % | n/a | 13.56 / 13.1 % | 13.85 / 11.5 % | 7.67 / 48.4 % |

  KITE's head does not transfer: 7.4 mm / 49 % on the nominal hand, 13–14 mm / 11–16 % on every variant.
  Geometry alone breaks it: the full hand with link scales 0.8–1.2 (g1–g6) gets 11.9–16.0 mm against
  7.5 mm at g0. B2 is no better than B1. The GET numbers come from Anushka's runs (same splits, her
  evaluation, not yet run through `eval_kite_baselines.py`): the comparison is preliminary until both are
  scored by the same script on the same examples.
- **B3** (fine-tuning per test hand, `b3/`, lr 1e-4): the best point comes after ~15 s (e.g. 13.9 → 11.4 mm
  on the middle-finger-removed hand), then it overfits (18–25 mm after 5 min). Best values 9.8–12.7 mm with
  1,000 examples, all far from GET's zero-shot ~7.5 mm. With lr 1e-5 (`b3_lr1e-5/`) the curves are stable,
  best after ~2 min, then slightly worse at 5 min; the best values are the same (9.75–12.6 mm, e.g.
  13.9 → 11.4 mm on the middle-finger-removed hand). So head-only fine-tuning with 1,000 examples of a
  test hand stays ~4 mm behind the GET decoder's zero-shot result.
  Picking the best point on the held-out examples flatters B3; a fair version needs a separate
  validation set.
- **Cluster results (Nov 26, `slurm/submit_kite_baselines.sh`; copied to `outputs/leap_head/cluster/`).**
  - **Template caveat.** KITE's LEAP surface template is seeded, but its random draws differ between
    machines (laptop md5 `f3bf89f7…`, cluster `6bc79cf1…`), and a head only works with the template it was
    trained with: the cluster's B0-ds scores 6.9 mm with the cluster's template, 11.0 mm with the
    laptop's; the laptop's b0-trunk 11.2 mm with its own, 18.4 mm with the cluster's. All numbers below
    use the cluster's template (kept in `outputs/leap_head/cluster/template/`; select it with
    `GETKITE_KITE_TEMPLATE`). The GET decoder does not use KITE's template.
  - **B0-ds, 1M examples, 20 epochs** (3.2 h on an A6000; started from the laptop's b0-trunk, i.e. from
    18.4 mm because of the template): **6.94 mm / 55.7 %** on the nominal hand (laptop, 300k: 7.36 / 49.3 %).
  - **Zero-shot baselines** (all 2,000 examples per hand; contact / success):

    | Split | No movement | Clamped | B1 sliced | B2 reassigned | GET (Anushka) |
    |---|---|---|---|---|---|
    | test_finger_subset (36) | 14.74 / 7.0 % | n/a | 17.11 / 4.4 % | 17.17 / 4.1 % | 7.54 / 49.7 % |
    | test_joint_count (378) | 14.27 / 7.8 % | 9.97 / 27.1 % (189 hands) | 11.24 / 22.3 % | 11.25 / 22.2 % | 7.48 / 50.6 % |
    | test_geometry (40) | 14.17 / 8.1 % | 11.00 / 21.0 % (12 hands) | 11.34 / 21.8 % | 11.84 / 19.8 % | 7.53 / 50.0 % |
    | test_combined (216) | 14.72 / 7.1 % | n/a | 17.11 / 5.3 % | 16.97 / 5.2 % | 7.67 / 48.4 % |

    The stronger B0-ds is better on variants that keep all fingers (11.3 mm against 13.5 on the laptop)
    and worse than no movement when a finger is removed. B2 is again no better than B1.
  - **B3** (fair protocol: training examples generated for the hand, checkpoint chosen on 500 separate
    validation examples, scored on the hand's 2,000 official test examples; lr 1e-5, 40 min; 3 hands per
    split). Test error at the selected checkpoint, range over the split's hands:

    | Training examples | finger_subset | joint_count | geometry | combined |
    |---|---|---|---|---|
    | 0 | 16.7–17.2 mm | 9.5–15.7 | 10.4–13.3 | 16.5–19.1 |
    | 1k | 13.6–14.0 | 9.0–13.1 | 9.4–11.3 | 13.6–14.4 |
    | 4k | 13.0–13.3 | 8.9–12.6 | 8.9–10.9 | 13.1–13.5 |
    | 16k | 12.6–12.8 | 8.5–12.0 | 8.5–10.4 | 12.5–13.0 |

    The validation-selected point is almost always the test optimum. With 1k examples the head overfits
    (22–27 mm after 40 min); 16k examples are stable. B3 stays 1–5 mm behind GET's zero-shot result.
  - **B4** (B0-ds's B1 head retrained on 200k examples of the hand, trunk too, 20 epochs, 30–40 min;
    official test examples): finger_subset I4-M0-R4-T4_g0 7.41 mm / 49.6 %, joint_count I3-M0-R0-T2_g0
    6.56 / 65.5 %, geometry I0-M2-R0-T2_g7 6.44 / 66.4 %, combined I0-M0-R2-T2_g1 6.73 / 64.0 %. With
    200k examples of its own hand, KITE's head matches or beats GET's zero-shot result.
  - Still open: score the GET decoder with `scripts/eval_kite_baselines.py`'s metrics on the same examples.
  - **Superseded (Nov 29; results below, Nov 30): rerun on `kite_code`.** These numbers use the dataset at `83d9516` (old `splits.json`,
    8 validation topologies) and the `kite` regime. The team's decoder (CF-3e) is trained and scored on the
    `kite_code` regime (KITE's released joint sampler, no repeated contact points) with the current splits (15
    validation topologies, Nov 18). Only 4 of the 40 `test_geometry` hands above are in the current split
    (as are B3's `I0-M2-R0-T2_g7`, `I2-M4-R3-T2_g7`, `I4-M4-R0-T2_g10` and B4's `I0-M2-R0-T2_g7`); the other
    three test splits have the same hands, but other records. The chain below reruns everything on `kite_code`.
- **Results on `kite_code` (Nov 30, cluster; copied to `outputs/leap_head/cluster_kite_code/`, JSON and logs only).**
  These replace the Nov 26 numbers. Same recipe and same starting checkpoint, cluster template; dataset at `6c6fc1b`,
  test files generated with `--gen-testdata` (identical on cluster and laptop: 670 of 670 SHA256 in
  `leap_data_manifest.json`).
  - **B0-ds, 1M examples, 20 epochs** (238 min on the cluster): **6.63 mm / 58.7 %** on the nominal hand's validation
    examples (best epoch 18); G4 on the nominal hand's official `kite_code` train examples 6.92 mm (no movement 15.02).
  - **Zero-shot baselines** (all 2,000 examples per hand; contact / success):

    | Split | No movement | Clamped | B1 sliced | B2 reassigned |
    |---|---|---|---|---|
    | test_finger_subset (36) | 14.78 / 7.1 % | n/a | 16.68 / 4.7 % | 16.76 / 4.4 % |
    | test_joint_count (378) | 14.41 / 7.6 % | 10.17 / 26.1 % (189 hands) | 11.28 / 22.2 % | 11.29 / 22.2 % |
    | test_geometry (40) | 14.52 / 7.8 % | 10.63 / 22.9 % (12 hands) | 11.82 / 20.2 % | 12.64 / 17.3 % |
    | test_combined (216) | 14.78 / 7.0 % | n/a | 16.72 / 5.5 % | 16.65 / 5.3 % |

    Within 0.5 mm of the Nov 26 numbers: the regime hardly matters for the baselines. KITE's head still does
    worse than not moving once a finger is removed, and lands around 11 mm on variants that keep all fingers.
  - **B4** (200k examples of the hand, 20 epochs; official test examples): finger_subset I4-M0-R4-T4_g0
    **7.21 mm / 53.6 %**, joint_count I3-M0-R0-T2_g0 **6.55 / 64.8 %**, geometry I0-M2-R2-T0_g7 (new hand)
    **6.51 / 66.3 %**, combined I0-M0-R2-T2_g1 **6.72 / 63.4 %**.
  - **B3** (1k / 4k / 16k examples of the hand, checkpoint chosen on 500 separate validation examples, official
    test examples; all 36 runs, 3 hands per split). Test error, range over the split's hands; 0 = B1 zero-shot on
    the same hands:

    | Training examples | finger_subset | joint_count | geometry | combined |
    |---|---|---|---|---|
    | 0 | 15.9–16.3 mm | 9.4–15.1 | 11.7–13.1 | 16.6–18.0 |
    | 1k | 13.4–13.8 | 8.9–13.0 | 10.7–11.3 | 13.6–14.0 |
    | 4k | 12.9–13.1 | 8.7–12.3 | 10.3–10.8 | 12.8–13.4 |
    | 16k | 12.3–12.6 | 8.4–11.7 | 9.8–10.2 | 12.2–12.9 |

    Within a few tenths of the Nov 26 B3. More data helps little (1–1.5 mm from 1k to 16k); with 16k examples and
    40 min B3 stays 3–6 mm behind B4 (200k examples). On the mildest hand, I3-M3-R2-T2_g0, B3 reaches 8.41 mm, still
    behind clamping with no training at all (7.58): B3 starts from the B1 head, not the clamped one. The
    validation-selected point tracks the test error (e.g. 12.19 vs 12.17 mm).
  - **The template effect also changes zero-shot transfer.** The same chain on the laptop (its own template;
    `slurm/run_kite_baselines_local.sh`, `outputs/leap_head/local_kite_code/`) gives B0-ds 6.60 mm / 59.5 %, but B1
    13.87 / 14.19 / 14.58 / 14.30 mm on the four splits: about 3 mm *better* than the cluster's with a finger
    removed, about 3 mm *worse* on joint_count and geometry. B3 inherits the starting point (laptop finger_subset at
    16k: 10.4–10.9 mm). Trained per hand, the machines agree: B4 within 0.1 mm (7.14 / 6.51 / 6.52 / 6.76), G4 6.86.
    Zero-shot transfer of a KITE head is fragile, down to its surface template; **the report uses the cluster's
    numbers throughout** and states this.
  - **CF-3e (the delivered GET decoder, seed 0) on the same test files** (Dec 1, laptop; team `main` @ `0c43467`,
    `scripts/decoder/predict_j1.py` from the stored start poses, checkpoint SHA256 verified; predictions in
    `outputs/cf3e_s0_kite_code/`): finger_subset **8.60 mm / 36.7 %**, joint_count **8.41 / 38.6 %**, geometry
    **8.33 / 39.8 %**, combined **8.54 / 37.1 %**; val 8.62 / 35.7 % (the team's benchmark: 8.61). Scored with our
    `contact_metrics` the predictions give the same numbers (at most 0.002 mm per hand; no movement identical), so
    the columns are comparable. The checkpoint stores KITE paths of Anushka's machine; a wrapper maps them to
    `$KITE_ROOT` without touching the checkpoint. Per hand on the 12 B3 hands, CF-3e zero-shot beats B3 at 16k on 11
    and ties on I3-M3-R2-T2_g0 (8.40 vs 8.41); B4 beats CF-3e by 1.1–3.5 mm on its 4 hands (worst: combined
    I0-M0-R2-T2_g1, 10.23 vs 6.72). CF-3e is multi-family (48 LEAP hands in training); the earlier LEAP-only GET
    reached ~7.5 mm. Seeds 1 / 2 (same procedure, `outputs/cf3e_s{1,2}_kite_code/`; judged separately, not averaged):
    finger_subset 8.64 / 8.42, joint_count 8.47 / 8.26, geometry 8.39 / 8.19, combined 8.58 / 8.38 mm; val 8.70 / 8.48.
    All three seeds lie within 0.2 mm, and our metric again agrees with CF-3e's own.
- **Scale:** KITE's budget is 1M examples per hand; its buffer is ~18 GB in RAM (369 MB per 20k), so the
  full run is a cluster job. Generation runs at ~380 examples/s (1M ≈ 45 min).

### Amendment 2026-12-11 16:55 EST: B3 on 200k examples (Simon decided; no B3-200k result exists)

Reason: at 16k examples B3 is 1–5 mm behind GETyourKITE and B4 (200k examples, trunk retrained) is ahead of it, so the
report cannot yet say whether the gap is the data (16k vs 200k) or the trunk (frozen vs retrained). The B3 curves at 16k
are flat after 20 min with validation equal to test, which suggests the trunk; B3-200k tests it directly.

- **B3-200k** = B3's recipe unchanged (`scripts/finetune_kite_head.py`: B0-ds's B1 head, per-hand parameters only, KITE's
  SHARED modules frozen, AdamW lr 1e-5, batch 128, evaluated at 0 s ... 40 min of training, checkpoint chosen on 500
  validation examples, test = the hand's 2,000 official test examples), with `--train 200000 --data $DATA/b4`: the
  training examples are exactly B4's (b4/train/<hand>.npz, 200,000 each), validation = b4/val (500 each).
- Hands: the 12 B4 hands (`b4_hands.txt`, 3 per test split). Shadow: B3-Shadow on N = 190,000, the whole B4-Shadow training
  part (`docs/shadow_offline_plan.md`, amendment of the same time).
- Only change to the code: the training tensors are built in chunks into preallocated tensors
  (`finetune_kite_head.chunked`; identical values, checked on random tensors), because at 200k the hand-surface tensors are
  ~20 GB and the one-call build needed about twice that.
- Cluster: `slurm/kite_baselines.sbatch b3big` (array 0-11), A6000, from a snapshot of the pushed commit; outputs in
  `$OUT/b3_200k/<hand>_200000.json`. One run per hand, no seeds beyond B3's (B3 used one).
- Reported descriptively next to B3-16k and B4, per hand and as the per-split mean of 3 hands (as Fig. 2). Nothing is
  selected on the test examples.
- Launch (2026-12-11 17:10 EST, record of facts): snapshot `~/GRILL/evals-snap/bee62f4` (commit bee62f4), KITE at
  1361595, dataset at 6c6fc1b (`get-ur-kite/third_party`, as the B3 jobs of Nov 30); `-p fang,gpu`, A6000. LEAP array job
  846133 (12 tasks), Shadow job 846135. SHA256: finetune_kite_head.py e0f3ddeb…, kite_shadow.py 81fb697f…,
  kite_baselines.sbatch 0037442b…, shadow_kite.sbatch 41ce86f4…, b4_hands.txt 12cf64d4…, B0-ds best.pt 1782e3c0…,
  Shadow 3b-1 last.pt c1bdbe63… (as recorded Dec 2), Shadow training records 9dd41ca7… (as recorded Dec 2).
- 2026-12-11 17:53 EST (record of facts): 846133 / 846135 cancelled before starting (estimated start Dec 13: the free
  A6000s sit on nodes with one idle CPU) and resubmitted unchanged from the same snapshot with `-c 1 --mem=48G`: LEAP
  847105 (12 tasks), Shadow 847106. Training runs on the GPU; the step counts per 40 min are compared with B3-16k's
  (Nov 30, `-c 8`) before the numbers are read as a like-for-like comparison.
- 2026-12-11 19:00 EST (record of facts): tasks 7 and 8 (I2-M3-R2-T3_g7, I4-M3-R2-T3_g10) were preempted by Slurm on
  portal-compute-01 at 18:53, after the 600 s checkpoint; no result was written and Slurm did not requeue them. Both were
  resubmitted unchanged from the same snapshot, with `--requeue` added: array job 847986 (tasks 7, 8). They train from
  the start again; the 40 min training and selection are unchanged.
- Readout (2026-12-11 19:50 EST, descriptive; all 13 runs finished, results in `b3_200k/<hand>_200000.json` and Shadow
  `stage2/kite_b3_190000.json`). Contact error on the 2000 test examples, mean of the 3 hands per split:

  | Split | B3, 16k | B3, 200k | B4 (trunk too, 200k) | GETyourKITE (B-new + tail, 3 seeds) |
  |---|---|---|---|---|
  | Finger subset | 12.52 | 12.04 | 7.28 | 8.32 |
  | Joint count | 10.04 | 9.59 | 6.96 | 7.96 |
  | Geometry | 9.98 | 9.47 | 7.08 | 8.07 |
  | Combined | 12.59 | 12.10 | 6.98 | 9.12 |
  | All 12 hands | 11.28 | 10.80 | 7.08 | 8.37 |

  B3-200k is lower than B3-16k on all 12 hands, by 0.38 to 0.54 mm; it is above GETyourKITE on 11 of 12 (corrected 2026-12-11 22:10: I3-M3-R2-T2_g0 is 8.03 vs. 8.06 mm; first written as "all 12") and above B4 on all
  12. Correct-contact success (all 12): 0.20 (16k), 0.22 (200k). Shadow, stage-2 records (x1): B3-16k 13.56 mm, B3-190k
  12.71 mm (success 0.257), B4-Shadow 4.81 mm, GETyourKITE 8.18 mm (mean of 3 seeds); stage-1 records: B3-190k 12.32 mm.
  Step counts at 2400 s: 106,930 to 130,033 for B3-200k (1 CPU) vs. 87,427 to 119,179 for B3-16k (8 CPUs, Nov 30), so
  the 1-CPU runs were not slower. Selection: every B3-200k run (and B3-190k on Shadow) selected its last checkpoint
  (2400 s), and validation error was still falling there; B3-16k selected 1200 s on 11 of 12 hands (600 s on one). So
  B3-200k is limited by the 40 min budget rather than by the data, and these numbers are what that budget gives, not a
  converged value. Result SHA256 (first 8 hex): Shadow stage-2 34c5e9c4; LEAP files listed in the commit message.
- Amendment 2026-12-11 20:34 EST (Simon decided, after the readout above; pushed as ceeef52 before launch; the code comments say 19:58, when it was drafted): **B3-200k with a 60 min budget.** Reason: every
  40 min run selected its last checkpoint, so 40 min may understate what fine-tuning alone reaches, and the report's claim
  (fine-tuning the per-hand parameters on 200k examples stays above GETyourKITE) should not rest on a budget that cut the
  runs short. Recipe unchanged except `--minutes 60` and one added checkpoint at 3600 s (`CHECKPOINTS_S` in
  `finetune_kite_head.py` and `kite_shadow.py`; runs with `--minutes 40` stop at 2400 s as before). Same 12 hands, same
  data, seed, lr, batch, validation and test examples; Shadow as `b3big` with N = 190,000. New runs from the start (not
  resumed), own output folders: LEAP `b3_200k_60min/`, Shadow `b3_60min/` and the added stage-2 row
  `kite_b3_190000_60min` (`slurm/kite_baselines.sbatch b3big60`, `slurm/shadow_kite.sbatch b3big60`). Declared now:
  the 60 min results replace the 40 min B3-200k values in the report figures (Fig. 1, 2, 5) whatever they show; the 40 min
  results stay recorded above and are reported next to them. If the 60 min runs again select their last checkpoint, that is
  reported as such (still budget-limited), with no further extension decided here.
- Launch (2026-12-11 20:35 EST, record of facts): snapshot `~/GRILL/evals-snap/ceeef52`, KITE 1361595, dataset 6c6fc1b,
  `-p fang,gpu`, A6000, `-c 1 --mem=48G`, LEAP with `--requeue`. LEAP array job 851005 (12 tasks), Shadow job 851006.
  SHA256: finetune_kite_head.py 4779240f…, kite_shadow.py b124d1e9…, kite_baselines.sbatch 982c4c1b…, shadow_kite.sbatch
  fa9b9597…, b4_hands.txt 12cf64d4…, B0-ds best.pt 1782e3c0…, Shadow 3b-1 last.pt c1bdbe63… (all inputs as for 40 min).
- Amendment 2026-12-11 20:42 EST (Simon decided; no 60 min result exists yet, 0 files in `b3_200k_60min/` and `b3_60min/`):
  **which budget goes into the figures.** Replaces "the 60 min results replace the 40 min B3-200k values ... whatever they
  show" above. Rule, applied per setting (LEAP as a whole: all 12 hands; Shadow) once all runs are in:
  - If the 60 min runs still select their last checkpoint (3600 s) — for LEAP: on more than half of the 12 hands — they
    are not converged either, and the figures keep the 40 min values, so every B3 run in the figures (1k, 4k, 16k, 200k)
    has the same 40 min budget. The 60 min values are reported in the text as a check of how much more time gives.
  - Otherwise (selected before 3600 s, i.e. validation error stopped improving within 60 min) the figures use the 60 min
    values, labelled as a 60 min budget, with the 40 min values reported next to them.
  Reason: a figure with one shared budget is simpler to state; a longer budget is worth showing only if it reaches the
  point where more time stops helping.
- Readout 2026-12-11 22:59 EST (descriptive; all 12 LEAP runs and Shadow finished, results in `b3_200k_60min/` and
  `stage2/kite_b3_190000_60min.json`): every run again selected its last checkpoint (3600 s): 12 of 12 LEAP hands, and
  Shadow. By the rule above the figures keep the 40 min values. Contact error, mean of 3 hands per split, 40 min → 60 min:
  finger subset 12.04 → 11.92, joint count 9.59 → 9.51, geometry 9.47 → 9.39, combined 12.10 → 12.00; all 12 hands 10.80
  → 10.70 (per hand 0.03 to 0.16 mm lower). Above GETyourKITE on 11 of 12 hands at 60 min as at 40 min (I3-M3-R2-T2_g0:
  7.99 vs. 8.06 mm). Shadow B3-190k: stage-2 x1 12.00 mm (success 0.279; 40 min: 12.71), stage-1 11.5 mm; validation
  12.52 mm at 2400 s, 11.99 mm at 3600 s. Steps at 3600 s: 145,000 to 195,000 (preempted tasks restarted; GPUs differ).
  Fine-tuning alone is still improving at 60 min, by about 0.1 mm per extra 20 min on LEAP and 0.5 mm on Shadow.

### Steps

1. **Reference numbers for G3** (*done Nov 19*, table above; laptop, ~1 h). Score KITE's released Allegro head on KITE's own
   Allegro test set (1,000 examples, same generator) with the metrics the training script logs
   (`test/<hand>/*`: action MSE on the masked joints, contact errors). That is the bar the LEAP head
   should reach on LEAP.
2. **Full B0 run** (cluster). KITE's settings unchanged: 1M train / 1,000 test examples, batch 128,
   AdamW 1e-4, cosine schedule with 2,000 warm-up steps, EMA, bf16, compiled heads, `full_mix` loss.
   The trunk was trained for 550 epochs; a head on a frozen trunk needs far fewer. Plan for up to
   100 epochs, keep the best test checkpoint, stop when the test metric is flat for 10 epochs.
   Three jobs, in parallel (commands in `slurm/leap_head.sbatch`), all starting the per-hand weights
   from Allegro's (same shapes; faster in the pilots) and with the corrected LEAP regions:
   - `b0-trunk`: trunk trained, ψ frozen; **the B0 we use**;
   - `b0-frozen`: trunk frozen (ablation; how much of KITE's per-hand claim holds for a new hand);
   - `b0-trunk-200k`: 200k examples, to see whether KITE's 1M budget is needed (sets B3/B4's budget).
3. **Adapter to the team dataset** (*done Nov 19*: `getkite.kite_head.KiteHead`, `scripts/eval_kite_head.py`,
   `tests/test_kite_head.py`): loads a KITE checkpoint with KITE's own loader and runs one head on
   `LeapSplit` batches. Joints map 1:1 by name. Wrist poses go through DRO's palm offset and KITE's Euler
   convention (intrinsic x-y-z); checked against KITE's robot model over all 17 links (0.11 mm, 0.06°).
   ψ is the same frozen encoder on both sides. **Open point: hand points and contact surfaces.** The
   two LEAP templates differ: KITE's comes from DRO's visual meshes, the dataset's from Menagerie's
   collision geometry; per link they are 2.5–3 mm apart on average and 7–10 mm at worst (palm 22 mm).
   This matters twice: KITE's head sees *its* 32 hand points, and dataset contacts lie on the
   collision surface, ~3 mm from the surface the head was trained on, against a 10 mm success
   tolerance. `--dataset-tokens` feeds the dataset's hand points instead; G4 measures both.
4. **G4** (laptop): open-loop contact error and success (10 mm, 15°, as `docs/decoder.md`) of B0 on the
   dataset's nominal-hand validation examples, against B0 on KITE's own test set. A large gap means the
   two contact recipes differ; then also train B0 on the dataset's nominal-hand examples (same script,
   data from the adapter) and use whichever matches the GET decoder's training data.
5. **B1 and B2** (laptop, no training): in KITE's per-joint mode the only joint-specific weights are the
   16 rows of `joint_identity_embed` (16 × 256) and the per-dimension normalizers; `qref_joint_proj`
   (1 → 256) and `head_joints` (256 → 1) are shared by all joints of a hand. So B1 builds a head with
   `action_dim = 6 + k` for a hand with `k` movable joints and copies those rows by joint name; B2
   permutes the rows of whole fingers first. "KITE clamped" keeps all 16 tokens and holds the locked
   joints at their value. Run on every matrix row through the adapter.
6. **B3** (laptop): fine-tune B0's per-hand parameters on each test hand with the dataset's examples of
   that hand (1k / 4k / 16k examples); log error against wall-clock minutes. A few hands per scenario.
7. **B4** (cluster): step 2's recipe from scratch on 4 test hands (one per scenario 1–4), 200k examples
   each (or what `B0-200k` says is enough).
8. **LEAP in KITE's simulator (G5, for closed loop)**:
   - Simulation model in KITE's frames (*done Nov 19*): `python scripts/make_leap_mjcf.py I4-M4-R4-T4_g0
     --kite-frame` writes the floating, actuated MJCF with the palm below the virtual chain by DRO's
     offset, so its qpos is KITE's LEAP configuration; `tests/test_kite_head.py` checks all LEAP bodies
     against KITE's robot model. Collision geometry is Menagerie's (MuJoCo-tuned), as in the dataset.
   - KITE's scene code has Allegro-only contact settings (`env.allegro_*`: fingertip pads, friction,
     solref; `experiment/tabletop_sim/factory.py`); LEAP needs its own equivalents, starting from Allegro's.
   - Register an `EmbodimentSpec` for `leaphand_right` from `getkite` at import time (as Allegro's in
     `experiment/tabletop_sim/robot.py`); KITE stays unmodified.
   - Start poses for Keyboard Pressing: LEAP's palm where Allegro's is.
   - Run Oracle-Intent Keyboard Pressing with B0, scored and watched with `scripts/demo_task.py`.
     Pass: LEAP presses chords at a rate comparable to Allegro's 15/20.

### Cluster chain (Nov 24)

`bash slurm/submit_kite_baselines.sh` submits the remaining baseline work as dependent jobs
(`slurm/kite_baselines.sbatch`, partition `fang`); results go to `$GETKITE_RUNS/leap_head/cluster/`:
- `gen` (CPU): with the dataset's code, 1M nominal-hand examples, 16k + 500 val for each of 12 B3 hands
  (3 per test split), 200k + 500 val for each of 4 B4 hands (`scripts/gen_kite_head_data.py`).
- `b0ds`: B0-ds at 1M examples, 20 epochs, from the laptop's b0-trunk (`outputs/leap_head/local/b0-trunk-init`,
  copied to `$GETKITE_RUNS/leap_head/init/b0-trunk/`), then G4.
- `matrix`: clamped / B1 / B2 on every test hand with all 2,000 examples per hand.
- `b3`: the fair B3: 1k / 4k / 16k training examples of the hand, checkpoint chosen on separate
  validation examples, scored on the hand's official test examples; lr 1e-5, up to 40 min.
- `b4`: B0-ds's B1 head retrained on 200k examples of the hand (trunk too, 20 epochs), the upper bound.
- optional `--with-kite-1m`: b0-trunk on KITE's own data at KITE's 1M budget (G3 at full scale).

**Rerun on `kite_code` (Nov 29).** The data regime is now `GETKITE_LEAP_REGIME` (default `kite_code`, also the
default of `getkite.leap`; `kite` gives the old behaviour). Non-`kite` runs use their own folders,
`$GETKITE_DATA/leap_head_kite_code/` and `$GETKITE_RUNS/leap_head/cluster_kite_code/`, so the Nov 26 results stay.
Two new stages run first:
- `check` (`scripts/check_leap_data.py`): `splits.json` must equal what the dataset code gives now, and every test hand
  must have its hand folder and one `examples/kite_code/<split>/<hand>.npz` with 2,000 records (36 / 378 / 40 / 216
  hands). It writes `leap_data_manifest.json` (SHA256 per test file) to the run folder, to compare with the copy CF-3e
  was scored on. Any failure stops the chain.
- `testdata` (only with `--gen-testdata`): generates the `kite_code` test examples with the dataset's own command
  (`kite_data.generate --regime kite_code`, as its `scripts/slurm/gen_kite_code.sbatch`), after rewriting
  `splits.json` from the current split code. Prefer the team's files (set `GETKITE_LEAP_DATA` to a `data/` folder with
  `hands/`, `splits.json` and `examples/kite_code/`): generation can differ between machines, as KITE's template did.

G4 scores B0-ds on the nominal hand's official *train* examples, so `testdata` also builds the `train` split (Anushka's
command builds only val and test); a failed G4 no longer fails `b0ds` (on Nov 30 it cancelled the later stages).
Rerunning a stage resumes: `b0ds` and `b4` continue from `resume.pt` (or skip a run whose `history.json` is complete),
`b3` skips finished runs. `slurm/run_kite_baselines_local.sh` runs the same chain stage by stage on one machine
(`--stop`, `--status`; rerun to resume).

The dataset submodule is at `6c6fc1b` (team `main`), which has the `kite_code` regime. On the cluster:
`git pull && git submodule update`, then `bash slurm/submit_kite_baselines.sh --check-only`; when `check` passes,
`bash slurm/submit_kite_baselines.sh` (or with `--gen-testdata` instead of copying the team's test files).

### Cluster request

| Job | GPU | CPU / RAM | Time | Disk |
|---|---|---|---|---|
| B0, B0-allegro-init (each) | 1 × A100 / L40S / A6000 class (≥ 24 GB) | 8 cores, 64 GB | ≤ 24 h | 30 GB |
| B0-200k, B4 (each) | 1 GPU, same class | 8 cores, 32 GB | ≤ 8 h | 10 GB |

Step time on the cluster is not measured yet; the laptop runs ~5 steps/s uncompiled (7,800 steps per
epoch at 1M examples). The first hour of the B0 job gives the real number; adjust the epoch cap then.

## 2. The GETyourKITE decoder

**Model.** KITE's decoder with the per-hand parts replaced, so every weight is shared:
- *Kept and initialised from `release.pt`:* ψ (frozen), `cls_unpacker`, `bottleneck_scene_encoder`,
  `action_decoder`, `hand_proj`, the wrist-pose projections.
- *Joint tokens:* an MLP over the batch's `joint_features` (URDF origin, orientation, axis,
  limits, depth, leaf), `joint_pos_init` / `joint_axis_init` (expressed in the wrist frame, so the
  token does not depend on where the hand is) and the joint's start angle. This replaces
  `joint_identity_embed` + `qref_joint_proj`.
- *Graph bias:* GET-Zero's learned scalars per head and layer, indexed by `spd`, `anc` and
  `desc`, added to the attention logits of the action decoder's self-attention
  (`_SpatialAttnBlock` takes an additive mask; the wrist pose tokens are graph node 0).
- *Joint positions in cross-attention:* let joint tokens query the hand tokens with their xyz
  (today `query_has_xyz=False`).
- *Output:* one shared per-joint head (residual added to q_init, normalized per joint by its range
  from `joint_features`), and KITE's wrist head (translation + 6D rotation residual).
- *Optional:* GET-Zero's self-model loss (predict each joint's position).

**Loss.** As KITE: L2 on the normalized residual towards the masked target; optionally the
contact error of the prediction (FK is differentiable: `HandBank.fk`).

**Stages.**
1. *Sanity (½ day):* overfit the nominal hand; open-loop error should reach the LEAP head's.
2. *Train split (1–2 days):* the 1,015 training hands, ~1M examples; validation split for model
   selection. Run the scaling test early (1k / 4k / 16k examples per hand on ~50 hands) to decide
   how much data to generate.
3. *Test splits:* open-loop metrics per split, against B0, B1, B3 (and B4 on a subset).
4. *Ablations (one flag each):* no graph bias; no joint-position features; joint index
   embedding instead of URDF features (= KITE's table, cannot transfer); frozen vs. fine-tuned
   trunk; with / without self-model loss.
5. *Closed loop (after step S):* Oracle-Intent Keyboard Pressing on nominal and held-out LEAP
   variants, scored with `getkite` scores and watched with `scripts/demo_task.py`.

**Compute.** ~16M parameters, batch 1,024: development and small runs on the laptop; the full
train split and ablations on the cluster. Data loading is not the bottleneck (16k examples/s,
the whole split on the GPU).

## Order of work and owners

Owners since the Nov 19 meeting: **Anushka** the GET decoder (architecture, training), **Aryan** the
training set (length variations and more), **Simon** the baselines (LEAP in KITE, B0–B4).

| Days | Baselines (Simon) | Depends on |
|---|---|---|
| Nov 19 | LEAP in KITE's robot model and trainer, pilot (G1, G2 passed) | – |
| Nov 20–21 | Allegro reference numbers; full B0 runs on the cluster; adapter to the dataset | cluster access |
| Nov 22 | **G3, G4: LEAP or Allegro, team decision** | B0 runs |
| Nov 22–24 | B1, B2 on all matrix rows; B3 curves; start the simulator integration | B0, adapter |
| Nov 25 | **G5: closed loop on LEAP or Allegro** | simulator integration |
| Nov 25–27 | B4 jobs; matrix and figures for the talk, with Anushka's GET numbers | – |
| Nov 28 – Dec 3 | Talk; Oracle-Intent Keyboard Pressing on LEAP variants | G5 |
| Dec 4–11 | Closed-loop results, report | – |

## Open decisions

- **Tolerance for success** in the open-loop metric: 10 mm and 15° (as `docs/decoder.md`) unless the team changes it.
- **How much data per hand** (the scaling test decides).
- **Joint tokens in the wrist frame or the world frame.** The wrist frame makes them pose-invariant;
  KITE's hand tokens are in the world frame, which the trunk expects.
- **Fine-tune the trunk or not.** Frozen keeps Z and all of KITE's hands intact; fine-tuning may be
  needed for capacity. Run both.
