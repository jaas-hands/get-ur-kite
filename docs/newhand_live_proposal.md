# New-hand live study (NH) and the exp-6 live gate (predeclared, 2026-12-01)

Approved by Aryan on 2026-12-01 (~20:45 UTC): "draft and execute stage 1 and 2 ... dont wait for me to start the stages", and
"yes, we'll run exp 6's live test, so queue this too". Written before any new-hand live run, before s8000000 / s9000000
exist, and before any exp-6 checkpoint exists. Amendments are appended at the end with time and reason.

## Question

Every new-hand result so far is offline: on the 7 external hands, BW-1 is +4.3 to +4.4 mm worse than bnew_tail_s0 near
the goal, PF +2.0 / +2.3 mm (checks/bw1-guards-p23), and Anushka's exp 3 attributes the gap to direction noise from wide
starts. Live, BW-1 beats bnew_tail_s0 on Barrett on two fresh sets. NH asks whether the offline new-hand gap shows up live
on hands no decoder (and not KITE's encoder) was trained on, and how the models rank there.

## Hands

The 7 external evaluation hands of `scripts/decoder/benchmark/external_hands_eval.py`: Ability, Inspire, XHand, Schunk SVH,
MetaHand, Sharpa Wave, Tetheria Aero. Their files are the ones the offline guard used: `$GETKITE_EXTERNAL/<h>_adapter/`
(`<h>_right_extended.urdf`: floating base + 6 virtual joints, couplings as `<mimic>`; `<h>_surface_template_n4096.pt`),
made by `scripts/decoder/external_hands/make_hand_adapter.py` (docs/external_hands.md). Barrett, Wuji and Allegro are not
part of NH.

## Stage 1: feasibility (automatic; no model selection)

Code (extender-getting-kite-universal, new commits; Barrett / Wuji / Allegro behaviour unchanged):
- `run_episode.sh` / `demo_task_j1.py` / `j1_rollout_adapter.py` accept the 7 hands, with the hand table pointing at the files
  above.
- KITE's runtime gets the 7 hands registered by additions only (no existing file changed), applied by a script in this repo to
  the sim root's KITE clone and recorded as a patch with sha256. Physics / controller settings for the new hands: KITE's
  defaults for floating hands, identical for every decoder; no per-hand tuning, before or after any result.
- Mimic joints: the decoder works in the offline bank's coordinates (independent joints, as in the offline guard); the adapter
  expands couplings (child = offset + multiplier x parent) when commanding the sim and reads parents when building the state.
  If KITE's runtime cannot represent a coupling, the hand is reported and dropped (no ad-hoc fix).

Checks, per hand (any failure = the hand is dropped from stage 2 and reported; nothing is tuned to pass):
- F0 no regression: after the change, Barrett episode 55 is bit-identical to before (actions, states, score), and Wuji /
  Allegro shipped episodes 0-2 give identical traces with KITE and bnew_tail_s0.
- F1 load: the hand loads in KITE's runtime and MuJoCo; the actuated joint list (after mimic handling) maps one-to-one onto
  the offline bank's coordinates for that hand.
- F2 geometry: the live surface points / normals equal the bank's at 8 random poses (max 2e-5 m), as for Wuji / Allegro.
- F3 adapter identity: `check_j1_adapter.py` on a recorded run: live predictions equal the benchmark's J1 inference on the
  same states (t <= 1e-5 m, R <= 1e-4, qc <= 1e-4).
- F4 sanity: shipped episodes 0-4 (the loader-check set) with KITE and bnew_tail_s0: every rollout finishes without crash or
  NaN, and at least one of the 10 rollouts reaches contact. Success counts are logged as loader information only and are not
  a criterion.

All hands that pass go to stage 2 (no cap, no choice among them).

## Stage 2: live readout (starts automatically when stage 1 is done)

Episode set: s8000000, 100 placing episodes made now with the fresh-set pipeline (`scripts/closed_loop_sim/fresh_set/`,
dataset.seed 8000000), validated and uploaded uninspected. Used only by NH, only on the external hands. Runner guard:
`BW1_JOB=newhand` may use s8000000 with an external hand only.

Rows (fixed), 100 episodes per hand, 1 decoder call per step:
- kite (KITE's released decoder; zero-shot on these hands, the reference);
- bnew_tail_s0; bnew_tail_s0_wrist15 (wrist-only alpha 1.5, probe A's A4);
- bw1_s2_100k_raw, bw1_s3_100k_raw;
- bw1pf_s2, bw1pf_s3;
- cf3e_s0 (the current delivery model).
Checkpoints are the same files (same sha256) as in the s5000000 / s7000000 runs.

Primary (exact McNemar, paired by hand and episode, two-sided; discordant pairs summed over all stage-2 hands; each BW-1 / PF
seed paired with the same episodes of the comparison row):
- P1: BW-1 (s2 + s3 pooled) vs bnew_tail_s0.
- P2: PF (s2 + s3 pooled) vs BW-1 (s2 + s3 pooled).
Holm-adjusted p for the two primaries is reported next to the raw p.

Secondary (report only): P1 / P2 per hand; bnew_tail_s0_wrist15 vs bnew_tail_s0; every row vs KITE; cf3e_s0 vs
bnew_tail_s0; Wilson intervals; failure stages; lag; max wrist step; finger closing after touch (median steps, never-close
count, max flex), as in CTL.md.

Exploratory (report only): offline-live link. Per hand, Spearman between the offline near-goal corr_mm on that hand
(checks/bw1-guards-p23 for bnew_tail_s0 / BW-1 / PF; cf3e_s0 from the same evaluator if run on the same box) and live
success, and the same pooled over hands.

Reading:
- P1 shows BW-1 not worse (or better) on new hands: the offline new-family guard does not predict live failure; BW-1's reach
  carries to unfamiliar hands.
- P1 shows BW-1 significantly worse: the offline gap is real live; wide starts cost new-hand success.
- P2 shows PF better than BW-1: precision matters live on new hands even though it cost Wuji.
- Hands where every row is near 0: report as a floor (the sim / hand limits), not as a model result.

## Exp-6 live gate (Anushka's design, run on our side)

Design: Anushka's experiment 6 (finger-opened training starts), relayed 2026-12-01; her offline checks and seed filtering
decide which seeds come here. Our side runs only the live gate as she specified, plus our readouts.
- Episode set s9000000, made now with the same pipeline, used only for exp 6 (Barrett / Wuji / Allegro). If her side asks for
  200 Wuji episodes per seed, a second set s9100000 is made the same way and Wuji runs on both (decided before any exp-6 live
  result). A winner's confirmation set (s10000000) is made only if a winner appears. Guard: `BW1_JOB=exp6` -> s9000000 /
  s9100000 only.
- Rows: e6_open s0-s2 and e6_ctl s0-s2 that pass her offline checks; their bases (bnew_tail_hf, _s1, _s2 finals); kite.
  Barrett / Wuji / Allegro x 100 (Wuji x 200 if asked). Checkpoints come from her side to our S3 with sha256; loaded weights
  only, canonical frame from each config.
- Decision as she wrote it: per seed, open vs its control, exact McNemar; primary = Wuji or Barrett significantly better in
  >= 2/3 seeds, neither significantly worse in any seed, Allegro not significantly worse. Seeds never pooled for the decision;
  a pooled readout is reported as secondary. Mechanism readouts: touch-to-close, never-close, max flex after touch, failure
  stages, overshoot flags.
- Optional addendum, only with her OK: the passing exp-6 seeds on s8000000's stage-2 hands, report only.

## Operations

- Sims on CPU Spot boxes (no GPU needed); set generation on CPU boxes. Launch only from pushed commits. Auto-resume and the
  watcher as before (with AWS credentials verified at start).
- Order: s8000000 and s9000000 generation start now in parallel with stage 1 code; stage 2 starts when stage 1 is done; the
  exp-6 gate starts when her checkpoints arrive.
- Budget: AWS cap $400 (about $185 used); message Aryan at ~$340. Estimated NH ~$15-25, exp-6 gate ~$5-10.
- Stop points (Aryan is told): every hand fails stage 1; F0 fails; budget; anything that would change this plan.
  Informational: stage 1 result per hand, sets ready, stage 2 launch, readouts.
- No reruns, exclusions or changes after results; crashes are reported, not dropped.

## Amendment log
- 2026-12-01 ~21:16 UTC, STOP POINT (stage 1), reported to the coordinator and Aryan; no stage-1 code written. KITE 1361595's
  runtime cannot take a new floating hand by additions only: rollout_gt_contacts.py dispatches floating hands through
  hard-coded sets in function bodies (main() L433, _main_floating_robot_model_hand L1255, manipulator inference L1902); the
  7 hands also have no KITE MJCF (floating root + actuators), no start pose, and the three shipped hands' configs differ in
  controller gains and contact settings, so "KITE's defaults for floating hands" has no single referent. Options sent: A
  (minimal generic runtime patch editing existing KITE files, existing hands on today's path, proven by F0, plus predeclared
  rules for MJCF / start pose / one controller block), B (runtime fork from an added module), C (drop or defer NH). Waiting
  for Aryan's decision; stage 1 does not start until it is relayed.
- 2026-12-01 21:21:53 UTC run log: s8000000 + s9000000 generation started on one CPU Spot box (gen-s8-s9,
  i-0e1d8ab5d8ed237c6, c7i.8xlarge) from pushed 6999e27 (fresh_set/gen_set.sh, sha256 f74725621b3d1bb7...).
- 2026-12-01 ~21:38 UTC, exp-6 logistics (relayed from Anushka's side; no action): our runs/bnew_tail_s0/best.pt (sha16
  669553ced044d7f7) is the slim copy of her bnew_tail_hf (s0) final, uploaded 2026-11-30 11:29Z with config.json (sha256
  2a9e8842...). Original full sha256: bnew_tail_hf 9f548ec4f4cef03b81a48f86805d2df525e49f1fd492dbcd2446f3d83be84416, _s1
  688927c1e9a4e6e162500ec1d922a544178c422e9817331cfee011870eb21dd9, _s2
  204db750ca64704771f884035d4ceaecc3da1d5b9391cafeeeade7f51084b6ef. Her exp-6 upload will include the 3 base finals (slim,
  each with original + slim sha256) with e6_open / e6_ctl s0-s2; nothing is uploaded before her launch go. She will send
  the rule for fewer than 3 passing seeds before any exp-6 live result. Exp 6 is not launched on her side yet; our gate
  stays queued.
- 2026-12-01 ~21:55 UTC, exp-6 decisions by Anushka (relayed by her Claude via Aryan's main session and the coordinator; her
  section of this plan), logged before any exp-6 live result:
  1. No automatic gate verdict ("after it runs we can decide we don't need to automatically evaluate it now on a gate"). The
     exp-6 readout is REPORT ONLY: per seed, each open vs its control (exact McNemar, paired by set and episode), per hand;
     pooled over seeds as secondary; open / control vs base per seed; the CTL.md-style mechanism table and overshoot flags;
     no pass / fail line. (This replaces the decision paragraph of the exp-6 section and removes the fewer-than-3-seeds issue.)
  2. Wuji 200 episodes per seed: YES, decided now. s9100000 is made with the same pipeline under the predeclared clause; Wuji
     rows run on s9000000 + s9100000 (200 episodes), Barrett / Allegro on s9000000 only.
  3. The optional exp-6 addendum on the new hands (report only): YES with her OK; it runs only if NH stage 2 runs (still
     pending Aryan's A / B / C).
  4. Her design changes, for the record: finger-joint term only, weighted 1/m; f ~ U[0, 0.5], 50/50 flat or random, on 30% of
     starts; no BW-1 arm. Exp 6 is not launched on her side (smoke test resubmitted); finals plus the 3 slim bases with sha256
     come when training is done.
  Code: bw1/readout.py exp6 mode made report-only, with --extra-root HAND=DIR:SET for Wuji's second set (episodes keyed by
  (set, episode)); existing modes unchanged (part2 output byte-identical to checks/bw1-ctl-s7000000/CTL.md).
- 2026-12-01 ~22:00 UTC, NH STAGE 1 DECISION by Aryan (relayed by the coordinator), logged before any NH code runs a rollout.
  Aryan's words: "go with A, use your rules". As relayed:
  OPTION A: a minimal generic runtime patch that EDITS existing KITE files.
  - Replace the 3 hard-coded floating-hand sets (rollout_gt_contacts.py L433, L1255, L1902) and the name tables
    (task_start_pose.py, tabletop_sim/trace_capture.py, robot.py EMBODIMENTS) with a registry lookup.
  - Existing hands keep exactly today's path.
  - Apply the patch by a script in our repo, on the sim root's KITE clone. Record it as a patch file with its sha256. NEVER
    commit to KITE's repo.
  - F0 must pass with the patch applied: Barrett ep55 bit-identical; Wuji / Allegro shipped eps 0-2 identical traces with KITE
    and bnew_tail_s0. If F0 fails, it's a STOP POINT.
  RULES (fixed now, before any NH result):
  1. Sim model:
     - each hand's source MJCF: SPIDER right.xml for ability / inspire / xhand / schunk / metahand; MuJoCo Menagerie for
       sharpa / aero;
     - KITE's Wuji floating-root convention (6 virtual wrist joints as in Wuji), loaded by the generic path;
     - collision geoms as in the source; NO per-hand contact or friction tuning;
     - Aero's 5 couplings are handled by the adapter's mimic expansion as planned. If KITE's runtime can't represent them,
       Aero is reported and dropped.
  2. Start pose: Wuji's calibrated start wrist pose for every new hand; fingers at q = 0, clamped to the joint limits (flat,
     open hand).
  3. Controller / contact settings: Wuji's block (base_xyz, base_rpy, finger gains, contact parameters) for all 7, identical
     for every decoder.
     - Caveat to carry in the report: Sharpa / Aero come from a different asset family (Menagerie).
  4. KITE row: KITE's released decoder loads our adapter files (<h>_right_extended.urdf, <h>_surface_template_n4096.pt) under
     added names.
  5. NEW F4 ENTRY RULE, replacing "success counts are info only":
     - A hand enters stage 2 only if KITE OR bnew_tail_s0 reaches the LIFT stage in at least 1 of its 10 F4 rollouts (shipped
       eps 0-4 x the 2 rows).
     - Shipped episodes only; s8000000 is never touched in stage 1.
     - F1-F3 as written.
  All passing hands go to stage 2, with no cap and no choice.
- 2026-12-01 ~22:05-22:15 UTC, STOP POINT #2 (stage 1), reported: KITE's released decoder (checkpoints/decoder/release.pt,
  mode cotrain, per_manipulator_action_io True) has one head per training hand (wujihand_right, allegro_right, barrett,
  robotiq_gripper_stick, mano_right) with hand-specific learned parameters (action_queries, joint_identity_embed,
  normalizers, action_dim); its loader refuses any other manipulator. The kite row cannot run on the 7 hands without
  inventing a head. No NH rollout result had been read.
- 2026-12-01 ~22:22 UTC, DECISIONS by Aryan on stop point #2 (relayed by the coordinator), logged before any F4 rollout. Aryan's
  words: "1 drop, 2 any, 3 yes". As relayed:
  1. DROP the kite row from NH.
     - Stage 2 = 7 rows: bnew_tail_s0, bnew_tail_s0_wrist15, bw1_s2/s3_100k_raw, bw1pf_s2/s3, cf3e_s0.
     - The "every row vs KITE" secondary is dropped; lag / contact-before isn't reported for NH. P1 and P2 are unchanged.
     - Failure stages, finger closing and max wrist step are still reported.
  2. F4 ENTRY RULE (replaces rule 5): a hand enters stage 2 if ANY of the 7 rows reaches the LIFT stage in >=1 of its F4
     rollouts on shipped episodes 0-4 (7 rows x 5 = 35 rollouts per hand).
     - Shipped episodes only; s8000000 is untouched in stage 1. F0-F3 as written.
  3. NEW: STAGE 2b, held-out LEAP bodies.
     - Bodies: 3 from the 105-hand held-out LEAP pool (the one in transfer_v1_leapval105 / leapval105).
       - Choose them by this fixed rule BEFORE building anything: the smallest, the median and the largest by hand size.
       - Hand size = the bounding-box diagonal of the surface template at q = 0, or the pool's own scale parameter if it has
         one; state which.
       - Record the IDs and sizes in the Amendment log FIRST.
     - Sim model:
       - the official LEAP hand MJCF from MuJoCo Menagerie (leap_hand) for the actuators, controller gains and contact
         parameters;
       - each body's geometry and kinematics from its own URDF / template (the files the offline pool uses);
       - the Wuji floating-root convention, via the generic builder, with NO per-body tuning.
       - If a body's kinematics can't be expressed with Menagerie's actuator set (e.g. a different joint count), report and
         drop that body. Do NOT substitute another body.
     - Start pose: Wuji's start wrist pose, fingers at q = 0 clamped to the limits. No KITE row.
     - Checks: F0-F4 as for the external hands, with the same "any of 7 rows lifts in >=1 of 5 shipped eps" entry rule.
     - Rows / episodes: the same 7 rows, s8000000, 100 episodes per body. Extend the newhand guard to the 3 recorded LEAP body
       names ONLY.
     - Readout, separate from the external-hand primaries:
       - P1-LEAP = BW-1 pooled vs bnew_tail_s0;
       - P2-LEAP = PF pooled vs BW-1 pooled;
       - exact McNemar, discordant pairs summed over the 3 bodies, Holm within this family;
       - plus the same secondaries.
     - Caveat for the report: the held-out LEAP pool informed an earlier offline diagnosis, so it isn't fully untouched; it
       has never been used live.
     - Order: stage 2b runs AFTER the external-hand stage 2 and never delays it. Report its F0-F4 per body as for the hands.
     - Budget: about $5 extra.

- 2026-12-01 22:35 UTC — stage 2b LEAP bodies, chosen by the fixed rule before anything was built (no sim, run or
  result for any LEAP body exists).
  - Pool: the 105 val-split hands of the dataset's splits.json (= extra_eval.leap_heldout of
    c3_psi50k_10x_wrist_leapval105.json), files from s3 .../data/dataset/hands/<id>/.
  - Size measure: the bounding-box diagonal (m) of the 4,096-point template.npz at q = 0 (locked joints at 0), palm
    frame, FK by getkite.leap.hands.HandBank. The pool has no single scale parameter (hand.json geometry.length_scales is
    a per-segment dict), so the bbox diagonal is used. Ties by id; median = rank 53 of 105.
    Code and full table: scripts/closed_loop_sim/newhand/leap/leap_sizes.{py,json} (json sha256 6b057a583d271998…).
  - Picks:

    | pick | id | size (m) | fingers | movable joints (locked) |
    |---|---|---|---|---|
    | smallest | I0-M2-R0-T4_g3 | 0.32920 | middle, thumb | 6 (2) |
    | median | I4-M2-R4-T4_g2 | 0.34393 | index, middle, ring, thumb | 14 (2) |
    | largest | I0-M4-R3-T2_g4 | 0.36684 | middle, ring, thumb | 9 (3) |

  - Found while recording (not yet acted on; sent to the coordinator as a stop point): no body in the pool has
    Menagerie leap_hand's 16 joints (movable counts 6-15), so the drop rule read literally ("a different joint count")
    drops all three and every substitute. Nothing is built until this is decided.

- 2026-12-01 ~23:15 UTC — stage-1 implementation notes and F0, logged before any F1-F4 result on the box (the only NH rollout
  so far is a local pipeline smoke test: Ability, bnew_tail_s0, shipped ep 5 — the F2/F3 episode, not an F4 episode).
  - KITE patch (option A): scripts/closed_loop_sim/newhand/kite_patch/nh_kite_runtime.patch, sha256
    ee623b88e18b477da2a3a429010bb0e0422cf38544238f5158f0c9427138cefd (7 files, +158 / -3), applied by apply_kite_patch.sh;
    hands not in experiment/conf/nh_hands_registry.json take today's code path.
  - Generic builder (rules 1 + 3): every new hand is built by Wuji's floating-hand spec builder (gravcomp, integrator,
    contact settings, joint dynamics, Wuji's controller block via the rollout config); contact is on the source's
    group-3 collision geoms with Wuji's friction / condim, other geoms off. Identical for all 7 hands.
  - Runtime object for NH hands: KITE's online runtime is constructed with the wujihand_right decoder head (it is never
    called; the kite row is dropped) so that its robot model / perception utilities exist for the new hand.
  - Hand-camera mount: KITE's hand_cam needs one of a fixed list of body names (Wuji's root body is "right_palm"); an
    empty, massless "right_palm" body at the root origin is added where none exists (MetaHand's root is already
    "right_palm"). No joint, geom or mass: no physics change.
  - KITE's own surface artifacts (built at first load, ~2 min and up to ~14 GB per hand) are built once on the stage-1
    box (this container's 14 GB limit is too small for Inspire's graph step) and uploaded; stage-2 boxes copy them and
    check sha256 against newhand/kite_artifacts.json (committed from the stage-1 box). The build's 10 GB
    cdist(...).argmin is computed in row chunks during the build only; Ability's artifact rebuilt that way is
    byte-identical (sha256 62e52d2f...).
  - Hand files generated by make_kite_hands.py are deterministic (459 files rebuilt on a fresh copy, sha256-equal;
    manifest newhand/nh_assets_sha256.txt). Inputs: newhand/nh_inputs.sha256 (adapters + SPIDER / Menagerie sources).
  - F0 PASS: 15 runs before vs after (Barrett ep55: KITE via Janice's adapter, KITE and bnew_tail_s0 via ours; Wuji /
    Allegro shipped eps 0-2 x KITE / bnew_tail_s0): execution / rollout traces, actions, KITE results and lag files
    byte-identical; score / adapter json equal except paths and decoder timing (newhand/f0_compare.py).
  - Stage-1 box (BW1_JOB=nhs1, guard: shipped eps 0-5, external hands only): build artifacts -> F1 (check_f1.py) ->
    7 rows x eps 0-4 per hand (F4, 245 rollouts) + bnew_tail_s0 ep 5 per hand -> F2/F3 (check_j1_adapter.py on ep 5) ->
    per-hand verdict by newhand/stage1_report.py. Checkpoints = the s7000000 files (same sha256).

- 2026-12-01 22:50 UTC — correction: the entry above headed "~23:15 UTC" was written at ~22:40 UTC (clock misread).
  Stage-2 readout rules for the report-only secondaries, fixed before any stage-1 or stage-2 result
  (bw1/readout.py newhand mode):
  - P1 / P2 exactly as written; P2 pairs each PF seed with its own BW-1 seed (bw1pf_s2 : bw1_s2_100k_raw,
    bw1pf_s3 : bw1_s3_100k_raw); discordant pairs summed over hands and both seeds; Holm over {P1, P2}. Stage 2b (LEAP)
    uses the same function as its own family.
  - No KITE row: each run is its own wrist reference; lag is not reported (Aryan's decision 1).
  - Finger closing for the new hands (generic, sign-free): mean over all finger joints of |q - q at step 0| in degrees
    (step 0 = the flat open start pose); touch->close = first step after first contact where it rose >= 3 deg (Wuji /
    Allegro value) above its value at touch; max closing after touch = its maximum. c2_pen threshold = Wuji's 16 mm.
  - FLOOR: a hand where every row has <= 2 / 100 successes is marked FLOOR (sim / hand limit), still in P1 / P2.
  - Exploratory link: offline corr_mm from checks/bw1-guards-p23/external_hands_guard.json (sha256 1b4fb563...) for
    bnew_tail_s0, bw1_s2/s3_100k_raw, bw1pf_s2/s3 (cf3e_s0 only if its offline number is produced by the same evaluator);
    Spearman per hand (5 systems) and pooled over hand x system.

- 2026-12-01 ~22:42 UTC, DECISION by Aryan on the stage-2b stop point (relayed by the coordinator), logged before anything is
  built for the LEAP bodies. Aryan's words: "A for LEAP". As relayed:
  - Map by joint identity: each movable joint of a body gets Menagerie leap_hand's actuator for the same LEAP joint (same kp,
    forcerange, ctrlrange).
  - Locked joints stay welded at 0, as in the dataset's hand.xml. Contact parameters come from Menagerie. No per-body tuning.
  - A body is dropped ONLY if one of its joints has no Menagerie counterpart.
  - The rest of stage 2b is as decided: the 3 recorded bodies (I0-M2-R0-T4_g3, I4-M2-R4-T4_g2, I0-M4-R3-T2_g4); F0-F4 with
    the any-of-7-rows lift entry rule; 7 rows on s8000000; separate P1-LEAP / P2-LEAP with Holm; run after stage 2.
  Also relayed (Aryan): "we finish in-flight work" - NH stages 1 / 2 / 2b and the exp-6 gate stay with this side until their
  readouts; Simon takes over evals afterwards.
  Push: 3082f2f pushed to extender-getting-kite-universal (coordinator, ~22:41 UTC); nhs1 launches first, then gen-s91.

- 2026-12-01 ~23:00 UTC, DECISION by Aryan on the stage-2b contact interpretation (relayed by the coordinator), logged before
  any 2b rollout. Aryan's words: "keep it that way". As relayed:
  - Menagerie's per-geom contact parameters apply to the LEAP bodies' hand geoms only.
  - The scene-global options (implicitfast, elliptic, impratio 10) stay as for every NH hand; Menagerie's impratio=100 is NOT
    applied.
  - KITE patch v2 (registry "physics": "source": finger joint dynamics and geom contact kept from the hand's MJCF; sha256
    bd30543d746c6d252cc8aa5693965058714cdd88ac2a2b2067451e1b0435582a) for 2b only, in its own commit; F0 is rerun under v2
    after stage 2 launches. Stage 1 / 2 stay on v1 (ee623b88...).
  Built so far (not run): all 3 bodies map onto Menagerie joints by kinematic position (fingers k = 0..3 -> mcp / rot / pip /
  dip; thumb -> th_cmc / th_axl / th_mcp / th_ipl), none dropped (6 / 14 / 9 actuators). Report caveat: the bodies' own thumb
  limits (URDF) differ from Menagerie's ctrlrange on joints 13 / 14; both kept as decided.

- 2026-12-01 ~23:08 UTC, DECISION by Aryan (relayed by the coordinator), logged before any exp-6 or NH stage-2 result.
  Aryan's words: "stop s9000000". Reason as relayed: s8000000's episodes do not depend on the hand, and NH uses s8000000
  only on the 7 external hands + the 3 LEAP bodies, so its Barrett / Wuji / Allegro episodes are untouched.
  - Exp 6 uses s8000000 on Barrett / Wuji / Allegro (100 episodes); Wuji's second 100 come from s9100000 (still made, as
    queued) for 200 Wuji episodes per seed. s9000000 is never used.
  - Guard: newhand -> s8000000 on the 7 external hands + the 3 recorded LEAP bodies only; exp6 -> s8000000 / s9100000 on
    barrett / wuji / allegro only (exp6 -> s9000000 removed). bw1/readout.py exp6 default set name -> 8000000.
  What was done on the gen-s8-s9 box (i-0e1d8ab5d8ed237c6), 23:10-23:12 UTC, via SSM:
  - Both sets had already finished (GEN_8000000_DONE 22:53, GEN_9000000_DONE 22:54; both exit 0, sha256 OK), but the box's
    userdata (gen_userdata.sh @6999e27) was stuck: its bare `wait` also waited for its own background S3-sync loop, so it
    would never have uploaded either set. No s9000000 process was running, so nothing had to be separated.
  - The stuck userdata was stopped (main script first, then the sync loop); s8000000 was uploaded with the userdata's own
    upload block (that seed only; prefix-empty and sha256 checks); s9000000 was NOT uploaded (no kite_fresh_s9000000 prefix
    exists) and its local outputs were deleted; status ALLDONE + DONE written; the box shut itself down.
  - s8000000 (uninspected): 100_franka_..._fresh_s8000000.pt c35bfda91e8e0c02470063f3346c94ab1cadd032b25c3fda5c0742cabed733e1,
    object_suite_main_paper_contacts_v1_fresh_s8000000.pt b48440b2ff27ad59738c3918a48a584494f5baf96672b1bea0a55ea7e41b1a9c;
    re-downloaded and sha256-checked; validator (gen_set step 6) passed.
  - gen_userdata.sh fixed (waits for the generation jobs' PIDs only); gen-s91 launches from the fixed commit once pushed.

- 2026-12-01 ~23:10 UTC, DECISION by Aryan (relayed by the coordinator), logged before any exp-6 result. Aryan's words:
  "stop s9100000 too".
  - The queued gen-s91 (s9100000) is cancelled; s9100000 is not generated (nothing had started).
  - Exp 6 uses s8000000 ONLY, on Barrett / Wuji / Allegro x 100, Wuji included: 100 Wuji episodes per seed, not 200.
    This differs from Anushka's earlier request for 200 Wuji episodes per seed (her decision 2, ~21:55 UTC, logged above);
    it can be reversed before any exp-6 live result if so decided.
  - Guard: exp6 -> s8000000 on barrett / wuji / allegro ONLY (s9000000 and s9100000 removed); newhand -> s8000000 on the 7
    external hands + the 3 recorded LEAP bodies only. The exp6 readout runs without --extra-root (the option stays, unused).
  - With gen-s91 cancelled, nhs1 is launched straight after gen-s8-s9 (s8000000 complete, above).

- 2026-12-01 ~23:50 UTC, DECISION by Aryan (relayed by the coordinator), logged before any exp-6 result. Aryan's words:
  "yes generate it" - this REVERSES the s9100000 stop (entry ~23:10 above), at Anushka's request, before any exp-6 live
  result.
  - s9100000 is generated with the same fresh-set pipeline and the fixed gen script (waits for the generation PIDs only),
    one CPU box, validated and uploaded uninspected (sha256 + validator verdict only). NH stage 1 has priority on the quota.
  - Exp 6 = Barrett / Allegro on s8000000 x 100; Wuji on s8000000 + s9100000 = 200 per seed, paired by set and episode
    (readout --extra-root wuji=<dir>:9100000). Report only, as logged.
  - Guard: exp6 -> s8000000 on barrett / wuji / allegro, s9100000 on wuji only; newhand unchanged (s8000000, 7 external
    hands + 3 LEAP bodies). s9000000 stays unused.
  - Checked from primary sources at ~23:52 UTC: nothing has been run on s8000000 on any hand. S3 holds only the set itself
    (data/getkite_data/kite_fresh_s8000000/) and its generation logs (checks/gen-s8-s9/s8000000/logs); no runs / scores.
    Locally only sha256 / structure checks were done on it; the only local NH runs are 3 smoke tests on KITE's shipped set
    (object_suite_main_paper_contacts_v1_test.pt, episode 5).

- 2026-12-02 ~00:00 UTC, run log (stage 1, infrastructure; no check or rollout had run):
  - The first nhs1 box (i-0b1e5b7b2691c5190, c6i.8xlarge, from pushed 3082f2f) failed at 23:19:49 UTC while building KITE's
    surface artifact for Ability (SIGKILL); it shut itself down. No F1-F4 step ran.
  - Diagnosed on a debug box (i-0eb81951ec15efe97, c7i.8xlarge, code = pushed a2303f7, driven over SSM): without an
    address-space limit the build's memory grows ~0.3 GB/s until it is OOM-killed (52 GB); under `ulimit -v` it completes
    (~12 GB; Inspire / Schunk ~19 GB at a 20 GB limit). The limit does not change the output: Ability, XHand, MetaHand and
    Aero built there are byte-identical to the local builds.
  - Sharpa's KITE artifact is NOT reproducible across machines: 21 / 4096 template points (and the expansion bank derived
    from them) differ between the local and the box build. This file is KITE's own surface for its robot model; the J1
    decoder, F2 and F3 use our adapter template and are unaffected. One set is used everywhere: the 7 box-built files,
    sha256 in newhand/kite_artifacts.json, staged at checks/nh-stage1/env/nh_artifacts/ (sha-checked).
  - Change (sim_userdata.sh): nhs1 copies the artifacts like newhand (sha256 against kite_artifacts.json) instead of
    building them; NH jobs run at most one sim per 2.5 GB of RAM (one NH sim peaks at ~1.8 GB, measured). Nothing else in
    stage 1 changes. nhs1 is relaunched from the pushed commit carrying this.

- 2026-12-02 ~02:12 UTC, DECISION by Aryan on the stage-1 F4 check definition (relayed by the main session and the
  coordinator), logged before any stage-2 run. Aryan's words: "A, and go with fresh controls" ("A" = this plan; the fresh
  controls are for FS on bw1-train). As relayed:
  - "NaN" in F4 means a non-finite robot / object state, action or score. KITE's NaN-by-design field
    `hand_object_min_dist_at_step_end` is excluded by name: it is NaN the same way in the shipped Barrett / Wuji / Allegro F0
    runs (14 of 15) and in every F4 run (its only non-finite field; e.g. 110 of 120 steps), and is KITE's logging, not a sim
    failure. stage1_report.py (pushed 3082f2f) tested every float array; ONLY that line is changed (the field excluded by
    name). Facts at the decision (box 406fc15, 252 / 252 rc=0): no state / action / score is non-finite in any of the 245 F4
    runs; LIFT in 35: inspire 21, aero 18, sharpa 7, metahand 3, schunk 1, ability 0, xhand 0.
  - Stage-2 hands: inspire, aero, sharpa, metahand, schunk. Dropped: ability and xhand (0 lifts in 35; contact in all 35).
  - Stage 2: 7 rows x these 5 hands x 100 episodes on s8000000 (guard newhand), launched from the pushed commit carrying this
    entry; then stage 2b as planned (KITE patch v2 in its own commit, F0 rerun).

- 2026-12-02 ~02:18 UTC, stage 2b implementation notes (no 2b rollout has run; stage 2 is on v1 from ebebaa0). Reason: record
  the 2b package before its F0 rerun and stage 1.
  - Commits: KITE patch v2 alone (kite_patch/nh_kite_runtime_v2.patch, sha256 bd30543d...; make_patch_edits.py), then the
    LEAP bodies. v2 = v1 + one early return in `_build_floating_nh_hand_spec` for registry entries with "physics": "source"
    (only the 3 LEAP entries have it); every other hand, and Barrett / Wuji / Allegro, take v1's code path unchanged.
  - make_leap_hands.py: root actuators as for every NH hand; finger actuators by joint identity from Menagerie leap_hand (kp 3,
    kv 0.01, Menagerie ctrlrange); Menagerie geom / joint defaults on the hand geoms; tip pads friction 0.5. Bodies:
    I0-M2-R0-T4_g3 (6 finger joints), I4-M2-R4-T4_g2 (14), I0-M4-R3-T2_g4 (9); none dropped.
  - Inputs: nh_inputs_v2.tar.gz (sha256 6aac122ae8979a77...; = v1's inputs + leap/{hands/<3 ids>, get_zero_leap_hand STLs,
    menagerie_leap_hand}); apply_kite_patch.sh applies v2 and makes the LEAP bodies when <external>/../leap exists.
  - Determinism: all generated hand files (7 external + 3 LEAP; 522 files) made from the v2 inputs in a fresh KITE copy equal
    the local tree; nh_assets_sha256.txt now lists them (the 7 external hands' entries are unchanged).
  - KITE artifacts for the 3 LEAP bodies (built locally under `ulimit -v`), sha256 in kite_artifacts.json (now 10 entries).
  - End-to-end: apply_kite_patch.sh on a clean KITE 1361595 copy with the v2 inputs and the 10 artifacts -> patch applied,
    files match, "KITE artifacts ok: 10", NH_KITE_READY; the resulting KITE diff has sha256 bd30543d... (= v2).
  - Next, in order: F0 rerun under v2 (shipped Barrett / Wuji / Allegro F0 episodes, compared to the v1 runs); 2b stage 1
    (F1-F4, any-of-7-rows lift rule) on the 3 bodies; then 2b stage 2 on s8000000 (P1-LEAP / P2-LEAP, Holm within the family).

- 2026-12-02 ~02:30 UTC, stage 2b checks before its stage 1 (stage 2 launched 02:19 from ebebaa0 on v1; nothing of it is read).
  Reason: record F0 under v2 and the box changes 2b needs.
  - F0 under v2 (local; f0_runs.sh, code = this branch, KITE with v2 applied): 15 / 15 runs (Barrett ep55, Wuji / Allegro eps
    0-2; KITE decoder and bnew_tail_s0) equal to the v1 "before" runs: traces / actions / results / lag byte-identical, scores
    equal except paths and decoder timing. F0 PASS.
  - Code preflight (local, shipped ep 5 only, bnew_tail_s0, the F2/F3 inputs; no F4 episode run): all 3 bodies run rc=0 and
    check_j1_adapter passes (geometry max <= 6.3e-8 m; J1 t / R / qc <= 1.7e-7 / 8.3e-7 / 9.3e-7). The box reruns F1-F4.
  - Box changes: sim_userdata.sh passes GETKITE_DATASET=$NHI/leap to the F3 check (the LEAP bodies' offline hand dirs from
    inputs v2); stage1_report.py takes NH_STAGE1_HANDS=<3 bodies> (default unchanged: the 7 hands).
  - 2b stage 1: BW1_JOB=nhs1, 108 runs (3 bodies x (7 rows x shipped eps 0-4 + bnew_tail_s0 ep 5)), env = nh_inputs v2 + the 10
    artifacts; launched after stage 2 frees the CPU quota (one 32-vCPU Spot box at a time).

- 2026-12-02 ~02:45 UTC, EXP-6 LIVE GO (relayed by the main session and the coordinator), logged before any exp-6 sim (no
  exp-6 checkpoint has been loaded or run on our side). Anushka's words: "Yes, send for live". Aryan's earlier approval of
  the exp-6 live test: "yes, we'll run exp 6's live test". FS (bw1-train) stays on HOLD. As relayed:
  - Inputs: her finals at S3 dropbox/anushka/e6_finals/ (open/s{0,1,2}/ and ctl/s{0,1,2}/: best.pt (slim) + config.json;
    SHA256SUMS (slim) and ORIGINAL_SHA256SUMS), every sha256 verified first. Bases: bnew_tail_s0 = our runs/bnew_tail_s0 (sha16
    669553ce); bnew_tail_s1 / _s2 fetched with scripts/fetch_checkpoints.sh (branch eval/live-candidates; eval/bnew_tail_s1 /
    _s2) and checked against its manifest sha256, cross-checked against the shas logged ~21:38 (full: 9f548ec4... /
    688927c1... / 204db750...), noting which file form (slim / full) each sha refers to.
  - Pre-check (STOP POINT on any mismatch): one loader-check episode per checkpoint (shipped ep 0): each of the 9 J1
    checkpoints loads through our adapter; j1_adapter.json shows canonical_frame true / canonical_origin false and the
    expected sha.
  - Rows (10): e6_open_s0..s2, e6_ctl_s0..s2, bnew_tail_s0..s2 (bases), kite; 1 call per step, no alpha.
  - Sets (as logged ~23:50): Barrett / Allegro s8000000 x 100; Wuji s8000000 + s9100000 = 200, paired by set and episode;
    guard BW1_JOB=exp6 (unchanged).
  - Queue, re-ordered: NH stage 2 (running) -> exp-6 sims on s8000000 -> gen-s91 -> exp-6 Wuji sims on s9100000 -> exp-6
    readout -> FS CPU tests -> NH 2b stage 1 -> 2b stage 2. The FS noise-floor test (GPU) is unaffected.
  - Readout: bw1/readout.py exp6, report only, no pass / fail line: per seed open vs its control (exact McNemar), pooled as
    secondary; each row vs its base and vs KITE; CTL.md mechanism table (touch-to-close median + never count, max flex after
    touch, failure stages, max wrist step) and overshoot flags (push, penetration, force).
  - All per-episode files kept (rollout_trace.npz, execution_trace.npz, j1_actions.npz, j1_adapter.json,
    kite_results_placing_<hand>.npz, scores) for her side's post-touch replay.
  - Addendum, report only, after the main readout: e6_open / e6_ctl s0-s2 on the NH stage-2 hands (inspire, aero, sharpa,
    metahand, schunk), s8000000 x 100, BW1_JOB=newhand; the guard is extended to these 6 row names and that amendment is
    logged and pushed before it runs.

- 2026-12-02 ~02:50 UTC, exp-6 pre-check gap (no exp-6 sim on s8000000 / s9100000 has run): j1_adapter.json recorded
  canonical_frame but not canonical_origin (the adapter reads it from the checkpoint config and wraps the model with
  CanonicalFrame(origin=...); False for all 9 checkpoints, from their configs). Decided (coordinator): the field is added to
  j1_adapter.json (j1_rollout_adapter.py, metadata only; behaviour unchanged), checked by one loader-check episode from the
  pushed commit (field written false; j1_actions.npz byte-identical to the pre-check episode of the same row).

- 2026-12-02 ~02:52 UTC, s9100000 on an On-Demand box (coordinator OK, relayed; reason: gen-s91 was Spot-reclaimed 3 times,
  the last at ~95% of encode, and it is now on the critical path for exp-6's Wuji half). Same seed, same gen_set.sh /
  gen_userdata.sh, same validator; only the market changes (launch_gen.sh GEN_MARKET=ondemand; default spot unchanged): one
  c7i.4xlarge (16 vCPU, separate On-Demand quota), 4 h box cap, alongside NH stage 2 / exp-6. Collect runs one process per
  object (6, seeded by dataset.seed) whatever the vCPU count. Reported: sha256 + validator verdict only.

- 2026-12-02 ~03:44 UTC, NH STAGE 2b CANCELLED by Aryan (relayed by the coordinator), logged before any 2b rollout. Aryan's
  words: "remove that from the plan". The 3 held-out LEAP bodies are removed from NH entirely. No 2b result exists (no 2b
  stage-1 or stage-2 run was ever launched; the only LEAP rollouts were the local code preflight on shipped ep 5 logged
  ~02:30, no F4 episode), so nothing is excluded after results.
  - Removed from the queue and every chain; nothing launches 2b (checked: process list and chain scripts; the two stopped
    chains that would have launched 2b stage 1 are disabled). The staged env checks/nh-stage2b-s1/env/ is left unused.
  - Guard (bw1/one.sh): newhand -> s8000000 and nhs1 -> shipped eps 0-5 are the 7 external hands only and refuse every LEAP
    body name (tested: each of the 3 names under newhand and nhs1 -> REFUSED). run_episode.sh keeps the 3 names in its hand
    list (inert: the guard refuses them; the pushed code and the patch-v2 commits stay as history; nothing runs them).
  - Queue: NH stage 2 (running) -> exp-6 s8000000 -> exp-6 Wuji s9100000 -> exp-6 readout -> probe B -> FS CPU tests (a)-(e)
    -> exp-6 new-hand addendum.

- 2026-12-02 ~04:20 UTC, NH STAGE 2 RESULT (s8000000; readout bw1/readout.py newhand at ebebaa0, as fixed; report:
  checks/nh-stage2/NH.md / .json / _per_run.csv; offline link: checks/nh-stage2/offline_merged.json = the p23 guard's corr_mm +
  cf3e_s0 from the cf3e offline guard, bnew_tail_s0 equal in both to 1e-6).
  - Runs: 3500 / 3500 done rc=0 (box i-00316c9c265a159ff Spot-reclaimed ~03:30 at ~2049; resumed on i-0c0b0c30cf09bd530 from
    the same commit, done runs restored and skipped). 1 crash, listed and left out of every test: metahand
    bnew_tail_s0_wrist15 ep 15 (its rollout_trace / j1_actions were never synced: written as the first box was reclaimed;
    its done file had synced, so the resumed box skipped it). Not rerun.
  - P1 (BW-1 s2+s3 vs bnew_tail_s0, 1000 pairs): 283 vs 262, n10 / n01 164 / 143, p 0.2536 (Holm 0.2536).
  - P2 (PF s2+s3 vs BW-1 s2+s3, 1000 pairs): 319 vs 283, n10 / n01 160 / 124, p 0.03763 (Holm 0.07525).
  - No FLOOR hand. Secondary / mechanism tables and the exploratory Spearman link (pooled rho 0.255, p 0.174) in the report.
  - FS wide-share rule (bw1-train docs/fs_finger_starts_proposal.md): P1 does NOT show BW-1 significantly worse -> F30 is not
    added.

- 2026-12-02 ~05:40 UTC, EXP-6 LIVE RESULT (report only, no verdict; readout bw1/readout.py exp6 at 98e12ac, as fixed;
  files checks/exp6-readout/EXP6.md / .json / per_run.csv; each row vs KITE in VS_KITE.md (vs_kite.py: the same loader and
  exact McNemar, paired by set and episode), as the ~02:45 GO's readout lists).
  - Runs: exp6-s8000000 3000 / 3000 rc=0 (i-01bf118abafae2c91, done 05:05); exp6-s9100000 (Wuji) 1000 / 1000 rc=0
    (i-0d0f6f54cf20d1e0c, done 05:29). 0 crashes; nothing excluded or rerun.
  - Success, open / control / base (bnew_tail_s<k>): Barrett s0 39 / 48 / 44, s1 50 / 56 / 54, s2 57 / 62 / 65 (KITE 75);
    Wuji (200) s0 54 / 63 / 52, s1 75 / 74 / 65, s2 37 / 41 / 39 (KITE 127); Allegro s0 12 / 10 / 9, s1 8 / 22 / 22,
    s2 4 / 9 / 13 (KITE 22).
  - Open vs control per seed: only Allegro s1 differs (p 0.0094, control better). Pooled over seeds (secondary): Barrett
    146 vs 166 p 0.049, Wuji 166 vs 178 p 0.39, Allegro 24 vs 41 p 0.030 (control better where significant).
  - Vs base (secondary): e6_open below base on Allegro s1 (p 0.0094) and s2 (p 0.035); no control row differs from its base.

- 2026-12-02 ~05:45 UTC, EXP-6 NEW-HAND ADDENDUM LAUNCH (as authorized in the ~02:45 exp-6 GO: "after the main readout ...
  guard extended to these 6 row names; amendment logged and pushed before it runs"; the coordinator confirmed no separate OK
  is needed; the main session can still say STOP). Logged and pushed before any addendum run; REPORT ONLY.
  - Runs: e6_open_s0-s2 / e6_ctl_s0-s2 on inspire / aero / sharpa / metahand / schunk, s8000000 eps 0-99 = 3000 runs,
    BW1_JOB=newhand, task checks/exp6-nh-s8000000, one CPU Spot box once the exp-6 slot is free (it is: both exp-6 boxes
    done). NH env = this commit's: inputs v2 (sha256 6aac122a..., = v1 + the LEAP files) + the 10 KITE artifacts + KITE patch
    v2 (NH stage 2 ran v1 from ebebaa0). v2 takes v1's code path for every non-LEAP hand (entry ~02:18). Checked locally
    before launch: bnew_tail_s0 ep 0 on s8000000 on the 5 hands under v2 -> rollout_trace / execution_trace / j1_actions /
    kite_results byte-identical to NH stage 2's runs (5 / 5).
  - Checkpoints: the same 6 finals as the main exp-6 runs (dropbox/anushka/e6_finals/{open,ctl}/s{0,1,2}/best.pt). No loader
    pre-check episode again (same files). The box checks every sha256 against env/ckpt_sha_expected.txt (the shas the exp-6
    boxes recorded) before any run and stops on a mismatch (new optional step in sim_userdata.sh; no other job sets it).
  - Guard (bw1/one.sh): under newhand, e6_open_s0-s2 / e6_ctl_s0-s2 run on inspire / aero / sharpa / metahand / schunk only;
    any other e6_* row is refused under newhand. Tested: the 6 rows pass the guard on the 5 hands; refused on ability / xhand
    (external, not stage-2 hands), on barrett / wuji, for e6_open_s3 / e6_foo, and under newhand on s9100000. Other jobs
    unchanged.
  - Readout, fixed now: bw1/readout.py e6nh (NH run metrics, no KITE row): per-hand table; per seed open vs its control
    (exact McNemar, paired by hand and episode, discordant pairs summed over hands) and per hand; pooled over seeds and
    hands (secondary); each e6 row vs NH stage 2's bnew_tail_s0 (same hands and episodes; --base-root) pooled over hands.
    No pass / fail line. Checked on stand-in data only (NH stage-2 rows symlinked under e6 names); existing modes
    unchanged (exp6 output byte-identical to checks/exp6-readout; newhand identical to NH stage 2 up to the run-path
    normalisation of its crash line).

- 2026-12-02 ~07:25 UTC, EXP-6 NEW-HAND ADDENDUM RESULT (report only, no verdict; readout bw1/readout.py e6nh at 834e317, as
  fixed ~05:45; base = NH stage 2's bnew_tail_s0 runs; files checks/exp6-nh-s8000000/E6NH.md / .json / _per_run.csv).
  - Runs: 3000 / 3000 rc=0 on i-09659feea1d33886b (launched 05:51 from pushed 834e317; ckpt sha ok: 6; done 07:19). 0 crashes;
    nothing excluded or rerun.
  - Open vs control, pooled over the 5 hands: s0 132 vs 132 (p 1), s1 123 vs 133 (p 0.39), s2 122 vs 126 (p 0.78); no hand
    differs at p < 0.05 in any seed. Pooled over seeds and hands: 377 vs 391, p 0.49.
  - Vs bnew_tail_s0 (131 / 500), pooled over hands: every e6 row within 122-133, all p >= 0.51.
- 2026-12-02 ~18:25 UTC, CORRECTION (precision only; no run or result changes) to the stage-1 note "Sharpa's KITE artifact is
  NOT reproducible across machines: 21 / 4096 template points": measured field by field (local build sha256 fcea1892... vs
  the pinned box build 12e2b499...), 7 / 4096 template points flip link assignment (right_thumb_MC -> right_thumb_MCP_VL),
  so their local points / normals differ (21 values each); the expansion bank differs in 2729 / 4096 rows (points) and
  2687 (normals); template / graph points and normals in world frame, graph neighbours and union mesh are identical. The
  box-built set stays pinned (newhand/kite_artifacts.json).
- 2026-12-02 ~20:20 UTC (Aryan's go, relayed by the coordinator): KITE vs bnew_tail_s0 vs bw1_s2 videos rendered by deterministic re-run on s7000000, Aryan's go; no effect on any readout.
- 2026-12-03 ~18:15 UTC (Aryan's go): D1-bv live check on s7000000, report only, logged in bw1-train docs/bw1_part2_proposal.md; its guard (BW1_JOB=d1bv), readout mode d1bv and d1bv_assemble.py are on extender branch d1bv-live (c9632da, on 9afc62f; sim / adapter path identical to 9afc62f).
