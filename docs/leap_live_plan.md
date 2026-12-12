# LEAP live: GET decoders on held-out LEAP variants in KITE's simulator (predeclared, 2026-12-09)

Simon, Dec 9: "Go for LEAP." Goal: fill the empty "LEAP variants x live" row of the results table (hub Overview). Written and
pushed before any LEAP live run and before the fresh set below exists. Changes only by dated amendment at the end.

## Question

Do GET decoders, zero-shot, grasp and place with held-out LEAP variants (missing fingers, a jammed joint, new link lengths)
about as well as with the nominal LEAP hand, in KITE's simulator with recorded intents (Objects Placing)?

## Hands (fixed now, by rule: the B4 hand of each test split, chosen in Nov before any live result, plus the nominal hand)

| hand | split | what is new | offline (B4 hand: B1 / B3 16k / CF-3e / B4 exist) |
|---|---|---|---|
| I4-M4-R4-T4_g0 | train (nominal LEAP) | nothing: reference | B0 |
| I4-M0-R4-T4_g0 | test_finger_subset | middle finger removed | yes |
| I3-M0-R0-T2_g0 | test_joint_count | 3-joint index (tip locked); middle, ring removed; 2-joint thumb | yes |
| I0-M2-R2-T0_g7 | test_geometry | unseen link lengths (g7); no index, no thumb | yes |
| I0-M0-R2-T2_g1 | test_combined | only ring and thumb (2 joints each), new geometry | yes |

The variants are hard hands (two have no thumb or only two fingers). That is the rule's outcome, not a choice by result;
a hand that cannot grasp at all fails the entry rule below and is reported as such.

## Rows

CF-3e s0 (delivered), B-new + tail s1, BW-1 s2, RT-1 s0 (checkpoints and SHA256 as in docs/nh2_live_plan.md /
docs/rt1_eval_plan.md). One decoder call per step. KITE row: stretch only (KITE's LEAP head, B0 on the nominal hand and B1
sliced on the variants, needs the head wired into KITE's runtime); if it exists before the s13000000 runs start, it is added
by amendment, otherwise the readout says there is no KITE row.

## Building the hands (NH path, docs/newhand_live_proposal.md rules 1-5, unchanged)

- Source MJCF: the dataset's `hands/<id>/hand.xml` (Menagerie LEAP collision boxes and pads deformed with the hand's geometry,
  locked joints rigid); `make_kite_hands.py` rule 1 adds Wuji's 6 root joints and position actuators, floating physics as
  for every NH hand. Adapter URDF: the dataset's `hand.urdf`; surface template: the dataset's `template.npz` (the points the
  decoders were trained with), converted to the NH template format, values unchanged.
- Start pose and rollout config: NH rules 2-3 (Wuji's, hand swapped). KITE's surface artifact: built on a cluster node.
- All builds and runs on the cluster, none on Simon's laptop.

## Checks and entry (as NH stage 1)

F1 the hand loads; F2 live surface vs offline template (max <= 2e-5 m); F3 the adapter reproduces the decoder's offline
predictions on that hand; F4 the check runs finish. Shipped episodes 0-5, all rows. A hand enters if any row lifts the object
in at least 1 of 5 episodes. A hand that fails F1-F4 or the entry rule is reported as failed, with the reason.
Go / no-go: if the nominal hand has not passed by 2026-12-10 14:00 ET, live LEAP is dropped from the report.

## Episode set: s13000000 (new, the final untouched set)

Made with `scripts/closed_loop_sim/fresh_set/gen_set.sh 13000000` (KITE's generator and encoder, the shipped test set's
objects and counts, 100 episodes), as s11000000. Seeds 13,000,000 + object index x 100,000 + attempt: no overlap with any
earlier set or training. Only the validator verdict and SHA256s are read before the readout. Every entered hand x row runs
all 100 episodes once.

## Readout (descriptive part, fixed now)

Per hand and row: successes / 100 with Wilson 95 %; failure stage (as bw1/readout.py nh_table); per variant and row the
paired difference to the nominal hand (same row, same episodes) with its 95 % interval. Seeds are not pooled. Crashes are
listed and left out; more than 2 % crashes in a hand stops its readout.

## Named test

To be fixed by Simon before any s13000000 run (amendment). Proposal: no pass / fail margin; the claim is the paired drop
from nominal to each variant with its 95 % interval, for the delivered decoder CF-3e s0 and for the best row of NH2
(BW-1 s2). If the KITE row exists: GET (BW-1 s2) vs KITE B1 on each variant, paired exact McNemar, Holm over the 4 variants.

## Task policy (other session, policy/interaction)

The same registered hands under KITE's task policy, shipped episodes, 3 seeds (descriptive), planned and run by the
task-policy session in its own sim root from the files built here (paths + SHA256 handed over).

## Amendments
- 2026-12-09 21:30 (record of facts; no LEAP live run yet): tooling. `stage_leap_nh.py` stages the 5 hands (dataset files,
  values unchanged; MJCF geoms put in group 3, the NH builder's collision group, since the dataset MJCF holds only collision
  geoms in group 0). Offline, before any sim run: the staged URDFs' FK equals the training description (leap_desc) within
  1.5e-8 m on all 5 hands; but decoder outputs on urdf_desc (URDF + converted template) differ from leap_desc (no dataset
  surface-sampling indices), so for LEAP hands the live bank and the F3 check use leap_desc (the description the decoders
  were trained with), and F2 then checks KITE's URDF against it. F1-F4 check runs use NH2's 8 rows (as NH stage 1); the
  s13000000 runs use this plan's 4 rows. Guards: BW1_JOB=leapc (shipped eps 0-5), leap13 (s13000000), LEAP hands only.
- 2026-12-10 02:00 (before any s13000000 run; no LEAP live result exists): named test fixed by Simon: the proposal above,
  no margin. The claim per variant is the paired drop from nominal (CF-3e s0 and BW-1 s2) with its 95 % interval; no
  pass / fail threshold. KITE row as written if it exists. Tooling: KITE's surface-artifact builder ran out of memory for
  the LEAP hands at 160 GB (job 754032) and 400 GB (job 756471, first hand). Cause: its surface graph runs scipy dijkstra
  from all 4096 samples and keeps a dense 4096 x V float64 matrix, read only at the sample columns. `build_kite_artifacts.py`
  now computes it in source chunks keeping those columns (identical values: each source row is independent; checked
  equal to the dense result on a test mesh). s13000000 generated (job 753660); SHA256 f18df25e... (episodes), aec0a537...
  (contacts).
- 2026-12-10 03:30 (tooling only; no LEAP live result exists): the 200 GB artifact job (765336) also ran out of memory,
  before the dijkstra step. A memory trace (job 766128) put the growth (~13 GB/min) in trimesh's ray broad phase called
  by KITE's surface sampler (`mesh.contains`). `build_kite_artifacts.py` now runs trimesh's ray_triangle_id on ray chunks;
  checked identical (contains with a fixed seed, all hits, first hits) to the original on a 16k-face watertight mesh.
- 2026-12-10 11:45 (before any s13000000 run; no LEAP live result exists): artifacts built per hand (jobs 770219-770223,
  10-16 GB peak each, 38-90 min), merged (770229); leap_kite_artifacts.json SHA256 bccd3858c248659d... Checks (770230,
  checks/checks.json): all 5 hands pass F1-F4 (F2 max 4.9e-8 to 5.8e-8 m). Entry rule (any row lifts in at least 1 of
  the 5 check episodes; 40 check runs per hand = 8 rows x 5): lifts / successes are leapnom 3 / 2, leapfs 1 / 0,
  leapjc 10 / 7, leapgeo 17 / 14, leapcomb 1 / 0. All 5 hands enter; s13000000 runs submitted for all 5 x 4 rows.
- 2026-12-10 15:45 (before any LEAP live result was read): 1,200 of the 2,000 s13000000 runs never started. Every run on
  jjs533-compute-01 (leapnom, leapjc) and dgx2-compute-01 (leapcomb) stopped at KITE start-up with "Cannot initialize a EGL
  device display" (KITE renders the episode video); the run wrapper still wrote its done marker. leapfs (shmatikov-compute-02)
  and leapgeo (dean-compute-02, then dutta-compute-01 after preemption) ran all 800 runs. The first readout attempt (laptop)
  read no result: every run failed to load (the traces point to the cluster's contacts file), so the readout runs on the
  cluster. The 1,200 failed run folders are moved to s13000000/failed_egl/ (kept, not deleted) and the same hand x row x
  episode runs are resubmitted from the same commit's code with those two nodes excluded. No episode, seed, row or rule
  changes; a run that never started has no outcome, so this is not a second draw.
- 2026-12-11 00:20 (after a first readout, recorded in docs/leap_live_readout_attempt1.md): 512 runs ended at the run
  wrapper's 30-minute wall-clock limit (rc=124) with no trace, so they have no outcome: on leapnom, leapjc and leapcomb
  exactly the first 160 queue items of each hand (all 100 bnew_tail_s1 runs and the first 60 bw1_s2 runs), when the three
  rerun jobs started together on one node (samitha-compute-01, ~96 concurrent episodes); and 32 leapgeo rt1_s0 runs around
  that job's preemption. The same rows ran without timeouts on leapfs and leapgeo on other nodes, so the cause is node
  load, not the decoder. The readout stopped those 4 hands, as written. The completed cells (including the 1,488 runs that
  finished) were seen in attempt 1. Rule fixed now, before the rerun: exactly the 512 runs listed in
  docs/leap_live_rerun_timeouts.txt (hand, row, episode) are moved to s13000000/failed_timeout/ and rerun, same code,
  episodes and rows, one hand per job with 16 concurrent episodes; no completed run is rerun or replaced. Then the
  committed readout runs unchanged. Grade: the named test stays as planned; the readout notes that partial results were
  seen before these 512 runs finished.
- 2026-12-11 00:40 (replaces the 00:20 rule before anything was moved or rerun; the outcomes of the 512 runs are still
  unread): checked on the cluster, all 512 runs finished their episode (rollout_trace.npz, the score file and KITE's
  "mean score" line are present); the 30-minute limit hit the post-processing step contact_lag.py (no lag/ folder), which
  the readout needs. Rerunning would replace an existing outcome with a second draw, so instead: for exactly these 512
  runs, contact_lag.py is run on the saved trace (deterministic analysis, no simulation), the original done file is kept as
  done.timeout, and done is rewritten as rc=0 with a postprocessed_20261211 marker. Nothing is moved, no episode is rerun,
  the readout runs unchanged.
- 2026-12-12 (Simon: KITE's number on nominal LEAP for the report table; before any KITE-row run): KITE row on the
  nominal hand only. Row kite_b0ds = B0-ds, KITE's LEAP head trained on the dataset's nominal-hand examples (the "KITE /
  B0" baseline of docs/training_plan.md; ~/GRILL/getkite_runs/leap_head/cluster_kite_code/b0-ds/best.pt). It runs through
  the J1 adapter with the decoder call swapped (KiteLeapRolloutAdapter): same inputs as the GET rows; KiteHead's LEAP
  frame and joint mapping; hand tokens = KITE's own LEAP template (the G4 setting). KITE's leaphand assets are copied
  (checksum-verified) into the LEAP sim root after checking that the 5 LEAP hands and barrett resolve to the same asset
  keys. Gates before the runs: G1 scripts/eval_kite_head.py through this root reproduces b0-ds.g4.json (contact_mm within
  0.01 mm, same examples); G2 shipped episodes 0-4 finish; G3 F3-K on shipped episode 5 (check_kite_leap_adapter.py,
  F3's tolerances, intents and both psi). Then 100 runs of s13000000 on leapnom, paired with the 4 GET rows. Readout:
  kite_shadow_live_readout.py --hand leapnom --kite-row kite_b0ds (Wilson; KITE vs each GET row: discordant counts,
  exact McNemar, Newcombe). Grade B: fresh episodes, but a comparison not named in advance, added after the GET results
  were read.
- 2026-12-12 (gates of the KITE row, before any s13000000 KITE-row run): name resolution unchanged for the 5 LEAP hands
  and barrett with leaphand added (leaphand_right -> dro/leaphand/leap_hand_right_extended); asset copy checksum-equal.
  G1 passed (job 857661): eval_kite_head.py through the LEAP sim root gives contact_mm within 5.3e-6 mm of b0-ds.g4.json
  (1,000 examples each). G2/G3 passed (job 857716): shipped episodes 0-5 all finished (120 steps, rc=0); F3-K on episode 5:
  intents equal, both psi re-encode to 7.9e-5, offline B0 path errors t 5.7e-8 m, R 6.4e-7, qc 7.5e-7; the live hand's
  coordinate order equals KITE's LEAP joint order. (Shipped outcomes as run: 0 of 6 successes.) s13000000 runs submitted.
