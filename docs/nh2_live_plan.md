# NH2: all candidate seeds live on new hands, on a fresh episode set (predeclared, 2026-12-02)

Owner: Simon (evals). Branch `eval/new-models` (with eval/live-candidates 310e430 merged: the new-hand live sim of PR #3).
Written and pushed before any result in this plan exists; changes go in the Amendment log only.

## Question

Aryan's side's new-hand study (NH, docs/newhand_live.md, set s8000000) ran 7 rows on the 5 external hands that work live,
but only B-new + tail s0 and BW-1 s2 / s3 of the candidates. How do **all** candidate seeds (B-new + tail s0-s2, BW-1
s0-s3) and CF-3e s0 do live on these hand families, on a set nobody has seen, and how do they compare with KITE on KITE's
own hands on the same episodes?

## Episode set

- **s11000000**, new, made with `scripts/closed_loop_sim/fresh_set/gen_set.sh` (KITE's generator and encoder, the shipped
  test set's objects and counts). s10000000 stays reserved for Aryan's side; s12000000 / s12100000 are left alone.
- Seeds: 11,000,000 + object index x 100,000 + attempt, no overlap with any earlier set or training (< 0.52e6).
- Only the validator verdict and the SHA256s are read before the readout.
- **Status after this plan:** s11000000 becomes selection data for every hand it is run on. A final reported claim needs
  one more set (proposed s13000000, not generated) scored once at the end.

## Rows (1 decoder call per step, our J1 adapter, no run-time scaling)

| row | checkpoint (run_dir, sha256 as in docs/new_models_eval_plan.md) |
|---|---|
| bnew_tail_s0, bnew_tail_s1, bnew_tail_s2 | eval/bnew_tail_s{0,1,2} |
| bw1_s0, bw1_s1, bw1_s2, bw1_s3 | eval/bw1_s{0..3} |
| cf3e_s0 | cf3e_long_hf (282f36ff…) |
| kite | KITE's released decoder: Barrett, Wuji, Allegro only |

## Hands and parts

- **Part A (new hands):** Inspire, Aero, Sharpa, MetaHand, Schunk (the 5 that passed NH stage 1; Ability and XHand were
  dropped there and are not re-tested). 8 rows x 5 hands x 100 episodes = 4,000 runs.
- **Part B (KITE's hands, same set):** Barrett, Wuji, Allegro, 9 rows (with KITE) x 3 x 100 = 2,700 runs. This gives the
  new seeds fresh-set numbers next to KITE, replacing the shipped-set Barrett numbers as the reference.
- **Part C (Shadow, exploratory, gated):** Shadow built by NH's fixed rules (Menagerie `shadow_hand/right_hand.xml`, Wuji's
  floating-hand builder, no per-hand tuning) and checked with NH stage 1 (F0-F4 on shipped episodes 0-5; enters if any row
  lifts in at least 1 of 5). If it enters: the 8 rows x 100 episodes of s11000000. A KITE row on Shadow (B4-Shadow, docs/
  shadow_offline_plan.md) only if an adapter for KITE's head in the live sim passes an identity check like F3; that would be
  added by amendment before any Shadow live result.

## Checks before any readout (as docs/newhand_live.md)

- Sim root: `setup_sim.sh`, then `newhand/apply_kite_patch.sh` with KITE's surface artifacts SHA256-checked against
  `newhand/kite_artifacts.json`, and the generated hand files against `nh_assets_sha256.txt`. A mismatch is a stop point
  (our rebuilt external-hand records already differed on 4 hands; the adapters may too).
- F0 (Barrett ep 55, Wuji / Allegro shipped eps 0-2 byte-identical before / after the patch), F1-F4 per new hand, as NH.
- `verify_ep55.sh` and `check_j1_adapter.py` on one run per hand.

## Readout and statistics

- Per hand and row: successes / 100, Wilson 95 %, failure stages, touch-to-close and the other mechanism columns
  (`bw1/readout.py newhand`, row list adapted).
- **Primary (P1), replication of NH's P1:** BW-1 (s2 + s3) vs B-new + tail s0, exact McNemar with discordant pairs summed
  over the 5 Part-A hands and both seeds, two-sided, p < 0.05. (NH on s8000000: 283 vs 262, p 0.254.)
- Secondary, reported, no pass/fail: every row vs CF-3e s0 and vs B-new + tail s0 per hand and pooled over Part A; on Part B
  every row vs KITE per hand. Seeds are reported separately and never pooled outside P1.
- Exploratory: offline-live link per hand (offline numbers from docs/shadow_stage1_all.json), seed spread.

## Compute, order, stop points

- Laptop (16 threads, 15 GB): sim root, fresh-set generation, F0-F4, then the runs, about 8-10 processes in parallel
  (~6,700 runs x ~25 s / 9 ~= 5 h). KITE's surface artifacts for the new hands need ~14 GB RAM each, so they are built
  on a cluster CPU node and copied, SHA256-checked.
- Order: checks -> Part B -> Part A -> Part C stage 1 -> Part C runs (if it enters). Launch only from pushed commits;
  the runner guard (`bw1/one.sh`) gets a job `nh2` that allows only s11000000 with the hands above.
- Stop and ask Simon if: any asset SHA256 or F0-F4 check fails; more than 2 % of runs crash; the set's validator fails;
  anything would need a change to this plan.

## Amendment log

- 2026-12-02 13:20 (record of facts; stop point reached, no result exists): cluster setup (job 462736) built the sim root
  (setup_sim.sh done) but `apply_kite_patch.sh` refused: the generated hand files differ from nh_assets_sha256.txt
  (350 files OK; the trimesh-exported .obj meshes of all 7 hands, 6 surface templates (.pt) and nh_hands_registry.json
  differ). Part A and Part C are on hold until Simon decides (Aryan's files, or functional checks in place of the byte
  check). The fresh-set job (independent of the hand files) was resubmitted on its own.
- 2026-12-02 13:25 (Simon decided): ask Aryan for his generated hand files and built KITE artifacts; Parts A and C wait for
  them and must then pass the byte check unchanged. Part B and the fresh set go ahead.
- 2026-12-02 15:30 (record of facts; no NH2 result exists): Aryan sent the files NH stage 2 ran on (`nh_kite_files.tar.gz`,
  sha256 0ff23ff7…, 466 files + per-file SHA256SUMS; `nh_inputs_v1.tar.gz`, sha256 ab589a37… = newhand/nh_inputs.sha256;
  VERSIONS.txt: Python 3.10.20, torch 2.9.1+cpu, trimesh 4.10.1, numpy 2.2.6, scipy 1.15.3, mujoco 3.8.0). Both downloads
  match his SHA256SUMS. Install as his VERSIONS.txt says (patch, extract, apply_kite_patch.sh must print NH_KITE_READY with
  the byte check unchanged), after the F0 "before" runs on the unpatched KITE. Part A goes ahead on the laptop sim root.
  Part C (Shadow live) stays on hold: his files cover the 7 external hands only, so a Shadow build cannot pass a byte check;
  it needs its own decision before any Shadow live run.
- 2026-12-02 16:00 (record of facts): laptop sim root (setup_sim.sh with uv-managed Python 3.10.22; torch 2.9.1+cpu, trimesh
  4.10.1, numpy 2.2.6, scipy 1.15.3, mujoco 3.8.0 as Aryan's VERSIONS.txt). verify_ep55: PASS (KITE 100 %, 22.835 / 32.496;
  CF-3e 2.83 %, 96.171 / 161.920). F0 before / after Aryan's files: 15 / 15 runs each, every npz / csv byte-identical, all 15
  scores json equal after normalising the output path (f0_compare.py normalises only /nh/f0/ paths; ours are /nh2/f0/).
  apply_kite_patch.sh with Aryan's files: NH_KITE_READY (459 files + 7 artifacts). Next: F1-F4 on the 5 hands with NH2's 8
  rows on shipped eps 0-5 (job nhs1), reported by scripts/eval_new_models/nh2_checks_report.py.
- 2026-12-02 16:20 (record of facts): F1-F4 on the laptop sim root with NH2's 8 rows, shipped eps 0-5 only (job nhs1):
  all 5 hands pass (F2 max 5.1e-8 to 7.6e-8 m; F3 passed; F4 40 / 40 finished each). docs/nh2_checks.json. F2/F3 use
  Aryan's adapters (nh_inputs/external), as his handover says.
- 2026-12-02 17:50 (record of facts; no s11000000 run yet): s11000000 generated on the cluster (collect + merge in job 466428,
  preempted during encoding; encode / validate / sha resumed with the same commands in job 467895, snapshot da7d839).
  Validator passed. SHA256: trajectories 88653381…, contacts e730e047… (full values in outputs/nh2_data/SHA256SUMS on the
  laptop and getkite_runs/nh2/genset_s11000000/SHA256SUMS on the cluster). Only these were read. Launch: Part B, then Part A,
  on the laptop (10 processes), from commit below.
- 2026-12-02 22:05 (record of facts; no NH2 result read): the laptop runner (xargs, 10 processes) was stopped at 21:47 when the
  Claude session ended. Done at that point: Part B 2,700 / 2,700 and Aero 800 / 800 (all rc=0). The 10 Inspire runs in
  flight kept running and finished at 21:57 (each: scores json exit_code 0, 120 steps, no failure, full traces), but their
  `done` markers were never written; the markers were restored from that evidence (no rerun). The remaining queue
  (Inspire, Sharpa, MetaHand, Schunk) is restarted from the same snapshot (2172d16) with setsid, detached from the session.
- 2026-12-02 23:15 (record of facts; no NH2 result read): one crash so far, inspire / bw1_s3 / ep 6, rc=137: the kernel's
  out-of-memory killer at 23:05:40 (laptop 15.5 GB, 10 parallel runs of ~1.4 GB plus contact_lag). It stays a crash in the
  readout (reported, left out of the tests, not rerun), as NH's precedent. To lower the risk, the runner's parallelism was
  reduced from 10 to 8 with SIGUSR2 to xargs (no run interrupted). Plan stop point: more than 2 % crashes.
- 2026-12-03 01:25 (record of facts; no NH2 result read): correction to the 23:15 entry: the SIGUSR2 never reached xargs (the
  runner kept 10 processes). A second out-of-memory crash followed: inspire / cf3e_s0 / ep 13, rc=137 (2 crashes in 5,290
  finished runs, 0.04 %). Paused at 01:21 because Simon needs the laptop: runner, wrappers and simulations stopped (wrappers
  first, so no `done` marker was written by the stop). Finished: Barrett / Wuji / Allegro 900 each, Aero / Inspire / MetaHand
  800 each, Schunk 190. Interrupted without any output (scores file absent): schunk / bnew_tail_s1 / eps 90-99; their
  folders are deleted before resuming, so they run once from the start. Not started: Schunk 600 more, Sharpa 800.
  Resume with NH2_JOBS=8 (memory), from the same snapshot 2172d16, detached (setsid).

- 2026-12-04 (record of facts, then Simon's decision): the runner finished all 6,700 runs on 2026-12-03 (resumed 03:28 with 8
  processes from snapshot 2172d16; the 10 interrupted schunk / bnew_tail_s1 / eps 90-99 folders were deleted first and ran
  once). Crashes: the 2 out-of-memory runs only. The committed `nh2_readout.py` (0fd8d8f) accepts a done marker only if it is
  exactly `rc=0`, so it counted the 10 Inspire bnew_tail_s0 runs whose markers were restored on 2026-12-02 22:05 (eps 0, 1,
  10-17; marker text `rc=0 (marker restored ...)`) as crashes, contrary to that amendment. Both readouts were shown to Simon:
  as committed, P1 979 pairs, 149 vs 103, p 0.0045; with the 10 runs counted, 999 pairs, 151 vs 103, p 0.0031 (all 10 runs
  failed; every success count is the same). Simon chose the second as the record: `nh2_readout_restored.py` runs
  `nh2_readout.py` unchanged and reads only those 10 markers as `rc=0` (no file on disk changed). The as-committed output is
  kept next to it (docs/nh2_readout_as_committed.md). s11000000 is now selection data for all 8 hands.
- 2026-12-08 (Simon's decision; no Shadow live result exists): Part C goes ahead with option (a). Shadow cannot pass a byte
  check (Aryan's files cover only the 7 external hands, so no reference build exists); its gate is NH's functional checks
  F1-F4 plus the lift entry rule, unchanged. The KITE row (B4-Shadow in the live sim) is deferred: Simon may train or add it
  later; it would get its own amendment and identity check, and it would come after the GET Shadow results exist (stated
  here so that this order is on record). Build, as NH's fixed rules: Menagerie `shadow_hand/right_hand.xml` (commit 370c439,
  outputs/external_assets), root `rh_palm`, Wuji's floating-hand builder (`make_kite_hands.py`, unchanged rules; Shadow added
  as a Menagerie hand), no per-hand tuning. The adapter is the offline one of docs/shadow_offline_plan.md (URDF, template,
  J1 = J2 couplings), staged under NH's file names with identical bytes (`scripts/eval_new_models/stage_shadow_nh.py`).
  Separate sim root `outputs/nh2_sim_shadow` (a copy of the NH2 root's KITE clone; the NH2 root and Aryan's 7 hands stay
  untouched); KITE's own surface artifact for Shadow built on the laptop with `build_kite_artifacts.py`, sha256 recorded.
  Then stage 1 (job nhs1, shipped eps 0-5, 8 rows: F1-F4 and the entry rule), and if Shadow enters, the 8 rows x 100 eps of
  s11000000 (job nh2, which already lists shadow). Readout per row: successes / 100, Wilson 95 %, failure stages
  (bw1/readout.py nh_table); exploratory: Spearman of offline corr_mm x1 (docs/shadow_stage1_all.json) vs live success. No
  primary test: Part C is exploratory and s11000000 is selection data.
- 2026-12-08 04:45 (record of facts; no Shadow live result exists): on the laptop, KITE's surface-artifact build for Shadow
  was killed by the out-of-memory killer (rc 137, 02:41, ~11 GB were free). My chained script then started the stage-1 checks
  anyway (a script error: it did not stop on the failed build): check_f1 and all 41 check rollouts were killed the same way
  (KITE builds the missing artifact at every load), no score file exists, and the laptop was unusable until 04:30. These
  folders are not results; they are deleted before the checks run again. Next: the artifact is built on a cluster CPU node
  (as for Aryan's 7 hands), sha256-recorded, copied to the Shadow sim root; the checks then run only if it exists.
- 2026-12-08 06:30 (record of facts, then Simon's decision; no Shadow live result exists): on the cluster, KITE's Shadow surface
  artifact built on a 400 GB node (job 709553, 27 min, peak RSS 334 GB; 64 GB was not enough, job 708931), sha256 656a6504…
  (getkite_runs/nh2_shadow/shadow_kite_artifact.json). The checks (job 709554) then failed at load for every run: KITE's robot
  model replaces any robot whose name contains "shadow" by a generated `<stem>_nobase.urdf` (forearm removed;
  robot_model.ensure_base_removed_asset), and our adapter accepted only our URDF path. Our URDF has no forearm; the copy has
  the same 29 links and 28 joints, element for element (sha256 12dfa4dd… vs ours 68601abd…: serialisation only). Simon chose to
  accept KITE's copy: `J1RolloutAdapter` (NH hands only; Barrett / Wuji / Allegro unchanged) accepts `<stem>_nobase.urdf` only
  if it is structurally identical to our URDF (`urdf_same_structure`), records both files (`urdf` = the bank's, `kite_urdf` =
  the one KITE loaded), and F2 / F3 still check the hand. The failed check folders hold no result and are deleted; the checks
  run again from the new commit.
- 2026-12-08 06:30 (record of facts): Shadow stage 1 on the cluster (job 711708, snapshot e116ad5, shipped eps 0-5, 8 rows):
  F1 pass, F2 max 4.7e-8 m, F3 pass, F4 40 / 40 finished; 1 lift in 40 rollouts, 0 successes (docs/nh2_shadow_checks.json).
  Shadow enters by the rule (a row lifts in at least 1 of 5). Next, as planned: the 8 rows x 100 eps of s11000000 on the
  cluster (job nh2, slurm/nh2_shadow.sbatch runs, same snapshot), then nh2c_readout.py.
- 2026-12-08 08:45 (record of facts; exploratory, s11000000 is selection data): the 800 Shadow runs (job 711879, snapshot
  e116ad5, lil-compute-01, 2 h 12 min) all finished, 0 crashes. nh2c_readout.py (docs/nh2_shadow_readout.md / .json):
  B-new + tail s0 / s1 / s2 0 / 9 / 10, BW-1 s0 / s1 / s2 / s3 6 / 4 / 1 / 4, CF-3e s0 3 (of 100 each). Most failures are at
  the lift stage. Spearman of offline corr_mm x1 vs live success over the 8 rows: rho 0.19, p 0.65. No primary test, no
  claim; the KITE row stays deferred.
- 2026-12-11 01:30 (Simon: "go ahead with the old episodes"; before any KITE-row run): the deferred KITE row of Part C.
  Row kite_b4 = B4-Shadow (docs/shadow_offline_plan.md: KITE's head and trunk retrained on 190k of our Shadow records, psi
  frozen; base ~/GRILL/getkite_runs/leap_head/shadow-b0-trunk-200k/last.pt, head ~/GRILL/getkite_runs/shadow_kite/b4/
  best_head.pt, the files of docs/shadow_stage2/kite_b4.json). In the live sim it runs through the J1 adapter with the
  decoder call swapped (src/getkite/closed_loop/kite_shadow_adapter.py): same hand bank, state mapping, coupling expansion
  and output checks as the GET rows; per step KITE's saved oracle latent and the state go through ShadowKite (the offline
  B4 mapping between our Shadow coordinates and KITE's DRO-Grasp Shadow configuration) and the B4 head. KITE's DRO Shadow
  assets come from a checksum-verified copy (see the next entry for where).
  Gates, in order, each before the next stage: (G1) offline: the B4 evaluation re-run through this loading path on the
  2,000 fresh Shadow test records reproduces docs/shadow_stage2/kite_b4.json (corr_mm and wrist_mm within 0.01 mm, x1 and
  x3); (G2) F4: shipped episodes 0-4 finish; (G3) F3-K on shipped episode 5 (scripts/closed_loop_sim/check_kite_shadow_
  adapter.py): saved intents = KITE's oracle latents, KITE's and B4's psi both re-encode them (<= 1e-4), the offline B4
  path on the recorded states reproduces the live predictions (t <= 1e-5 m, R <= 1e-4, qc <= 1e-4, couplings <= 1e-6),
  and the files equal the offline B4 evaluation's. No entry rule (KITE is a reference row). Then 100 runs of s11000000,
  the episodes the 8 GET rows ran on Dec 8, one call per step. Readout: scripts/eval_new_models/kite_shadow_live_readout.py
  (Wilson per row; KITE vs each GET row on the same episodes: discordant counts, exact McNemar p, Newcombe interval).
  Grade C (descriptive): the GET rows' results on these episodes were read on Dec 8. Jobs exclude the two nodes without EGL.
- 2026-12-11 02:10 (tooling; no KITE-row result exists, G1 never scored): a copy outside the sim root fails, because KITE
  names cached surface files by the asset path relative to its root (the existing DRO Shadow surface file would not be
  found; rebuilding it took 334 GB). The checksum-verified copy goes to the sim root's assets/dro_urdf_robot/shadowhand
  instead. Checked before adding it: with the folder added, nh_shadow_right, barrett, allegro and "shadow" resolve to the
  same asset keys and files; only shadowhand_right gains a match. The live hand's files are unchanged. The GET rows ran
  on Dec 8 without this folder.
- 2026-12-11 02:05 (gates of the KITE row; no s11000000 KITE-row run yet): G1 passed (job 821947): the B4 evaluation
  through the live loading path gives corr_mm 4.809 (x1) / 20.734 (x3), wrist_mm 5.058 / 18.497, equal to
  docs/shadow_stage2/kite_b4.json; the existing DRO Shadow surface file was found (not rebuilt). G2 and G3 passed (job
  822029): shipped episodes 0-5 all finished (120 steps, rc=0, no EGL error); F3-K on episode 5: intents equal KITE's
  oracle latents, KITE's and B4's psi re-encode them to 7.9e-5, offline B4 path errors t 1.3e-7 m, R 4.8e-7, qc 2.6e-7,
  couplings 0, hand files and B4 files equal. (Shipped-episode outcomes, recorded as run: 0 of 6 successes.) s11000000
  runs submitted.
