# Live sim on new hands (NH)

This page explains how to run our decoders in KITE's live simulator (Objects-Placing) on hands outside KITE's set, and what
the first study found. It is for evaluation only. The full predeclared plan and its decision log are in
[newhand_live_proposal.md](newhand_live_proposal.md). Results are in [`checks/nh-stage2/`](../checks/nh-stage2/).

## Hands

The 7 external evaluation hands of the offline guard are Ability, Inspire, XHand, Schunk SVH, MetaHand, Sharpa Wave and
Tetheria Aero ([external_hands.md](external_hands.md)).

- 5 of them run live: **Inspire, Aero, Sharpa, MetaHand and Schunk**.
- **Ability and XHand were dropped at stage 1.** No model lifted the object in any of their 35 check rollouts, although
  every rollout reached contact. A hand enters only if at least one model lifts in at least 1 of 5 shipped episodes.
- **There is no KITE reference row on these hands.** KITE's released decoder has no head for them, so every comparison is
  between our models.
- LEAP bodies are not supported. A held-out LEAP stage was planned and then cancelled, so the runner guard refuses LEAP names.

## How it works

KITE's runtime is patched by additions only. Barrett, Wuji and Allegro are byte-identical before and after the patch (check
F0 below).

- **Physics:** every new hand is built by Wuji's floating-hand builder: same gravity compensation, integrator, contact
  settings, joint dynamics and controller block. There is no per-hand tuning.
- **Contact:** contact is on the source model's collision geoms, with Wuji's friction and condim.
- **Coupled joints (mimic):** the decoder works in the offline bank's independent coordinates. Our J1 adapter expands
  couplings (child = offset + multiplier × parent) when commanding the sim, and reads the parents back when building the
  state.

Code (all in `scripts/closed_loop_sim/newhand/` unless noted):

| File | What it does |
|---|---|
| `apply_kite_patch.sh` | Applies `kite_patch/nh_kite_runtime.patch` to the sim root's KITE clone (KITE must be at `1361595`, otherwise clean; the patch sha256 is checked), then generates the hands' files, sha256-checks them against `nh_assets_sha256.txt`, and installs or builds KITE's surface artifacts |
| `make_kite_hands.py` | Writes each hand's sim MJCF, robot-model URDF and template, start pose, rollout config and registry entry (new files only) |
| `build_kite_artifacts.py` | Builds KITE's own surface artifact per hand: about 2 min and up to ~14 GB RAM per hand |
| `kite_artifacts.json` | sha256 of the artifacts we built; yours should match |
| `check_f1.py`, `f0_compare.py`, `f0_runs.sh`, `stage1_report.py` | Stage-1 checks and the per-hand verdict (below). `f0_runs.sh` has our local paths in it; treat it as a template |
| `../run_episode.sh`, `src/getkite/closed_loop/j1_rollout_adapter.py` | Already on this branch: `--hand inspire` and the other new hands, our adapter, mimic expansion |
| `../bw1/readout.py newhand` | The stage-2 readout (rows fixed to the study's rows; adapt the row list for other models) |
| `../bw1/one.sh` | Runner guard: `BW1_JOB=newhand` may use s8000000 with an external hand only |

## Running it

1. **Hand adapters.** Run `scripts/decoder/external_hands/fetch_assets.sh`, then `make_hand_adapter.py`, as in
   [external_hands.md](external_hands.md). This gives `$GETKITE_EXTERNAL/<h>_adapter/`: the extended URDF (floating base +
   6 virtual joints, couplings as `<mimic>`) and the surface template. These are the same files the offline guard uses.
2. **Patch KITE in your sim root** (the root from [closed_loop_sim.md](closed_loop_sim.md), holding `env.sh` and `kite/`):
   ```bash
   bash scripts/closed_loop_sim/newhand/apply_kite_patch.sh <sim root> $GETKITE_EXTERNAL <SPIDER robots dir> <Menagerie dir> BUILD:<out.json>
   ```
   - `BUILD:` builds KITE's artifacts. Do it once, on a machine with ~16 GB free RAM; it prints `NH_KITE_READY` when done.
   - After that, pass a directory holding the built artifacts instead of `BUILD:...`, and they're sha256-checked against
     `kite_artifacts.json`.
   - If the generated hand files don't match `nh_assets_sha256.txt`, the inputs differ from ours: stop and compare
     before running anything. Our inputs' sha256 is in `nh_inputs.sha256`.
3. **Run an episode:**
   ```bash
   bash scripts/closed_loop_sim/run_episode.sh <sim root> <ep> <out dir> <checkpoint.pt> --hand inspire --adapter ours --contacts <contacts .pt> --reset <reset .pt>
   ```
   - The hand names are `ability`, `inspire`, `xhand`, `schunk`, `metahand`, `sharpa` and `aero`.
   - Use 1 decoder call per step, as in all our live results.
   - Drop `--contacts` and `--reset` to use KITE's shipped episodes.
4. **Readout:**
   ```bash
   python scripts/closed_loop_sim/bw1/readout.py newhand --out-root <dir holding runs/<hand>/<row>/<ep>/> --report <out.md> --hands inspire aero sharpa metahand schunk --offline <external_hands_guard.json>
   ```
   It reports exact McNemar paired by hand and episode, Wilson intervals, failure stages and the mechanism columns.

## Checks before trusting a new hand

Run these before any readout. If a hand fails any of them, drop it and report it; don't tune anything to make it pass.

- **F0, no regression:** Barrett episode 55, and Wuji / Allegro shipped episodes 0-2 (KITE and bnew_tail_s0), give
  byte-identical traces, actions and results before and after the patch (`f0_compare.py`).
- **F1, load:** the hand loads in KITE's runtime and MuJoCo, and its actuated joints map one-to-one onto the offline bank's
  coordinates (`check_f1.py`).
- **F2, geometry:** live surface points and normals equal the bank's at 8 random poses, max 2e-5 m.
- **F3, adapter identity:** `scripts/closed_loop_sim/check_j1_adapter.py` on a recorded run. Live predictions must equal the
  offline J1 inference on the same states (t <= 1e-5 m, R <= 1e-4, qc <= 1e-4).
- **F4, sanity:** shipped episodes 0-4 for each row finish with no crash and no non-finite state, action or score; plus the
  lift entry rule above.

## Results so far (stage 2, set s8000000, 100 episodes per hand, 1 call per step)

Successes out of 100. This was report-only, with two predeclared tests.

| Model | Inspire | Aero | Sharpa | MetaHand | Schunk | Pooled /500 |
|---|---|---|---|---|---|---|
| B-new + tail s0 | 48 | 22 | 16 | 10 | 35 | 131 |
| B-new + tail s0, wrist 1.5× | 36 | 14 | 19 | 12 (of 99) | 29 | 110 (of 499) |
| BW-1 s2 | 47 | 21 | 29 | 10 | 42 | 149 |
| BW-1 s3 | 52 | 19 | 15 | 16 | 32 | 134 |
| BW-1 precision fine-tune (PF) s2 | 29 | 21 | 30 | 21 | 34 | 135 |
| BW-1 precision fine-tune (PF) s3 | 73 | 12 | 46 | 23 | 30 | 184 |
| CF-3e s0 | 0 | 7 | 18 | 1 | 5 | 31 |

- **P1, BW-1 (s2 + s3) vs B-new + tail s0:** 283 vs 262 over 1000 pairs, p 0.254 (Holm 0.254). Not significant: BW-1's
  extra offline error on new hands did not show up as a live loss.
- **P2, PF (s2 + s3) vs BW-1 (s2 + s3):** 319 vs 283, p 0.038 (Holm 0.075). Not significant after Holm.
  - PF is better on Sharpa (p 0.0002) and MetaHand (p 0.020).
  - Most of the gain is one seed (PF s3 on Inspire, 73 vs 52).
- **Wrist 1.5× is not a gain on new hands:** pooled 110 vs 131, p 0.064. It is worse on Inspire (p 0.036), although it
  helped on Barrett.
- **CF-3e nearly fails live on new hands:** 31 of 500. On Inspire it fails at the contact stage in 94 of 100 episodes, and on
  the other hands it often never closes its fingers after touch.
- **Offline vs live:** offline near-goal error doesn't rank models by live success on these hands. Spearman rho is -0.12 to
  0.60 per hand, none significant.
- **Fingers:** they often never close after touch (Sharpa, Schunk and Aero especially). This is the same weakness as on Wuji.
- **Lost run:** one run crashed (MetaHand, wrist 1.5×, after a cloud machine was reclaimed). It is listed as a crash, not
  dropped silently.

Files:
- `checks/nh-stage2/NH.md`: per-hand tables with failure stages, touch-to-close, max flex after touch, wrist step and
  overshoot flags.
- `NH.json`
- `NH_per_run.csv`: one row per episode.
- `offline_merged.json`: the offline numbers used for the link.

## Episode sets

- **s8000000 is used:** the external hands have been run on it, so it is now selection data for these hands.
- **Any new claim on new hands needs a fresh set.** Make it with `scripts/closed_loop_sim/fresh_set/`.
- **The final reported number** needs one more set that nobody has looked at, scored once at the end.
