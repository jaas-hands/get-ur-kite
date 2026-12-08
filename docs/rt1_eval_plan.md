# RT-1 (rt1_s0, rt1_s2) under the CF-3e protocol (predeclared, 2026-12-08)

Owner: Simon (evals). Branch `eval/new-models`. Written and pushed before any rt1 result of this plan exists; changes go in
the Amendment log only.

## Models

Aryan's side, handed over Dec 8 (Drive folder `1MxCrRgR7NSrF31rgPCjjAVd6bjG8Nh91`, README sha256 f7d5073b…): BW-1-size
J1 decoders trained exactly like BW-1 s0 / s2 (100k steps), plus 85 real-task tuples per step, (z_t, q_prev_t) labelled
with KITE's decoder output on Barrett and Allegro (seed set s30000000): half from KITE-driven rollouts, half from BW-1
s2-driven rollouts with KITE's decoder called on the same states (one DAgger round). Checkpoint `snap_100000_raw`, no
selection. For diagnostics, not a delivery candidate (Aryan).

| row | parent | slim sha256 (Aryan) | eval file sha256 (`outputs/runs/eval/<row>/best.pt`) |
|---|---|---|---|
| rt1_s0 | bw1_s0 | d6b9eade… (original ee89d44f…) | 7703640a… |
| rt1_s2 | bw1_s2 | 40a531e9… (original 8aa3d993…) | 45f71756… |

Both slim files match Aryan's SHA256SUMS. `scripts/eval_new_models/import_rt1.py` converts them to the J1 eval format of
eval/bw1_s* (model = raw weights; model_config and set_config equal to the parent's, checked). The configs also carry
Aryan's training-data keys (traj_*) and keys his README calls inactive defaults (cl_*, start_open_*, start_tail_*).

## Split with the task-policy session

Everything under KITE's task policy (T1 gain/drift probe, plain J1 and calls3 on Barrett / Wuji / Allegro), which is what
Aryan asked for first, is run by the task-policy session (getyourkite-7d, branch policy/interaction, team-only results).
This plan covers the tests without the policy, as for every earlier candidate.

## Tests (the same code, data and settings as docs/new_models_eval_plan.md and docs/shadow_offline_plan.md)

- **A, offline kite_code:** `run_offline.sh rt1_s0 rt1_s2` (val + the 4 LEAP test splits, 2,000 examples per hand, our
  metric). Descriptive, next to bw1_s0 / bw1_s2 and the other rows.
- **B, new families offline (validation records):** `run_new_family_eval.py --rows bw1_s0 bw1_s2 rt1_s0 rt1_s2 --external
  --refs bw1_s0 bw1_s2` on the stage-1 Shadow records and the 7 external hands, starts x1 and x3. The parents are rescored
  in the same run (their numbers must equal docs/shadow_stage1_all.json; a mismatch is a stop point). Paired bootstrap
  difference rt1 minus same-seed BW-1, report only. The fresh Shadow stage-2 records are **not** used: that plan scored
  them once and allows no added rows.
- **C, Barrett closed loop:** `run_closed_loop.sh rt1_s0 rt1_s2`, shipped episodes 0-99, recorded oracle intents, 1 call per
  step, mjlab on the laptop GPU, Janice's runner at e1bb7a8 (patched) as for every earlier row.
  Primary pairs: rt1_s0 vs bw1_s0 and rt1_s2 vs bw1_s2, exact McNemar, two-sided, per seed (never pooled). Also vs KITE
  (73/100) and CF-3e s0. **Descriptive only:** the shipped episodes have been looked at many times; nothing here selects a
  model. Aryan's s12000000 numbers have already been used to judge these models.

## Readout

`scripts/eval_new_models/rt1_readout.py` (committed with this plan) -> outputs/new_models/rt1/readout.{md,json}, then
docs/rt1_readout.md. Results go to the public hub (New models section) and Simon's Tab, as for the earlier rows.

## Compute, order, stop points

Laptop (RTX 5050): A (minutes), B (minutes), C (~25 min per row). Order A, B, C. Launch only from the pushed commit.
Stop and ask Simon if: a SHA256 differs; the parents' rescored B numbers differ from docs/shadow_stage1_all.json; more than
2 % of closed-loop episodes crash; anything would need a change to this plan.

## Amendment log
- 2026-12-08 04:45 (record of facts): A, B, C finished from snapshot cbc25b6 (A 00:54-01:39, B 01:39, C 01:39-02:30; all rc=0,
  Barrett 100 / 100 episodes per row, no crash). B identity check passed: bw1_s0 / bw1_s2 rescored equal
  docs/shadow_stage1_all.json on all 8 hands and both starts. Readout docs/rt1_readout.md (rt1_readout.py, unchanged).
