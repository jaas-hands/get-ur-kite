# Live closed-loop simulator (Janice's Oracle-Intent rollout) on a Linux CPU machine

Janice's Barrett Objects-Placing rollout (`cf3e-evaluation` 00341fe; `docs/CF3E_ROLLOUT.md` and
`docs/EPISODE55_ANALYSIS.md` there) feeds each decoder the saved oracle intent at every control step (20 Hz, 120 steps) and runs
the hand in MuJoCo. These scripts set it up off her Mac so the same rollouts can be run anywhere. The code they run stays on her
branch (read-only); nothing here changes it.

| script | does |
|---|---|
| `scripts/closed_loop_sim/setup_sim.sh <ROOT> [<decoder_dir>]` | clones getkite @ 00341fe, KITE @ 1361595, the dataset repo @ 83d9516; Python 3.10 venv with KITE's pins and CPU torch 2.9.1; CPU build of KITE's vendored pytorch3d; KITE assets (runtime, examples, decoder) sha256-checked; writes `<ROOT>/env.sh` |
| `scripts/closed_loop_sim/run_episode.sh <ROOT> <ep> <out> [ckpt\|kite] [--video]` | one decoder, one episode, with the per-step trace; prints success / staged score |
| `scripts/closed_loop_sim/verify_ep55.sh <ROOT> <cf3e_long_hf/best.pt>` | reruns episode 55 with KITE and CF-3e s0, compares with her numbers, prints PASS/FAIL |
| `scripts/closed_loop_sim/requirements.lock.txt` | pip freeze of the env that reproduced her results |

Env: `<ROOT>/env.sh` sets `KITE_ROOT`, `GETKITE_KITE_ROOT`, `PYTHONPATH=<ROOT>/gk/src:<ROOT>/gkd`, `OMP_NUM_THREADS=1`,
`OPENBLAS_NUM_THREADS=1`, `WANDB_MODE=disabled`, `MUJOCO_GL=egl` (software EGL via Mesa; no GPU). One episode takes about
12-20 s on one core, so run episodes as parallel processes. Headless runs need `--record` (otherwise `demo_task.py` opens a GLFW
viewer); `run_episode.sh` records at 320x240 unless `--video` (960x640). Software EGL prints a harmless `EGLError` from
`GLContext.__del__` at exit.

Tested 2026-11-29 from a fresh directory (setup 4 min 17 s on 4 vCPU, mostly the pytorch3d build; verify 44 s): PASS.

## Expected verify output

```
kite  success True score 100.00%  lag 5-35 mean 22.835 max 32.496 first>=40 None  ok
cf3e  success False score 2.83%  lag 5-35 mean 96.171 max 161.920 first>=40 7  ok
verify_cf3e_rollout passed: True
PASS
```

Janice's Mac: KITE 100%, 22.835 / 32.496 / never; CF-3e s0 2.84%, 96.170 / 161.919 / step 7 (lag = `contact_before_mm` in
`analysis/per_step.csv`, steps 5-35).

## Known differences from her Mac (2026-11-29)

- Intents and requested contacts are identical. KITE's states are bit-identical up to step 47, then differ by at most
  0.32 mm / 7.9e-4 rad (wrist) and 0.006 rad (fingers), after the lift, mostly at steps 100-119. CF-3e's differ by at most
  0.005 mm / 1.5e-4 rad. Staged score 2.83% vs 2.84%. This is float divergence between platforms (CPU math libraries), not a
  setup difference; `verify_cf3e_rollout.py` passes with the same error levels as hers.
- Her `.venv-mac` has no lock, so her exact versions are unknown. Ours follow KITE's `requirements.txt` pins (mujoco 3.8.0,
  numpy 2.2.6, scipy 1.15.3, ...) except torch/torchvision (2.9.1+cpu / 0.24.1+cpu instead of +cu128); nvidia-*, triton,
  manotorch and chumpy are not installed (CUDA / MANO only).
- Tracking in the sim (episode 55, before first contact): wrist translation executes ~0.65 of each request linearly up to
  30 mm; wrist rotation executes ~0.23 of small requests but saturates at ~3-4 deg per step for large ones.

## Wuji and Allegro (our hand-agnostic J1 adapter)

`run_episode.sh ... --hand wuji|allegro` runs `scripts/closed_loop_sim/demo_task_j1.py`: Janice's `demo_task.py` flow
(imported read-only from `<ROOT>/gk/scripts`) with `getkite.closed_loop.j1_rollout_adapter.J1RolloutAdapter`, a
generalised copy of her Barrett-only `CF3eAdapter`, and a generalised copy of her `ExecutionTrace`. Her files are not
changed and nothing is imported from her branch's `src/`; this repo's `src/` is put first on `PYTHONPATH`. The Barrett
path (no `--hand`, or `--hand barrett`) still runs her script and adapter unchanged.

- Hand files: whatever KITE's runtime loads for the manipulator (`wujihand_right`: `assets/spider_robots/wujihand/right_floating.urdf`
  + `surface_template_graph_n4096_998694447d62.pt`; `allegro_right`: `assets/ohra_urdf_robot/allegro/allegro_hand_right_extended.urdf`
  + `surface_template_graph_n4096_ddcc74fe8fec.pt`; Barrett as before), checked against the adapter's table; these are
  the files our benchmark banks use.
- Joint order: KITE's action order (`pk_chain` names after the six virtual joints), the same as the order exported
  with our training / held-out records for all three hands.
- Mimic joints: KITE's `RobotModel` never parses `<mimic>`; every actuated joint is an independent action. Barrett's
  URDF declares 4 mimics (ignored, as before); Wuji's and Allegro's declare none. `ignore_mimic=True` for every hand.
- Guard: her `check_fk` unchanged (4096 points / normals vs KITE's FK at 8 random poses, 2e-5): max 5.3e-8 m (Barrett),
  5.8e-8 m (Wuji), 5.5e-8 m (Allegro). A rotated joint order fails it by ~0.13-0.15 m.
- `contact_lag.py --run OUT`: her `contact_before_mm` (steps 5-35 mean / max / first >= 40) for any hand, from KITE's
  built-in `rollout_trace.npz`; identical to her `analyze_oracle_trace.py` on Barrett episode 55.
- `check_j1_adapter.py --run OUT`: the run's predictions vs our benchmark's J1 inference path (bank built as the
  benchmark builds it) on the recorded states; max errors ~4e-8 m (t), 2e-6 (R), 9e-7 (qc) on Wuji / Allegro.
- On Barrett episode 55 the new adapter is bit-identical to hers (actions, states, score 2.83%, lag 96.171 / 161.920 / 7).
