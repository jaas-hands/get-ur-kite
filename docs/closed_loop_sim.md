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
