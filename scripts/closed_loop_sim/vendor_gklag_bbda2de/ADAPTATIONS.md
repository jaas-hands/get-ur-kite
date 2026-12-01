# Adaptations for the fresh s2000000 set (evaluation only; nothing trained or selected on it)

The vendored originals (`barrett_divergence.py`, `barrett_contact_rot_replay.py`) are unmodified (`SHA256SUMS`).
Adaptations are separate files here:

| file | what |
|---|---|
| `divergence_fresh.py` | copy of `barrett_divergence.py` + `--hand barrett\|wuji` (scores file name, FLEX indices per hand). Barrett results were produced with the unmodified original. |
| `contact_rot_replay_fresh.py` | copy of `barrett_contact_rot_replay.py`: (a) object from the scores file, not `obj_of(ep)`; (b) `j1_actions.npz` / `j1_adapter.json` when `cf3e_*` are absent (same keys); `--hand`; KITE runtime manipulator from the run's `kite_results_placing_<hand>.npz` (`wujihand_right` for Wuji); raw decoded vectors (`q_in`, `q_out`) kept per frame in `frames.json`. |
| `wuji_flex_supplement.py` | supplementary Wuji flexion readout from first touch (see its docstring for why). |
| `liftfail_report.py` | tables (REPORT.md) from the outputs. |

Inputs: the run dirs are reached through a symlink tree `<hand>_<system>/epNN -> fresh/runs/<hand>/<system>/<N>`, because
the scripts glob `ep[0-9][0-9]`.

## Wuji joint mapping (wujihand_right, right_floating.urdf; joint order from j1_adapter.json)

Order: 6 wrist dofs (virtual x y z roll pitch yaw), then `right_finger{1..5}_joint{1..4}` (index 6 + 4(f-1) + (j-1)).
URDF: for fingers 2-5, joint1 (axis y, -0.16..1.56 rad) is MCP flexion, joint2 (axis x, +-0.37 rad) is abduction, joints 3-4
(axis y) are flexion; finger1 is the thumb (joint1 0.05..1.60 / joint2: opposition/rotation; joints 3-4 flexion).
The literal mapping "FLEX = joints 2-4, SPREAD = joint 1" would count abduction as flexion and MCP flexion as spread,
so the URDF mapping is used:

- FLEX (14): right_finger{2,3,4,5}_joint{1,3,4} and right_finger1_joint{3,4}; indices [10,12,13,14,16,17,18,20,21,22,24,25,8,9]; + = more flexed.
- SPREAD (4): right_finger{2,3,4,5}_joint2; indices [11,15,19,23].
- Thumb joint1/joint2 are in neither set.

Any other mapping can be recomputed from `frames.json` (`q_in`, `q_out`).

Axes: the wujihand palm link is the wrist (virtual yaw) frame. x = palm normal (the side the fingers curl to; +y rotation of
an MCP joint moves a z-pointing finger to +x), y = across the palm (the flexion axis), z = along the fingers (finger bases
at z ~ 0.09 m). Barrett: the original's palm-frame x / y / z.

## Commands (scratchpad paths abbreviated: E = ep55 dir, L = symlink tree, O = output dir)

    python barrett_divergence.py --run L/barrett_bnew_tail_s0 --kite L/barrett_kite --out O/div_barrett_bnew_tail_s0
    python barrett_divergence.py --run L/barrett_cf3e_long_hf --kite L/barrett_kite --out O/div_barrett_cf3e_long_hf
    python divergence_fresh.py --hand wuji --run L/wuji_<sys> --kite L/wuji_kite --out O/div_wuji_<sys>
    python wuji_flex_supplement.py --run L/wuji_<sys> --kite L/wuji_kite --out O/wuji_flex_supplement_<sys>.json
    python contact_rot_replay_fresh.py --hand <hand> --runs L/<hand>_bnew_tail_s0 L/<hand>_cf3e_long_hf \
        --dec cf3e_s0=E/ckpt/cf3e_s0.pt cf3htail_s0=E/ckpt/cf3h_tail_hf.pt bnewtail_s0=E/ckpt/bnew_tail_s0.pt \
        --multistart cf3e_s0 cf3htail_s0 bnewtail_s0 --pre 20 --post 10 --out O/replay_<hand>
    python liftfail_report.py O

Checkpoints (sha256/16): cf3e_s0 = cf3e_long_hf 282f36ffc6945b69; cf3h_tail_hf s0 93a087655115ba41 (= S3 runs/cf3h_tail_hf/best.pt);
bnew_tail_s0 669553ced044d7f7. KITE 1361595, release.pt, cpu.

## Wuji replay run in chunks (2026-12-01)

The single-process Wuji replay slowed from ~15 s to ~10 min per episode after ~45 episodes (KITE's decode inside the long-running
process; a fresh process decodes in ~30 ms). It was stopped at episode 53 of the first run and rerun from scratch as 10
fresh processes of 10 episodes (both runs each; `wuji_replay_chunk.sh`), merged by `contact_rot_replay_fresh.py --merge`.
Decoding per frame is deterministic. The multistart perturbations restart from the same RNG seed (5) in every chunk, so they
differ from a single-process run's draws (same distribution). The self-check covers every decoded frame.
