"""Copied from outputs/handoff_2026-12-01/generalize_janice_runner.py (used for CF-3e s0 / KITE in outputs/barrett_mjlab100).
Apply to a checkout of origin/cf3e-evaluation e1bb7a8 (run from its root): lets Janice's Barrett runner/analysis take the
episode list, backend and device from env (BARRETT_EPISODES=all -> 0-99, seed offset = position; BARRETT_BACKEND,
BARRETT_DEVICE). Her checks are otherwise unchanged. Used for outputs/barrett_mjlab100 (mjlab, cuda)."""
from pathlib import Path

r = Path('scripts/run_barrett_comparison.py'); s = r.read_text()
s = s.replace("EPISODES = [0, 17, 34, 51, 68, 84, 1, 18, 35, 52, 69, 85]",
"""EPISODES = [0, 17, 34, 51, 68, 84, 1, 18, 35, 52, 69, 85]
# Cross-check overrides (Simon, Linux): BARRETT_EPISODES=all -> 0-99 in order, seed offset = position.
if os.environ.get('BARRETT_EPISODES') == 'all':
    EPISODES = list(range(100))
BACKEND = os.environ.get('BARRETT_BACKEND', 'raw')
DEVICE = os.environ.get('BARRETT_DEVICE', 'cpu')
# BARRETT_DECODERS=cf3e: run only the J1 row (KITE's runs are reused from an earlier folder, symlinked as <out>/kite).
DECODERS = tuple(os.environ.get('BARRETT_DECODERS', 'kite,cf3e').split(','))""")
s = s.replace("device='cpu', backend='raw',", "device=DEVICE, backend=BACKEND,")
s = s.replace("        for decoder in ('kite', 'cf3e'):\n            out = a.out", "        for decoder in DECODERS:\n            out = a.out")
s = s.replace("'Each offset preserves the episode position in the equivalent 12-episode KITE batch.'",
              "f'Each offset preserves the episode position in the equivalent {len(EPISODES)}-episode KITE batch.'")
s = s.replace("command += ['--', 'online_rollout.device=cpu', 'online_rollout.backend=raw',\n                        'env.backend=raw',",
              "command += ['--', f'online_rollout.device={DEVICE}', f'online_rollout.backend={BACKEND}',\n                        f'env.backend={BACKEND}',")
s = s.replace("({offset+1}/12)", "({offset+1}/{len(EPISODES)})").replace("All 24 runs", "All runs")
assert s.count('BACKEND') >= 4 and 'for decoder in DECODERS' in s
r.write_text(s)

a = Path('scripts/analyze_barrett_comparison.py'); s = a.read_text()
s = s.replace("assert config['online_rollout']['device'] == 'cpu'", "assert config['online_rollout']['device'] == manifest['device']")
s = s.replace("== config['env']['backend'] == 'raw'", "== config['env']['backend'] == manifest['backend']")
s = s.replace("episodes=12,", "episodes=len(EPISODES),").replace(")/12,", ")/len(EPISODES),")
s = s.replace("            assert len(subset) == 2\n", "")
s = s.replace("episodes=2, mean_score", "episodes=len(subset), mean_score")
s = s.replace("x = np.arange(12)", "x = np.arange(len(EPISODES))")
s = s.replace("figsize=(12, 8)", "figsize=(max(12, len(EPISODES)*.25), 8)")
s = s.replace("'Barrett development comparison · one call per step\\n12 episodes",
              "f'Barrett comparison ({manifest[\"backend\"]}, {manifest[\"device\"]}) · one call per step\\n{len(EPISODES)} episodes")
a.write_text(s)
print("patched")

# Run (from the checkout root), resumable:
#   export GETKITE_KITE_ROOT=/home/simte/GETyourKITE/third_party/KITE KITE_ROOT=$GETKITE_KITE_ROOT
#   export MUJOCO_GL=egl WANDB_MODE=disabled BARRETT_EPISODES=all BARRETT_BACKEND=mjlab BARRETT_DEVICE=cuda
#   python scripts/run_barrett_comparison.py --checkpoint <cf3e best.pt> --out <out> --resume
#   cd scripts && PYTHONPATH=../src python analyze_barrett_comparison.py --run <out>
# Always pass --record to demo_task.py runs (the runner does); without it a MuJoCo viewer opens on the user's screen.
