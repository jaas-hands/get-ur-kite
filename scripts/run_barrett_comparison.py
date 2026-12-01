"""Run the agreed 12-episode Barrett comparison with separate, resumable traces."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
EPISODES = [0, 17, 34, 51, 68, 84, 1, 18, 35, 52, 69, 85]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    a.out, a.checkpoint = a.out.resolve(), a.checkpoint.resolve(strict=True)
    manifest = dict(episodes=EPISODES, checkpoint=str(a.checkpoint),
                    checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                    decoder_calls_per_step=1, device='cpu', backend='raw',
                    seed=0, seed_offsets=list(range(len(EPISODES))),
                    seed_note='Each offset preserves the episode position in the equivalent 12-episode KITE batch.',
                    video_size='960x640', python=sys.executable,
                    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    a.out.mkdir(parents=True, exist_ok=True)
    mp = a.out / 'run_manifest.json'
    if mp.exists():
        if not a.resume or json.loads(mp.read_text()) != manifest:
            raise SystemExit('Output exists; use --resume with the same settings, or a new output folder')
    else:
        mp.write_text(json.dumps(manifest, indent=2) + '\n')
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', WANDB_MODE='disabled')
    for offset, episode in enumerate(EPISODES):
        for decoder in ('kite', 'cf3e'):
            out = a.out / decoder / f'ep{episode:03d}'
            command = [sys.executable, str(ROOT / 'scripts/demo_task.py'), '--hand', 'barrett',
                       '--indices', str(episode), '--record', '--trace', '--video-size', '960x640',
                       '--decoder', decoder, '--out', str(out)]
            if decoder == 'cf3e':
                command += ['--cf3e-calls', '1', '--decoder-checkpoint', str(a.checkpoint)]
            command += ['--', 'online_rollout.device=cpu', 'online_rollout.backend=raw',
                        'env.backend=raw', f'online_rollout.seed_offset={offset}']
            marker = out / 'completed.json'
            if marker.exists():
                saved = json.loads(marker.read_text())
                if saved['command'] != command:
                    raise SystemExit(f'Command mismatch in {out}')
                print(f'Skipping completed {decoder} episode {episode}', flush=True)
                continue
            out.mkdir(parents=True, exist_ok=True)
            print(f'Running {decoder} episode {episode} ({offset+1}/12)', flush=True)
            start = time.monotonic()
            with (out / 'runner.log').open('w') as log:
                p = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            if p.returncode:
                raise SystemExit(f'Run failed: {out}/runner.log (exit {p.returncode})')
            result = json.loads((out / 'scores_placing_barrett.json').read_text())
            assert result['exit_code'] == 0 and len(result['episodes']) == 1
            row = result['episodes'][0]
            assert row['source_episode'] == episode and row['steps'] == 120 and row['failure'] is None
            for name in ('rollout_trace.npz', 'execution_trace.npz', 'kite_results_placing_barrett.npz'):
                assert (out / name).is_file(), name
            marker.write_text(json.dumps(dict(command=command, wall_seconds=time.monotonic()-start), indent=2)+'\n')
            print(f"  success={row['success']}; score={row['score']:.4f}", flush=True)
    print('All 24 runs completed. Run analyze_barrett_comparison.py next.', flush=True)


if __name__ == '__main__':
    main()
