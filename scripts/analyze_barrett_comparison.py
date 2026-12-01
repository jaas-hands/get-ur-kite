"""Verify matched Barrett runs and report the 12-episode development comparison."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from analyze_oracle_trace import (CF3eAdapter, add_kite_to_path, contact_distance,
                                  load_npz, normalise, pose_gap)
from run_barrett_comparison import EPISODES


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    a = ap.parse_args()
    run = a.run.resolve()
    manifest = json.loads((run / 'run_manifest.json').read_text())
    assert manifest['episodes'] == EPISODES
    checkpoint = Path(manifest['checkpoint'])
    assert digest(checkpoint) == manifest['checkpoint_sha256']
    out = run / 'analysis'
    out.mkdir(exist_ok=True)
    root = add_kite_to_path()
    if sys.platform == 'darwin':
        os.environ['MUJOCO_GL'] = 'glfw'
    from experiment import rollout_gt_contacts as rollout
    first = load_npz(run / 'kite/ep000/rollout_trace.npz')
    old = Path.cwd()
    os.chdir(root)
    try:
        runtime = rollout._load_online_low_level_runtime(
            low_level_config_path=Path(str(first['low_level_config_path'])),
            low_level_checkpoint_path=Path(str(first['low_level_checkpoint_path'])),
            low_level_manipulator='barrett', low_level_use_ema=True, device='cpu')
        adapter = CF3eAdapter(runtime, checkpoint, root)
    finally:
        os.chdir(old)
    rows, steps, checks = [], [], []
    standard = None
    for offset, episode in enumerate(EPISODES):
        traces, built, configs = {}, {}, {}
        for decoder in ('kite', 'cf3e'):
            folder = run / decoder / f'ep{episode:03d}'
            assert (folder / 'completed.json').exists()
            scores = json.loads((folder / 'scores_placing_barrett.json').read_text())
            assert scores['exit_code'] == 0 and scores['requested_indices'] == [episode]
            assert scores['decoder'] == decoder and scores['decoder_calls_per_control_step'] == 1
            assert len(scores['episodes']) == 1
            result = scores['episodes'][0]
            assert result['failure'] is None and result['steps'] == 120 and result['source_episode'] == episode
            t, b = normalise(folder, decoder)
            traces[decoder], built[decoder] = t, b
            assert int(b['source_indices'][0]) == episode and int(b['completed_steps'][0]) == 120
            assert bool(b['success'][0]) == result['success']
            for key in ('q_before_world', 'q_after_world', 'q_target_world', 'object_pose_after', 'intent'):
                assert np.isfinite(t[key]).all(), (episode, decoder, key)
            config = OmegaConf.to_container(OmegaConf.load(folder / 'hydra/.hydra/config.yaml'), resolve=True)
            for key in ('save_results_npz', 'save_vis_trace_npz'):
                config['online_rollout'].pop(key, None)
            assert config['online_rollout']['seed_offset'] == offset
            assert config['online_rollout']['seed'] == 0
            assert config['online_rollout']['initial_pose']['mode'] == 'saved'
            assert config['online_rollout']['controller_steps_per_prediction'] == 1
            assert config['online_rollout']['device'] == 'cpu'
            assert config['online_rollout']['backend'] == config['env']['backend'] == 'raw'
            configs[decoder] = config
            if decoder == 'cf3e':
                meta = json.loads((folder / 'cf3e_adapter.json').read_text())
                assert meta['checkpoint_sha256'] == manifest['checkpoint_sha256']
                assert meta['decoder_calls'] == 120 and meta['calls_per_control_step'] == 1
                actions = load_npz(folder / 'cf3e_actions.npz')
                np.testing.assert_allclose(t['q_target_world'][:, :3] + t['dataset_shift'], actions['q_pred'][:, :3], atol=1e-6)
            np.testing.assert_allclose(np.diff(t['time_before']), .05, atol=1e-10)
            ranges = np.diff(t['hand_q_range'], axis=1).ravel()
            gap = pose_gap(t['q_after_world'], t['q_target_world'], ranges)
            distance = contact_distance(adapter, t['q_before_world'], t['requested_contacts_world'], t['contact_valid'])
            lift = (t['object_pose_after'][:, 2] - t['object_pose_before'][0, 2]) * 1000
            clipping = np.abs(t['requested_native'][:, 6:] - t['executed_ctrl_native'][:, 6:]).max(1)
            close = t['phase'] == 2
            assert close.any()
            saved = load_npz(folder / 'kite_results_placing_barrett.npz')
            max_z = float(saved['max_cube_z'][0])
            assert max_z + 1e-6 >= float(t['object_pose_after'][:, 2].max())
            row = dict(episode=episode, object=result['object_id'], decoder=decoder,
                       success=result['success'], score=result['score'],
                       max_lift_mm=max(0., (max_z - float(t['object_pose_before'][0, 2])) * 1000),
                       max_object_z_m=max_z, lowered_into_bin=result['flags']['placed'],
                       close_contact_distance_mm=float(distance[close].mean()),
                       close_tracking_mm=float(gap['wrist_mm'][close].mean()),
                       close_clipped_steps=int((clipping[close] > 1e-6).sum()),
                       duration_s=result['duration_s'], trace_folder=str(folder.relative_to(run)))
            rows.append(row)
            for i in range(120):
                steps.append(dict(episode=episode, object=row['object'], decoder=decoder, step=i,
                                  time_s=float(t['time_before'][i]), phase=int(t['phase'][i]),
                                  contact_distance_mm=float(distance[i]), wrist_tracking_mm=float(gap['wrist_mm'][i]),
                                  wrist_tracking_deg=float(gap['wrist_deg'][i]),
                                  finger_tracking_max_pct=float(gap['joint_max_pct'][i]),
                                  object_lift_mm=float(lift[i]), finger_clipping_rad=float(clipping[i])))
        assert configs['kite'] == configs['cf3e'], f'Config mismatch, episode {episode}'
        for key in ('source_indices', 'contact_episode_indices', 'initial_robot_model_q_world',
                    'dataset_xyz_translation', 'dt', 'frame_skip', 'completed_steps', 'low_level_checkpoint_path'):
            np.testing.assert_array_equal(built['kite'][key], built['cf3e'][key])
        for key in ('intent', 'phase', 'requested_contacts_world', 'contact_valid', 'joint_names',
                    'ctrl_limits', 'hand_q_range', 'time_before', 'time_after'):
            np.testing.assert_array_equal(traces['kite'][key], traces['cf3e'][key])
        for key in ('q_before_world', 'object_pose_before'):
            np.testing.assert_array_equal(traces['kite'][key][0], traces['cf3e'][key][0])
        common = json.loads(json.dumps(configs['kite']))
        common['online_rollout'].pop('indices')
        common['online_rollout'].pop('seed_offset')
        if standard is None:
            standard = common
        assert common == standard, 'Settings changed between episodes'
        checks.append(dict(episode=episode, configs_match=True, starting_states_match=True,
                           intents_match=True, controller_and_timing_match=True, completed_steps_each=120))
        print(f'Verified episode {episode}', flush=True)
    overall, by_object = {}, []
    for decoder in ('kite', 'cf3e'):
        selected = [r for r in rows if r['decoder'] == decoder]
        overall[decoder] = dict(episodes=12, successes=sum(r['success'] for r in selected),
                               success_rate=sum(r['success'] for r in selected)/12,
                               mean_score=float(np.mean([r['score'] for r in selected])),
                               mean_max_lift_mm=float(np.mean([r['max_lift_mm'] for r in selected])))
        for obj in dict.fromkeys(r['object'] for r in rows):
            subset = [r for r in selected if r['object'] == obj]
            assert len(subset) == 2
            by_object.append(dict(object=obj, decoder=decoder, successes=sum(r['success'] for r in subset),
                                  episodes=2, mean_score=float(np.mean([r['score'] for r in subset]))))
    paired = {'both_success': [], 'kite_only': [], 'cf3e_only': [], 'both_fail': []}
    for ep in EPISODES:
        k, c = [r['success'] for r in rows if r['episode'] == ep]
        paired['both_success' if k and c else 'kite_only' if k else 'cf3e_only' if c else 'both_fail'].append(ep)
    summary = dict(overall=overall, by_object=by_object, paired=paired)
    write_csv(out / 'episodes.csv', rows)
    write_csv(out / 'per_step.csv', steps)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (out / 'verification.json').write_text(json.dumps(dict(pairs=checks, all_passed=True,
        kite_checkpoint_sha256=digest(str(first['low_level_checkpoint_path'])),
        cf3e_checkpoint_sha256=manifest['checkpoint_sha256'],
        note='Full YAML matches per pair except output paths; CF-3e action checkpoint is tracked separately from KITE runtime bootstrap.'), indent=2)+'\n')
    (out / 'common_config.json').write_text(json.dumps(standard, indent=2)+'\n')
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), layout='constrained')
    x = np.arange(12)
    for decoder, shift, color in (('kite', -.19, '#276aa1'), ('cf3e', .19, '#c94e40')):
        selected = [next(r for r in rows if r['episode'] == ep and r['decoder'] == decoder) for ep in EPISODES]
        bars = axes[0].bar(x+shift, [100*r['score'] for r in selected], .36, color=color, label=decoder.upper())
        axes[1].bar(x+shift, [r['max_lift_mm'] for r in selected], .36, color=color)
        for bar, r in zip(bars, selected):
            if r['success']: axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, '✓', ha='center')
    axes[0].set_ylim(0, 113); axes[0].set_ylabel('Task progress score (%)'); axes[0].legend()
    axes[1].set_ylabel('Maximum object lift (mm)')
    labels = [f"{ep}\n{next(r['object'] for r in rows if r['episode']==ep).split('_',1)[1].replace('_',' ')}" for ep in EPISODES]
    for ax in axes:
        ax.set_xticks(x, labels, rotation=35, ha='right', fontsize=8)
        ax.grid(axis='y', alpha=.2)
    axes[1].set_xlabel('Episode / object')
    fig.suptitle('Barrett development comparison · one call per step\n12 episodes per decoder; check marks indicate task success', fontsize=14)
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
