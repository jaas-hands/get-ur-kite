"""Verify and compare episode 55 with one, two and three CF-3e calls per step."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from analyze_oracle_trace import (CF3eAdapter, add_kite_to_path, annotate,
                                  contact_distance, load_npz, normalise, pose_gap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    a = parser.parse_args()
    a.run, a.original, a.checkpoint = a.run.resolve(), a.original.resolve(), a.checkpoint.resolve()
    out = a.run / 'analysis'
    out.mkdir(exist_ok=True)
    folders = {'kite': a.original / 'kite', 'cf3e_1': a.run / 'cf3e_1',
               'cf3e_2': a.run / 'cf3e_2', 'cf3e_3': a.run / 'cf3e_3'}
    traces, built, configs = {}, {}, {}
    for name, folder in folders.items():
        traces[name], built[name] = normalise(folder, 'kite' if name == 'kite' else 'cf3e')
        config = OmegaConf.to_container(OmegaConf.load(folder / 'hydra/.hydra/config.yaml'), resolve=True)
        for key in ('save_results_npz', 'save_vis_trace_npz'):
            config['online_rollout'].pop(key, None)
        configs[name] = config
    assert all(c == configs['kite'] for c in configs.values()), 'Simulator settings differ'
    original, old_built = normalise(a.original / 'cf3e', 'cf3e')
    for key in ('q_before', 'q_pred', 'q_after_world', 'intent', 'object_pose_after'):
        np.testing.assert_array_equal(original[key], traces['cf3e_1'][key])
    for name in folders:
        for key in ('source_indices', 'contact_episode_indices', 'initial_robot_model_q_world',
                    'dataset_xyz_translation', 'dt', 'frame_skip', 'completed_steps'):
            np.testing.assert_array_equal(built[name][key], built['kite'][key])
        for key in ('intent', 'phase', 'requested_contacts_world', 'contact_valid', 'joint_names',
                    'ctrl_limits', 'time_before', 'time_after'):
            np.testing.assert_array_equal(traces[name][key], traces['kite'][key])
    refmeta = json.loads((a.original / 'cf3e/cf3e_adapter.json').read_text())
    for calls in (1, 2, 3):
        name = f'cf3e_{calls}'
        folder = folders[name]
        inner = load_npz(folder / 'cf3e_refinement.npz')
        actions = load_npz(folder / 'cf3e_actions.npz')
        meta = json.loads((folder / 'cf3e_adapter.json').read_text())
        assert meta['checkpoint_sha256'] == refmeta['checkpoint_sha256']
        assert meta['decoder_calls'] == 120 * calls
        assert meta['calls_per_control_step'] == calls
        np.testing.assert_array_equal(inner['control_step'], np.repeat(np.arange(120), calls))
        np.testing.assert_array_equal(inner['call_in_step'], np.tile(np.arange(calls), 120))
        qin = inner['q_before'].reshape(120, calls, 14)
        qout = inner['q_pred'].reshape(120, calls, 14)
        np.testing.assert_array_equal(qin[:, 0], actions['q_before'])
        np.testing.assert_array_equal(qout[:, -1], actions['q_pred'])
        np.testing.assert_array_equal(qin[:, 1:], qout[:, :-1])
        np.testing.assert_array_equal(inner['intent'], np.repeat(actions['intent'], calls, axis=0))
        np.testing.assert_allclose(traces[name]['q_target_world'][:, :3] + traces[name]['dataset_shift'],
                                   actions['q_pred'][:, :3], atol=1e-6)
    root = add_kite_to_path()
    if sys.platform == 'darwin':
        os.environ['MUJOCO_GL'] = 'glfw'
    from experiment import rollout_gt_contacts as rollout
    old = Path.cwd()
    os.chdir(root)
    try:
        runtime = rollout._load_online_low_level_runtime(
            low_level_config_path=Path(str(built['kite']['low_level_config_path'])),
            low_level_checkpoint_path=Path(str(built['kite']['low_level_checkpoint_path'])),
            low_level_manipulator='barrett', low_level_use_ema=True, device='cpu')
        adapter = CF3eAdapter(runtime, a.checkpoint, root)
    finally:
        os.chdir(old)
    assert adapter.meta['checkpoint_sha256'] == refmeta['checkpoint_sha256']
    phase = traces['kite']['phase']
    metrics, summary = {}, {}
    for name, t in traces.items():
        ranges = np.diff(t['hand_q_range'], axis=1).ravel()
        m = {f'requested_{k}': v for k, v in pose_gap(t['q_before_world'], t['q_target_world'], ranges).items()}
        m.update({f'tracking_{k}': v for k, v in pose_gap(t['q_after_world'], t['q_target_world'], ranges).items()})
        m['contact_before_mm'] = contact_distance(adapter, t['q_before_world'], t['requested_contacts_world'], t['contact_valid'])
        m['object_lift_mm'] = (t['object_pose_after'][:, 2] - t['object_pose_before'][0, 2]) * 1000
        m['finger_clipping_rad'] = np.abs(t['requested_native'][:, 6:] - t['executed_ctrl_native'][:, 6:]).max(1)
        scores = json.loads((folders[name] / 'scores_placing_barrett.json').read_text())
        episode = scores['episodes'][0]
        assert scores['exit_code'] == 0 and episode['failure'] is None
        assert episode['steps'] == 120
        assert episode['success'] == bool(built[name]['success'][0])
        summary[name] = dict(success=episode['success'], score=episode['score'],
                             lowered_into_bin=episode['flags']['placed'],
                             close_contact_distance_mm=float(m['contact_before_mm'][phase == 2].mean()),
                             close_tracking_mm=float(m['tracking_wrist_mm'][phase == 2].mean()),
                             max_requested_wrist_mm=float(m['requested_wrist_mm'].max()),
                             peak_sampled_lift_mm=float(m['object_lift_mm'].max()),
                             close_clipped_steps=int((m['finger_clipping_rad'][phase == 2] > 1e-6).sum()))
        metrics[name] = m
    labels = {'kite': 'KITE · 1 call', 'cf3e_1': 'CF-3e · 1 call',
              'cf3e_2': 'CF-3e · 2 calls', 'cf3e_3': 'CF-3e · 3 calls'}
    colors = {'kite': '#276aa1', 'cf3e_1': '#c94e40', 'cf3e_2': '#be8500', 'cf3e_3': '#25804b'}
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), layout='constrained')
    for name, m in metrics.items():
        for ax, key in zip(axes, ('contact_before_mm', 'requested_wrist_mm', 'object_lift_mm')):
            ax.plot(m[key], label=labels[name], color=colors[name], lw=1.8)
    for i, ylabel in enumerate(('Target contacts → actual hand (mm)', 'Requested wrist movement (mm)', 'Mug height change (mm)')):
        annotate(axes[i], phase, labels=i == 0)
        axes[i].set_ylabel(ylabel)
    axes[0].legend(ncol=2)
    axes[0].set_title('Nearest sampled hand surface; geometric diagnostic', pad=28)
    fig.suptitle('Episode 55: extra CF-3e calls within each control step', fontsize=15)
    fig.savefig(out / 'comparison.png', dpi=160)
    plt.close(fig)
    with (out / 'per_step.csv').open('w') as f:
        keys = list(metrics['kite'])
        writer = csv.DictWriter(f, fieldnames=['model', 'step', 'phase', *keys])
        writer.writeheader()
        for name, m in metrics.items():
            for i in range(120):
                writer.writerow(dict(model=name, step=i, phase=int(phase[i]), **{k: float(v[i]) for k, v in m.items()}))
    verification = dict(same_simulator_config=True, same_checkpoint=True, same_initial_state=True,
                        same_intents_and_timing=True, control_steps=120,
                        calls={'cf3e_1': 120, 'cf3e_2': 240, 'cf3e_3': 360},
                        inner_predictions_chained_exactly=True, intent_fixed_within_step=True,
                        each_step_starts_from_measured_state=True,
                        one_call_reproduces_original_arrays_exactly=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    (out / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    print('All protocol checks passed.')


if __name__ == '__main__':
    main()
