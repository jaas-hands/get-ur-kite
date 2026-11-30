"""Observe actual hand states, controls and object contacts per control step, alongside KITE's built-in trace.

A copy of Janice Shen's ExecutionTrace (get-ur-kite cf3e-evaluation @ 00341fe, src/getkite/rollout_trace.py) with the
Barrett-only check relaxed to any floating hand (6-DoF virtual arm + hand joints); her recorded fields are identical.
Added (read-only, step end): hand_object_min_dist_at_step_end = min MuJoCo contact.dist over hand-object contacts
(m; negative = penetration; +inf when there is no hand-object contact) and hand_object_contacts_any_dist (count incl.
dist > 0 within the margin). Used for probe A's penetration flag.
"""
from pathlib import Path

import mujoco
import numpy as np


class ExecutionTrace:
    def __init__(self, out, decoder):
        self.out, self.decoder = Path(out), decoder
        self.rows, self.metadata = [], {}

    def __enter__(self):
        from experiment.tabletop_sim.env import TabletopManipulationEnv
        from experiment.rollout_gt_contacts import _current_robot_model_q_from_env
        self.cls = TabletopManipulationEnv
        self.original = self.cls.step
        capture = self

        def step(env, action, *args, **kwargs):
            side = env.robot.side("right")
            if side.arm_dim != 6:
                raise ValueError(f"ExecutionTrace supports floating hands (6-DoF virtual arm); got arm_dim={side.arm_dim}")
            qids = np.concatenate((side.arm_qpos_indices, side.hand_qpos_indices))
            aids = np.concatenate((side.arm_actuator_ids, side.hand_actuator_ids))
            if not capture.metadata:
                joints = [int(np.flatnonzero(env.model.jnt_qposadr == adr)[0]) for adr in qids]
                capture.metadata = dict(
                    decoder=np.asarray(capture.decoder), embodiment=np.asarray(str(env.embodiment)),
                    joint_names=np.asarray([mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]),
                    joint_limits=env.model.jnt_range[joints].copy(),
                    ctrl_limits=env.model.actuator_ctrlrange[aids].copy(),
                    hand_q_range=side.hand_q_range.copy(),
                    hand_ctrl_range=side.hand_ctrl_range.copy(),
                    qpos_indices=qids, actuator_indices=aids,
                )
                capture.robot_roots = set(env.model.body_rootid[env.model.jnt_bodyid[joints]])
                capture.object_root = env.model.body_rootid[env.model.body("task_object").id]
            before = _current_robot_model_q_from_env(env).copy()
            time_before = float(env.data.time)
            requested = np.concatenate((action["right"]["arm_q"], action["right"]["hand_q"])).copy()
            result = capture.original(env, action, *args, **kwargs)
            contacts = 0; min_dist = np.inf; any_dist = 0
            for c in env.data.contact:
                roots = env.model.body_rootid[env.model.geom_bodyid[[c.geom1, c.geom2]]]
                pair = ((roots[0] in capture.robot_roots and roots[1] == capture.object_root)
                        or (roots[1] in capture.robot_roots and roots[0] == capture.object_root))
                if pair:
                    any_dist += 1; min_dist = min(min_dist, float(c.dist))
                if c.dist <= 0 and pair:
                    contacts += 1
            capture.rows.append(dict(
                time_before=time_before, time_after=float(env.data.time),
                q_before_world=before, q_after_world=_current_robot_model_q_from_env(env).copy(),
                requested_native=requested, executed_ctrl_native=env.data.ctrl[aids].copy(),
                object_contacts_at_step_end=contacts,
                hand_object_min_dist_at_step_end=min_dist, hand_object_contacts_any_dist=any_dist,
            ))
            return result

        self.cls.step = step
        return self

    def __exit__(self, *exc):
        self.cls.step = self.original
        if self.rows:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self.out, **self.metadata,
                                **{k: np.asarray([r[k] for r in self.rows]) for k in self.rows[0]})
