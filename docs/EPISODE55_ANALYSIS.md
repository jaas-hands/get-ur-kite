# Episode 55: where CF-3e falls behind

Both decoders were rerun on the same Barrett mug episode with matching state, target and simulator-control logging. KITE still succeeds; CF-3e still misses the grasp. Logging did not change the results: final object poses match the original runs exactly, and every saved CF-3e input and prediction is unchanged.

Files are in the shared Drive: [Janice - episode 55 traces and analysis](https://drive.google.com/drive/folders/1B0eLFEZkR9zGpWVxEVBlFdC-xkupUQ8Z). The original videos and CF-3e trace are at the top level; the detailed comparison is in **Per-step analysis**.

## Main findings

- **The gap appears before grasping.** CF-3e's actual-hand contact distance exceeds KITE's by more than 5 mm for three consecutive steps starting at step 4 (0.20 s, pregrasp). This is a descriptive threshold for locating the gap, not a training-distribution boundary. Finger closing starts at step 36 (1.80 s), lift at step 48 (2.40 s).
- **During closing, the mean target-to-hand distance is 155.7 mm for CF-3e versus 13.7 mm for KITE.** Their predicted poses are also different: the corresponding distances at the decoder targets are 147.5 mm and 2.7 mm. CF-3e is already far behind when the grasp instruction arrives.
- **Finger clipping does not explain the missed grasp here.** Neither run has clipped finger commands during closing. CF-3e has seven tiny out-of-limit commands across the whole episode; the maximum excess is 0.000384 rad (0.022 degrees).
- **The simulator is not simply failing to follow much larger CF-3e wrist commands.** During closing, the target-to-next-state wrist error averages 2.01 mm / 1.63 degrees for CF-3e, versus 5.44 mm / 2.07 degrees for KITE. This is a tracking diagnostic, not a controller-quality ranking: the runs request different motions and have different physical contacts.
- **Same-state comparison:** on KITE's recorded states, mean predicted contact distance is 5.51 mm for KITE and 7.78 mm for CF-3e. On CF-3e's states, it is 39.14 mm and 47.69 mm respectively. Both struggle more on CF-3e's lagging states. These are offline predictions, not recovery rollouts.

This points to an early prediction/intent-tracking problem rather than finger-limit clipping. It is consistent with accumulated prediction error, but this episode does not prove that repeated-call drift is the sole cause.

## Read the plots

1. **01_pose_tracking.png:** left = current state to requested target; right = requested target to actual state after the 50 ms control interval. Wrist rotation uses geodesic angles, not subtraction of Euler angles. Finger gaps use the largest absolute joint difference divided by that joint's range.
2. **02_contacts_and_lift.png:** distance to the intended contacts, mug height and physical hand–mug contacts sampled at each control-step end. CF-3e's first sampled touch is at the end of step 60; KITE's is at step 36. A touch is not a successful grasp.
3. **03_joint_limits.png:** each finger joint's requested position, CF-3e's actually applied control and the simulator limits. Applied controls agree with clipping the requested controls to those limits.
4. **04_same_state.png:** both decoders receive identical states and intents, first from KITE's trajectory and then CF-3e's. No physics runs in this comparison.

Contact distance is the mean distance from each valid recorded target point to the nearest of 4,096 sampled Barrett hand-surface points, using forward kinematics. It is a geometric diagnostic; it does not enforce normal agreement or finger/contact correspondence. It is **not** the offline evaluator's matched-contact metric or a success rate. It also does not measure MuJoCo's added collision capsules. There is no ground-truth Barrett grasp pose here, so neither the command gap nor this contact distance establishes an exact training-support boundary.

## Data and checks

- `kite_trace.npz` and `cf3e_trace.npz`: matching portable schemas. `q_before_world`, `q_target_world`, `q_after_world` are absolute world-frame poses; `q_before` and `q_pred` retain KITE's dataset translation for compatibility with the original action trace. First three coordinates are metres; next three are intrinsic XYZ Euler radians; final eight are finger joints in `joint_names` order.
- `intent`, `requested_contacts_world`, `contact_valid`, `phase`, `time_before`, `time_after` identify the exact inputs and timing. `requested_native`, `executed_ctrl_native`, `ctrl_limits` and `joint_limits` expose the simulator boundary.
- `same_state_predictions.zip`: all four combinations of decoder and source trajectory. These are counterfactual predictions, not measured trajectories.
- `per_step.csv` and `summary.json`: numerical values behind the plots and phase means.
- `raw_traces.zip`: KITE's built-in trace, the separate actual-state observer, run configurations, score files and logs for both runs.
- `verification.json` and `reproduction_check.json`: inference/geometry checks and comparison with the original runs. Both decoders reproduce their own logged targets in the offline replay; states align across step boundaries, and simulator controls match both loggers.
- Twenty relevant tests passed, including rotation wrapping, metric units, joint-limit boundaries and sustained-gap detection.

The two runs use the same seed, recorded intents, initial state, controller and physics configuration. This is one episode with one CF-3e checkpoint (seed 0, step 95,000), not a benchmark or a held-out-family result.

## Reproduce

Use the [cf3e-evaluation branch](https://github.com/jaas-hands/get-ur-kite/tree/cf3e-evaluation) and the environment setup in [CF3E_ROLLOUT.md](CF3E_ROLLOUT.md). The trace and analysis code is on this branch and also included in `analysis_code.zip` on Drive. Run the same two demo commands with `--trace`, saving them under `outputs/episode55_diagnostics/cf3e` and `outputs/episode55_diagnostics/kite`, then:

```sh
"$PY" scripts/analyze_oracle_trace.py --run outputs/episode55_diagnostics --checkpoint "$CKPT"
"$PY" scripts/verify_cf3e_rollout.py --run outputs/episode55_diagnostics
"$PY" -m pytest tests/test_trace_metrics.py tests/test_cf3e_rollout.py tests/test_kite_scores.py tests/test_scoring.py tests/test_viz.py -q
```

`--trace` currently supports a single Barrett placing episode and one worker. Source code and hashes are included with the upload. The two recorded videos remain representative because the traced reruns reproduce the original outcomes and CF-3e actions exactly.

## Next steps

1. Anushka/Aryan: inspect early pregrasp predictions and the same-state plots alongside the repeated-call drift tests. Separate prediction bias from closed-loop accumulation before changing the model or rollout protocol.
2. Simon/Janice: agree on a fixed episode list and baseline settings before expanding the comparison. Obtaining a learned task policy remains a separate task; fixed recorded intents cannot adapt to a failed grasp.
3. Janice: once the model/data versions and baseline artifacts are confirmed, score all three models on matching validation records and starts, then the agreed test splits. That full comparison has not been run here.
