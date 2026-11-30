# Episode 55: extra CF-3e calls

Three calls per control step succeeded on the Barrett mug episode. Two calls still failed.
This is a diagnostic requested after the early tracking gap in the original run, not a new baseline protocol.

| Decoder | Calls per step | Task success | Progress score | Mean contact distance during closing |
|---|---:|---|---:|---:|
| KITE | 1 | Yes | 100% | 13.7 mm |
| CF-3e | 1 | No | 2.84% | 155.7 mm |
| CF-3e | 2 | No | 2.73% | 170.5 mm |
| CF-3e | 3 | Yes | 100% | 18.2 mm |

Progress is Simon's staged task score, not a success rate across episodes. Contact distance
is the mean distance from recorded target contact points to the nearest sampled hand surface,
measured before each step in the closing phase (steps 36–47). It is a geometric tracking
diagnostic, not the corresponding-contact metric used for the offline LEAP evaluation.

The three-call hand stayed much closer to the recorded contacts, lifted and carried the mug,
and reached the task's success rule at 4.9 s. The video also shows the mug brought into the bin.
The rule does not require a clean release. This was still an imperfect, late lift.
Two calls increased the largest requested wrist movement from 16.1 to 22.2 mm, but did not
prevent the tracking gap. Three calls reached 30.7 mm. No finger commands were clipped
during closing in any of these runs.

This supports insufficient movement and accumulating lag as contributors to the missed grasp.
It does not establish a single cause or a general fix: two calls did not improve the closing
gap, and changing the number of calls also changes the trajectory. This is one episode,
one checkpoint, and fixed recorded intents; no reactive task policy was added.
Keep the main KITE/CF-3e comparison at one call per step.

## What changed

`scripts/demo_task.py --cf3e-calls 2` or `3` enables the diagnostic; the default stays at one.
Each control step starts from the measured hand state. The intent stays fixed while each
prediction becomes the input state for the next call. Only the last prediction goes to the
simulator. There is no physics step between the inner calls.

All runs used seed-0 CF-3e at step 95k, the same episode, initial state, recorded intents,
controller, and 120 control steps at 50 ms each. This means 240 or 360 model calls instead
of 120, with the same six simulated seconds. Actual compute time is not matched.

The comparison script checked the saved simulator configurations (excluding output paths),
checkpoint hashes, initial states, intents, timing, and every inner-call chain. It also
checked the final predictions against the simulator trace. A fresh one-call run exactly
reproduced the original states, predictions and object trajectory. All 24 relevant tests passed.

## Reproduce and inspect

Use the existing Mac environment and KITE assets described in [the setup notes](CF3E_ROLLOUT.md).
Set `GETKITE_KITE_ROOT` and `KITE_ROOT` to that KITE checkout. Set `CHECKPOINT` to CF-3e's
`cf3e_long_hf/best.pt`; use the Mac environment's Python below.

```bash
for calls in 1 2 3; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled python scripts/demo_task.py \
    --hand barrett --indices 55 --record --trace --video-size 960x640 \
    --decoder cf3e --cf3e-calls "$calls" --decoder-checkpoint "$CHECKPOINT" \
    --out "outputs/episode55_refinement/cf3e_$calls" -- \
    online_rollout.device=cpu online_rollout.backend=raw env.backend=raw
done

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/compare_cf3e_refinement.py \
  --original outputs/episode55_diagnostics --run outputs/episode55_refinement \
  --checkpoint "$CHECKPOINT"
```

The comparison needs the original KITE and CF-3e traces from [episode 55](EPISODE55_ANALYSIS.md).
The [shared diagnostic folder](https://drive.google.com/drive/folders/15PMpfnkTvDbkWwyiNxZfn8VENqZGPLyL)
contains the videos, plot, results and traces. Locally, outputs are under `outputs/episode55_refinement/`:

- `cf3e_1/`, `cf3e_2/`, `cf3e_3/`: videos, scores, simulator traces and model predictions.
- `cf3e_actions.npz` in each run: one row per control step, from measured input to final prediction.
- `cf3e_refinement.npz`: every inner prediction, indexed by `control_step` and `call_in_step` (both zero-based).
- `analysis/comparison.png`: contact tracking, requested wrist movement and mug height.
- `analysis/summary.json`, `per_step.csv`, `verification.json`: results and protocol checks.

Videos: [two calls](https://drive.google.com/file/d/1eNDgKL1PWKwau8PjOvmmIbByKMZoW_2f/view),
[three calls](https://drive.google.com/file/d/16xQpYf7LSvRQN5-FMqbOSOStylKbJ-l9/view).
Run outputs stay outside Git. On Drive, `episode55_traces.zip` includes all three CF-3e runs
and the original KITE reference, preserving the `outputs/` paths for the comparison command.
The archive also includes the original one-call CF-3e trace needed to verify reproduction.

## Next steps

- Anushka and Aryan: review the extra-call traces, especially why two calls still fell behind while three succeeded.
- Keep this result separate from the one-call baseline table and label it a single-episode diagnostic.
- Agree on the shared episode list with Simon before broader comparison runs; use the same inputs and settings for each model.
