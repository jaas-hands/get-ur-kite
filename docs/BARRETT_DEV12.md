# Barrett: 12-episode development comparison

Two decoders, the same 12 recorded-intent episodes, one prediction per control step.
This is a development comparison run on the Mac; it is not the full 100-episode report result.

## Results

All 24 runs completed without execution errors. All 12 pairs passed the configuration,
initial-state, intent, controller and timing checks. Both decoders produced 120 steps per episode.

| Metric | KITE | CF-3e |
|---|---:|---:|
| Task successes | 8/12 (66.7%) | 0/12 (0%) |
| Mean task progress score | 68.35% | 1.44% |
| Mean maximum object lift | 93.6 mm | 1.0 mm |
| Mean target-to-hand distance during closing | 16.9 mm | 262.7 mm |

| Object | Episodes | KITE successes | CF-3e successes |
|---|---|---:|---:|
| Pudding box | 0, 1 | 2/2 | 0/2 |
| Bowl | 17, 18 | 0/2 | 0/2 |
| Potted meat can | 34, 35 | 2/2 | 0/2 |
| Mug | 51, 52 | 0/2 | 0/2 |
| Sugar box | 68, 69 | 2/2 | 0/2 |
| Mustard bottle | 84, 85 | 2/2 | 0/2 |

The hand moved in the CF-3e runs, but the objects mostly stayed on the table. Its largest
object lift was 10.3 mm on episode 85; that run scored 15.34% but did not succeed.
The final video frame shows the bottle tipped over, not successfully placed. The other
CF-3e episodes had at most 0.2 mm of object lift. No CF-3e finger commands were clipped
during the closing phase. The large contact gaps are consistent with the earlier tracking
problem, but this comparison does not isolate the cause of every failure.

KITE's four failures were both bowl and both mug episodes. Some failures still lifted or
tipped an object, which is why max lift alone is not a task-success measure. Success here
uses KITE's rule; it does not guarantee a clean release into the bin.

This is evidence of a large one-call execution gap on these recorded-intent Barrett episodes.
It does not invalidate the separate near-goal contact results or the three-call episode 55
diagnostic, and it is not a result for unseen hand families. No model or controller was tuned
during these runs.

[Comparison plot](https://drive.google.com/file/d/1LlIW48N1g0H5dU1Hrxgb9wkPAa1GXuba/view) ·
[Per-episode results](https://drive.google.com/file/d/1cYh0n9kZG9durqFarIU2FUigXjRuAlyp/view) ·
[Verification](https://drive.google.com/file/d/15bWCgVzK74O9o2uMPuNpQXIuRueo5z6v/view)

Example videos: [KITE episode 0](https://drive.google.com/file/d/1vxJOLPcgzIRWy3Pz61BaP1TJGB8aAzmp/view),
[CF-3e episode 0](https://drive.google.com/file/d/1CPkQ8TiMnoetfGQrBZi09xpwLTh0yQhV/view).
The [shared Drive folder](https://drive.google.com/drive/folders/16ooapKGjhYpW_viRhwZFPupOPmYuq4cU)
contains the results, all 24 runs' traces/configs and all 24 videos. Start with `README.txt`.
Extract `barrett_dev12_traces.zip` and, optionally, `barrett_dev12_videos.zip` into the repo root;
the archives preserve the `outputs/barrett_dev12/` paths used below. Large outputs stay outside Git.

## Setup

- Episodes, in order: `0,17,34,51,68,84,1,18,35,52,69,85` (two per object).
- KITE: shipped `release.pt`. CF-3e: seed 0, step 95k (`cf3e_long_hf/best.pt`).
- Barrett Objects Placing, saved starting pose, executed-state feedback, KITE's success rule.
- Both use CPU and the `raw` simulator backend. These are explicit Mac overrides of the shipped `mjlab` configuration.
- Same controller and physics parameters, 120 control steps at 50 ms, one call per step.
- Camera observations are disabled for both; the recorded latent intents do not use them. Videos are recorded separately at 960×640.
- Each episode runs separately to preserve per-step traces. Seed offsets 0–11 follow the episode's position in the list, matching KITE's decoder seed schedule for a single 12-episode batch.
- Episode 55 and the two/three-call diagnostic are excluded.

`run_barrett_comparison.py` runs all 24 jobs, logs each command, and stops on execution errors.
`analyze_barrett_comparison.py` verifies the paired settings and states before reporting results.
CF-3e uses its adapter and checkpoint; the KITE checkpoint recorded in the base config is still needed to initialize the shared runtime.
The verification therefore checks the full YAML and CF-3e's separate checkpoint metadata together.

## Files

The local copy is under `outputs/barrett_dev12/`:

- `kite/epNNN/`, `cf3e/epNNN/`: score JSON, raw rollout trace, measured execution trace, video, full Hydra YAML and run log.
- CF-3e folders also have `cf3e_actions.npz` and `cf3e_refinement.npz`; with one call per step both contain 120 predictions.
- `analysis/episodes.csv`: one row per episode/model, including success, score and max lift.
- `analysis/per_step.csv`: contact distance, tracking error, lift and clipping by step.
- `analysis/comparison.png`: paired progress scores and maximum lift.
- `analysis/summary.json`, `verification.json`, `common_config.json`: aggregate results and configuration checks.
- `run_manifest.json`, `environment.json`: episode order, checkpoint hash, commands' settings and software versions.

Success is KITE's yes/no task outcome. Score is Simon's staged progress score, not a success rate.
Maximum lift is the peak recorded object-center height minus its initial height; it does not establish a stable grasp.
Contact distance measures recorded contact points to the nearest sampled hand surface. It is not the matched-contact metric in the offline LEAP evaluator.

## Reproduce

Use the existing Mac Python environment and set `GETKITE_KITE_ROOT` and `KITE_ROOT` to the existing KITE checkout, as in [the rollout notes](CF3E_ROLLOUT.md).
Set `CHECKPOINT` to CF-3e's `cf3e_long_hf/best.pt`.

```bash
python scripts/run_barrett_comparison.py \
  --checkpoint "$CHECKPOINT" --out outputs/barrett_dev12

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/analyze_barrett_comparison.py \
  --run outputs/barrett_dev12
```

Use `--resume` with the same settings to continue an interrupted batch; completed runs are preserved.
For a fresh experiment, use a new output directory.

## Next steps

- Share the matched Mac settings and development results with Simon before combining them with his runs.
- Review CF-3e failures using the saved traces; keep extra-call tests separate from this one-call comparison.
- Freeze the setup before the full 100-episode comparison. Disclose overlap with these development episodes if they inform model or settings changes.
- For 100 episodes, agree on the ordering and seed schedule too. Do not reuse a development run if its seed offset differs from its position in the final batch.
- Treat Barrett as a task-execution check, not evidence of generalization to an unseen hand family. The replay uses recorded intents, not a reactive task policy.
