# Episode 55 traces (Janice)

Copied 2026-11-29 from Janice's shared Drive folder "Janice - episode 55 traces and analysis" / "Per-step analysis":
`kite_trace.npz`, `cf3e_trace.npz` and `per_step.csv`. They were made by `scripts/analyze_oracle_trace.py` on her branch
`cf3e-evaluation` (00341fe); see `docs/EPISODE55_ANALYSIS.md` there.

They come from a Barrett Oracle-Intent rollout (mug, source episode 55), 120 control steps at 20 Hz, one rollout with KITE's
decoder and one with CF-3e s0. Per step they hold the saved oracle intent (256), the requested contacts (world), the phase,
the dataset shift, and the logged states, targets and executed states.

Used by `scripts/decoder/closed_loop/replay_ep55.py`, the offline closed-loop replay. Unmodified copies; `SHA256SUMS` lists
their hashes.
