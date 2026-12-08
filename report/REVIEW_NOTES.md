# A few things to confirm before submission

Start with `main.pdf`; edit `main.tex`. The brown notes still need the team's review.

- Anushka / Aryan: please confirm the J1 architecture and CF-3e, B-new + tail, BW-1, and RT1 recipes. Is RT1 still a diagnostic checkpoint, or the final model? The report uses its raw step 100,000 snapshots for seeds 0 and 2.
- Simon: please confirm which results to retain for submission. Table 3 uses NH2 recorded intents; Table 4 uses the shipped 100 episodes with three task policy seeds. The extra calls are separate diagnostics, not an equal compute comparison.
- Simon: please confirm the two 499-run denominators and the ten recovered B-new seed 0 failures in NH2, and the Shadow B3/B4 additional data budgets and prior head training.
- Simon: the seven new hand policy evaluations remain pending while the evaluator is adapted. Please share the final readout and settings when ready. The completed Shadow recorded intent runs are included; they do not include RT1 or a KITE Shadow baseline.
- Anushka / Aryan: the proposed RT1 robustness training is marked pending. Let us know if it finishes, with its changed training recipe and matched results. It is separate from the earlier BW-1 multistep trial.
- Simon / team: the current results reuse inspected episodes. Please identify any fresh confirmation set and review the collision settings limitation before submission.
- Everyone: check author order, NetIDs, contributions, and the AI disclosure. Resolve the highlighted notes and confirm what details of the privately supplied policy may appear in the submitted report.

`RESULT_SOURCES.md` points to the readouts behind this update. No new training or evaluation was run for the report revision.
