# A few things to confirm before submission

Start with `main.pdf`; edit `main.tex`. The brown notes in the report still need review.

- Anushka / Aryan: could you check the J1 architecture description, including how the contact stage is used during inference, and confirm the CF-3e, B-new + tail, and BW-1 recipes and names?

- Anushka / Aryan: are there newer results or a final checkpoint we should use? Please also check the multistep training and larger model summaries. If we include FS v2, we’ll need its final results for each episode and a matched control.

- Simon: are NH2 / s11000000 still the main task results? Could you confirm one call per step, the success rule, and simulation version, or point us to the final evaluation if it changed?

- Simon: could you confirm the denominators of 499 for CF-3e and BW-1 seed 3, and that the ten recovered B-new seed 0 runs should count as failures?

- Simon: could you check the Shadow B3/B4 data budgets and earlier Shadow head training? The table uses the fresh 2,000 records.

- Simon: if we include the reactive policy results, could you share the final readout with the policy and decoder checkpoints/seeds, hands, episode IDs/counts, success rule, calls per step, and any wrist scaling? We’ll keep these separate from the recorded intent results.

- Simon / team: if we make a statistical significance claim across training seeds, how should we handle the repeated baseline episodes? Do we have a final evaluation set that we haven’t used for model selection?

- Everyone: please check author order, NetIDs, contributions, and the AI disclosure. Can the private policy details be included in the submitted report? We should also resolve the highlighted notes before submitting.

The current AI disclosure also needs to include the analysis and report drafting assistance before submission, as required by the course.
