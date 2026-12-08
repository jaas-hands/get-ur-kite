# Sources for the report update

The report keeps three settings separate: offline contact tests, physics simulation with recorded intents, and execution under KITE's task policy. Results from different episode sets are not combined.

| Report content | Source |
| --- | --- |
| RT1 recipe and raw step 100,000 checkpoints | [RT1 evaluation plan](https://github.com/jaas-hands/get-ur-kite/blob/cbc25b6/docs/rt1_eval_plan.md) |
| RT1 LEAP row and shipped Barrett recorded intent counts | [RT1 readout](https://github.com/jaas-hands/get-ur-kite/blob/c860a12/docs/rt1_readout.md) |
| Shadow recorded intent success counts | [NH2 Shadow readout](https://github.com/jaas-hands/get-ur-kite/blob/f98ac69/docs/nh2_shadow_readout.md) |
| Task policy table, per-seed examples, and point cloud failures | [Team's task policy results](https://claude.ai/artifact/LGpau79h6ANv8Qcs3btkbv#task-policy) and [evaluation plan](https://github.com/jaas-hands/get-ur-kite/blob/fb19f3f/docs/task_policy_rt1_plan.md) |
| Collision settings and Wuji full collision comparison | [Team's video and collision notes](https://claude.ai/artifact/LGpau79h6ANv8Qcs3btkbv#videos) |
| Pending policy evaluations on seven additional hands | [New hand policy plan](https://github.com/jaas-hands/get-ur-kite/blob/4dbdf3c/docs/task_policy_nh_plan.md) |

The task policy table records the published results available for this revision. These are descriptive counts from 100 shipped episodes repeated with policy seeds 1, 2, and 3, not 300 independent tasks. Three calls use more computation than KITE's one call. The policy code and weights are not included here.

RT1's Shadow offline results use earlier validation records, so they are not added to the fresh 2,000-record Shadow table. The eight completed Shadow simulation rows use recorded intents, not the task policy.

Simon's memo, *Training spec: closed-loop robustness on unseen hands*, proposes further RT1 training. That proposal and the new hand policy runs remain pending in this report. Neither is presented as completed work.
