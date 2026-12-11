# Candidate result figures (Dec 11)

Made by `scripts/plot_result_candidates.py` from committed readouts only (inputs listed in the script docstring). That script was removed on Dec 11 when the report figures moved to `scripts/plot_report.py`; get it back with `git show 1e47645:scripts/plot_result_candidates.py`.
Two settings are kept apart: **recorded intents** (KITE's recorded Oracle-Intent episode, no task policy) and
**task policy** (KITE's trained task policy drives the episode).

| file | question | finding |
|---|---|---|
| cand_a_offline_vs_closed_loop | Does offline accuracy predict closed-loop success? | No. BW-1 and RT-1 are ~2 mm worse offline than B-new + tail but match KITE on Barrett (58–83 vs 73); on Shadow all fail regardless. |
| cand_b_recorded_all_hands | How far out does the decoder carry, with recorded intents? | LEAP family 15–56, KITE's hands up to KITE (Barrett BW-1 76 vs 65), new families 6–40 for B-new + tail and BW-1 (CF-3e 0–15), Shadow ≤ 10. |
| cand_c_task_policy_all_hands | Same question under KITE's task policy, 15 hands | RT-1 nearly matches KITE on Allegro and Barrett; Wuji and most new hands stay far below. |
| cand_d_three_calls_per_step | What do 3 decoder calls per step buy? | +24 to +45 points on LEAP finger subset / combined, MetaHand, Barrett, Schunk; nothing or slightly negative on XHand, LEAP geometry, Allegro. |
| cand_e_decoder_versions_kite_hands | Progress over decoder versions on KITE's hands | Barrett 0 → 67 (RT-1) → 98 (3 calls, above KITE 76); Allegro 39 → 82 (KITE 86); Wuji stays at 20–46 (KITE 80). |
| cand_f_leap_variants_vs_nominal | Robust to held-out LEAP variants? | Named tests (CF-3e s0, BW-1 s2): no clear drop on any variant. |
| cand_g_component_swap | Which part of our output costs the episode? | Fingers: KITE's fingers lift Wuji/Allegro for B-new + tail and Barrett for BW-1 (36 → 80), but they hurt B-new + tail on Barrett (39 → 25). The wrist matters less. |
| cand_h_failure_stages | Where do episodes fail? | Mostly "grasped, no lift"; CF-3e often never touches the object (lag). |
| cand_i_offline_kite_hands | Offline gap to KITE on its own hands | KITE 3.3–4.3 mm vs ours 5.4–10.0 mm; largest gap on Wuji (new to GET). |
