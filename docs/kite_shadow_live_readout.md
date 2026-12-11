# Shadow live: KITE row (B4-Shadow) next to the GET rows, s11000000

Plan: docs/nh2_live_plan.md (Part C; KITE row by amendment 2026-12-11). Descriptive (C): the GET rows' results on
these episodes were read on Dec 8.

## Successes / 100 (Wilson 95 %)

| row | successes | Wilson 95 % |
|---|---|---|
| kite_b4 | 9/100 | 5-16 % |
| bnew_tail_s0 | 0/100 | 0-4 % |
| bnew_tail_s1 | 9/100 | 5-16 % |
| bnew_tail_s2 | 10/100 | 6-17 % |
| bw1_s0 | 6/100 | 3-12 % |
| bw1_s1 | 4/100 | 2-10 % |
| bw1_s2 | 1/100 | 0-5 % |
| bw1_s3 | 4/100 | 2-10 % |
| cf3e_s0 | 3/100 | 1-8 % |

## KITE (kite_b4) vs each GET row, same episodes

| GET row | pairs | only KITE | only GET | KITE − GET (points, Newcombe 95 %) | exact McNemar p |
|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 9 | 0 | +9 [+3, +16] | 0.00391 |
| bnew_tail_s1 | 100 | 7 | 7 | +0 [-8, +8] | 1 |
| bnew_tail_s2 | 100 | 8 | 9 | -1 [-10, +8] | 1 |
| bw1_s0 | 100 | 7 | 4 | +3 [-4, +10] | 0.549 |
| bw1_s1 | 100 | 7 | 2 | +5 [-1, +12] | 0.18 |
| bw1_s2 | 100 | 9 | 1 | +8 [+2, +15] | 0.0215 |
| bw1_s3 | 100 | 8 | 3 | +5 [-2, +13] | 0.227 |
| cf3e_s0 | 100 | 7 | 1 | +6 [+0, +13] | 0.0703 |

## Failure stages (bw1/readout.py nh_table)

### shadow

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| kite_b4 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 1/29/54/0/7; 9 | 54.0 (50) | 6.1 | 17.7 | 0.00 | 0.00 |
| bnew_tail_s0 | 100 | 0/100 (0.0%) | [0.0, 3.7] | 0/17/80/0/3; 0 | 48.5 (20) | 12.2 | 19.6 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 0/25/56/0/10; 9 | 49.0 (65) | 6.1 | 18.6 | 0.00 | 0.00 |
| bnew_tail_s2 | 100 | 10/100 (10.0%) | [5.5, 17.4] | 0/21/61/2/6; 10 | 28.0 (63) | 5.5 | 16.7 | 0.01 | 0.00 |
| bw1_s0 | 100 | 6/100 (6.0%) | [2.8, 12.5] | 0/30/62/0/2; 6 | 58.0 (58) | 13.0 | 24.4 | 0.00 | 0.00 |
| bw1_s1 | 100 | 4/100 (4.0%) | [1.6, 9.8] | 0/4/92/0/0; 4 | 72.0 (90) | 13.6 | 23.2 | 0.00 | 0.00 |
| bw1_s2 | 100 | 1/100 (1.0%) | [0.2, 5.4] | 2/41/55/0/1; 1 | 34.0 (59) | 14.8 | 24.6 | 0.00 | 0.00 |
| bw1_s3 | 100 | 4/100 (4.0%) | [1.6, 9.8] | 0/29/65/1/1; 4 | 14.0 (37) | 14.8 | 30.1 | 0.00 | 0.00 |
| cf3e_s0 | 100 | 3/100 (3.0%) | [1.0, 8.5] | 6/8/80/0/3; 3 | 69.0 (86) | 5.6 | 11.7 | 0.00 | 0.00 |

## Crashes (left out)

- none
