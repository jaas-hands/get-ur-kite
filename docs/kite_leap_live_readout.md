# LEAP live: KITE row (B0-ds) on the nominal LEAP hand, s13000000

Plan: docs/leap_live_plan.md (amendment 2026-12-12). Grade B: fresh episodes, but a comparison not named in advance, added after the GET results were read.

## Successes / 100 (Wilson 95 %)

| row | successes | Wilson 95 % |
|---|---|---|
| kite_b0ds | 15/100 | 9-23 % |
| cf3e_s0 | 9/100 | 5-16 % |
| bnew_tail_s1 | 27/100 | 19-36 % |
| bw1_s2 | 27/100 | 19-36 % |
| rt1_s0 | 33/100 | 25-43 % |

## KITE (kite_b0ds) vs each GET row, same episodes

| GET row | pairs | only KITE | only GET | KITE − GET (points, Newcombe 95 %) | exact McNemar p |
|---|---|---|---|---|---|
| cf3e_s0 | 100 | 15 | 9 | +6 [-4, +16] | 0.307 |
| bnew_tail_s1 | 100 | 10 | 22 | -12 [-23, -1] | 0.0501 |
| bw1_s2 | 100 | 7 | 19 | -12 [-22, -2] | 0.029 |
| rt1_s0 | 100 | 8 | 26 | -18 [-29, -7] | 0.00294 |

## Failure stages (bw1/readout.py nh_table)

### leapnom

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| kite_b0ds | 100 | 15/100 (15.0%) | [9.3, 23.3] | 0/6/60/16/3; 15 | 18.0 (28) | 14.7 | 22.4 | 0.03 | 0.00 |
| cf3e_s0 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 58/11/16/0/6; 9 | 30.0 (28) | 11.2 | 16.6 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 27/100 (27.0%) | [19.3, 36.4] | 0/5/61/1/6; 27 | 59.0 (73) | 14.6 | 53.5 | 0.15 | 0.00 |
| bw1_s2 | 100 | 27/100 (27.0%) | [19.3, 36.4] | 0/0/67/0/6; 27 | 60.5 (96) | 11.4 | 55.0 | 0.05 | 0.00 |
| rt1_s0 | 100 | 33/100 (33.0%) | [24.6, 42.7] | 0/5/57/0/5; 33 | 55.0 (68) | 16.3 | 60.3 | 0.10 | 0.00 |

## Crashes (left out)

- none
