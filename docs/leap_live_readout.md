# LEAP live: recorded intents, fresh set s13000000

Plan: docs/leap_live_plan.md (named test: amendment 2026-12-10 02:00, no margin).

Run record (amendments 2026-12-10 15:45, 2026-12-11 00:40): all 2,000 runs complete, none left out. 1,200 runs that never started (no EGL on two nodes) were rerun; 512 runs that hit the wall clock in post-processing got only contact_lag.py on their saved trace (no episode rerun). A first readout (docs/leap_live_readout_attempt1.md) showed every cell complete at that time: all of leapfs and leapgeo except leapgeo RT-1 (68 of 100 shown), and CF-3e and RT-1 on leapnom, leapjc and leapcomb, with 40 of 100 BW-1 runs there; B-new + tail on those three hands was not shown before the remaining runs were final; no run was changed after it. Readout job 819985, code 5940459.

## Successes / 100 (Wilson 95 %)

| hand | cf3e_s0 | bnew_tail_s1 | bw1_s2 | rt1_s0 |
|---|---|---|---|---|
| leapnom (nominal LEAP) | 9/100 (5-16 %) | 27/100 (19-36 %) | 27/100 (19-36 %) | 33/100 (25-43 %) |
| leapfs (middle finger removed) | 33/100 (25-43 %) | 15/100 (9-23 %) | 28/100 (20-37 %) | 19/100 (13-28 %) |
| leapjc (3-joint index, middle + ring removed, 2-joint thumb) | 9/100 (5-16 %) | 38/100 (29-48 %) | 37/100 (28-47 %) | 26/100 (18-35 %) |
| leapgeo (unseen geometry, no index, no thumb) | 4/100 (2-10 %) | 37/100 (28-47 %) | 32/100 (24-42 %) | 56/100 (46-65 %) |
| leapcomb (ring + thumb only, new geometry) | 6/100 (3-12 %) | 15/100 (9-23 %) | 22/100 (15-31 %) | 24/100 (17-33 %) |

## Paired difference to the nominal hand (variant − nominal, percentage points, Newcombe 95 %)

| variant | cf3e_s0 | bnew_tail_s1 | bw1_s2 | rt1_s0 |
|---|---|---|---|---|
| leapfs | +24 [+14, +34] * | -12 [-24, +0] | +1 [-7, +9] * | -14 [-26, -2] |
| leapjc | +0 [-8, +8] * | +11 [-2, +24] | +10 [-1, +21] * | -7 [-19, +5] |
| leapgeo | -5 [-12, +1] * | +10 [-1, +21] | +5 [-7, +17] * | +23 [+11, +34] |
| leapcomb | -3 [-10, +4] * | -12 [-23, -1] | -5 [-15, +5] * | -9 [-19, +2] |

\* named in advance (CF-3e s0, the delivered decoder; BW-1 s2, NH2's best row). The others are descriptive.

## Failure stages (bw1/readout.py nh_table)

### leapnom

### leapnom

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 58/11/16/0/6; 9 | 30.0 (28) | 11.2 | 16.6 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 27/100 (27.0%) | [19.3, 36.4] | 0/5/61/1/6; 27 | 59.0 (73) | 14.6 | 53.5 | 0.15 | 0.00 |
| bw1_s2 | 100 | 27/100 (27.0%) | [19.3, 36.4] | 0/0/67/0/6; 27 | 60.5 (96) | 11.4 | 55.0 | 0.05 | 0.00 |
| rt1_s0 | 100 | 33/100 (33.0%) | [24.6, 42.7] | 0/5/57/0/5; 33 | 55.0 (68) | 16.3 | 60.3 | 0.10 | 0.00 |

### leapfs

### leapfs

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 33/100 (33.0%) | [24.6, 42.7] | 12/14/33/4/4; 33 | 12.5 (32) | 15.0 | 17.1 | 0.01 | 0.00 |
| bnew_tail_s1 | 100 | 15/100 (15.0%) | [9.3, 23.3] | 0/14/62/4/5; 15 | 39.5 (80) | 17.5 | 54.7 | 0.02 | 0.00 |
| bw1_s2 | 100 | 28/100 (28.0%) | [20.1, 37.5] | 0/3/59/0/10; 28 | 43.5 (94) | 10.8 | 55.6 | 0.06 | 0.00 |
| rt1_s0 | 100 | 19/100 (19.0%) | [12.5, 27.8] | 0/11/62/3/5; 19 | 54.0 (73) | 11.2 | 63.4 | 0.07 | 0.00 |

### leapjc

### leapjc

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 0/25/64/0/2; 9 | 15.0 (20) | 16.3 | 16.5 | 0.02 | 0.00 |
| bnew_tail_s1 | 100 | 38/100 (38.0%) | [29.1, 47.8] | 0/8/47/0/7; 38 | 5.0 (10) | 54.6 | 54.1 | 0.08 | 0.00 |
| bw1_s2 | 100 | 37/100 (37.0%) | [28.2, 46.8] | 0/9/47/1/6; 37 | 7.5 (20) | 37.0 | 57.0 | 0.09 | 0.00 |
| rt1_s0 | 100 | 26/100 (26.0%) | [18.4, 35.4] | 1/3/59/2/9; 26 | 10.0 (46) | 18.1 | 65.0 | 0.14 | 0.00 |

### leapgeo

### leapgeo

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 4/100 (4.0%) | [1.6, 9.8] | 76/6/12/0/2; 4 | 6.0 (10) | 31.4 | 19.9 | 0.01 | 0.00 |
| bnew_tail_s1 | 100 | 37/100 (37.0%) | [28.2, 46.8] | 0/5/45/2/11; 37 | 11.0 (19) | 39.9 | 54.0 | 0.05 | 0.00 |
| bw1_s2 | 100 | 32/100 (32.0%) | [23.7, 41.7] | 0/6/51/0/11; 32 | 14.0 (10) | 44.6 | 36.5 | 0.05 | 0.00 |
| rt1_s0 | 100 | 56/100 (56.0%) | [46.2, 65.3] | 0/8/32/0/4; 56 | 15.0 (12) | 37.0 | 57.2 | 0.04 | 0.00 |

### leapcomb

### leapcomb

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 6/100 (6.0%) | [2.8, 12.5] | 37/30/21/1/5; 6 | 11.5 (13) | 23.8 | 20.4 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 15/100 (15.0%) | [9.3, 23.3] | 0/8/72/1/4; 15 | 8.0 (23) | 18.6 | 53.1 | 0.09 | 0.00 |
| bw1_s2 | 100 | 22/100 (22.0%) | [15.0, 31.1] | 0/9/66/0/3; 22 | 7.0 (10) | 29.4 | 40.0 | 0.11 | 0.00 |
| rt1_s0 | 100 | 24/100 (24.0%) | [16.7, 33.2] | 0/6/66/0/4; 24 | 65.5 (30) | 11.2 | 47.6 | 0.01 | 0.00 |

## Crashes (left out)

- none
