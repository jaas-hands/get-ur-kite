# LEAP live: recorded intents, fresh set s13000000

Plan: docs/leap_live_plan.md (named test: amendment 2026-12-10 02:00, no margin).

## Successes / 100 (Wilson 95 %)

| hand | cf3e_s0 | bnew_tail_s1 | bw1_s2 | rt1_s0 |
|---|---|---|---|---|
| leapnom (nominal LEAP) STOPPED: crashes | 9/100 (5-16 %) | – | 8/40 (10-35 %) | 33/100 (25-43 %) |
| leapfs (middle finger removed) | 33/100 (25-43 %) | 15/100 (9-23 %) | 28/100 (20-37 %) | 19/100 (13-28 %) |
| leapjc (3-joint index, middle + ring removed, 2-joint thumb) STOPPED: crashes | 9/100 (5-16 %) | – | 16/40 (26-55 %) | 26/100 (18-35 %) |
| leapgeo (unseen geometry, no index, no thumb) STOPPED: crashes | 4/100 (2-10 %) | 37/100 (28-47 %) | 32/100 (24-42 %) | 36/68 (41-64 %) |
| leapcomb (ring + thumb only, new geometry) STOPPED: crashes | 6/100 (3-12 %) | – | 4/40 (4-23 %) | 24/100 (17-33 %) |

## Paired difference to the nominal hand (variant − nominal, percentage points, Newcombe 95 %)

| variant | cf3e_s0 | bnew_tail_s1 | bw1_s2 | rt1_s0 |
|---|---|---|---|---|
| leapfs | +24 [+14, +34] * | – | -8 [-19, +3] * | -14 [-26, -2] |

\* named in advance (CF-3e s0, the delivered decoder; BW-1 s2, NH2's best row). The others are descriptive.

## Failure stages (bw1/readout.py nh_table)

### leapnom

### leapnom

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 58/11/16/0/6; 9 | 30.0 (28) | 11.2 | 16.6 | 0.00 | 0.00 |
| bnew_tail_s1 | 0 | | | | | | | | |
| bw1_s2 | 40 | 8/40 (20.0%) | [10.5, 34.8] | 0/0/31/0/1; 8 | 55.0 (39) | 11.1 | 55.3 | 0.03 | 0.00 |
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
| bnew_tail_s1 | 0 | | | | | | | | |
| bw1_s2 | 40 | 16/40 (40.0%) | [26.3, 55.4] | 0/2/17/1/4; 16 | 8.5 (14) | 19.8 | 56.8 | 0.10 | 0.00 |
| rt1_s0 | 100 | 26/100 (26.0%) | [18.4, 35.4] | 1/3/59/2/9; 26 | 10.0 (46) | 18.1 | 65.0 | 0.14 | 0.00 |

### leapgeo

### leapgeo

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 4/100 (4.0%) | [1.6, 9.8] | 76/6/12/0/2; 4 | 6.0 (10) | 31.4 | 19.9 | 0.01 | 0.00 |
| bnew_tail_s1 | 100 | 37/100 (37.0%) | [28.2, 46.8] | 0/5/45/2/11; 37 | 11.0 (19) | 39.9 | 54.0 | 0.05 | 0.00 |
| bw1_s2 | 100 | 32/100 (32.0%) | [23.7, 41.7] | 0/6/51/0/11; 32 | 14.0 (10) | 44.6 | 36.5 | 0.05 | 0.00 |
| rt1_s0 | 68 | 36/68 (52.9%) | [41.2, 64.3] | 0/5/24/0/3; 36 | 16.0 (7) | 37.2 | 57.2 | 0.04 | 0.00 |

### leapcomb

### leapcomb

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| cf3e_s0 | 100 | 6/100 (6.0%) | [2.8, 12.5] | 37/30/21/1/5; 6 | 11.5 (13) | 23.8 | 20.4 | 0.00 | 0.00 |
| bnew_tail_s1 | 0 | | | | | | | | |
| bw1_s2 | 40 | 4/40 (10.0%) | [4.0, 23.1] | 0/8/26/0/2; 4 | 7.0 (9) | 28.1 | 39.6 | 0.15 | 0.00 |
| rt1_s0 | 100 | 24/100 (24.0%) | [16.7, 33.2] | 0/6/66/0/4; 24 | 65.5 (30) | 11.2 | 47.6 | 0.01 | 0.00 |

## Crashes (left out)

- leapnom: bnew_tail_s1 bnew_tail_s1 ep0: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep1: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep2: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep3: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep4: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep5: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep6: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep7: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep8: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep9: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep10: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep11: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep12: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep13: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep14: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep15: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep16: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep17: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep18: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep19: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep20: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep21: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep22: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep23: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep24: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep25: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep26: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep27: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep28: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep29: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep30: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep31: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep32: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep33: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep34: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep35: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep36: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep37: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep38: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep39: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep40: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep41: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep42: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep43: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep44: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep45: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep46: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep47: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep48: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep49: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep50: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep51: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep52: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep53: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep54: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep55: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep56: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep57: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep58: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep59: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep60: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep61: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep62: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep63: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep64: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep65: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep66: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep67: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep68: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep69: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep70: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep71: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep72: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep73: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep74: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep75: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep76: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep77: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep78: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep79: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep80: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep81: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep82: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep83: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep84: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep85: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep86: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep87: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep88: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep89: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep90: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep91: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep92: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep93: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep94: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep95: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep96: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep97: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep98: RuntimeError: done rc=124
- leapnom: bnew_tail_s1 bnew_tail_s1 ep99: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep0: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep1: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep2: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep3: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep4: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep5: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep6: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep10: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep11: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep12: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep13: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep14: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep15: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep16: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep17: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep18: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep19: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep20: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep21: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep22: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep23: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep24: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep25: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep26: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep27: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep28: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep29: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep30: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep31: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep32: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep33: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep34: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep35: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep36: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep37: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep38: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep39: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep40: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep41: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep42: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep43: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep44: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep45: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep46: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep47: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep48: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep49: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep50: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep51: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep52: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep53: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep54: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep55: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep56: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep57: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep58: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep59: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep60: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep61: RuntimeError: done rc=124
- leapnom: bw1_s2 bw1_s2 ep62: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep0: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep1: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep2: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep3: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep4: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep5: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep6: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep7: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep8: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep9: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep10: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep11: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep12: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep13: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep14: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep15: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep16: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep17: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep18: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep19: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep20: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep21: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep22: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep23: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep24: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep25: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep26: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep27: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep28: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep29: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep30: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep31: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep32: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep33: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep34: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep35: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep36: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep37: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep38: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep39: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep40: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep41: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep42: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep43: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep44: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep45: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep46: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep47: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep48: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep49: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep50: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep51: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep52: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep53: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep54: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep55: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep56: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep57: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep58: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep59: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep60: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep61: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep62: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep63: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep64: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep65: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep66: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep67: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep68: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep69: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep70: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep71: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep72: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep73: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep74: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep75: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep76: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep77: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep78: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep79: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep80: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep81: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep82: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep83: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep84: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep85: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep86: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep87: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep88: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep89: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep90: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep91: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep92: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep93: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep94: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep95: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep96: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep97: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep98: RuntimeError: done rc=124
- leapjc: bnew_tail_s1 bnew_tail_s1 ep99: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep0: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep1: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep2: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep3: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep4: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep5: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep6: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep10: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep11: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep12: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep13: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep14: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep15: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep16: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep17: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep18: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep19: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep20: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep21: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep22: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep23: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep24: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep25: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep26: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep27: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep28: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep29: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep30: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep31: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep32: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep33: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep34: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep35: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep36: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep37: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep38: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep39: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep40: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep41: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep42: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep43: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep44: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep45: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep46: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep47: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep48: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep49: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep50: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep51: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep52: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep53: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep54: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep55: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep56: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep57: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep58: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep59: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep60: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep61: RuntimeError: done rc=124
- leapjc: bw1_s2 bw1_s2 ep62: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep6: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep7: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep8: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep56: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep57: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep58: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep59: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep60: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep61: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep62: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep63: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep64: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep65: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep66: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep67: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep68: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep69: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep70: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep71: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep72: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep73: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep74: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep75: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep76: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep77: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep78: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep79: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep80: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep81: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep82: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep83: RuntimeError: done rc=124
- leapgeo: rt1_s0 rt1_s0 ep84: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep0: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep1: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep2: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep3: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep4: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep5: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep6: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep7: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep8: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep9: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep10: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep11: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep12: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep13: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep14: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep15: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep16: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep17: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep18: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep19: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep20: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep21: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep22: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep23: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep24: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep25: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep26: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep27: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep28: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep29: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep30: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep31: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep32: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep33: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep34: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep35: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep36: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep37: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep38: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep39: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep40: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep41: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep42: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep43: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep44: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep45: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep46: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep47: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep48: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep49: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep50: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep51: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep52: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep53: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep54: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep55: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep56: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep57: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep58: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep59: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep60: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep61: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep62: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep63: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep64: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep65: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep66: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep67: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep68: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep69: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep70: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep71: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep72: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep73: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep74: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep75: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep76: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep77: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep78: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep79: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep80: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep81: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep82: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep83: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep84: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep85: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep86: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep87: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep88: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep89: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep90: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep91: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep92: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep93: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep94: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep95: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep96: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep97: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep98: RuntimeError: done rc=124
- leapcomb: bnew_tail_s1 bnew_tail_s1 ep99: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep0: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep1: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep2: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep3: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep4: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep5: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep6: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep10: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep11: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep12: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep13: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep14: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep15: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep16: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep17: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep18: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep19: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep20: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep21: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep22: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep23: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep24: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep25: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep26: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep27: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep28: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep29: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep30: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep31: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep32: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep33: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep34: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep35: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep36: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep37: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep38: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep39: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep40: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep41: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep42: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep43: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep44: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep45: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep46: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep47: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep48: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep49: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep50: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep51: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep52: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep53: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep54: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep55: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep56: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep57: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep58: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep59: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep60: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep61: RuntimeError: done rc=124
- leapcomb: bw1_s2 bw1_s2 ep62: RuntimeError: done rc=124
