> Not the record: output of nh2_readout.py as committed (10 restored Inspire runs counted as crashes). The record is docs/nh2_readout.md (see the 2026-12-04 entry in docs/nh2_live_plan.md).

# NH2: candidate seeds live on new hands and KITE's hands (fresh set s11000000)

Plan: docs/nh2_live_plan.md. 1 decoder call per step, our J1 adapter, 100 episodes per hand and row.

## Primary P1 (Part A): BW-1 (s2 + s3) vs B-new + tail s0, summed over the 5 new hands and both seeds

| pairs | BW-1 ok | B-new + tail s0 ok | only BW-1 | only B-new + tail s0 | exact p |
|---|---|---|---|---|---|
| 979 | 266 | 220 | 149 | 103 | 0.004492 |

## Part A, successes / 100 per hand (pooled = / 500)

| row | inspire | aero | sharpa | metahand | schunk | pooled |
|---|---|---|---|---|---|---|
| bnew_tail_s0 | 40 (of 90) | 18 | 18 | 8 | 26 | 110 |
| bnew_tail_s1 | 36 | 22 | 30 | 6 | 25 | 119 |
| bnew_tail_s2 | 31 | 18 | 25 | 8 | 30 | 112 |
| bw1_s0 | 66 | 17 | 20 | 10 | 33 | 146 |
| bw1_s1 | 54 | 17 | 18 | 7 | 18 | 114 |
| bw1_s2 | 38 | 20 | 29 | 20 | 40 | 147 |
| bw1_s3 | 53 (of 99) | 9 | 14 | 12 | 33 | 121 |
| cf3e_s0 | 1 (of 99) | 1 | 15 | 0 | 3 | 20 |

## Part A, secondary (report only): each row vs CF-3e s0 and vs B-new + tail s0

| comparison | hands | pairs | a ok | b ok | only a | only b | p |
|---|---|---|---|---|---|---|---|
| bnew_tail_s0 vs cf3e_s0 | inspire | 90 | 40 | 1 | 39 | 0 | 3.638e-12 |
| bnew_tail_s0 vs cf3e_s0 | aero | 100 | 18 | 1 | 18 | 1 | 7.629e-05 |
| bnew_tail_s0 vs cf3e_s0 | sharpa | 100 | 18 | 15 | 11 | 8 | 0.6476 |
| bnew_tail_s0 vs cf3e_s0 | metahand | 100 | 8 | 0 | 8 | 0 | 0.007812 |
| bnew_tail_s0 vs cf3e_s0 | schunk | 100 | 26 | 3 | 24 | 1 | 1.55e-06 |
| bnew_tail_s0 vs cf3e_s0 | pooled | 490 | 110 | 20 | 100 | 10 | 8.01e-20 |
| bnew_tail_s1 vs cf3e_s0 | inspire | 99 | 36 | 1 | 35 | 0 | 5.821e-11 |
| bnew_tail_s1 vs cf3e_s0 | aero | 100 | 22 | 1 | 22 | 1 | 5.722e-06 |
| bnew_tail_s1 vs cf3e_s0 | sharpa | 100 | 30 | 15 | 24 | 9 | 0.01353 |
| bnew_tail_s1 vs cf3e_s0 | metahand | 100 | 6 | 0 | 6 | 0 | 0.03125 |
| bnew_tail_s1 vs cf3e_s0 | schunk | 100 | 25 | 3 | 24 | 2 | 1.049e-05 |
| bnew_tail_s1 vs cf3e_s0 | pooled | 499 | 119 | 20 | 111 | 12 | 3.026e-21 |
| bnew_tail_s2 vs cf3e_s0 | inspire | 99 | 31 | 1 | 31 | 1 | 1.537e-08 |
| bnew_tail_s2 vs cf3e_s0 | aero | 100 | 18 | 1 | 18 | 1 | 7.629e-05 |
| bnew_tail_s2 vs cf3e_s0 | sharpa | 100 | 25 | 15 | 20 | 10 | 0.09874 |
| bnew_tail_s2 vs cf3e_s0 | metahand | 100 | 8 | 0 | 8 | 0 | 0.007812 |
| bnew_tail_s2 vs cf3e_s0 | schunk | 100 | 30 | 3 | 28 | 1 | 1.118e-07 |
| bnew_tail_s2 vs cf3e_s0 | pooled | 499 | 112 | 20 | 105 | 13 | 4.764e-19 |
| bw1_s0 vs cf3e_s0 | inspire | 99 | 66 | 1 | 65 | 0 | 5.421e-20 |
| bw1_s0 vs cf3e_s0 | aero | 100 | 17 | 1 | 17 | 1 | 0.000145 |
| bw1_s0 vs cf3e_s0 | sharpa | 100 | 20 | 15 | 13 | 8 | 0.3833 |
| bw1_s0 vs cf3e_s0 | metahand | 100 | 10 | 0 | 10 | 0 | 0.001953 |
| bw1_s0 vs cf3e_s0 | schunk | 100 | 33 | 3 | 32 | 2 | 6.938e-08 |
| bw1_s0 vs cf3e_s0 | pooled | 499 | 146 | 20 | 137 | 11 | 7.775e-29 |
| bw1_s1 vs cf3e_s0 | inspire | 99 | 53 | 1 | 52 | 0 | 4.441e-16 |
| bw1_s1 vs cf3e_s0 | aero | 100 | 17 | 1 | 16 | 0 | 3.052e-05 |
| bw1_s1 vs cf3e_s0 | sharpa | 100 | 18 | 15 | 13 | 10 | 0.6776 |
| bw1_s1 vs cf3e_s0 | metahand | 100 | 7 | 0 | 7 | 0 | 0.01562 |
| bw1_s1 vs cf3e_s0 | schunk | 100 | 18 | 3 | 18 | 3 | 0.00149 |
| bw1_s1 vs cf3e_s0 | pooled | 499 | 113 | 20 | 106 | 13 | 2.671e-19 |
| bw1_s2 vs cf3e_s0 | inspire | 99 | 37 | 1 | 36 | 0 | 2.91e-11 |
| bw1_s2 vs cf3e_s0 | aero | 100 | 20 | 1 | 20 | 1 | 2.098e-05 |
| bw1_s2 vs cf3e_s0 | sharpa | 100 | 29 | 15 | 22 | 8 | 0.01612 |
| bw1_s2 vs cf3e_s0 | metahand | 100 | 20 | 0 | 20 | 0 | 1.907e-06 |
| bw1_s2 vs cf3e_s0 | schunk | 100 | 40 | 3 | 37 | 0 | 1.455e-11 |
| bw1_s2 vs cf3e_s0 | pooled | 499 | 146 | 20 | 135 | 9 | 5.457e-30 |
| bw1_s3 vs cf3e_s0 | inspire | 98 | 53 | 1 | 53 | 1 | 6.106e-15 |
| bw1_s3 vs cf3e_s0 | aero | 100 | 9 | 1 | 9 | 1 | 0.02148 |
| bw1_s3 vs cf3e_s0 | sharpa | 100 | 14 | 15 | 8 | 9 | 1 |
| bw1_s3 vs cf3e_s0 | metahand | 100 | 12 | 0 | 12 | 0 | 0.0004883 |
| bw1_s3 vs cf3e_s0 | schunk | 100 | 33 | 3 | 33 | 3 | 2.272e-07 |
| bw1_s3 vs cf3e_s0 | pooled | 498 | 121 | 20 | 115 | 14 | 6.51e-21 |
| bnew_tail_s1 vs bnew_tail_s0 | inspire | 90 | 32 | 40 | 13 | 21 | 0.2295 |
| bnew_tail_s1 vs bnew_tail_s0 | aero | 100 | 22 | 18 | 15 | 11 | 0.5572 |
| bnew_tail_s1 vs bnew_tail_s0 | sharpa | 100 | 30 | 18 | 22 | 10 | 0.0501 |
| bnew_tail_s1 vs bnew_tail_s0 | metahand | 100 | 6 | 8 | 5 | 7 | 0.7744 |
| bnew_tail_s1 vs bnew_tail_s0 | schunk | 100 | 25 | 26 | 14 | 15 | 1 |
| bnew_tail_s1 vs bnew_tail_s0 | pooled | 490 | 115 | 110 | 69 | 64 | 0.7289 |
| bnew_tail_s2 vs bnew_tail_s0 | inspire | 90 | 27 | 40 | 10 | 23 | 0.03508 |
| bnew_tail_s2 vs bnew_tail_s0 | aero | 100 | 18 | 18 | 13 | 13 | 1 |
| bnew_tail_s2 vs bnew_tail_s0 | sharpa | 100 | 25 | 18 | 17 | 10 | 0.2478 |
| bnew_tail_s2 vs bnew_tail_s0 | metahand | 100 | 8 | 8 | 8 | 8 | 1 |
| bnew_tail_s2 vs bnew_tail_s0 | schunk | 100 | 30 | 26 | 13 | 9 | 0.5235 |
| bnew_tail_s2 vs bnew_tail_s0 | pooled | 490 | 108 | 110 | 61 | 63 | 0.9285 |
| bw1_s0 vs bnew_tail_s0 | inspire | 90 | 64 | 40 | 27 | 3 | 8.43e-06 |
| bw1_s0 vs bnew_tail_s0 | aero | 100 | 17 | 18 | 14 | 15 | 1 |
| bw1_s0 vs bnew_tail_s0 | sharpa | 100 | 20 | 18 | 12 | 10 | 0.8318 |
| bw1_s0 vs bnew_tail_s0 | metahand | 100 | 10 | 8 | 9 | 7 | 0.8036 |
| bw1_s0 vs bnew_tail_s0 | schunk | 100 | 33 | 26 | 20 | 13 | 0.2962 |
| bw1_s0 vs bnew_tail_s0 | pooled | 490 | 144 | 110 | 82 | 48 | 0.003634 |
| bw1_s1 vs bnew_tail_s0 | inspire | 90 | 48 | 40 | 20 | 12 | 0.2153 |
| bw1_s1 vs bnew_tail_s0 | aero | 100 | 17 | 18 | 10 | 11 | 1 |
| bw1_s1 vs bnew_tail_s0 | sharpa | 100 | 18 | 18 | 10 | 10 | 1 |
| bw1_s1 vs bnew_tail_s0 | metahand | 100 | 7 | 8 | 7 | 8 | 1 |
| bw1_s1 vs bnew_tail_s0 | schunk | 100 | 18 | 26 | 4 | 12 | 0.07681 |
| bw1_s1 vs bnew_tail_s0 | pooled | 490 | 108 | 110 | 51 | 53 | 0.9219 |
| bw1_s2 vs bnew_tail_s0 | inspire | 90 | 37 | 40 | 12 | 15 | 0.7011 |
| bw1_s2 vs bnew_tail_s0 | aero | 100 | 20 | 18 | 15 | 13 | 0.8506 |
| bw1_s2 vs bnew_tail_s0 | sharpa | 100 | 29 | 18 | 20 | 9 | 0.06143 |
| bw1_s2 vs bnew_tail_s0 | metahand | 100 | 20 | 8 | 19 | 7 | 0.02896 |
| bw1_s2 vs bnew_tail_s0 | schunk | 100 | 40 | 26 | 19 | 5 | 0.006611 |
| bw1_s2 vs bnew_tail_s0 | pooled | 490 | 146 | 110 | 85 | 49 | 0.002372 |
| bw1_s3 vs bnew_tail_s0 | inspire | 89 | 52 | 40 | 23 | 11 | 0.05761 |
| bw1_s3 vs bnew_tail_s0 | aero | 100 | 9 | 18 | 4 | 13 | 0.04904 |
| bw1_s3 vs bnew_tail_s0 | sharpa | 100 | 14 | 18 | 8 | 12 | 0.5034 |
| bw1_s3 vs bnew_tail_s0 | metahand | 100 | 12 | 8 | 11 | 7 | 0.4807 |
| bw1_s3 vs bnew_tail_s0 | schunk | 100 | 33 | 26 | 18 | 11 | 0.2649 |
| bw1_s3 vs bnew_tail_s0 | pooled | 489 | 120 | 110 | 64 | 54 | 0.4075 |
| cf3e_s0 vs bnew_tail_s0 | inspire | 90 | 1 | 40 | 0 | 39 | 3.638e-12 |
| cf3e_s0 vs bnew_tail_s0 | aero | 100 | 1 | 18 | 1 | 18 | 7.629e-05 |
| cf3e_s0 vs bnew_tail_s0 | sharpa | 100 | 15 | 18 | 8 | 11 | 0.6476 |
| cf3e_s0 vs bnew_tail_s0 | metahand | 100 | 0 | 8 | 0 | 8 | 0.007812 |
| cf3e_s0 vs bnew_tail_s0 | schunk | 100 | 3 | 26 | 1 | 24 | 1.55e-06 |
| cf3e_s0 vs bnew_tail_s0 | pooled | 490 | 20 | 110 | 10 | 100 | 8.01e-20 |

## Part B, successes / 100 (KITE's hands, with KITE)

| row | barrett | wuji | allegro |
|---|---|---|---|
| bnew_tail_s0 | 39 | 26 | 3 |
| bnew_tail_s1 | 44 | 32 | 22 |
| bnew_tail_s2 | 62 | 20 | 16 |
| bw1_s0 | 73 | 15 | 11 |
| bw1_s1 | 66 | 49 | 14 |
| bw1_s2 | 76 | 29 | 10 |
| bw1_s3 | 63 | 44 | 17 |
| cf3e_s0 | 1 | 12 | 0 |
| kite | 65 | 65 | 17 |

## Part B, secondary (report only): each row vs KITE, CF-3e s0, B-new + tail s0

| comparison | hand | pairs | a ok | b ok | only a | only b | p |
|---|---|---|---|---|---|---|---|
| bnew_tail_s0 vs kite | barrett | 100 | 39 | 65 | 14 | 40 | 0.0005354 |
| bnew_tail_s0 vs kite | wuji | 100 | 26 | 65 | 3 | 42 | 8.655e-10 |
| bnew_tail_s0 vs kite | allegro | 100 | 3 | 17 | 2 | 16 | 0.001312 |
| bnew_tail_s1 vs kite | barrett | 100 | 44 | 65 | 16 | 37 | 0.005486 |
| bnew_tail_s1 vs kite | wuji | 100 | 32 | 65 | 5 | 38 | 2.5e-07 |
| bnew_tail_s1 vs kite | allegro | 100 | 22 | 17 | 15 | 10 | 0.4244 |
| bnew_tail_s2 vs kite | barrett | 100 | 62 | 65 | 23 | 26 | 0.7754 |
| bnew_tail_s2 vs kite | wuji | 100 | 20 | 65 | 4 | 49 | 7.054e-11 |
| bnew_tail_s2 vs kite | allegro | 100 | 16 | 17 | 13 | 14 | 1 |
| bw1_s0 vs kite | barrett | 100 | 73 | 65 | 26 | 18 | 0.2912 |
| bw1_s0 vs kite | wuji | 100 | 15 | 65 | 5 | 55 | 1.038e-11 |
| bw1_s0 vs kite | allegro | 100 | 11 | 17 | 8 | 14 | 0.2863 |
| bw1_s1 vs kite | barrett | 100 | 66 | 65 | 19 | 18 | 1 |
| bw1_s1 vs kite | wuji | 100 | 49 | 65 | 18 | 34 | 0.03648 |
| bw1_s1 vs kite | allegro | 100 | 14 | 17 | 13 | 16 | 0.7111 |
| bw1_s2 vs kite | barrett | 100 | 76 | 65 | 26 | 15 | 0.1173 |
| bw1_s2 vs kite | wuji | 100 | 29 | 65 | 7 | 43 | 2.099e-07 |
| bw1_s2 vs kite | allegro | 100 | 10 | 17 | 9 | 16 | 0.2295 |
| bw1_s3 vs kite | barrett | 100 | 63 | 65 | 15 | 17 | 0.8601 |
| bw1_s3 vs kite | wuji | 100 | 44 | 65 | 17 | 38 | 0.006456 |
| bw1_s3 vs kite | allegro | 100 | 17 | 17 | 15 | 15 | 1 |
| cf3e_s0 vs kite | barrett | 100 | 1 | 65 | 0 | 64 | 1.084e-19 |
| cf3e_s0 vs kite | wuji | 100 | 12 | 65 | 5 | 58 | 1.662e-12 |
| cf3e_s0 vs kite | allegro | 100 | 0 | 17 | 0 | 17 | 1.526e-05 |
| bnew_tail_s0 vs cf3e_s0 | barrett | 100 | 39 | 1 | 38 | 0 | 7.276e-12 |
| bnew_tail_s0 vs cf3e_s0 | wuji | 100 | 26 | 12 | 22 | 8 | 0.01612 |
| bnew_tail_s0 vs cf3e_s0 | allegro | 100 | 3 | 0 | 3 | 0 | 0.25 |
| bnew_tail_s1 vs cf3e_s0 | barrett | 100 | 44 | 1 | 44 | 1 | 2.615e-12 |
| bnew_tail_s1 vs cf3e_s0 | wuji | 100 | 32 | 12 | 26 | 6 | 0.0005351 |
| bnew_tail_s1 vs cf3e_s0 | allegro | 100 | 22 | 0 | 22 | 0 | 4.768e-07 |
| bnew_tail_s2 vs cf3e_s0 | barrett | 100 | 62 | 1 | 61 | 0 | 8.674e-19 |
| bnew_tail_s2 vs cf3e_s0 | wuji | 100 | 20 | 12 | 12 | 4 | 0.07681 |
| bnew_tail_s2 vs cf3e_s0 | allegro | 100 | 16 | 0 | 16 | 0 | 3.052e-05 |
| bw1_s0 vs cf3e_s0 | barrett | 100 | 73 | 1 | 72 | 0 | 4.235e-22 |
| bw1_s0 vs cf3e_s0 | wuji | 100 | 15 | 12 | 12 | 9 | 0.6636 |
| bw1_s0 vs cf3e_s0 | allegro | 100 | 11 | 0 | 11 | 0 | 0.0009766 |
| bw1_s1 vs cf3e_s0 | barrett | 100 | 66 | 1 | 65 | 0 | 5.421e-20 |
| bw1_s1 vs cf3e_s0 | wuji | 100 | 49 | 12 | 41 | 4 | 9.335e-09 |
| bw1_s1 vs cf3e_s0 | allegro | 100 | 14 | 0 | 14 | 0 | 0.0001221 |
| bw1_s2 vs cf3e_s0 | barrett | 100 | 76 | 1 | 76 | 1 | 1.032e-21 |
| bw1_s2 vs cf3e_s0 | wuji | 100 | 29 | 12 | 26 | 9 | 0.005988 |
| bw1_s2 vs cf3e_s0 | allegro | 100 | 10 | 0 | 10 | 0 | 0.001953 |
| bw1_s3 vs cf3e_s0 | barrett | 100 | 63 | 1 | 62 | 0 | 4.337e-19 |
| bw1_s3 vs cf3e_s0 | wuji | 100 | 44 | 12 | 39 | 7 | 1.832e-06 |
| bw1_s3 vs cf3e_s0 | allegro | 100 | 17 | 0 | 17 | 0 | 1.526e-05 |
| bnew_tail_s1 vs bnew_tail_s0 | barrett | 100 | 44 | 39 | 19 | 14 | 0.4869 |
| bnew_tail_s1 vs bnew_tail_s0 | wuji | 100 | 32 | 26 | 11 | 5 | 0.2101 |
| bnew_tail_s1 vs bnew_tail_s0 | allegro | 100 | 22 | 3 | 21 | 2 | 6.604e-05 |
| bnew_tail_s2 vs bnew_tail_s0 | barrett | 100 | 62 | 39 | 30 | 7 | 0.0001911 |
| bnew_tail_s2 vs bnew_tail_s0 | wuji | 100 | 20 | 26 | 7 | 13 | 0.2632 |
| bnew_tail_s2 vs bnew_tail_s0 | allegro | 100 | 16 | 3 | 14 | 1 | 0.0009766 |
| bw1_s0 vs bnew_tail_s0 | barrett | 100 | 73 | 39 | 42 | 8 | 1.164e-06 |
| bw1_s0 vs bnew_tail_s0 | wuji | 100 | 15 | 26 | 10 | 21 | 0.07076 |
| bw1_s0 vs bnew_tail_s0 | allegro | 100 | 11 | 3 | 10 | 2 | 0.03857 |
| bw1_s1 vs bnew_tail_s0 | barrett | 100 | 66 | 39 | 39 | 12 | 0.000198 |
| bw1_s1 vs bnew_tail_s0 | wuji | 100 | 49 | 26 | 38 | 15 | 0.00219 |
| bw1_s1 vs bnew_tail_s0 | allegro | 100 | 14 | 3 | 14 | 3 | 0.01273 |
| bw1_s2 vs bnew_tail_s0 | barrett | 100 | 76 | 39 | 46 | 9 | 4.336e-07 |
| bw1_s2 vs bnew_tail_s0 | wuji | 100 | 29 | 26 | 19 | 16 | 0.7359 |
| bw1_s2 vs bnew_tail_s0 | allegro | 100 | 10 | 3 | 10 | 3 | 0.09229 |
| bw1_s3 vs bnew_tail_s0 | barrett | 100 | 63 | 39 | 38 | 14 | 0.001195 |
| bw1_s3 vs bnew_tail_s0 | wuji | 100 | 44 | 26 | 34 | 16 | 0.01535 |
| bw1_s3 vs bnew_tail_s0 | allegro | 100 | 17 | 3 | 16 | 2 | 0.001312 |
| cf3e_s0 vs bnew_tail_s0 | barrett | 100 | 1 | 39 | 0 | 38 | 7.276e-12 |
| cf3e_s0 vs bnew_tail_s0 | wuji | 100 | 12 | 26 | 8 | 22 | 0.01612 |
| cf3e_s0 vs bnew_tail_s0 | allegro | 100 | 0 | 3 | 0 | 3 | 0.25 |

### inspire

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 90 | 40/90 (44.4%) | [34.6, 54.7] | 0/15/32/0/3; 40 | 41.0 (7) | 14.2 | 52.3 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 36/100 (36.0%) | [27.3, 45.8] | 0/23/36/1/4; 36 | 19.0 (0) | 15.8 | 58.9 | 0.01 | 0.00 |
| bnew_tail_s2 | 100 | 31/100 (31.0%) | [22.8, 40.6] | 0/29/39/0/1; 31 | 24.5 (4) | 13.7 | 57.5 | 0.00 | 0.00 |
| bw1_s0 | 100 | 66/100 (66.0%) | [56.3, 74.5] | 0/6/23/1/4; 66 | 21.0 (0) | 17.1 | 33.2 | 0.03 | 0.00 |
| bw1_s1 | 100 | 54/100 (54.0%) | [44.3, 63.4] | 0/11/33/0/2; 54 | 17.0 (0) | 22.3 | 46.3 | 0.00 | 0.00 |
| bw1_s2 | 100 | 38/100 (38.0%) | [29.1, 47.8] | 0/30/29/0/3; 38 | 32.0 (6) | 16.7 | 58.5 | 0.00 | 0.00 |
| bw1_s3 | 99 | 53/99 (53.5%) | [43.8, 63.0] | 0/16/27/0/3; 53 | 21.0 (2) | 19.6 | 33.9 | 0.00 | 0.00 |
| cf3e_s0 | 99 | 1/99 (1.0%) | [0.2, 5.5] | 95/2/0/0/1; 1 | 53.0 (3) | 11.6 | 22.8 | 0.00 | 0.00 |

### aero

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 18/100 (18.0%) | [11.7, 26.7] | 4/19/21/22/16; 18 | 44.0 (57) | 10.8 | 25.3 | 0.05 | 0.00 |
| bnew_tail_s1 | 100 | 22/100 (22.0%) | [15.0, 31.1] | 1/14/14/35/14; 22 | 66.5 (51) | 8.7 | 22.2 | 0.04 | 0.00 |
| bnew_tail_s2 | 100 | 18/100 (18.0%) | [11.7, 26.7] | 2/21/29/16/14; 18 | 66.0 (62) | 9.2 | 18.6 | 0.04 | 0.00 |
| bw1_s0 | 100 | 17/100 (17.0%) | [10.9, 25.5] | 2/20/19/28/14; 17 | 64.0 (51) | 11.8 | 25.0 | 0.00 | 0.00 |
| bw1_s1 | 100 | 17/100 (17.0%) | [10.9, 25.5] | 2/20/15/34/12; 17 | 68.5 (60) | 8.5 | 23.5 | 0.00 | 0.00 |
| bw1_s2 | 100 | 20/100 (20.0%) | [13.3, 28.9] | 1/16/33/25/5; 20 | 72.0 (67) | 10.0 | 30.4 | 0.05 | 0.00 |
| bw1_s3 | 100 | 9/100 (9.0%) | [4.8, 16.2] | 5/47/18/14/7; 9 | 72.0 (68) | 12.9 | 35.2 | 0.03 | 0.00 |
| cf3e_s0 | 100 | 1/100 (1.0%) | [0.2, 5.4] | 40/13/15/18/13; 1 | - (55) | 6.6 | 10.2 | 0.00 | 0.00 |

### sharpa

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 18/100 (18.0%) | [11.7, 26.7] | 0/15/64/0/3; 18 | 56.0 (76) | 3.5 | 15.0 | 0.06 | 0.00 |
| bnew_tail_s1 | 100 | 30/100 (30.0%) | [21.9, 39.6] | 1/9/51/1/8; 30 | 62.0 (96) | 3.7 | 18.2 | 0.08 | 0.00 |
| bnew_tail_s2 | 100 | 25/100 (25.0%) | [17.5, 34.3] | 0/13/53/1/8; 25 | 53.5 (94) | 3.2 | 19.5 | 0.05 | 0.00 |
| bw1_s0 | 100 | 20/100 (20.0%) | [13.3, 28.9] | 0/37/42/0/1; 20 | 71.5 (46) | 16.5 | 23.2 | 0.00 | 0.00 |
| bw1_s1 | 100 | 18/100 (18.0%) | [11.7, 26.7] | 0/19/56/0/7; 18 | 76.0 (59) | 18.6 | 19.6 | 0.03 | 0.00 |
| bw1_s2 | 100 | 29/100 (29.0%) | [21.0, 38.5] | 0/19/41/0/11; 29 | 82.5 (82) | 13.9 | 21.5 | 0.10 | 0.00 |
| bw1_s3 | 100 | 14/100 (14.0%) | [8.5, 22.1] | 0/18/63/0/5; 14 | 67.0 (32) | 19.6 | 19.5 | 0.08 | 0.00 |
| cf3e_s0 | 100 | 15/100 (15.0%) | [9.3, 23.3] | 4/11/61/3/6; 15 | 57.5 (94) | 3.7 | 11.8 | 0.07 | 0.00 |

### metahand

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 8/100 (8.0%) | [4.1, 15.0] | 0/25/65/0/2; 8 | 11.0 (35) | 8.7 | 20.2 | 0.03 | 0.00 |
| bnew_tail_s1 | 100 | 6/100 (6.0%) | [2.8, 12.5] | 0/28/62/2/2; 6 | 14.0 (45) | 9.5 | 26.6 | 0.09 | 0.00 |
| bnew_tail_s2 | 100 | 8/100 (8.0%) | [4.1, 15.0] | 1/16/67/1/7; 8 | 16.0 (24) | 11.9 | 38.9 | 0.11 | 0.00 |
| bw1_s0 | 100 | 10/100 (10.0%) | [5.5, 17.4] | 0/29/54/1/6; 10 | 60.0 (51) | 8.9 | 44.0 | 0.14 | 0.00 |
| bw1_s1 | 100 | 7/100 (7.0%) | [3.4, 13.7] | 0/16/71/1/5; 7 | 15.0 (53) | 11.6 | 43.0 | 0.06 | 0.00 |
| bw1_s2 | 100 | 20/100 (20.0%) | [13.3, 28.9] | 1/25/48/0/6; 20 | 38.0 (76) | 11.3 | 43.4 | 0.07 | 0.00 |
| bw1_s3 | 100 | 12/100 (12.0%) | [7.0, 19.8] | 5/25/55/1/2; 12 | 16.5 (31) | 13.6 | 50.6 | 0.03 | 0.00 |
| cf3e_s0 | 100 | 0/100 (0.0%) | [0.0, 3.7] | 40/23/33/0/4; 0 | 58.5 (58) | 1.7 | 13.1 | 0.00 | 0.00 |

### schunk

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 26/100 (26.0%) | [18.4, 35.4] | 0/19/50/0/5; 26 | 71.0 (54) | 6.4 | 22.3 | 0.04 | 0.00 |
| bnew_tail_s1 | 100 | 25/100 (25.0%) | [17.5, 34.3] | 0/6/63/0/6; 25 | 75.0 (52) | 8.4 | 19.0 | 0.00 | 0.00 |
| bnew_tail_s2 | 100 | 30/100 (30.0%) | [21.9, 39.6] | 0/8/53/0/9; 30 | 73.0 (48) | 7.2 | 19.4 | 0.02 | 0.00 |
| bw1_s0 | 100 | 33/100 (33.0%) | [24.6, 42.7] | 0/9/53/0/5; 33 | 63.0 (91) | 5.2 | 28.8 | 0.04 | 0.00 |
| bw1_s1 | 100 | 18/100 (18.0%) | [11.7, 26.7] | 0/2/71/0/9; 18 | 79.0 (39) | 8.0 | 27.2 | 0.00 | 0.00 |
| bw1_s2 | 100 | 40/100 (40.0%) | [30.9, 49.8] | 0/5/49/0/6; 40 | 74.0 (65) | 7.9 | 23.9 | 0.04 | 0.00 |
| bw1_s3 | 100 | 33/100 (33.0%) | [24.6, 42.7] | 0/9/55/0/3; 33 | 76.5 (34) | 9.8 | 23.3 | 0.03 | 0.00 |
| cf3e_s0 | 100 | 3/100 (3.0%) | [1.0, 8.5] | 25/7/58/0/7; 3 | 81.0 (72) | 5.6 | 15.5 | 0.00 | 0.00 |

### barrett

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | cb mean | touch->close median (never) | max flex after touch median | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 39/100 (39.0%) | [30.0, 48.8] | 5/2/46/4/4; 39 | 25.8 | 22.0 (53) | 35.5 | 16.7 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 44/100 (44.0%) | [34.7, 53.8] | 2/4/46/0/4; 44 | 18.7 | 45.0 (55) | 37.8 | 17.6 | 0.00 | 0.00 |
| bnew_tail_s2 | 100 | 62/100 (62.0%) | [52.2, 70.9] | 0/0/34/2/2; 62 | 17.1 | 33.0 (47) | 39.3 | 17.5 | 0.01 | 0.00 |
| bw1_s0 | 100 | 73/100 (73.0%) | [63.6, 80.7] | 0/6/16/0/5; 73 | 18.7 | 21.0 (89) | 14.3 | 17.1 | 0.00 | 0.00 |
| bw1_s1 | 100 | 66/100 (66.0%) | [56.3, 74.5] | 0/2/25/2/5; 66 | 17.7 | 15.0 (71) | 35.4 | 17.8 | 0.03 | 0.00 |
| bw1_s2 | 100 | 76/100 (76.0%) | [66.8, 83.3] | 0/2/16/0/6; 76 | 17.3 | 21.0 (82) | 39.7 | 17.6 | 0.00 | 0.00 |
| bw1_s3 | 100 | 63/100 (63.0%) | [53.2, 71.8] | 0/3/29/0/5; 63 | 15.1 | 13.0 (49) | 39.3 | 18.1 | 0.04 | 0.00 |
| cf3e_s0 | 100 | 1/100 (1.0%) | [0.2, 5.4] | 88/11/0/0/0; 1 | 115.7 | 15.0 (7) | 31.0 | 8.3 | 0.00 | 0.00 |
| kite | 100 | 65/100 (65.0%) | [55.3, 73.6] | 0/2/20/2/11; 65 | 26.9 | 25.0 (31) | 34.2 | 15.9 | 0.04 | 0.00 |

### wuji

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | cb mean | touch->close median (never) | max flex after touch median | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 26/100 (26.0%) | [18.4, 35.4] | 0/13/55/2/4; 26 | 11.5 | 79.0 (99) | 12.5 | 22.5 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 32/100 (32.0%) | [23.7, 41.7] | 0/5/56/1/6; 32 | 11.3 | 69.0 (95) | 14.8 | 27.5 | 0.00 | 0.00 |
| bnew_tail_s2 | 100 | 20/100 (20.0%) | [13.3, 28.9] | 0/13/59/1/7; 20 | 11.8 | 73.0 (89) | 14.2 | 22.9 | 0.00 | 0.00 |
| bw1_s0 | 100 | 15/100 (15.0%) | [9.3, 23.3] | 1/20/60/0/4; 15 | 17.7 | 53.0 (93) | 15.3 | 18.8 | 0.00 | 0.00 |
| bw1_s1 | 100 | 49/100 (49.0%) | [39.4, 58.7] | 0/7/38/0/6; 49 | 19.4 | 81.0 (95) | 13.6 | 23.2 | 0.02 | 0.00 |
| bw1_s2 | 100 | 29/100 (29.0%) | [21.0, 38.5] | 0/9/56/1/5; 29 | 13.0 | 77.0 (96) | 14.7 | 26.7 | 0.00 | 0.00 |
| bw1_s3 | 100 | 44/100 (44.0%) | [34.7, 53.8] | 0/8/44/0/4; 44 | 16.8 | - (100) | 12.4 | 21.7 | 0.03 | 0.00 |
| cf3e_s0 | 100 | 12/100 (12.0%) | [7.0, 19.8] | 0/11/70/1/6; 12 | 17.8 | - (100) | 13.3 | 13.5 | 0.01 | 0.00 |
| kite | 100 | 65/100 (65.0%) | [55.3, 73.6] | 0/9/22/0/4; 65 | 9.5 | 20.0 (35) | 22.1 | 22.8 | 0.07 | 0.00 |

### allegro

| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | cb mean | touch->close median (never) | max flex after touch median | max wrist step mm median | c2_pen | d_clamp |
|---|---|---|---|---|---|---|---|---|---|---|
| bnew_tail_s0 | 100 | 3/100 (3.0%) | [1.0, 8.5] | 0/15/22/22/38; 3 | 23.0 | 14.5 (32) | 37.3 | 16.9 | 0.00 | 0.00 |
| bnew_tail_s1 | 100 | 22/100 (22.0%) | [15.0, 31.1] | 0/23/13/14/28; 22 | 22.9 | 14.0 (21) | 38.4 | 16.2 | 0.00 | 0.00 |
| bnew_tail_s2 | 100 | 16/100 (16.0%) | [10.1, 24.4] | 0/16/18/20/30; 16 | 22.7 | 17.5 (26) | 36.9 | 17.2 | 0.00 | 0.00 |
| bw1_s0 | 100 | 11/100 (11.0%) | [6.3, 18.6] | 3/43/27/9/7; 11 | 24.0 | 15.0 (47) | 36.6 | 17.0 | 0.00 | 0.00 |
| bw1_s1 | 100 | 14/100 (14.0%) | [8.5, 22.1] | 2/34/37/3/10; 14 | 22.2 | 17.0 (57) | 35.6 | 16.9 | 0.00 | 0.00 |
| bw1_s2 | 100 | 10/100 (10.0%) | [5.5, 17.4] | 7/40/29/9/5; 10 | 21.5 | 28.0 (53) | 35.3 | 17.0 | 0.00 | 0.00 |
| bw1_s3 | 100 | 17/100 (17.0%) | [10.9, 25.5] | 1/42/31/8/1; 17 | 23.1 | 18.5 (55) | 35.3 | 16.7 | 0.00 | 0.00 |
| cf3e_s0 | 100 | 0/100 (0.0%) | [0.0, 3.7] | 64/26/6/2/2; 0 | 71.3 | 16.0 (11) | 29.5 | 9.1 | 0.00 | 0.00 |
| kite | 100 | 17/100 (17.0%) | [10.9, 25.5] | 8/17/38/3/17; 17 | 50.4 | 12.0 (32) | 39.9 | 15.0 | 0.00 | 0.00 |

## Exploratory: offline near-goal corr_mm (x1, 500 records per hand) vs live success, Spearman over the 8 rows

| hand | rho | p |
|---|---|---|
| inspire | 0.762 | 0.028 |
| aero | -0.133 | 0.754 |
| sharpa | -0.204 | 0.629 |
| metahand | 0.778 | 0.0229 |
| schunk | 0.419 | 0.301 |

## Crashes (left out of every test)

- inspire bnew_tail_s0 ep0: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep1: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep10: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep11: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep12: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep13: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep14: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep15: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep16: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bnew_tail_s0 ep17: RuntimeError: done rc=0 (marker restored 2026-12-02 22:05: the run finished at 21:57 with exit_code 0 / 120 steps after its runner was stopped by a session end; see docs/nh2_live_plan.md)
- inspire bw1_s3 ep6: FileNotFoundError: [Errno 2] No such file or directory: '/home/simte/GETyourKITE/outputs/new_models/nh2/s11000000/runs/inspire/bw1_s3/6/rollout_trace.npz'
- inspire cf3e_s0 ep13: FileNotFoundError: [Errno 2] No such file or directory: '/home/simte/GETyourKITE/outputs/new_models/nh2/s11000000/runs/inspire/cf3e_s0/13/rollout_trace.npz'
