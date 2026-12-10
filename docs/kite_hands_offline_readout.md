# KITE's own hands offline: readout (docs/kite_hands_offline_plan.md)

Fresh records (seed 20261210, 2,000 per hand, KITE's own sampler), scored once on 2026-12-10 at f26548b with
`scripts/eval_new_models/kite_hands_offline.py` (benchmark protocol: near-goal start, KITE start noise, frozen ψ).
Contact error = mean corr_mm; intervals are 95 % bootstrap over records; "minus KITE" is paired. Full numbers: kite_hands_offline_readout.json.

**Named test (Wuji, CF-3e s0 − KITE released, contact error):** +4.00 mm [+3.85, +4.15]. KITE's released decoder, trained on
Wuji, is far ahead of GET's zero-shot decoder on Wuji offline. On Barrett / Allegro, where both were trained, KITE leads by
1.3–3.4 mm. Every GET row is well below no movement (11.9–14.2 mm) on all three hands. B-new + tail s1 is the best GET row
on every hand; BW-1 s2 and RT-1 s0 are 1.5–3 mm behind it.

## Barrett (in GET training), n = 2000

| row | contact error mm | corr success | compat success | wrist mm | minus KITE, contact mm |
|---|---|---|---|---|---|
| no_movement | 13.96 [13.69, 14.24] | 0.111 | 0.258 | 7.91 | – |
| kite_released | 3.82 [3.73, 3.92] | 0.921 | 0.990 | 3.61 | – |
| cf3e_s0 | 5.72 [5.61, 5.84] | 0.724 | 0.911 | 4.89 | +1.90 [+1.81, +1.99] |
| bnew_tail_s1 | 5.38 [5.26, 5.49] | 0.774 | 0.934 | 4.62 | +1.55 [+1.47, +1.64] |
| bw1_s2 | 6.97 [6.82, 7.12] | 0.610 | 0.849 | 5.65 | +3.15 [+3.01, +3.29] |
| rt1_s0 | 7.17 [7.01, 7.34] | 0.585 | 0.839 | 5.75 | +3.35 [+3.20, +3.50] |

## Allegro (in GET training), n = 2000

| row | contact error mm | corr success | compat success | wrist mm | minus KITE, contact mm |
|---|---|---|---|---|---|
| no_movement | 11.89 [11.69, 12.09] | 0.140 | 0.345 | 7.91 | – |
| kite_released | 4.29 [4.19, 4.40] | 0.893 | 0.982 | 3.71 | – |
| cf3e_s0 | 5.99 [5.87, 6.10] | 0.708 | 0.892 | 4.92 | +1.69 [+1.61, +1.78] |
| bnew_tail_s1 | 5.62 [5.51, 5.74] | 0.753 | 0.913 | 4.65 | +1.33 [+1.25, +1.41] |
| bw1_s2 | 7.12 [6.99, 7.26] | 0.579 | 0.822 | 5.76 | +2.83 [+2.70, +2.95] |
| rt1_s0 | 7.13 [7.00, 7.26] | 0.572 | 0.814 | 5.77 | +2.84 [+2.71, +2.96] |

## Wuji (new to GET), n = 2000

| row | contact error mm | corr success | compat success | wrist mm | minus KITE, contact mm |
|---|---|---|---|---|---|
| no_movement | 14.17 [13.90, 14.45] | 0.121 | 0.212 | 7.91 | – |
| kite_released | 3.30 [3.19, 3.41] | 0.948 | 0.988 | 4.16 | – |
| cf3e_s0 | 7.31 [7.14, 7.47] | 0.602 | 0.783 | 6.49 | +4.00 [+3.85, +4.15] |
| bnew_tail_s1 | 6.99 [6.82, 7.15] | 0.630 | 0.808 | 6.54 | +3.69 [+3.54, +3.83] |
| bw1_s2 | 9.98 [9.75, 10.20] | 0.328 | 0.548 | 7.94 | +6.68 [+6.46, +6.90] |
| rt1_s0 | 9.90 [9.68, 10.12] | 0.339 | 0.560 | 7.84 | +6.60 [+6.38, +6.82] |

Caveats: offline contact error does not predict live success (NH2: per-hand rank correlation −0.20 to 0.78). KITE's
decoder had its own heads trained on these hands with far more data; this is the B0 reference, not an equal-data comparison.
