# Our decoders vs KITE's under the task policy: diagnostics D1, D2, and Allegro (plan, written before results)

Simon, Dec 3 2026. Branch `policy/interaction`. Follows docs/task_policy_new_decoders_plan.md (results on the team-only
page). Policy results stay out of the repo; this file has none.

## Hypotheses

- **H1 (intents):** the policy's intents differ from the recorded (Oracle) intents in a way that hurts our decoders more
  than KITE's: given the same intent and the same previous command, our predictions are further from KITE's on policy
  intents than on recorded intents, and on policy intents our fingers are less closed than KITE's.
- **H2 (out of distribution):** policy intents lie further from the intents our decoders were trained on than recorded
  intents do, and our deviation from KITE grows with that distance.

## D1: shadow decoding (`scripts/run_decoder_shadow.py`, `getkite.decoder_shadow`)

KITE's decoder drives every episode (so the episodes are KITE's own); at each control step the same intent and the same
previous command also go to each of our decoders (`J1RolloutAdapter`, as in the policy runs), and all predictions are
logged. No physics is run for ours.

- Sources: `policy` = KITE's task policy, seed 2; `recorded` = KITE's recorded-intent replay (`rollout_gt_contacts`,
  `object_suite_<hand>` config). Both on the same 100 shipped placing test episodes.
- Hands: Barrett, Wuji, Allegro (Allegro and Barrett are in our training data, Wuji is not; KITE has heads for all three).
- Rows: the 8 of the previous plan (cf3e_s0, bnew_tail_s0-s2, bw1_s0-s3), same checkpoints and SHA256s.
- Machines: Barrett on cluster A6000s (mjlab, as its configs), Wuji and Allegro on cluster CPU nodes (raw MuJoCo).
- Measures per step, on KITE's joint order, finger joints = all but the 6 wrist coordinates:
  - finger deviation = mean over finger joints of |q_ours - q_kite| / (upper - lower limit);
  - signed closure = mean over finger joints of s_j (q_ours - q_kite) / range_j, where s_j = +1 or -1 is joint j's closing
    direction: the sign of the median, over episodes where KITE's decoder succeeded in the policy run, of KITE's last
    command minus its first. Positive = ours more closed than KITE;
  - wrist deviation: position (mm) and rotation angle (deg) between our and KITE's wrist command.
- Episode-level means are compared between sources per hand and row: difference policy - recorded with a 95 % bootstrap
  interval over episodes (10,000 resamples). Also reported by thirds of the episode (steps 1-40, 41-80, 81-120).
- Primary readout (H1): finger deviation policy vs recorded, and signed closure on policy intents, for B-new + tail s1
  and BW-1 s3, on all three hands. All other rows reported alongside.

## D2: distance of intents to the training intents

- Training intents: the Barrett and Allegro KITE-family records our decoders were trained on, regenerated with the same
  generator and seeds (`get-ur-kite-dataset/scripts/kite_family/gen_kite_family.py`, train seed 101, n = 2,000; the 10x
  set seed 303), encoded with KITE's released encoder psi (`release.pt`). The regenerated files cannot be byte-checked
  against the originals (they are on Aryan's machine); their SHA256s are recorded. For Wuji (not in our training) the same
  generator gives KITE's own training distribution for Wuji, as a reference only.
- For every logged intent of D1 (both sources): Euclidean distance to its nearest training intent of the same hand (256-D,
  raw). Report the distributions per source and hand (median, quartiles); H2 holds if policy intents are further than
  recorded ones (Mann-Whitney on episode-level medians).
- Link to D1: Spearman correlation, per hand and row, between a step's nearest-neighbour distance and our finger deviation.
- Also logged: |q_prev - q_kite| per step (start-to-goal gap), because our decoders were trained with near-goal starts
  (Anushka's training breakdown); reported per source as a possible alternative explanation.

## How the results will be read

- H1 and H2 both hold: the intents are out of distribution for our decoders; training on more varied intents (e.g. intents
  from policy rollouts on training episodes, or noise around recorded ones) becomes the candidate fix.
- H1 holds, H2 not: our decoders react differently to the policy's intents for another reason (e.g. the start-to-goal gap);
  look at the gap measure first.
- H1 does not hold (our deviation from KITE is the same on both sources): the difference comes from the closed loop
  (small errors compounding), not from the intents.
- All of this is descriptive (shipped test episodes, looked at before). Nothing here selects a decoder.

## E: Allegro placing with the policy (a hand both decoders were trained on)

The 8 rows of the previous plan with `--decoder j1` on Allegro placing (raw MuJoCo, cluster CPU nodes), policy seeds 1-3,
100 episodes, plus KITE's decoder rerun next to them. Analysis as in the previous plan (Wilson intervals, paired exact
McNemar per policy seed vs KITE). Before the runs: one smoke episode with the FK guard (`check_fk`) on Allegro.

## Order and stop points

Code and this plan pushed first; smoke (one episode per source and hand) on the cluster; then D1 runs (chunks of 10
episodes), the D2 records, and E. Stop and ask if the smoke shows KITE's episode changing when shadowed (its success and
steps must match an unshadowed run of the same episode on the same machine), if an FK guard fails, or if more than 2 % of
episodes error for a reason other than KITE's point-cloud check.
