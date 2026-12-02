# Press probe (probe B): run-time post-contact finger press (CANCELLED (Aryan, 2026-12-02 ~03:51))

Draft 2026-12-02 ~03:45 UTC for Aryan's approval. Nothing runs until it is approved and pushed. Amendments are appended at
the end with time and reason.

## Question

Is the missing post-contact press on blocked finger joints what keeps our decoders from lifting, especially on Wuji? Run-time
only: no training, no new model.

Evidence:
- Squeeze check (docs/squeeze_check.md, s7000000 traces). After first touch, KITE commands its most-blocked flex joint
  +1.33 deg past the executed pose on Wuji, near the finger's force limit; ours command +0.10 to +0.39. On Barrett: KITE +5.4,
  ours +2.9 to +4.5. KITE presses harder in its successes.
- Anushka's fixed-point check (same states): KITE settles ~3.4 deg (4.4% of range) past the real Wuji touch state; our
  decoders reach 0.18-0.75 of that.

## Change (adapter, default off)

A run-time option in getkite.closed_loop.j1_rollout_adapter, `--press-frac P` (default 0 = off, byte-identical to today):
- From the first step with object contact (t0, as in the touch-to-close metric) onward, at every step: for each active FLEX
  joint (probe A's flex list: Wuji 14 joints; Barrett j12/13/22/23/32/33) on a finger whose links touch the object at that
  step, add P x (that joint's range) in the closing direction to the decoder's commanded target, clamped to the joint limits.
- Nothing else changes: wrist, non-contacting fingers, steps before t0, 1 decoder call per step, no alpha.
- Tests before any run:
  - P = 0 is byte-identical to the pushed adapter (actions, traces, score) on 3 shipped episodes per hand;
  - P > 0 changes only the targeted joints after t0, by the stated amount, within limits.

## Design (fixed)

- Rows: bnew_tail_s0 and bw1_s2_100k_raw, each at P = 0, 0.02 and 0.04 (6 rows). P = 0.02 / 0.04 is about 1.5 / 3 deg on
  Wuji, which brackets KITE's gap and fixed-point margin. KITE's existing s3000000 rows are a reference only, not rerun.
- Hands: Wuji and Barrett. Episodes: s3000000 (probe A's diagnostic set, already used) eps 0-99. This is a mechanism probe,
  not a claim. Runner guard: new job `probe_b` → s3000000, wuji / barrett, these 6 rows only.
- Checkpoints: the same files and sha256 as the s7000000 runs.

## Readout (report-only)

- Per model: P = 0.02 and P = 0.04 vs P = 0 on the same episodes, paired exact McNemar per hand.
- Also: failure stages; touch-to-close (median, never count); max flex after touch; max blocked-joint commanded-minus-executed
  gap (as in the squeeze check); overshoot flags (push, penetration, force); object drop / slip after lift.
- Reading:
  - Wuji success rises with P without new overshoot: the press is a lever. The training target should include a post-contact
    margin (an FS design input for Anushka).
  - No change: the press isn't the bottleneck; look elsewhere (intent-to-flex mapping, thumb) before redesigning training.
  - Success falls or overshoot flags rise: too much press, or the press needs to be selective.
- No reruns, exclusions or changes after results.

## Operations

- After the exp-6 readout, on the CPU queue (1200 runs ≈ 45-60 min), or in parallel if quota allows. About $2.
- Launch only from a pushed commit. Results go to Aryan, then to Anushka's side.

## Amendment log

- 2026-12-02 ~03:45 UTC, APPROVAL by Aryan (relayed by the coordinator), logged before any probe-B run. Aryan's words: "yes
  approve the press probe". Gate: it runs only after Anushka's side also OKs the plan (her side: "in principle, plan first",
  reviewing). Header changed from DRAFT to "approved by Aryan; pending Anushka's side"; the plan body is unchanged.

- 2026-12-02 ~04:00 UTC, implementation notes and tests (prep only; no s3000000 run; launch only after Anushka's OK is
  relayed).
  - Code: j1_rollout_adapter.py `Press` + run_j1_rollout(press_frac=...); demo_task_j1.py / run_episode.sh `--press-frac P`
    (J1 only, implies our adapter; not given = the code path of before). Recorded: j1_adapter.json "press_frac" (also for
    P = 0) and, for P > 0, "press" (summary) + j1_press.npz (per command: q_pred, q_cmd, pressed joints, touching fingers).
  - "Touching at that step", as read at command time: after every env.step the adapter reads the simulator's contact list
    at the end of that step (MuJoCo contacts with dist <= 0, the same test as execution_trace.object_contacts_at_step_end)
    and keeps the fingers that have a link geom (any body below the finger's first joint; Barrett's fingertip pads included)
    in contact with the object. The NEXT command is pressed for those fingers only. So contact always comes from the state
    BEFORE the command (the previous step's end): no look-ahead. The first pressable command is the one right after the
    first step that ended in finger-object contact (t0 of the touch-to-close metric when the first contact is a finger's;
    a palm-only contact presses nothing).
  - Joints: probe A's flex list (Wuji 14; Barrett j12/13/22/23/32/33); finger membership from the joint names (Wuji
    right_finger<k>_joint*, Barrett bh_j<k>*). Closing = increasing angle on every one of them.
  - Amount: q_cmd = min(q_pred + P x (hi - lo), max(hi, q_pred)), lo / hi = the MuJoCo joint range (= KITE's hand_q_range =
    the ctrl range for both hands): closing direction, never above the limit, a command already above it left as is.
  - Runner guard (bw1/one.sh): BW1_JOB=probe_b -> s3000000, wuji / barrett, rows bnew_tail_s0_p000 / _p002 / _p004 and
    bw1_s2_100k_raw_p000 / _p002 / _p004 only (checkpoint = the name before _p00x, --press-frac 0 / 0.02 / 0.04); the press
    rows are refused for every other job; check -> s3000000 is unchanged (tested: 10 guard cases).
  - Tests (scripts/closed_loop_sim/check_press.py; local; shipped episodes 0-2 per hand, bnew_tail_s0; never s3000000;
    checks/probe-b-tests/check_press.json):
    (i) PASS: --press-frac 0 vs the pushed adapter (fce6231, no option): j1_actions, execution_trace, rollout_trace,
        kite_results, lag/ byte-identical and score json equal on all 6 episodes; j1_adapter.json equal except the added
        "press_frac": 0 (and decoder timing).
    (ii) PASS (P = 0.04): the decoder's prediction is unchanged in j1_press; the simulator received q_cmd on every finger joint;
        q_cmd - q_pred = 0 exactly on the wrist, non-flexion joints, non-touching fingers and every command up to the first
        finger-contact step; on pressed joints it equals min(P x range, limit headroom) (max error 1e-7 rad); within limits;
        every pressed command follows a step that ended in hand-object contact. Pressed commands per episode: Wuji 4 / 12 /
        29, Barrett 31 / 77 / 75 (Barrett ep 2: 24 presses clamped at the limit).
  - OPEN (reported, not changed): the plan says "P = 0.02 / 0.04 is about 1.5 / 3 deg on Wuji". With the joint range as
    written, P x range is 2.3 / 4.6 deg on Wuji's flexion joints (ranges 98-117 deg; median 2.32 / 4.64 deg) and 1.9 / 3.8 deg
    on Barrett's (140 / 48 deg). Either the P values or the stated degrees need a decision before launch.

- 2026-12-02 ~03:42 UTC, BOTH APPROVALS (relayed by the coordinator), logged before any probe-B run. Anushka: "OK the plan"
  (this document at fce6231). Aryan: "yes approve the press probe". Header changed to "approved by Aryan and Anushka's
  side"; the plan body is unchanged.
  - Launch: after the exp-6 readout, once tests (i) and (ii) pass, from the pushed commit; no further OK needed.
  - Her two readout notes, added to the readout spec as written (no plan change):
    1. KITE already presses one step BEFORE touch (+0.83 deg at t0-1), while this probe presses only from t0; so a modest
       effect does not rule out the press as a lever. The readout's reading states this.
    2. The overshoot flags (push, slip, drop) go right NEXT TO success in the main table, since a harder press can knock
       objects.
  - Results go to the coordinator, who relays them to the main session (for Aryan) and to Anushka's side together.
  - Still OPEN (see the ~04:00 entry): P x joint range is 2.3 / 4.6 deg on Wuji (1.9 / 3.8 deg on Barrett), not the plan's
    "about 1.5 / 3 deg on Wuji"; nothing launches until that is decided.

- 2026-12-02 ~03:51 UTC, PROBE B CANCELLED by Aryan (relayed by the coordinator), logged before any s3000000 run (none has
  run; the only press rollouts were the local tests (i) / (ii) on shipped episodes). Aryan's words: "Cancel the press probe and
  remove the port tests from the [queue] only for now".
  - Reason, as relayed: a post-contact press is task-specific (pick-and-place grip); KITE's training has no press or grip
    margin (targets = the exact contact pose; object patches 0.2-3 mm outside the hand; effector_execution_offset off in all
    object-suite configs). So no press is built or tested.
  - The open P-value vs degrees question is moot.
  - Disarmed: no chain or queue entry launches probe B; the runner guard's probe_b job now refuses everything (bw1/one.sh), and
    the press rows remain refused for every other job. The adapter's --press-frac (default off) and check_press.py stay in the
    tree as history; nothing runs them.
