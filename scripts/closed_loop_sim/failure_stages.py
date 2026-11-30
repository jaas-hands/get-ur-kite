"""Where a live-sim placing run failed: stage reached, wrist moves, contact lag and the wrist error against a reference.

    python scripts/closed_loop_sim/failure_stages.py --runs runs.csv --out stages.csv

runs.csv columns: system, calls, hand, episode, run, reference [, lag_csv, lag_decoder]
  run        a run directory with execution_trace.npz, rollout_trace.npz and scores_placing_<hand>.json
             (our demo_task_j1.py --trace, or Janice's demo_task.py --trace; both write the same three files)
  reference  the KITE run directory of the same hand and episode (the wrist-error reference); may equal run
  lag_csv    per-step contact_before_mm (contact_lag.py lag/per_step.csv or analyze_oracle_trace.py
             analysis/per_step.csv); default <run>/lag/per_step.csv
  lag_decoder  for analyze_oracle_trace's per_step.csv, which holds both decoders' rows: "kite" or "cf3e"

Stages, in order (the first one NOT reached is where the run failed):
  contact   any physical hand-object contact at a control-step end (execution_trace object_contacts_at_step_end)
  grasp     hand-object contact at the end of the last closing-phase step (phase 2 = close in KITE's episode),
            i.e. the hand had closed on the object when lifting started
  lift      the staged score's lift stage completed (object's lowest point raised by task.lift_delta)
  carry     the carry stage started and made progress (staged score > 0.4)
  success   KITE's success rule (= the score file's success)
A run that never touches the object failed at "approach". Phases come from KITE's episode (the recorded intent's
phase), the same for every decoder.

Also per run:
  max_wrist_step_mm / _deg  largest executed wrist move in one control step (q_after - q_before, world frame)
  first_cb_ge40             first step >= 5 with contact_before_mm >= 40 (steps 0-4 excluded as in the predeclared
                            5-35 lag window: every decoder, KITE included, starts ~45 mm away), or "never"
  ref_step / ref_kind       the step where the wrist error is taken: first physical contact ("contact"), else the
                            first closing-phase step ("closing")
  wrist_err_mm / _deg       |run wrist - reference wrist| at ref_step, both the measured state before that step
                            (q_before_world); rotation as the geodesic angle. Reference = KITE's executed state at the
                            same control step of the same hand and episode (KITE's oracle-intent rollout).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from getkite.closed_loop.j1_rollout_adapter import wrist_matrix

STAGES = ("approach", "contact", "grasp", "lift", "carry", "success")


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def geodesic_deg(Ra, Rb):
    c = (np.einsum("...ij,...ij->...", Ra, Rb) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def contact_before(lag_csv, decoder=""):
    with open(lag_csv) as fh:
        rows = list(csv.DictReader(fh))
    if rows and "decoder" in rows[0]:
        if not decoder:
            raise ValueError(f"{lag_csv} has several decoders' rows; set lag_decoder")
        rows = [r for r in rows if r["decoder"] == decoder]
    return np.array([float(r["contact_before_mm"]) for r in rows])


def phases(rollout_trace):
    """KITE's episode phase per control step, from the contact source the rollout used."""
    import torch
    src = torch.load(str(rollout_trace["contact_source_pt_path"]), map_location="cpu", weights_only=False)
    ep = int(rollout_trace["contact_episode_indices"][0]); ends = src["episode_ends"]
    sl = slice(int(ends[ep - 1]) if ep else 0, int(ends[ep]))
    return src["data"]["phase"][sl].numpy().reshape(-1).astype(int)


_phase_cache = {}


def analyse(run, reference, lag_csv, lag_decoder=""):
    run, reference = Path(run), Path(reference)
    ex, rt = load(run / "execution_trace.npz"), load(run / "rollout_trace.npz")
    score = json.loads(next(run.glob("scores_placing_*.json")).read_text())["episodes"][0]
    n = int(rt["completed_steps"][0])
    key = (str(rt["contact_source_pt_path"]), int(rt["contact_episode_indices"][0]))
    if key not in _phase_cache:
        _phase_cache[key] = phases(rt)
    ph = _phase_cache[key][:n]
    contacts = ex["object_contacts_at_step_end"][:n] > 0
    close = np.flatnonzero(ph == 2)
    reached = ["approach"]
    if contacts.any():
        reached.append("contact")
        if len(close) and contacts[close[-1]]:
            reached.append("grasp")
    if score["stage_done_s"].get("lift") is not None:
        reached += [s for s in ("contact", "grasp") if s not in reached] + ["lift"]
        if score["score"] > 0.4 + 1e-9:
            reached.append("carry")
    if score["success"]:
        reached = list(STAGES)
    stage = reached[-1]
    failed_at = None if stage == "success" else STAGES[STAGES.index(stage) + 1]

    qb, qa = ex["q_before_world"][:n], ex["q_after_world"][:n]
    move_mm = np.linalg.norm(qa[:, :3] - qb[:, :3], axis=1) * 1000
    move_deg = geodesic_deg(wrist_matrix(qa), wrist_matrix(qb))
    cb = contact_before(lag_csv, lag_decoder)
    if len(cb) < n:
        raise ValueError(f"{lag_csv}: {len(cb)} steps < {n}")
    cb = cb[:n]
    first40 = next((k for k in range(5, n) if cb[k] >= 40), None)

    if contacts.any():
        k, kind = int(np.argmax(contacts)), "contact"
    else:
        k, kind = (int(close[0]) if len(close) else n - 1), "closing"
    ref = load(reference / "execution_trace.npz")["q_before_world"]
    k_ref = min(k, len(ref) - 1)
    err_mm = float(np.linalg.norm(qb[k, :3] - ref[k_ref, :3]) * 1000)
    err_deg = float(geodesic_deg(wrist_matrix(qb[k:k + 1]), wrist_matrix(ref[k_ref:k_ref + 1]))[0])
    return {"success": int(bool(score["success"])), "staged_score": round(float(score["score"]), 6),
            "stage_reached": stage, "failed_at": failed_at or "",
            "first_contact_step": int(np.argmax(contacts)) if contacts.any() else "",
            "max_wrist_step_mm": round(float(move_mm.max()), 3), "max_wrist_step_deg": round(float(move_deg.max()), 3),
            "first_cb_ge40": first40 if first40 is not None else "never",
            "ref_step": k, "ref_kind": kind, "wrist_err_mm": round(err_mm, 3), "wrist_err_deg": round(err_deg, 3),
            "object_id": str(rt["object_id"][0]), "steps": n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.runs)))
    out = []
    for r in rows:
        lag = r.get("lag_csv") or str(Path(r["run"]) / "lag" / "per_step.csv")
        base = {k: r[k] for k in ("system", "calls", "hand", "episode")}
        try:
            out.append(base | analyse(r["run"], r["reference"], lag, r.get("lag_decoder") or "") | {"error": ""})
        except Exception as exc:  # reported, never dropped
            out.append(base | {"error": f"{type(exc).__name__}: {exc}"})
    keys = list(dict.fromkeys(k for row in out for k in row))
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(out)
    print(f"{len(out)} runs, {sum(1 for o in out if o['error'])} errors -> {a.out}")


if __name__ == "__main__":
    main()
