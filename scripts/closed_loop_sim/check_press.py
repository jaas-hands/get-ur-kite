"""Press probe tests (docs/press_probe_proposal.md), on shipped episodes only (never s3000000).

    python check_press.py <old_root> <p0_root> <pP_root> <out.json>     each root: <hand>/<ep>/ (run_episode.sh outputs)

(i)  P = 0 == the adapter before the press option (old_root: the pushed code without --press-frac; p0_root: this code with
     --press-frac 0): j1_actions, execution_trace, rollout_trace, kite_results and lag/ byte-identical; score json equal; the
     j1_adapter.json equal except the added "press_frac": 0 and decoder timing.
(ii) P > 0 (pP_root, --press-frac P): j1_press.npz's q_pred = the decoder's prediction (j1_actions.q_pred); the command the
     simulator received (execution_trace.requested_native) = j1_press q_cmd on every finger joint; q_cmd - q_pred is
     exactly 0 on the wrist, on non-flexion joints, on flexion joints of fingers not touching, and on every command before
     the first finger contact; on a pressed joint it is min(P * range, max(hi, q_pred) - q_pred) (float32), i.e. within
     the joint limit; a pressed command always follows a step that ended with hand-object contact (execution_trace).
"""
import json, sys
from pathlib import Path
import numpy as np

old, p0, pp, outp = map(Path, sys.argv[1:5])
res = {"i": {}, "ii": {}}
TIMING = ("decoder_ms_per_control_step",)


def norm_json(o, a, b):
    if isinstance(o, dict):
        return {k: norm_json(v, a, b) for k, v in o.items() if k not in TIMING}
    if isinstance(o, list):
        return [norm_json(v, a, b) for v in o]
    return o.replace(str(a), "RUN") .replace(str(b), "RUN") if isinstance(o, str) else o


for d in sorted(old.glob("*/*")):
    key = f"{d.parent.name}/{d.name}"; e = p0 / key; r = {}
    for f in sorted(d.iterdir()):
        if f.is_dir() or f.suffix in (".mp4", ".log", ".txt") or f.name == "j1_step_ms.npy":
            continue
        g = e / f.name
        if not g.exists():
            r[f.name] = "MISSING"; continue
        if f.name == "j1_adapter.json":
            A, Bj = json.loads(f.read_text()), json.loads(g.read_text())
            extra = sorted(set(Bj) - set(A)); Bj = {k: v for k, v in Bj.items() if k != "press_frac"}
            same = norm_json(A, d, e) == norm_json(Bj, d, e)
            r[f.name] = f"equal except {extra} (press_frac={json.loads(g.read_text()).get('press_frac')}) and timing" if same and extra == ["press_frac"] else "DIFFERENT"
        elif f.suffix == ".json":
            r[f.name] = "equal (run paths normalised)" if norm_json(json.loads(f.read_text()), d, e) == norm_json(json.loads(g.read_text()), d, e) else "DIFFERENT"
        else:
            r[f.name] = "byte-identical" if f.read_bytes() == g.read_bytes() else "DIFFERENT"
    for f in sorted((d / "lag").glob("*")):
        r["lag/" + f.name] = "byte-identical" if f.read_bytes() == (e / "lag" / f.name).read_bytes() else "DIFFERENT"
    res["i"][key] = r
res["i_pass"] = all(v in ("byte-identical",) or v.startswith("equal") for r in res["i"].values() for v in r.values())

ok_all = True
for d in sorted(pp.glob("*/*")):
    key = f"{d.parent.name}/{d.name}"; z = np.load(d / "j1_press.npz"); a = np.load(d / "j1_actions.npz"); ex = np.load(d / "execution_trace.npz")
    meta = json.loads((d / "j1_adapter.json").read_text()); P = meta["press_frac"]; flex = z["flex_q_indices"]; lo, hi = z["lo"], z["hi"]
    qp, qc, pressed, touch = z["q_pred"].astype(np.float64), z["q_cmd"].astype(np.float64), z["pressed"], z["finger_touch"]
    n = len(qc); req = ex["requested_native"][:n].astype(np.float64); c = ex["object_contacts_at_step_end"]
    diff = qc - qp; mask = np.zeros_like(diff, bool); mask[:, flex] = pressed
    expect = np.minimum(P * (hi - lo)[None, :], np.maximum(hi[None, :], qp) - qp)
    first = meta["press"]["first_finger_contact_step"]
    chk = {
        "q_pred_equals_decoder_prediction": bool(np.array_equal(z["q_pred"], a["q_pred"][:n])),
        "simulator_received_q_cmd_fingers": bool(np.array_equal(ex["requested_native"][:n, 6:], z["q_cmd"][:, 6:])),
        "unchanged_outside_pressed_joints": bool((diff[~mask] == 0).all()),
        "wrist_unchanged": bool((diff[:, :6] == 0).all()),
        "pressed_amount_max_abs_err": float(np.abs(diff[mask] - expect[mask]).max()) if mask.any() else 0.0,
        "within_limits": bool((qc[mask] <= np.maximum(hi[None, :], qp)[mask] + 1e-6).all()),
        "no_press_before_first_finger_contact": first is None or not pressed[:first + 1].any(),
        "pressed_steps_follow_contact_step": bool(all(c[t - 1] > 0 for t in np.flatnonzero(pressed.any(1)))),
        "touch_rows_follow_contact_step": bool(all(c[t - 1] > 0 for t in np.flatnonzero(touch.any(1)))),
        "commands": n, "commands_pressed": int(pressed.any(1).sum()), "joint_presses": int(pressed.sum()),
        "first_finger_contact_step": first, "first_object_contact_step": int(np.argmax(c > 0)) if (c > 0).any() else None,
        "press_deg_median": float(np.degrees(np.median(diff[mask]))) if mask.any() else None,
        "clamped_presses": int(z["clamped"].sum()),
    }
    chk["pass"] = (chk["q_pred_equals_decoder_prediction"] and chk["simulator_received_q_cmd_fingers"] and chk["unchanged_outside_pressed_joints"]
                   and chk["wrist_unchanged"] and chk["pressed_amount_max_abs_err"] < 1e-6 and chk["within_limits"]
                   and chk["no_press_before_first_finger_contact"] and chk["pressed_steps_follow_contact_step"]
                   and chk["touch_rows_follow_contact_step"])
    ok_all &= chk["pass"]; res["ii"][key] = chk
res["ii_pass"] = ok_all and bool(res["ii"]) and any(v["joint_presses"] > 0 for v in res["ii"].values())
res["pass"] = res["i_pass"] and res["ii_pass"]
outp.write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1)); sys.exit(0 if res["pass"] else 1)
