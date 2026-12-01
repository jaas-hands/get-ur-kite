"""Validity check for the StepGain wrapper (probe A): alpha = 1 THROUGH the wrapper must reproduce the unwrapped run
bit-for-bit (every array of rollout_trace.npz, execution_trace.npz, j1_actions.npz; success and score).

    python scripts/closed_loop_sim/check_step_gain_identity.py --pairs UNWRAPPED_DIR:WRAPPED_DIR ... --out check.json

WRAPPED_DIR = run_episode.sh ... --adapter ours with J1_STEP_GAIN_FORCE=1 (alpha 1, wrapper on: j1_gain.npz written).
Also reported (not part of the pass rule): the wrapper's arithmetic path evaluated at alpha = 1 without the identity
shortcut, on every logged (q_in, q_pred) of the wrapped runs: max |q_out - q_pred| (float roundoff only).
"""
import argparse
import json
from pathlib import Path

import numpy as np


def arrays(d):
    out = {}
    for f in ("rollout_trace.npz", "execution_trace.npz", "j1_actions.npz"):
        with np.load(Path(d) / f, allow_pickle=True) as z:
            for k in z.files:
                out[f"{f}:{k}"] = z[k]
    return out


def score(d):
    e = json.loads(next(Path(d).glob("scores_placing_*.json")).read_text())["episodes"][0]
    return bool(e["success"]), float(e["score"])


def math_path(q_in, q_pred):
    from scipy.spatial.transform import Rotation
    from getkite.closed_loop.j1_rollout_adapter import nearby_euler, wrist_matrix
    a, b = q_in.astype(np.float64), q_pred.astype(np.float64)
    o = b.copy(); o[:, :3] = a[:, :3] + 1.0 * (b[:, :3] - a[:, :3])
    Ri, Rp = wrist_matrix(a), wrist_matrix(b)
    rv = Rotation.from_matrix(np.einsum("bji,bjk->bik", Ri, Rp)).as_rotvec()
    o[:, 3:6] = nearby_euler(np.einsum("bij,bjk->bik", Ri, Rotation.from_rotvec(rv).as_matrix()), b[:, 3:6])
    o[:, 6:] = a[:, 6:] + 1.0 * (b[:, 6:] - a[:, 6:])
    return float(np.abs(o.astype(np.float32) - q_pred).max())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--pairs", nargs="+", required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(); rep, ok_all = [], True
    for p in a.pairs:
        u, w = p.split(":")
        A, B = arrays(u), arrays(w)
        diff = sorted(k for k in set(A) | set(B) if k not in A or k not in B or A[k].shape != B[k].shape
                      or not (np.array_equal(A[k], B[k]) if A[k].dtype.kind not in "fc" else np.array_equal(A[k], B[k], equal_nan=True)))
        diff = [k for k in diff if not k.endswith(("_path", "path"))]  # run directories differ by name only
        g = np.load(Path(w) / "j1_gain.npz")
        cmd_same = bool(np.array_equal(g["q_cmd"], g["q_pred"]))
        sa, sb = score(u), score(w)
        ok = not diff and cmd_same and sa == sb and int(g["n_clamped"].sum()) == 0
        ok_all &= ok
        rep.append({"unwrapped": u, "wrapped": w, "identical": ok, "differing_arrays": diff, "wrapper_cmd_equals_pred": cmd_same,
                    "steps_through_wrapper": int(len(g["q_cmd"])), "clamps": int(g["n_clamped"].sum()), "score_unwrapped": sa,
                    "score_wrapped": sb, "math_path_alpha1_max_abs": math_path(g["q_in"], g["q_pred"])})
        print(("OK  " if ok else "FAIL"), u, "|", w, diff[:5], rep[-1]["math_path_alpha1_max_abs"])
    a.out.write_text(json.dumps({"pass": ok_all, "pairs": rep}, indent=1)); print("PASS" if ok_all else "FAIL")


if __name__ == "__main__":
    main()
