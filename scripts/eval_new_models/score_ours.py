"""Copied unchanged from outputs/handoff_2026-12-01/score_cf3e_ours.py (the script that scored CF-3e s0-s2), except REPO.
The "cf3e_*" keys hold predict_j1's own metric for whichever checkpoint made the predictions.

Score CF-3e's saved predictions (predict_j1.py output) with OUR metric (eval_kite_head.contact_metrics), per hand, and
compare with CF-3e's own corr_mm / corr_success stored in the same files.
    python score_cf3e_ours.py PRED_DIR SPLIT [SPLIT ...]  -> prints per split, writes PRED_DIR/ours_<split>.json"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from getkite.leap.data import LeapSplit, split_hand_ids

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ekh", REPO / "scripts" / "eval_kite_head.py")
ekh = importlib.util.module_from_spec(spec); spec.loader.exec_module(ekh)

pred_dir = Path(sys.argv[1])
for split in sys.argv[2:]:
    rows = []
    for h in split_hand_ids(split):
        z = np.load(pred_dir / split / f"{h}.npz")
        s = LeapSplit.load(split, device="cuda", hands=[h], full_template=True)
        b = s.batch(torch.arange(len(s)), dtype=torch.float64)
        n = len(s)
        assert n == len(z["joints_pred"]), (h, n, len(z["joints_pred"]))
        W = np.tile(np.eye(4), (n, 1, 1))
        q = z["wrist_quat_pred"].astype(np.float64)  # w, x, y, z
        W[:, :3, :3] = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        W[:, :3, 3] = z["wrist_pos_pred"]
        W = torch.as_tensor(W, device="cuda")
        J = torch.zeros_like(b["joints_init"])
        J[:, : z["joints_pred"].shape[1]] = torch.as_tensor(z["joints_pred"], dtype=J.dtype, device=J.device)
        nd = int(s.bank.n_dof[0])
        lo, hi = s.bank.lower[0, :nd].to(J), s.bank.upper[0, :nd].to(J)
        Jc = J.clone(); Jc[:, :nd] = torch.maximum(torch.minimum(J[:, :nd], hi), lo)
        raw = ekh.contact_metrics(s, b, W, J)
        clp = ekh.contact_metrics(s, b, W, Jc)
        nm = ekh.contact_metrics(s, b, b["wrist_init"].double(), b["joints_init"].double())
        rows.append({"hand": h, "n": n,
                     "ours_mm": float(raw["contact_mm"].mean()), "ours_success": float(raw["success"].mean()),
                     "ours_clamped_mm": float(clp["contact_mm"].mean()), "ours_clamped_success": float(clp["success"].mean()),
                     "ours_noop_mm": float(nm["contact_mm"].mean()),
                     "cf3e_corr_mm": float(z["model_corr_mm"].mean()), "cf3e_success": float(z["model_corr_success"].mean()),
                     "cf3e_noop_mm": float(z["noop_corr_mm"].mean())})
    w = np.array([r["n"] for r in rows], float)
    agg = {k: float(np.average([r[k] for r in rows], weights=w)) for k in rows[0] if k not in ("hand", "n")}
    (pred_dir / f"ours_{split}.json").write_text(json.dumps({"split": split, "hands": len(rows), "mean": agg, "per_hand": rows}, indent=1))
    print(split, len(rows), "hands", {k: round(v, 3) for k, v in agg.items()}, flush=True)
