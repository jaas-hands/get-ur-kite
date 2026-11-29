"""Per-hand validation of prim_x / prim_more bodies (2026-11-28; docs/bigdata_proposal.md Stage 0).

Runs scripts/decoder/dlevels/validate_prim.py's check() unchanged (adapter FK vs generator FK on all template points,
MuJoCo FK of hand.xml, goal limits and contact reproduction for every record split, finger tokens / covering radius,
coupling (none in prim_x)), plus checks for prim_x's new joint types:
  6. physical joints <= J_MAX (decoder) and == spec.n_dof (no coupling);
  7. joint axes: the decoder's (hand.json) == the generator's (FingerSpec.axes, normalised) for every joint; MuJoCo's
     jnt_axis == the generator's;
  8. palm joints ("cmc"): joint 0 of its finger, child link without geometry, the next joint's origin == palm_offset;
  9. every link with geometry keeps template points;
 10. layout (prim_hand.joint_layout) not in build_prim.EXCLUDED_LAYOUTS (prim_x bodies; prim bodies: the 5 x 4 rule);
 11. records: every split in --plan that lists the hand has a file with the planned row count.
    PYTHONPATH=src python scripts/decoder/primx/validate_prim_x.py --hands <dir> --records <examples dir> --plan <json> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/decoder/dlevels"))
from validate_prim import check  # noqa: E402
from getkite.decoder.get_scratch import J_MAX  # noqa: E402
from kite_data.build_prim import EXCLUDED_LAYOUTS, excluded  # noqa: E402
from kite_data.prim_hand import joint_layout, load_prim  # noqa: E402


def check_x(hd: Path, rec_dir, cover_max_mm, plan_rows):
    R = check(hd, rec_dir, cover_max_mm)
    hand, d = load_prim(hd), json.loads((hd / "hand.json").read_text())
    spec, err = hand.spec, []
    if len(hand.joints) > J_MAX or len(hand.joints) != spec.n_dof:
        err.append(f"joints {len(hand.joints)} (J_MAX {J_MAX}, n_dof {spec.n_dof})")
    m = mujoco.MjModel.from_xml_path(str(hd / "hand.xml"))
    byname = {j["name"]: j for j in d["joints"]}
    ax_err = 0.0
    for j in hand.joints:
        f = next(f for f in spec.fingers if f.name == j.finger)
        want = np.asarray(f.axes[j.k], float) / np.linalg.norm(f.axes[j.k]) if f.axes else j.axis
        ax_err = max(ax_err, float(np.abs(np.asarray(byname[j.name]["axis"]) - want).max()),
                     float(np.abs(m.jnt_axis[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j.name)] - want).max()))
    R["axis_max_abs"] = ax_err
    if ax_err > 1e-7:
        err.append(f"axis mismatch {ax_err:.2e}")
    for f in spec.fingers:
        for k, t in enumerate(f.joint_types):
            if t != "cmc":
                continue
            child = f"{f.name}_l{k}"
            nxt = next(j for j in hand.joints if j.finger == f.name and j.k == k + 1)
            if k != 0 or child in hand.geom or not np.allclose(nxt.origin[:3, 3], f.palm_offset, atol=1e-12):
                err.append(f"{f.name}: palm joint structure")
    tl = set(np.load(hd / "template.npz")["link"].tolist())
    lost = [l for l in hand.geom_links() if hand.links.index(l) not in tl]
    if lost:
        err.append(f"links without template points: {lost}")
    lay = joint_layout(spec)
    R["layout"] = ".".join(map(str, lay))
    if (spec.variant == "prim_x" and lay in EXCLUDED_LAYOUTS) or (spec.variant is None and excluded(spec)):
        err.append(f"excluded layout {lay}")
    for split, n in plan_rows.get(hd.name, {}).items():
        k = f"records/{split}"
        if k not in R or R[k]["n"] != n:
            err.append(f"{k}: missing or {R.get(k, {}).get('n')} rows != {n}")
    R["x_errors"] = err
    R["pass"] = bool(R["pass"] and not err)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", required=True)
    ap.add_argument("--records", default=None)
    ap.add_argument("--plan", default=None, help="record plan: every planned (split, hand) must have its rows")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--cover_max_mm", type=float, default=45.0, help="G1's LEAP threshold (as validate_prim)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    hd = Path(a.hands)
    ids = a.ids or sorted(p.name for p in hd.iterdir() if (p / "hand.json").exists())
    plan_rows = {}
    if a.plan:
        for s, p in json.loads(Path(a.plan).read_text()).items():
            if not s.startswith("_"):
                for h in p["hands"]:
                    plan_rows.setdefault(h, {})[s] = int(p["n"])
    missing = sorted(set(plan_rows) - set(ids)) if a.plan and not a.ids else []
    out, ok_all = {}, not missing
    for n_done, i in enumerate(ids):
        R = check_x(hd / i, Path(a.records) if a.records else None, a.cover_max_mm, plan_rows)
        out[i] = R; ok_all &= R["pass"]
        if not R["pass"]:
            print(i, json.dumps(R), flush=True)
        if (n_done + 1) % 250 == 0:
            print(f"  {n_done + 1}/{len(ids)}", flush=True)
    cr = np.array([r["cover_radius_mm"] for r in out.values()])
    rec = [v for r in out.values() for k, v in r.items() if k.startswith("records/")]
    res = {"all_pass": bool(ok_all), "n_hands": len(out), "n_fail": sum(not r["pass"] for r in out.values()),
           "planned_hands_missing": missing,
           "n_coupled_joints": sum(r["mimic_joints"] for r in out.values()),
           "adapter_fk_max_abs_m": max(r["adapter_fk_max_abs_m"] for r in out.values()),
           "mjcf_native_fk_max_abs": max(r["mjcf_native_fk_max_abs"] for r in out.values()),
           "axis_max_abs": max(r["axis_max_abs"] for r in out.values()),
           "fingers_uncovered_hands": sum(bool(r["fingers_uncovered"]) for r in out.values()),
           "cover_radius_mm": {"median": float(np.median(cr)), "max": float(cr.max())},
           "record_files": len(rec), "record_rows": sum(v["n"] for v in rec),
           "goal_out_of_limits": sum(v["goal_out_of_limits"] for v in rec),
           "contact_reproduction_max_m": max([v["contact_reproduction_max_m"] for v in rec] or [0.0]),
           "x_error_hands": sum(bool(r["x_errors"]) for r in out.values()),
           "hands": out}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "hands"}, indent=1))


if __name__ == "__main__":
    main()
