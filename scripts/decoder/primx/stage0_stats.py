"""Stage-0 statistics for prim_x / prim_more vs the 800 old training bodies (docs/bigdata_proposal.md Stage 0; 2026-11-28).

Reads hand.json of every body (no regeneration). Reports: joint-count histograms; distinct joint layouts (sorted per-finger
joint counts), ordered count topologies and joint-type topologies (prim_hand.type_topology), and how many are new vs the
800 old training bodies; exact-layout matches with every evaluation / sealed hand (build_prim.EXCLUDED_LAYOUTS); redraws
by reason; realised axis frequencies; a contact sheet of 50 random prim_x bodies at the zero pose (template points only).
    PYTHONPATH=src python scripts/decoder/primx/stage0_stats.py --out_dir $GETKITE_RUNS/prim_x_stage0
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from kite_data.build_prim import EXCLUDED_LAYOUTS
from kite_data.prim_hand import joint_layout, load_prim, spec_from_dict, type_topology

DS = Path(os.environ["GETKITE_DATASET"])
SETS = {"old_train": (DS / "prim/hands", [f"P{i:04d}" for i in range(800)]),
        "prim_more": (DS / "prim_more/hands", [f"P{i:04d}" for i in range(900, 1700)]),
        "prim_x": (DS / "prim_x/hands", [f"X{i:04d}" for i in range(2500)])}


def count_topology(s):
    longs = [f.n_joints for f in s.fingers if f.name != "thumb"]
    th = [f.n_joints for f in s.fingers if f.name == "thumb"]
    return f"L{'.'.join(map(str, longs))}-T{th[0] if th else 0}"


def reason(x):
    return "free_rate" if x.startswith("free_rate") else x


def contact_sheet(root, ids, path, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pick = sorted(np.random.default_rng(seed).choice(ids, size=min(50, len(ids)), replace=False).tolist())
    fig = plt.figure(figsize=(20, 11))
    for k, hid in enumerate(pick):
        h = load_prim(root / hid); t = np.load(root / hid / "template.npz")
        T = h.fk(np.zeros(h.n_dof))
        P = np.stack([T[h.links[l]][:3, :3] @ p + T[h.links[l]][:3, 3] for l, p in zip(t["link"], t["pos"])])
        ax = fig.add_subplot(5, 10, k + 1, projection="3d")
        ax.scatter(P[:, 1], P[:, 0], P[:, 2], c=t["region"], cmap="tab10", vmin=0, vmax=9, s=0.4, linewidths=0)
        ax.set_box_aspect(np.ptp(P[:, [1, 0, 2]], 0) + 1e-3)
        ax.view_init(elev=20, azim=-60); ax.set_axis_off()
        ax.set_title(f"{hid} {h.n_dof}j\n{h.spec.topology}", fontsize=5)
    fig.suptitle("prim_x: 50 random bodies, zero pose, template points coloured by finger (palm = 0)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return pick


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out_dir", required=True); a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = {}
    for name, (root, ids) in SETS.items():
        rows = []
        for i in ids:
            d = json.loads((root / i / "hand.json").read_text())
            rows.append((i, spec_from_dict(d["spec"]), d))
        data[name] = rows
    old = data["old_train"]
    old_lay = {joint_layout(s) for _, s, _ in old}
    old_cnt = {count_topology(s) for _, s, _ in old}
    old_typ = {type_topology(s) for _, s, _ in old}
    R = {"sets": {}}
    for name, rows in data.items():
        specs = [s for _, s, _ in rows]
        lay = Counter(joint_layout(s) for s in specs)
        cnt = {count_topology(s) for s in specs}
        typ = {type_topology(s) for s in specs}
        nd = Counter(s.n_dof for s in specs)
        ex = Counter(EXCLUDED_LAYOUTS[joint_layout(s)] for s in specs if joint_layout(s) in EXCLUDED_LAYOUTS)
        rej = Counter(reason(x) for _, _, d in rows for x in d["build"]["rejected"])
        rej_detail = Counter(x for _, _, d in rows for x in d["build"]["rejected"] if x.startswith("excluded"))
        S = {"n_bodies": len(rows),
             "n_dof_hist": {str(k): nd[k] for k in sorted(nd)}, "n_dof_max": max(nd), "n_dof_mean": float(np.mean([s.n_dof for s in specs])),
             "n_dof_gt19": sum(v for k, v in nd.items() if k > 19),
             "n_fingers_hist": dict(sorted(Counter(str(s.n_fingers) for s in specs).items())),
             "joints_per_finger_hist": dict(sorted(Counter(str(f.n_joints) for s in specs for f in s.fingers).items())),
             "distinct_layouts": len(lay), "layouts_new_vs_old800": len(set(lay) - old_lay),
             "bodies_with_layout_new_vs_old800": sum(v for k, v in lay.items() if k not in old_lay),
             "distinct_count_topologies": len(cnt), "count_topologies_new_vs_old800": len(cnt - old_cnt),
             "distinct_type_topologies": len(typ), "type_topologies_new_vs_old800": len(typ - old_typ),
             "evaluation_layout_matches": dict(ex), "evaluation_layout_matches_total": sum(ex.values()),
             "bodies_redrawn": sum(bool(d["build"]["rejected"]) for _, _, d in rows),
             "redraws_by_reason": dict(rej), "excluded_layout_redraws_by_hand": dict(rej_detail)}
        if name == "prim_x":
            longs = [f for s in specs for f in s.fingers if f.name != "thumb"]
            thumbs = [f for s in specs for f in s.fingers if f.name == "thumb"]
            palm = [f for f in longs if f.joint_types[0] == "cmc"]
            own = lambda f: f.n_joints - (f.joint_types[0] == "cmc")  # noqa: E731
            tilt = [float(np.degrees(np.arctan2(-f.axes[k][0], f.axes[k][1]))) for f in longs + thumbs
                    for k, t in enumerate(f.joint_types) if t == "flex"]
            ptilt = [float(np.degrees(np.arctan2(abs(f.axes[0][2]), f.axes[0][1]))) for f in palm]
            L = {id(f): s.palm_size[1] for s in specs for f in s.fingers}
            # knuckle height: the mount, or palm joint + |palm_offset| (the offset is the knuckle's, rotated by the splay)
            depth = [1 - (f.mount_xyz[2] + (np.linalg.norm(f.palm_offset) if f.palm_offset else 0.0)) / L[id(f)] for f in longs]
            S["axes_realised"] = {
                "mixed_layout_bodies": sum(s.layout == "mixed" for s in specs) / len(specs),
                "hand_layout_counts": dict(Counter(s.layout for s in specs)),
                "long_finger_5_own_joints": sum(own(f) == 5 for f in longs) / len(longs),
                "long_finger_palm_joint": len(palm) / len(longs),
                "bodies_with_palm_joint": sum(any(f.joint_types[0] == "cmc" for f in s.fingers) for s in specs) / len(specs),
                "thumb_present": len(thumbs) / len(specs),
                "thumb_5_joints": sum(f.n_joints == 5 for f in thumbs) / len(thumbs),
                "thumb_2dof_base": sum(f.joint_types[:2] == ["abd", "twist"] for f in thumbs) / len(thumbs),
                "thumb_joints_hist": dict(sorted(Counter(str(f.n_joints) for f in thumbs).items())),
                "flex_axis_tilt_deg": {"n": len(tilt), "mean_abs": float(np.mean(np.abs(tilt))), "min": float(min(tilt)), "max": float(max(tilt))},
                "palm_joint_axis_tilt_deg": {"n": len(ptilt), "min": float(min(ptilt)), "max": float(max(ptilt)), "mean": float(np.mean(ptilt))},
                "knuckle_depth_frac_palm": {"mean": float(np.mean(depth)), "max": float(np.max(depth)),
                                            "frac_gt_0.1": float(np.mean(np.asarray(depth) > 0.1))},
                "joint_types_count": dict(Counter(t for s in specs for f in s.fingers for t in f.joint_types))}
            S["layouts_top20"] = {".".join(map(str, k)): v for k, v in lay.most_common(20)}
        R["sets"][name] = S
        print(name, json.dumps({k: v for k, v in S.items() if k not in ("n_dof_hist",)}), flush=True)
    xr, xi = SETS["prim_x"]
    R["contact_sheet"] = {"png": str(out / "prim_x_contact_sheet.png"), "ids": contact_sheet(xr, xi, out / "prim_x_contact_sheet.png")}
    (out / "stage0_stats.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
