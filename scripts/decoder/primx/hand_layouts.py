"""Joint layouts of the evaluation / sealed hands for prim_x's exclusion rule (2026-11-28; docs/bigdata_proposal.md Stage 0).

Layout = sorted tuple of per-finger joint counts: a finger is a movable joint attached (through fixed joints only) to the
hand base; its count is that joint plus the most movable joints on any path from it to a tip (non-fixed joints palm -> tip,
mimic joints included, a palm-embedded joint counts for its finger). Same definition as kite_data.prim_hand.joint_layout
for generated bodies. KITE *_extended URDFs: the 6 virtual wrist joints are dropped by urdf_desc. Wuji: KITE's floating URDF.

    PYTHONPATH=src python scripts/decoder/primx/hand_layouts.py --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts/decoder/benchmark"))
sys.path.insert(0, str(REPO / "scripts/decoder/diagnostics"))
from getkite.decoder import paths  # noqa: E402
from getkite.decoder.robots import RobotDesc, leap_desc, urdf_desc  # noqa: E402

EVAL = ["ability", "inspire", "xhand", "schunk", "metahand", "sharpa", "aero"]
# sealed new-family candidates + ORCA (docs/sealed_newfamily_test_proposal.md); looked up under $GETKITE_EXTERNAL
SEALED = {"linker_l25": ["*linker*", "*l25*"], "unitree_dex3_1": ["*dex3*"], "robotiq_3f": ["*robotiq*3f*", "*robotiq_3finger*"],
          "dclaw": ["*dclaw*", "*d_claw*"], "orca": ["*orca*"]}
# their layouts as written in docs/sealed_newfamily_test_proposal.md (from the source models); used only when no local model
SEALED_DOC = {"linker_l25": (4, 4, 4, 4, 5), "unitree_dex3_1": (2, 2, 3), "robotiq_3f": (3, 4, 4), "dclaw": (3, 3, 3),
              "orca": (3, 3, 3, 3, 4)}


def layout(desc: RobotDesc) -> tuple:
    children = {}
    for j in desc.joints:
        children.setdefault(j.parent, []).append(j)
    rigid, stack = {desc.base_link}, [desc.base_link]
    while stack:
        for j in children.get(stack.pop(), []):
            if j.type == "fixed":
                rigid.add(j.child); stack.append(j.child)

    def depth(link):  # most movable joints on a path below link
        return max([(j.type != "fixed") + depth(j.child) for j in children.get(link, [])] or [0])
    roots = [j for l in rigid for j in children.get(l, []) if j.type != "fixed"]
    return tuple(sorted(1 + depth(j.child) for j in roots))


def kite_spec(urdf, tpl, name):
    return urdf_desc(urdf, tpl, name, name, ignore_mimic=False)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    from crossbody_heldout_eval import WUJI  # noqa: E402
    from transfer_benchmark import SHADOW  # noqa: E402
    from transfer_benchmark import EXT_ROOT  # noqa: E402
    ext = Path(EXT_ROOT)
    R = {"definition": __doc__.split("\n\n")[1], "hands": {}}
    R["hands"]["wuji"] = {"layout": layout(kite_spec(WUJI["urdf"], WUJI["template"], "wuji")), "source": WUJI["urdf"]}
    R["hands"]["shadow"] = {"layout": layout(kite_spec(SHADOW["urdf"], SHADOW["template"], "shadow")), "source": SHADOW["urdf"]}
    for h in EVAL:
        ad = ext / f"{h}_adapter"
        u = ad / f"{h}_right_extended.urdf"
        R["hands"][h] = {"layout": layout(kite_spec(u, ad / f"{h}_surface_template_n4096.pt", h)), "source": str(u)}
    for h, pats in SEALED.items():
        found = sorted({str(p) for pat in pats for p in ext.rglob(pat) if p.suffix in (".urdf", ".xml")})
        R["hands"][h] = {"layout": SEALED_DOC[h], "source": None, "local_model": found or None,
                         "note": "no local URDF/MJCF under $GETKITE_EXTERNAL (incl. mujoco_menagerie): layout taken from "
                                 "docs/sealed_newfamily_test_proposal.md, not computed" if not found else
                                 "local model found; compute with an adapter before use"}
    R["exclusion_layouts"] = sorted({tuple(v["layout"]) for v in R["hands"].values()})
    for k, v in R["hands"].items():
        print(f"{k:16s} {v['layout']}  {'computed' if v['source'] else 'DOC (no local model)'}")
    Path(a.out).write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
