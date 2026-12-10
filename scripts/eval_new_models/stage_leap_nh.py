"""docs/leap_live_plan.md: stage dataset LEAP hands as NH hands, so make_kite_hands.py and the J1 adapter read them like the
external hands. Per hand <h> (short name) -> <out>/<h>_adapter/:
  source.xml                    the dataset's hand.xml (collision MJCF) with every geom put in group 3 (the NH builder's collision
                                group; the dataset file has only collision geoms, in group 0); nothing else changed
  <h>_right_extended.urdf       the dataset's hand.urdf with KITE's 6 virtual floating-base joints in front (as every *_extended
                                URDF) and mesh paths pointing at meshes/; joints, origins, limits, scales unchanged
  meshes/                       the STL files hand.urdf references
  leap/hand.json, template.npz  copies: the description the decoders were trained with (getkite.decoder.robots.leap_desc)
  <h>_surface_template_n4096.pt template.npz in KITE's template format (values unchanged), for KITE's robot-model cache path
  adapter_info.json             root palm_lower, no couplings, the dataset hand id, sha256 of every source file
    python scripts/eval_new_models/stage_leap_nh.py <dataset hands dir> <out dir>"""
import hashlib, json, shutil, sys, xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

HANDS = {"leapnom": "I4-M4-R4-T4_g0", "leapfs": "I4-M0-R4-T4_g0", "leapjc": "I3-M0-R0-T2_g0", "leapgeo": "I0-M2-R2-T0_g7",
         "leapcomb": "I0-M0-R2-T2_g1"}  # docs/leap_live_plan.md: nominal + the B4 hand of each test split
VIRTUAL = [("virtual_joint_x", "prismatic", "1 0 0", "-2", "2"), ("virtual_joint_y", "prismatic", "0 1 0", "-2", "2"),
           ("virtual_joint_z", "prismatic", "0 0 1", "-2", "2"), ("virtual_joint_roll", "revolute", "1 0 0", "-3.14159265", "3.14159265"),
           ("virtual_joint_pitch", "revolute", "0 1 0", "-3.14159265", "3.14159265"),
           ("virtual_joint_yaw", "revolute", "0 0 1", "-3.14159265", "3.14159265")]  # as in the staged Shadow / NH extended URDFs
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def extended_urdf(src: Path, out: Path, mesh_dir: Path, root: str):
    tree = ET.parse(src); r = tree.getroot()
    for m in r.iter("mesh"):  # copy each referenced STL next to the URDF; the path becomes meshes/<name>
        f = (src.parent / m.get("filename")).resolve()
        if not f.exists():
            raise SystemExit(f"{src}: mesh {f} missing")
        shutil.copy2(f, mesh_dir / f.name); m.set("filename", f"meshes/{f.name}")
    links = ["virtual_base_link"] + [f"{n}_link" for n, *_ in VIRTUAL[:-1]]
    new = [ET.Element("link", {"name": n}) for n in links]
    for i, (n, t, ax, lo, hi) in enumerate(VIRTUAL):
        j = ET.Element("joint", {"name": n, "type": t})
        ET.SubElement(j, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"}); ET.SubElement(j, "parent", {"link": links[i]})
        ET.SubElement(j, "child", {"link": links[i + 1] if i + 1 < len(links) else root}); ET.SubElement(j, "axis", {"xyz": ax})
        ET.SubElement(j, "limit", {"lower": lo, "upper": hi, "effort": "1000", "velocity": "1000"}); new.append(j)
    for k, e in enumerate(new):
        r.insert(k, e)
    tree.write(out)


def main():
    hands_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    report = {}
    for h, hid in HANDS.items():
        src, ad = hands_dir / hid, out / f"{h}_adapter"
        if ad.exists():
            raise SystemExit(f"refusing: {ad} exists")
        (ad / "meshes").mkdir(parents=True); (ad / "leap").mkdir()
        x = ET.parse(src / "hand.xml")
        for g in x.getroot().iter("geom"):
            g.set("group", "3")
        x.write(ad / "source.xml")
        extended_urdf(src / "hand.urdf", ad / f"{h}_right_extended.urdf", ad / "meshes", "palm_lower")
        for f in ("hand.json", "template.npz"):
            shutil.copy2(src / f, ad / "leap" / f)
        t = np.load(src / "template.npz")
        torch.save({"link_names": [str(s) for s in t["link_names"]],
                    "surface_template_link_indices": torch.from_numpy(t["link"].astype(np.int64)),
                    "surface_template_points_local": torch.from_numpy(t["pos"].astype(np.float32)),
                    "surface_template_normals_local": torch.from_numpy(t["normal"].astype(np.float32)),
                    "meta": {"note": f"dataset template.npz of {hid} in KITE's template format (stage_leap_nh.py)"}},
                   ad / f"{h}_surface_template_n4096.pt")
        info = {"hand": h, "robot": f"{h}_right", "leap_id": hid, "root": "palm_lower", "couplings": {},
                "source": {f: sha(src / f) for f in ("hand.xml", "hand.urdf", "hand.json", "template.npz")},
                "staging": "stage_leap_nh.py (docs/leap_live_plan.md)"}
        (ad / "adapter_info.json").write_text(json.dumps(info, indent=1) + "\n")
        report[h] = {"id": hid, **{k: v[:16] for k, v in info["source"].items()}}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
