"""NH stage 2b (docs/newhand_live_proposal.md, Amendment log: Aryan "A for LEAP"): the 3 recorded held-out LEAP bodies as added
KITE hands, next to the 7 external hands of make_kite_hands.py (same registry, same Wuji root convention, same start-pose rule).

Per body (dataset hands/<id>/: hand.json, template.npz, hand.xml, hand.urdf; the files the offline leapval105 pool uses):
  sim MJCF  <KITE>/assets/nh_sim/<hand>/right.xml
            geometry + kinematics = the dataset's hand.xml (locked joints already welded at 0, Menagerie's collision boxes and
            tip pads placed for this body); root palm_lower at the origin with Wuji's 6 root joints, "right_palm" site + empty
            body (make_kite_hands.sim_mjcf); Menagerie leap_hand (b0655057) for the rest, by joint identity:
              actuators: one <position> per movable joint with Menagerie's class for the same LEAP joint (fingers k = 0..3 ->
                mcp / rot / pip / dip, thumb k = 0..3 -> thumb_cmc / thumb_axl / thumb_mcp / thumb_ipl; matched by kinematic
                position: the same parent body and joint origin pattern as Menagerie's chain): kp 3.0, kv 0.01, Menagerie's
                ctrlrange, no force limit (Menagerie sets none);
              finger joint dynamics: Menagerie's joint default (damping 0.03, frictionloss 0.001);
              contact: Menagerie's geom default (solimp 0.999 0.999 0.001 0.0001 1, solref 0.0001 1, friction 0.2) and its
                tip / thumb_tip friction 0.5 on the tip pads (meshes *_pad);
            registry "physics": "source" makes the patch's generic builder keep these (it applies only the Wuji floating-root
            convention: gravcomp, scene options, root joint ranges / dynamics); the rollout config sets controller.fingers to
            null with unit hand scales, so KITE leaves Menagerie's gains as they are.
            A body is dropped only if one of its movable joints has no Menagerie counterpart.
  robot model <KITE>/assets/spider_robots/nh_<hand>/<hand>_right_extended.urdf: the dataset's hand.urdf with KITE's six
            virtual_joint_* ahead of palm_lower; each link's mesh baked (scale + visual origin) to meshes/<link>.obj in the
            link frame; locked joints stay fixed. The J1 bank is the offline one: leap_desc(<nh_<hand>/leap/>) (copies of
            hand.json / template.npz, sha256-checked against the dataset files).
  start pose / config / registry as make_kite_hands.py (Wuji's wrist pose, fingers 0 clamped to limits; Wuji's rollout yaml).
Usage: python make_leap_hands.py <KITE root> <dataset hands dir> <get_zero leap_hand mesh dir> <menagerie leap_hand dir>"""
import hashlib, json, shutil, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_kite_hands as MK  # noqa: E402

BODIES = {"leap_i0m2r0t4g3": "I0-M2-R0-T4_g3", "leap_i4m2r4t4g2": "I4-M2-R4-T4_g2", "leap_i0m4r3t2g4": "I0-M4-R3-T2_g4"}
FINGER_CLASS = ["mcp", "rot", "pip", "dip"]
THUMB_CLASS = ["thumb_cmc", "thumb_axl", "thumb_mcp", "thumb_ipl"]
MEN_JOINT = {"index": "if", "middle": "mf", "ring": "rf", "thumb": "th"}
MEN_SUFFIX = {"mcp": "mcp", "rot": "rot", "pip": "pip", "dip": "dip", "thumb_cmc": "cmc", "thumb_axl": "axl", "thumb_mcp": "mcp", "thumb_ipl": "ipl"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def menagerie(men: Path):
    top = ET.parse(men / "right_hand.xml").getroot(); d = top.find("default")
    main = {"geom": dict(d.find("geom").attrib), "position": dict(d.find("position").attrib), "joint": dict(d.find("joint").attrib)}
    cls = {}
    for c in d.findall("default"):
        p = c.find("position"); g = c.find("geom")
        cls[c.get("class")] = {"ctrlrange": p.get("ctrlrange") if p is not None else None, "friction": g.get("friction") if g is not None else None}
    acts = {a.get("joint"): a.get("class") for a in top.find("actuator").findall("position")}
    return main, cls, acts, (top.find("option").attrib if top.find("option") is not None else {})


def bake_urdf(src: Path, mesh_dir: Path, out: Path, name: str):
    import trimesh
    root = ET.parse(src).getroot(); (out.parent / "meshes").mkdir(parents=True, exist_ok=True)
    R = ET.Element("robot", {"name": name})
    virt = ["virtual_base_link", "virtual_joint_x_link", "virtual_joint_y_link", "virtual_joint_z_link", "virtual_joint_roll_link",
            "virtual_joint_pitch_link"]
    for v in virt:
        ET.SubElement(R, "link", {"name": v})
    chain = [("virtual_joint_x", "prismatic", "1 0 0", "-2", "2"), ("virtual_joint_y", "prismatic", "0 1 0", "-2", "2"),
             ("virtual_joint_z", "prismatic", "0 0 1", "-2", "2"), ("virtual_joint_roll", "revolute", "1 0 0", "-3.14159265", "3.14159265"),
             ("virtual_joint_pitch", "revolute", "0 1 0", "-3.14159265", "3.14159265"), ("virtual_joint_yaw", "revolute", "0 0 1", "-3.14159265", "3.14159265")]
    for i, (n, t, ax, lo, hi) in enumerate(chain):
        j = ET.SubElement(R, "joint", {"name": n, "type": t})
        ET.SubElement(j, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"}); ET.SubElement(j, "parent", {"link": virt[i]})
        ET.SubElement(j, "child", {"link": virt[i + 1] if i + 1 < len(virt) else "palm_lower"}); ET.SubElement(j, "axis", {"xyz": ax})
        ET.SubElement(j, "limit", {"lower": lo, "upper": hi, "effort": "1000", "velocity": "1000"})
    for L in root.findall("link"):
        ln = L.get("name"); nl = ET.SubElement(R, "link", {"name": ln})
        meshes = []
        for v in L.findall("visual"):
            g = v.find("geometry/mesh"); o = v.find("origin")
            m = trimesh.load(mesh_dir / Path(g.get("filename")).name, force="mesh", process=False)
            m.apply_scale(np.array([float(x) for x in g.get("scale", "1 1 1").split()]))
            T = np.eye(4)
            if o is not None:
                from scipy.spatial.transform import Rotation
                T[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in o.get("rpy", "0 0 0").split()]).as_matrix()
                T[:3, 3] = [float(x) for x in o.get("xyz", "0 0 0").split()]
            m.apply_transform(T); meshes.append(m)
        if meshes:
            mm = trimesh.util.concatenate(meshes); mm.export(out.parent / "meshes" / f"{ln}.obj")
            for tag in ("visual", "collision"):
                e = ET.SubElement(nl, tag); ET.SubElement(e, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
                ET.SubElement(ET.SubElement(e, "geometry"), "mesh", {"filename": f"meshes/{ln}.obj"})
        if L.find("inertial") is not None:
            nl.append(L.find("inertial"))
    for j in root.findall("joint"):
        R.append(j)
    ET.indent(R); ET.ElementTree(R).write(out, xml_declaration=True, encoding="utf-8")


def main():
    kite, hands_dir, mesh_dir, men = map(Path, sys.argv[1:5])
    sys.path.insert(0, str(kite))
    import mujoco
    main_def, cls, men_acts, men_opt = menagerie(men)
    wuji = torch.load(kite / MK.WUJI_START, map_location="cpu", weights_only=False); wrist = [float(x) for x in np.asarray(wuji["q"])[:6]]
    wuji_cfg = (kite / "experiment/conf/rollout_gt_contacts/object_suite_wuji.yaml").read_text()
    reg_path = kite / "experiment/conf/nh_hands_registry.json"; reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    for h, bid in BODIES.items():
        key = f"nh_{h}_right"; hd = hands_dir / bid; d = json.loads((hd / "hand.json").read_text())
        # Menagerie counterpart of every movable joint (by finger and position in the finger's chain)
        mapping = {}
        for j in d["joints"]:
            if j["locked"]:
                continue
            c = (THUMB_CLASS if j["finger"] == "thumb" else FINGER_CLASS)[j["k"]] if j["k"] < 4 else None
            mj = f"{MEN_JOINT.get(j['finger'], '?')}_{MEN_SUFFIX.get(c, '?')}"
            if c is None or men_acts.get(mj) != c:
                raise SystemExit(f"DROP {bid}: joint {j['name']} (finger {j['finger']}, k {j['k']}) has no Menagerie counterpart")
            mapping[j["name"]] = {"menagerie_joint": mj, "class": c, "ctrlrange": cls[c]["ctrlrange"]}
        sim_dir = kite / "assets/nh_sim" / h
        if sim_dir.exists():
            raise SystemExit(f"refusing: {sim_dir} exists")
        sim_dir.mkdir(parents=True)
        xml, root_j, hand_j = MK.sim_mjcf(hd / "hand.xml", "palm_lower", sim_dir)
        if sorted(hand_j) != sorted(mapping):
            raise SystemExit(f"{bid}: hand.xml joints {hand_j} != movable joints {sorted(mapping)}")
        tree = ET.parse(xml); top = tree.getroot()
        dflt = top.find("default")
        g = dflt.find("geom")
        for k in ("solimp", "solref", "friction"):
            g.set(k, main_def["geom"][k])
        jd = dflt.find("joint") if dflt.find("joint") is not None else ET.SubElement(dflt, "joint")
        for k, v in main_def["joint"].items():
            jd.set(k, v)
        assert cls["tip"]["friction"] == cls["thumb_tip"]["friction"]
        for geom in top.iter("geom"):
            if geom.get("mesh", "").endswith("_pad"):  # fingertip pads: Menagerie's tip / thumb_tip class friction
                geom.set("friction", "thumb_" in geom.get("mesh") and cls["thumb_tip"]["friction"] or cls["tip"]["friction"])
        act = top.find("actuator")
        for a in list(act):  # root joints keep make_kite_hands' actuators (gains from the controller's base blocks, as every NH hand)
            if a.get("joint") in hand_j:
                act.remove(a)
        for jn in hand_j:
            ET.SubElement(act, "position", {"name": f"{jn}_position", "joint": jn, "kp": main_def["position"]["kp"],
                                            "kv": main_def["position"]["kv"], "ctrlrange": mapping[jn]["ctrlrange"]})
        tree.write(xml)
        m = mujoco.MjModel.from_xml_path(str(xml))
        # robot model files: hand.urdf + virtual chain, baked meshes; offline bank files
        rm_dir = kite / "assets/spider_robots" / f"nh_{h}"; rm_dir.mkdir(parents=True)
        urdf = rm_dir / f"{h}_right_extended.urdf"; bake_urdf(hd / "hand.urdf", mesh_dir, urdf, f"{h}_right")
        (rm_dir / "leap").mkdir()
        for f in ("hand.json", "template.npz", "hand.urdf", "hand.xml"):
            shutil.copy2(hd / f, rm_dir / "leap" / f)
        urdf_j = [j.get("name") for j in ET.parse(urdf).getroot().findall("joint") if j.get("type") != "fixed" and not j.get("name").startswith("virtual_joint")]
        if urdf_j != hand_j:
            raise SystemExit(f"{h}: MJCF hand joints {hand_j} != URDF joints {urdf_j}")
        lims = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
                for j in ET.parse(urdf).getroot().findall("joint") if j.find("limit") is not None}
        fingers = [min(max(0.0, lims[j][0]), lims[j][1]) for j in urdf_j]
        sp = kite / f"experiment/data/high_level_policy/nh_{h}_start_pose.pt"
        torch.save({"schema": "robot_model_start_pose_v1", "q": torch.tensor(wrist + fingers, dtype=torch.float32), "robot_name": key,
                    "resolved_robot_name": f"spider/nh_{h}/{h}_right_extended",
                    "joint_names": ["virtual_joint_x", "virtual_joint_y", "virtual_joint_z", "virtual_joint_roll", "virtual_joint_pitch",
                                    "virtual_joint_yaw", *urdf_j],
                    "meta": {"rule": "NH rule 2: Wuji's calibrated start wrist pose (wuji_start_pose_12.pt q[:6]); fingers 0 clamped to limits",
                             "q_layout": "robot_model floating q in robot.get_joint_orders() order", "euler_convention": "XYZ"}}, sp)
        cfg = wuji_cfg.replace("embodiment: wujihand_right", f"embodiment: {key}").replace("target_embodiment: wujihand_right", f"target_embodiment: {key}")
        cfg = cfg.replace("pose_pt: ./experiment/data/high_level_policy/wuji_start_pose_12.pt", f"pose_pt: ./experiment/data/high_level_policy/nh_{h}_start_pose.pt")
        cfg = cfg.replace("wujihand_right", key).replace("rollout_gt_contacts_object_suite_wuji", f"rollout_gt_contacts_object_suite_nh_{h}")
        # Menagerie's gains stay: no finger override, unit hand scales (KITE then only multiplies the MJCF's own kp / kv / force by 1)
        blk = cfg[cfg.index("controller:"):cfg.index("online_rollout:")]
        new = blk.replace("  hand_kv_scale: 0.1", "  hand_kv_scale: 1.0")
        new = new[:new.index("  fingers:")] + "  fingers: null\n"
        assert "hand_kp_scale: 1.0" in new and "hand_force_scale: 1.0" in new and "hand_kv_scale: 1.0" in new, new
        cfg = cfg.replace(blk, new)
        (kite / f"experiment/conf/rollout_gt_contacts/object_suite_nh_{h}.yaml").write_text(cfg)
        reg[key] = {"hand": h, "kind": "leap", "leap_id": bid, "physics": "source", "sim_xml": f"assets/nh_sim/{h}/right.xml",
                    "root_body": "palm_lower", "root_joints": root_j, "hand_joints": hand_j,
                    "robot_model_name": f"spider/nh_{h}/{h}_right_extended", "start_pose": f"experiment/data/high_level_policy/nh_{h}_start_pose.pt",
                    "template": f"assets/spider_robots/nh_{h}/leap/template.npz", "hand_dir": f"assets/spider_robots/nh_{h}/leap",
                    "trace_name": h, "couplings": [], "menagerie_map": mapping, "source_mjcf": f"dataset hands/{bid}/hand.xml + menagerie leap_hand",
                    "menagerie_option_not_applied": men_opt, "n_actuators": int(m.nu), "n_geoms": int(m.ngeom),
                    "dataset_sha256": {f: sha(hd / f) for f in ("hand.json", "template.npz", "hand.xml", "hand.urdf")}}
        print(h, bid, "ok", int(m.nu), "actuators", len(hand_j), "joints", flush=True)
    reg_path.write_text(json.dumps(reg, indent=1) + "\n")


if __name__ == "__main__":
    main()
