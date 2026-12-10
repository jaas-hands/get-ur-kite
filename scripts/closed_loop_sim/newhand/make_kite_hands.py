"""NH stage 1 (docs/newhand_live_proposal.md, option A + rules 1-5, Aryan 2026-12-01): build the KITE runtime files for the 7
external hands. Run with KITE's environment (env.sh) on the sim root's KITE clone; writes NEW files only:

  <KITE>/assets/nh_sim/<h>/right.xml (+ its meshes)       sim MJCF (rule 1)
  <KITE>/assets/spider_robots/nh_<h>/<h>_right_extended.urdf (+ meshes) and <h>_surface_template_n4096.pt
                                                           KITE's robot model loads our adapter URDF; the J1 bank uses our
                                                           template (KITE builds its own surface artifact for its runtime:
                                                           prebuilt once by build_kite_artifacts.py, sha256-checked)
  <KITE>/experiment/data/high_level_policy/nh_<h>_start_pose.pt              start pose (rule 2)
  <KITE>/experiment/conf/rollout_gt_contacts/object_suite_nh_<h>.yaml        Wuji's rollout config with the hand swapped (rule 3)
  <KITE>/experiment/conf/nh_hands_registry.json                              registry read by the KITE patch (kite_patch/)

Rule 1, sim MJCF: the source MJCF (SPIDER right.xml / Menagerie right_hand.xml); the hand's root body (adapter_info.json
"root", the URDF base) becomes the only worldbody child at the origin with identity orientation (as the URDF's virtual
chain), carrying Wuji's 6 root joints (right_pos_x/y/z slides, right_rot_x/y/z hinges, Wuji's order and axes) and the
"right_palm" site (the source's, SPIDER convention as Wuji; added at the root origin when the source has none) and, unless
a body KITE's hand camera mounts on already exists (perception.py parent_body_candidates; MetaHand's root is "right_palm"), an
empty "right_palm" child body at the root origin (no joint / geom / mass: no physics change; the camera sits on the root frame
as on Wuji, whose root body is "right_palm"); joints the root body or its ancestors had are removed with the ancestors; every hinge / slide
joint below it gets one position actuator <joint>_position (inheritrange 1; gains are set by the rollout config's
controller block); source actuators, tendons, equalities (Aero's couplings: expanded by our adapter instead), sensors,
keyframes, cameras, lights and the skybox are removed; geoms, meshes, inertias and contact excludes are kept as in the source.
Floating physics (gravcomp, integrator, joint dynamics, contact on the group-3 collision geoms with Wuji's friction / condim)
is applied at load time by the patch's generic builder, identically for every new hand.
Usage: python make_kite_hands.py <KITE root> <external dir with <h>_adapter/> <spider robots dir> <menagerie dir> [hands...]"""
import copy, hashlib, json, shutil, sys, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import torch

HANDS = ["ability", "inspire", "xhand", "schunk", "metahand", "sharpa", "aero"]
MENAGERIE = {"sharpa": ("sharpa_wave", "right_hand.xml"), "aero": ("tetheria_aero_hand_open", "right_hand.xml"),
             "shadow": ("shadow_hand", "right_hand.xml")}  # shadow: docs/nh2_live_plan.md Part C (not in HANDS: by name only)
CAM_BODIES = ("g_base", "fr3_flange", "right_wuji_palm", "right_palm", "Link7_R", "base_link", "bh_base_link")  # perception.py hand_cam
ROOT_JOINTS = [("right_pos_x", "slide", "1 0 0", "-1.0 1.0"), ("right_pos_y", "slide", "0 1 0", "-1.0 1.0"),
               ("right_pos_z", "slide", "0 0 1", "-1.0 1.0"), ("right_rot_x", "hinge", "1 0 0", "-6.28 6.28"),
               ("right_rot_y", "hinge", "0 1 0", "-6.28 6.28"), ("right_rot_z", "hinge", "0 0 1", "-6.28 6.28")]
# Wuji's calibrated start wrist pose (experiment/data/high_level_policy/wuji_start_pose_12.pt q[:6]): rule 2
WUJI_START = "experiment/data/high_level_policy/wuji_start_pose_12.pt"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sim_mjcf(src: Path, root_name: str, out_dir: Path):
    tree = ET.parse(src); top = tree.getroot()
    wb = top.find("worldbody")
    parent = {c: p for p in top.iter() for c in p}
    R = next((b for b in top.iter("body") if b.get("name") == root_name), None)
    if R is None:
        raise SystemExit(f"{src}: root body {root_name!r} not found")
    inherited = None  # the nearest removed ancestor's childclass still applies to the hand (e.g. Aero's tetheria_rh)
    a = parent.get(R)
    while a is not None and inherited is None:
        inherited = a.get("childclass") if a.tag == "body" else None; a = parent.get(a)
    R = copy.deepcopy(R)
    if R.get("childclass") is None and inherited is not None:
        R.set("childclass", inherited)
    for c in list(wb):
        wb.remove(c)
    for k in ("euler", "axisangle", "xyaxes", "zaxis", "quat", "pos"):
        R.attrib.pop(k, None)
    R.set("pos", "0 0 0"); R.set("quat", "1 0 0 0")
    for j in [c for c in R if c.tag in ("joint", "freejoint")]:
        R.remove(j)
    for el in [e for e in R.iter() if e.tag in ("camera", "light")]:
        for p in R.iter():
            if el in list(p):
                p.remove(el)
    head = [ET.Element("joint", {"name": n, "type": t, "pos": "0 0 0", "axis": a, "range": r}) for n, t, a, r in ROOT_JOINTS]
    if not any(s.get("name") == "right_palm" for s in R.iter("site")):  # SPIDER sources have it (as Wuji); Menagerie: add at the root
        head.append(ET.Element("site", {"name": "right_palm", "pos": "0 0 0", "size": "0.005", "type": "sphere", "group": "4"}))
    if not any(b.get("name") in CAM_BODIES for b in R.iter("body")):  # KITE's hand_cam mounts on the first of these bodies;
        head.append(ET.Element("body", {"name": "right_palm", "pos": "0 0 0"}))  # Wuji's is its root "right_palm": empty, massless
    for i, e in enumerate(head):
        R.insert(i, e)
    wb.append(R)
    for tag in ("actuator", "tendon", "equality", "sensor", "keyframe"):
        for e in top.findall(tag):
            top.remove(e)
    bodies = {b.get("name") for b in R.iter("body")} | {R.get("name")}
    for c in top.findall("contact"):
        for e in list(c):
            if e.tag != "exclude" or e.get("body1") not in bodies or e.get("body2") not in bodies:
                c.remove(e)
    for a in top.findall("asset"):
        for t in [t for t in a.findall("texture") if t.get("type") == "skybox"]:
            a.remove(t)
    joints = [j.get("name") for j in R.iter("joint") if j.get("name") and j.get("type", "hinge") in ("hinge", "slide")]
    act = ET.SubElement(top, "actuator")
    for j in joints:
        ET.SubElement(act, "position", {"name": f"{j}_position", "joint": j, "kp": "1", "inheritrange": "1"})
    # meshes / textures next to the new file
    comp = top.find("compiler")
    if comp is None:
        comp = ET.Element("compiler"); top.insert(0, comp)
    for attr, default in (("meshdir", ""), ("texturedir", "")):
        d = (src.parent / comp.get(attr, comp.get("assetdir", default))).resolve()
        if d.exists() and d != src.parent.resolve():
            shutil.copytree(d, out_dir / attr, dirs_exist_ok=True); comp.set(attr, f"{attr}/")
    comp.attrib.pop("assetdir", None)
    if comp.get("meshdir") is None:  # meshes relative to the source file: copy the whole source dir's mesh files
        for f in src.parent.rglob("*"):
            if f.is_file() and f.suffix.lower() in (".stl", ".obj", ".msh", ".png"):
                dst = out_dir / f.relative_to(src.parent); dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dst)
    out = out_dir / "right.xml"; tree.write(out)
    return out, [n for n, *_ in ROOT_JOINTS], [j for j in joints if j not in {n for n, *_ in ROOT_JOINTS}]


def main():
    kite, ext, spider, men = map(Path, sys.argv[1:5]); hands = sys.argv[5:] or HANDS
    sys.path.insert(0, str(kite))
    import mujoco
    wuji = torch.load(kite / WUJI_START, map_location="cpu", weights_only=False)
    wrist = [float(x) for x in np.asarray(wuji["q"])[:6]]
    wuji_cfg = (kite / "experiment/conf/rollout_gt_contacts/object_suite_wuji.yaml").read_text()
    reg_path = kite / "experiment/conf/nh_hands_registry.json"
    reg = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    manifest = {}
    for h in hands:
        key = f"nh_{h}_right"; ad = ext / f"{h}_adapter"; info = json.loads((ad / "adapter_info.json").read_text())
        src = (men / MENAGERIE[h][0] / MENAGERIE[h][1]) if h in MENAGERIE else (spider / h / "right.xml")
        if (ad / "source.xml").exists():  # LEAP (docs/leap_live_plan.md): the staged dataset hand.xml (stage_leap_nh.py)
            src = ad / "source.xml"
        sim_dir = kite / "assets/nh_sim" / h
        if sim_dir.exists():
            raise SystemExit(f"refusing: {sim_dir} exists")
        sim_dir.mkdir(parents=True)
        xml, root_j, hand_j = sim_mjcf(src, info["root"], sim_dir)
        m = mujoco.MjModel.from_xml_path(str(xml))  # must compile
        # robot model files (rule 4): the adapter URDF + meshes, our template at KITE's cache path
        rm_dir = kite / "assets/spider_robots" / f"nh_{h}"
        rm_dir.mkdir(parents=True)
        shutil.copy2(ad / f"{h}_right_extended.urdf", rm_dir / f"{h}_right_extended.urdf")
        shutil.copytree(ad / "meshes", rm_dir / "meshes")
        tpl_dst = rm_dir / f"{h}_surface_template_n4096.pt"  # our adapter template (the J1 bank's, as offline)
        shutil.copy2(ad / f"{h}_surface_template_n4096.pt", tpl_dst)
        leap_dir = rm_dir / "leap" if (ad / "leap").exists() else None  # LEAP: the training description for the J1 bank
        if leap_dir is not None:
            shutil.copytree(ad / "leap", leap_dir)
        urdf_j = [j.get("name") for j in ET.parse(ad / f"{h}_right_extended.urdf").getroot().findall("joint")
                  if j.get("type") != "fixed" and not j.get("name").startswith("virtual_joint")]
        if urdf_j != hand_j:
            raise SystemExit(f"{h}: MJCF hand joints {hand_j} != URDF joints {urdf_j}")
        # start pose (rule 2): Wuji's wrist pose, fingers at 0 clamped to the URDF limits
        lims = {j.get("name"): (float(j.find("limit").get("lower")), float(j.find("limit").get("upper")))
                for j in ET.parse(ad / f"{h}_right_extended.urdf").getroot().findall("joint") if j.find("limit") is not None}
        fingers = [min(max(0.0, lims[j][0]), lims[j][1]) for j in urdf_j]
        sp = kite / f"experiment/data/high_level_policy/nh_{h}_start_pose.pt"
        torch.save({"schema": "robot_model_start_pose_v1", "q": torch.tensor(wrist + fingers, dtype=torch.float32), "robot_name": key,
                    "resolved_robot_name": f"spider/nh_{h}/{h}_right_extended",
                    "joint_names": ["virtual_joint_x", "virtual_joint_y", "virtual_joint_z", "virtual_joint_roll", "virtual_joint_pitch",
                                    "virtual_joint_yaw", *urdf_j],
                    "meta": {"rule": "NH rule 2: Wuji's calibrated start wrist pose (wuji_start_pose_12.pt q[:6]); fingers 0 clamped to limits",
                             "q_layout": "robot_model floating q in robot.get_joint_orders() order", "euler_convention": "XYZ"}}, sp)
        # rollout config (rule 3): Wuji's file, hand swapped
        cfg = wuji_cfg.replace("embodiment: wujihand_right", f"embodiment: {key}").replace("target_embodiment: wujihand_right", f"target_embodiment: {key}")
        cfg = cfg.replace("pose_pt: ./experiment/data/high_level_policy/wuji_start_pose_12.pt", f"pose_pt: ./experiment/data/high_level_policy/nh_{h}_start_pose.pt")
        cfg = cfg.replace("wujihand_right", key).replace("rollout_gt_contacts_object_suite_wuji", f"rollout_gt_contacts_object_suite_nh_{h}")
        (kite / f"experiment/conf/rollout_gt_contacts/object_suite_nh_{h}.yaml").write_text(cfg)
        reg[key] = {"hand": h, "sim_xml": f"assets/nh_sim/{h}/right.xml", "root_body": info["root"], "root_joints": root_j, "hand_joints": hand_j,
                    "robot_model_name": f"spider/nh_{h}/{h}_right_extended", "start_pose": f"experiment/data/high_level_policy/nh_{h}_start_pose.pt",
                    "template": str(tpl_dst.relative_to(kite)), "trace_name": h, "couplings": info["couplings"], "source_mjcf": str(src.relative_to(src.parents[2])),
                    "n_actuators": int(m.nu), "n_geoms_group3": int((m.geom_group == 3).sum()),
                    **({"leap_hand_dir": str(leap_dir.relative_to(kite)), "leap_id": info["leap_id"]} if leap_dir is not None else {})}
        manifest[key] = {"sim_xml_sha256": sha(xml), "urdf_sha256": sha(rm_dir / f"{h}_right_extended.urdf"),
                         "template_sha256": sha(tpl_dst), "template_path": str(tpl_dst.relative_to(kite)),
                         "start_pose_sha256": sha(sp), "config_sha256": sha(kite / f"experiment/conf/rollout_gt_contacts/object_suite_nh_{h}.yaml")}
        print(h, "ok", {k: v for k, v in reg[key].items() if k in ("n_actuators", "n_geoms_group3")}, len(hand_j), "hand joints", flush=True)
    reg_path.write_text(json.dumps(reg, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
