"""Presentation images of the robot hands, light finger curl, palm towards the camera, fingers up. Offscreen (EGL), never
opens a window. Two styles:
    python scripts/render_hand_images.py [hand ...]          -> docs/figures/hands/hands_cutout/<hand>.png
        transparent background, one uniform gray material for all hands
    python scripts/render_hand_images.py --scene [hand ...]  -> docs/figures/hands/hands_scene/<hand>.png
        the hand's own colors in MuJoCo Menagerie's standard scene (gradient sky, checker floor, two lights, shadows)"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K = "third_party/KITE/assets/"
N = "outputs/nh2_sim/nh_inputs_dir/nh_inputs/"
# name: (model file, options). curl = fraction of each finger joint's range; az/el = 3/4 view around the palm-facing pose.
HANDS = {
    "leap": (K + "dro_urdf_robot/leaphand/leap_hand_right.urdf", {}),
    "barrett": (K + "dro_urdf_robot/barrett/model_extended_floating_actuated.xml", {"curl": 0.25, "spread": 0.5}),
    "allegro": (K + "ohra_urdf_robot/allegro/allegro_hand_right_extended_floating_actuated.xml", {}),
    "shadow": ("outputs/external_assets/mujoco_menagerie/shadow_hand/right_hand.xml", {"hide_bodies": ("rh_forearm",)}),
    "inspire": (N + "spider/inspire/right.xml", {"dist": 1.75}),
    "ability": (N + "spider/ability/right.xml", {}),
    "aero": (N + "menagerie/tetheria_aero_hand_open/right_hand.xml", {"hide_bodies": ("tetheria_mount",), "dist": 1.7}),
    "schunk": (N + "spider/schunk/right.xml", {}),
}
BASE_JOINT = ("virtual", "_pos_", "_rot_", "forearm_", "WRJ")
COLOR = np.array([0.72, 0.75, 0.79, 1.0])
RES, OUT_RES = 1600, 900


def finger_joints(m):
    return [j for j in range(m.njnt) if m.jnt_type[j] in (2, 3)
            and not any(t in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "") for t in BASE_JOINT)]


def set_pose(m, d, frac, spread=None):
    for j in finger_joints(m):
        lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-1.0, 1.0)
        a = m.jnt_qposadr[j]
        if lo < 0 < hi and abs(abs(lo) - abs(hi)) < 0.25 * (hi - lo):
            d.qpos[a] = 0.0                              # symmetric range: abduction, keep neutral
        else:
            d.qpos[a] = lo + frac * (hi - lo)
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if spread is not None and ("j11" in name or "j21" in name):   # Barrett finger spread
            d.qpos[a] = lo + spread * (hi - lo)
    mujoco.mj_forward(m, d)


def leaves(m):
    has_child = set(int(p) for p in m.body_parentid[1:])
    return [b for b in range(1, m.nbody) if b not in has_child]


def hand_frame(m, d, curl):
    """u: palm -> fingertips, n: palm normal (side the fingers curl to)."""
    tips = leaves(m)
    root = finger_root_body(m)
    set_pose(m, d, 0.0)
    p0 = d.xpos[tips].copy()
    palm = d.xpos[root].copy()
    set_pose(m, d, max(curl, 0.5))
    p1 = d.xpos[tips].copy()
    u = p0.mean(0) - palm
    u /= np.linalg.norm(u)
    n = (p1 - p0).mean(0)
    n -= n.dot(u) * u
    if np.linalg.norm(n) < 1e-6:                      # e.g. opposing fingers: use any normal
        n = np.cross(u, [0, 0, 1.0]) if abs(u[2]) < 0.9 else np.cross(u, [1.0, 0, 0])
    n /= np.linalg.norm(n)
    return u, n


def finger_root_body(m):
    """Parent body of the first finger joint (the palm)."""
    j = finger_joints(m)[0]
    b = m.jnt_bodyid[j]
    while m.body_parentid[b] != 0 and not any(m.jnt_bodyid[k] == m.body_parentid[b] for k in finger_joints(m)):
        nxt = m.body_parentid[b]
        if any(m.jnt_bodyid[k] == nxt and k not in finger_joints(m) for k in range(m.njnt)) or m.body_parentid[nxt] == 0:
            return nxt
        b = nxt
    return m.body_parentid[b]


def load(path, scene=False):
    """MJCF as is; a URDF with its visual meshes only (collision shapes stripped, mesh paths kept).
    scene=True adds MuJoCo Menagerie's standard scene (as in mujoco_menagerie/shadow_hand/scene_right.xml)."""
    if path.suffix != ".urdf":
        spec = mujoco.MjSpec.from_file(str(path))
    else:
        import re
        txt = re.sub(r"<collision>.*?</collision>", "", path.read_text(), flags=re.S)
        tag = f'<mujoco><compiler meshdir="{path.parent}" strippath="false" discardvisual="false"/></mujoco>'
        spec = mujoco.MjSpec.from_string(re.sub(r"(<robot[^>]*>)", r"\1" + tag, txt, count=1))
    if scene:
        for t in list(spec.textures):                  # the model's own skybox, if any, would win over ours
            if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                spec.delete(t)
        spec.visual.rgba.haze = [0.15, 0.25, 0.35, 1]
        spec.visual.quality.shadowsize = 8192
        spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=3072)
        spec.add_texture(name="groundplane", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         mark=mujoco.mjtMark.mjMARK_EDGE, rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3],
                         markrgb=[0.8, 0.8, 0.8], width=300, height=300)
        mat = spec.add_material(name="groundplane", texuniform=True, texrepeat=[10, 10], reflectance=0.2)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane"
        spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1])
        spec.worldbody.add_light(pos=[0.3, -0.6, 1.5], dir=[-0.15, 0.4, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
        spec.worldbody.add_geom(name="scene_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                                material="groundplane", contype=0, conaffinity=0)
    return spec.compile()


def lowest_z(m, d, geoms):
    z = []
    for g in geoms:
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            z.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min())
        else:
            z.append(d.geom_xpos[g, 2] - m.geom_rbound[g])
    return min(z)


def render(name, scene=False):
    f, o = HANDS[name]
    m = load(ROOT / f, scene)
    d = mujoco.MjData(m)
    curl = o.get("curl", 0.22)
    hidden = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in o.get("hide_bodies", ())}
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "scene_floor")
    for g in range(m.ngeom):                           # collision geoms (group 3) stay hidden
        if g == floor:
            continue
        if not scene:                                  # uniform matte look
            m.geom_matid[g] = -1
            m.geom_rgba[g] = COLOR
        if m.geom_bodyid[g] in hidden:
            m.geom_rgba[g, 3] = 0.0
    u, n = hand_frame(m, d, curl)
    if o.get("flip"):
        n = -n
    s = np.cross(u, n)
    R = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, 1]]) @ np.column_stack([s, n, u]).T
    for b in range(1, m.nbody):                        # rotate everything attached to the world
        if m.body_parentid[b] == 0:
            q = Rotation.from_matrix(R) * Rotation.from_quat(m.body_quat[b][[1, 2, 3, 0]])
            m.body_quat[b] = q.as_quat()[[3, 0, 1, 2]]
            m.body_pos[b] = R @ m.body_pos[b]
    set_pose(m, d, curl, o.get("spread"))

    m.vis.global_.offwidth = m.vis.global_.offheight = RES
    m.vis.quality.offsamples = 8
    vis = [g for g in range(m.ngeom) if g != floor and m.geom_group[g] < 3 and m.geom_rgba[g, 3] > 0]
    if scene:
        m.vis.headlight.ambient[:] = 0.3
        m.vis.headlight.diffuse[:] = 0.4
        m.vis.headlight.specular[:] = 0.0
        lift = 0.015 - lowest_z(m, d, vis)              # move the hand to just above the floor (z = 0)
        for b in range(1, m.nbody):
            if m.body_parentid[b] == 0:
                m.body_pos[b, 2] += lift
        mujoco.mj_forward(m, d)
    else:
        m.vis.headlight.ambient[:] = 0.42
        m.vis.headlight.diffuse[:] = 0.55
        m.vis.headlight.specular[:] = 0.15
    pts = d.geom_xpos[vis]
    size = float(np.max(pts.max(0) - pts.min(0)) + 0.05)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (pts.min(0) + pts.max(0)) / 2
    cam.distance = (o.get("dist", 1.45) if scene else 3.2) * size
    cam.azimuth, cam.elevation = o.get("az", 90 - 28), o.get("el", -9 if scene else -12)
    w, h = (RES, RES * 3 // 4) if scene else (RES, RES)
    r = mujoco.Renderer(m, h, w)  # noqa
    opt = mujoco.MjvOption()
    for k in range(6):
        opt.geomgroup[k] = k < 3
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    r.update_scene(d, cam, opt)
    if scene:
        out = ROOT / "docs" / "figures" / "hands" / "hands_scene" / f"{name}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(r.render()).resize((OUT_RES * 4 // 3, OUT_RES), Image.LANCZOS).save(out)
        print("wrote", out.relative_to(ROOT), flush=True)
        return
    rgb = r.render().copy()
    r.enable_segmentation_rendering()
    r.update_scene(d, cam, opt)
    seg = r.render()[..., 0]
    r.disable_segmentation_rendering()
    alpha = np.isin(seg, vis).astype(np.uint8) * 255
    ys, xs = np.nonzero(alpha)
    side = int(max(np.ptp(ys), np.ptp(xs)) * 1.08)
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    img = np.zeros((side, side, 4), np.uint8)
    y0, x0 = cy - side // 2, cx - side // 2
    sy0, sx0, sy1, sx1 = max(y0, 0), max(x0, 0), min(y0 + side, RES), min(x0 + side, RES)
    img[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, :3] = rgb[sy0:sy1, sx0:sx1]
    img[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, 3] = alpha[sy0:sy1, sx0:sx1]
    out = ROOT / "docs" / "figures" / "hands" / "hands_cutout" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img, "RGBA").resize((OUT_RES, OUT_RES), Image.LANCZOS).save(out)
    print("wrote", out.relative_to(ROOT), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    scene = "--scene" in args
    for h in [a for a in args if a != "--scene"] or HANDS:
        render(h, scene)
    os._exit(0)   # skip EGL teardown errors at interpreter exit
