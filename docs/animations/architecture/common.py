"""Shared colours, helpers and the schematic 2D hand used by every scene in hand_decoder.py.

The hands are schematic side views (a palm plus chains of links); they show topology (a root, joints in a kinematic
tree, surface points on the links), not real geometry.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from manim import (DOWN, LEFT, ORIGIN, RIGHT, UP, Circle, Dot, Line, Polygon, RoundedRectangle, Text, VGroup,
                   config, MathTex)

config.background_color = "#0F1117"

FONT = "Lato"

# colour code (kept identical across scenes)
C_CONTACT = "#FFD166"   # requested / predicted contacts
C_KITE = "#58C4DD"      # KITE: psi, z
C_ROOT = "#FC6255"      # GET root (wrist) token
C_JOINT = "#83C167"     # GET joint tokens
C_SURF = "#B189E0"      # GET surface-point tokens
C_BRIDGE = "#5CD0B3"    # contact-set predictor (ContactSetBridge)
C_LOSS = "#FF8C42"      # losses / gradients
C_OUT = "#F5F5F5"       # motion output
C_DIM = "#6B7080"       # secondary text / masked things
C_LINK = "#C9CED6"      # hand links
C_PALM = "#2A2F3A"


def T(s, size=28, color=C_OUT, **kw):
    return Text(s, font=FONT, font_size=size, color=color, **kw)


def M(s, size=36, color=C_OUT, **kw):
    return MathTex(s, font_size=size, color=color, **kw)


def caption(s, size=26):
    """Small interpretation / source caption at the bottom edge."""
    return T(s, size=size, color=C_DIM).to_edge(DOWN, buff=0.3)


def rot2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


@dataclass
class Finger:
    x: float                 # attachment along the palm top, in units of half palm width (-1..1); thumb: side
    angle: float             # base direction offset from "up", degrees
    links: list              # link lengths
    bend: float = 1.0        # curl direction (+1 toward +x)
    side: bool = False       # attached on the palm side (thumb)
    y: float = 1.0           # attachment height in units of palm height (for side fingers)


@dataclass
class HandSpec:
    name: str
    palm_w: float
    palm_h: float
    fingers: list = field(default_factory=list)

    @property
    def n_joints(self):
        return sum(len(f.links) for f in self.fingers)


def _f(x, a, links, bend=1.0, side=False, y=1.0):
    return Finger(x, a, links, bend, side, y)


ALLEGRO = HandSpec("Allegro", 1.0, 1.0, [_f(-0.65, 4, [.42, .38, .30, .22]), _f(0.0, 0, [.44, .40, .32, .22]),
                                         _f(0.65, -4, [.42, .38, .30, .22]),
                                         _f(1.0, -55, [.30, .34, .30, .22], bend=-1, side=True, y=0.35)])
BARRETT = HandSpec("Barrett", 1.1, 0.75, [_f(-0.65, 0, [.10, .55, .45]), _f(-0.15, 0, [.10, .55, .45]),
                                          _f(0.65, 0, [.55, .45], bend=-1)])
LEAP_A = HandSpec("LEAP", 1.05, 1.05, [_f(-0.65, 3, [.34, .44, .36, .26]), _f(0.0, 0, [.34, .46, .36, .26]),
                                       _f(0.65, -3, [.34, .44, .36, .26]),
                                       _f(1.0, -60, [.28, .36, .32, .24], bend=-1, side=True, y=0.3)])
LEAP_B = HandSpec("LEAP variant", 1.05, 1.05, [_f(-0.65, 5, [.30, .30, .24, .18]), _f(0.0, 0, [.36, .54, .42, .30]),
                                               _f(0.65, -5, [.30, .38, .30, .22]),
                                               _f(1.0, -60, [.22, .40, .34, .26], bend=-1, side=True, y=0.3)])
GEN_A = HandSpec("generated", 0.9, 0.8, [_f(-0.7, 15, [.5, .4]), _f(0.0, 0, [.35, .3, .25, .2, .15]),
                                         _f(0.7, -20, [.6, .5])])
GEN_B = HandSpec("generated", 1.2, 0.7, [_f(-0.8, 0, [.3, .3]), _f(-0.25, 0, [.45, .35, .3]),
                                         _f(0.3, 0, [.45, .35, .3]), _f(0.85, 0, [.3, .3])])
WUJI = HandSpec("Wuji", 1.05, 1.1, [_f(-0.75, 6, [.30, .36, .28, .22]), _f(-0.25, 2, [.32, .40, .30, .22]),
                                    _f(0.25, -2, [.32, .38, .28, .22]), _f(0.75, -6, [.28, .32, .24, .20]),
                                    _f(1.0, -60, [.30, .34, .28, .22], bend=-1, side=True, y=0.3)])
SHADOW = HandSpec("Shadow", 1.05, 1.15, [_f(-0.75, 6, [.12, .30, .36, .26, .20]), _f(-0.25, 2, [.12, .32, .38, .28, .20]),
                                         _f(0.25, -2, [.12, .32, .36, .26, .20]), _f(0.75, -6, [.12, .28, .32, .24, .18]),
                                         _f(1.0, -60, [.30, .34, .28, .20], bend=-1, side=True, y=0.3)])


class HandGeom:
    """Joint positions etc. of a schematic hand at a given base pose and uniform curl."""

    def __init__(self, spec: HandSpec, origin=ORIGIN, rot=0.0, curl=0.0, scale=1.0):
        self.spec = spec
        o = np.array(origin[:2], dtype=float)
        R = rot2(rot)
        W, H = spec.palm_w * scale, spec.palm_h * scale
        to3 = lambda p: np.array([p[0], p[1], 0.0])  # noqa: E731
        self.root = to3(o)
        self.palm = [to3(o + R @ np.array(p)) for p in [(-W / 2, 0), (W / 2, 0), (W / 2, H), (-W / 2, H)]]
        self.joints, self.parent, self.tips, self.fingers = [], [], [], []
        for f in spec.fingers:
            if f.side:
                p = np.array([np.sign(f.x) * W / 2, f.y * H])
            else:
                p = np.array([f.x * W / 2, f.y * H])
            a = math.pi / 2 + math.radians(f.angle)
            chain, par = [], -1  # -1 = root
            for k, L in enumerate(f.links):
                idx = len(self.joints)
                self.joints.append(to3(o + R @ p))
                self.parent.append(par)
                chain.append(idx)
                par = idx
                a -= f.bend * curl * (0.6 if k == 0 else 1.0)
                p = p + L * scale * np.array([math.cos(a), math.sin(a)])
            self.tips.append(to3(o + R @ p))
            self.fingers.append(chain)
        self.rot = rot

    def link_segments(self):
        segs = []
        for chain, tip in zip(self.fingers, self.tips):
            pts = [self.joints[i] for i in chain] + [tip]
            segs += list(zip(pts[:-1], pts[1:]))
        return segs

    def surface_points(self, per_link=1):
        """Points offset to the side of each link (schematic stand-ins for the surface tokens)."""
        out = []
        for a, b in self.link_segments():
            d = b - a
            n = np.array([-d[1], d[0], 0.0])
            n = n / (np.linalg.norm(n) + 1e-9)
            for t in np.linspace(0.3, 0.7, per_link) if per_link > 1 else [0.5]:
                out.append(a + t * d + 0.07 * n)
        W = np.linalg.norm(self.palm[1] - self.palm[0])
        for t in (0.3, 0.7):  # palm points
            out.append(self.palm[0] + t * (self.palm[1] - self.palm[0]) + 0.45 * (self.palm[3] - self.palm[0]))
        return out

    def spd(self):
        """Shortest-path distances over [root] + joints in the kinematic tree."""
        n = 1 + len(self.joints)
        adj = [[] for _ in range(n)]
        for j, p in enumerate(self.parent):
            a, b = j + 1, p + 1  # root = 0
            adj[a].append(b)
            adj[b].append(a)
        D = np.full((n, n), -1)
        for s in range(n):
            D[s, s] = 0
            q = deque([s])
            while q:
                u = q.popleft()
                for v in adj[u]:
                    if D[s, v] < 0:
                        D[s, v] = D[s, u] + 1
                        q.append(v)
        return D


def hand_mob(spec, origin=ORIGIN, rot=0.0, curl=0.0, scale=1.0, show_joints=True, show_root=True, show_surf=False,
             show_graph=False, link_color=C_LINK, joint_r=0.055, stroke=6, opacity=1.0, palm_fill=C_PALM,
             joint_color=C_JOINT, root_color=C_ROOT, surf_color=C_SURF):
    g = HandGeom(spec, origin, rot, curl, scale)
    palm = Polygon(*g.palm, color=link_color, fill_color=palm_fill, fill_opacity=0.9 * opacity, stroke_width=3,
                   stroke_opacity=opacity)
    links = VGroup(*[Line(a, b, color=link_color, stroke_width=stroke * scale, stroke_opacity=opacity)
                     for a, b in g.link_segments()])
    mob = VGroup(palm, links)
    mob.geom = g
    if show_graph:
        edges = VGroup()
        for j, p in enumerate(g.parent):
            a = g.root if p < 0 else g.joints[p]
            edges.add(Line(a, g.joints[j], color=joint_color, stroke_width=2.5, stroke_opacity=0.8))
        mob.add(edges)
        mob.edges = edges
    if show_surf:
        mob.surf = VGroup(*[Dot(p, radius=0.035 * scale + 0.01, color=surf_color) for p in g.surface_points()])
        mob.add(mob.surf)
    if show_joints:
        mob.jdots = VGroup(*[Dot(p, radius=joint_r * max(scale, 0.6), color=joint_color, fill_opacity=opacity)
                             for p in g.joints])
        mob.add(mob.jdots)
    if show_root:
        mob.rdot = Dot(g.root, radius=joint_r * 1.6 * max(scale, 0.6), color=root_color, fill_opacity=opacity)
        mob.add(mob.rdot)
    return mob


def blob(center=ORIGIN, r=1.0, color="#3B4252", seed=3):
    rng = np.random.default_rng(seed)
    n = 9
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rad = r * (1 + 0.12 * rng.standard_normal(n))
    pts = [np.array(center) + np.array([rr * math.cos(a), rr * math.sin(a), 0]) for a, rr in zip(ang, rad)]
    from manim import VMobject
    v = VMobject(color="#8A93A6", fill_color=color, fill_opacity=1.0, stroke_width=3)
    v.set_points_smoothly(pts + [pts[0]])
    return v


def token(color, w=0.32, h=0.42, label=None, fill=0.85):
    r = RoundedRectangle(corner_radius=0.06, width=w, height=h, color=color, fill_color=color, fill_opacity=fill,
                         stroke_width=1.5)
    if label:
        t = T(label, size=16, color="#111111").move_to(r)
        return VGroup(r, t)
    return VGroup(r)


def lock_icon(color=C_KITE, s=0.25):
    from manim import Arc
    body = RoundedRectangle(corner_radius=0.03, width=s, height=s * 0.8, color=color, fill_color=color,
                            fill_opacity=1, stroke_width=1)
    shackle = Arc(radius=s * 0.32, start_angle=0, angle=math.pi, color=color, stroke_width=4).next_to(body, UP, buff=0)
    return VGroup(body, shackle)


def zvec(n=8, color=C_KITE, w=0.22, seed=0):
    rng = np.random.default_rng(seed)
    cells = VGroup()
    for i in range(n):
        v = rng.uniform(0.25, 1.0)
        cells.add(RoundedRectangle(corner_radius=0.03, width=w, height=w, color=color, fill_color=color,
                                   fill_opacity=v, stroke_width=1))
    cells.arrange(DOWN, buff=0.04)
    return cells


def contact_glyph_light(p, n, length=0.32, color="#D99A00"):
    """Contact dot + normal arrow for light backgrounds."""
    from manim import Arrow
    p = np.array(p, dtype=float)
    n = np.array(n, dtype=float) / np.linalg.norm(n)
    return VGroup(Dot(p, radius=0.06, color=color),
                  Arrow(p, p + length * n, buff=0, color=color, stroke_width=4, max_tip_length_to_length_ratio=0.35))
