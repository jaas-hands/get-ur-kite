"""Method diagram (light theme, for the white slide deck): KITE's frozen intent encoder and our trained decoder (J1).

    manim -qh method_diagram.py MethodDiagram          # animation (~25 s)
    manim -qh -s method_diagram.py MethodDiagram       # last frame as a PNG for the slide

Left panel, KITE (released, frozen): requested contacts -> psi -> intent z.
Right panel, ours (trained, one set of weights for every robot):
    z -> contact-set predictor -> up to 6 contacts (position, normal, exists?) -> exact map into the start-wrist frame
      -> GET tokens [wrist | joints | surface points | contacts] built from the robot graph G (URDF) and start state s0
      -> graph transformer (attention biased by the kinematic tree) -> wrist move + one joint change per joint.
Facts follow src/getkite/decoder/joint_contact_get.py, spatial_bridge.py and get_scratch.py.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from manim import *  # noqa: F403

sys.path.insert(0, os.path.dirname(__file__))
from common import BARRETT, blob, contact_glyph_light, hand_mob, zvec  # noqa: F401  # noqa: E402
from motivation import (BG, CONTACT_C, GET_C, INK, KITE_C, MUTED, intent_front, rbox, small_hand,  # noqa: E402
                        txt)

BRIDGE_C = "#2A9D8F"
ROOT_C = "#D94A38"
JOINT_C = "#3E8E33"
SURF_C = "#8A63C9"


# red / blue theme: KITE (encoder, intent) in blue, our decoder in red
BLUE = "#1F5FA8"
BLUE_L = "#8DB3DF"
RED = "#C0392B"
RED_D = "#7E1F17"
RED_L = "#E9A29B"
HAND_KW = dict(link_color="#8C95A3", palm_fill="#E6EAEF", joint_color=RED, root_color=RED_D, surf_color=BLUE_L)


def tok(color, w=0.17, h=0.36, fill=0.85):
    return RoundedRectangle(corner_radius=0.04, width=w, height=h, color=color, fill_color=color, fill_opacity=fill,
                            stroke_width=1)


def region(x0, x1, y0, y1, color, label, sub):
    r = RoundedRectangle(corner_radius=0.25, width=x1 - x0, height=y1 - y0, color=color, fill_color=color,
                         fill_opacity=0.05, stroke_width=2.5).move_to(np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0]))
    t = txt(label, 26, color).next_to(r.get_corner(UL), DR, buff=0.18)
    s = txt(sub, 19, MUTED).next_to(t, RIGHT, buff=0.25).align_to(t, DOWN)
    return VGroup(r, t, s)


def arrow(a, b, color=MUTED, w=3):
    return Arrow(a, b, buff=0.08, color=color, stroke_width=w, max_tip_length_to_length_ratio=0.18)


def trapezoid(x0, x1, h0, h1, color, y=0.0, fill=0.10, dashed=False):
    """Left edge at x0 with height h0, right edge at x1 with height h1."""
    t = Polygon(np.array([x0, y + h0 / 2, 0]), np.array([x1, y + h1 / 2, 0]), np.array([x1, y - h1 / 2, 0]),
                np.array([x0, y - h0 / 2, 0]), color=color, fill_color=color, fill_opacity=fill, stroke_width=3)
    return t


def hand_r(spec, pos, scale=0.42):
    return hand_mob(spec, pos, 0.0, 0.15, scale=scale, joint_r=0.05, **HAND_KW)


class MethodDiagram(Scene):
    """Encoder (KITE, frozen) -> intent z <- task policy -> our decoder -> wrist + joints for any hand."""

    def construct(self):
        self.camera.background_color = BG
        Y = -0.1

        # ------------------------------------------------------------------ 1. encode (KITE, frozen)
        oc = np.array([-6.2, Y, 0])
        obj = blob(oc, 0.42, color="#D8DEE6", seed=3).set_stroke("#8A93A6", 2)
        cs = VGroup(*[contact_glyph_light(oc + 0.42 * d, d, length=0.28, color=RED) for d in
                      (np.array([-0.8, 0.6, 0]), np.array([0.8, 0.6, 0]), np.array([0.0, -1.0, 0]),
                       np.array([0.9, -0.45, 0]))])
        cl = txt("demo contacts", 20, RED).next_to(obj, DOWN, buff=0.45)
        enc = trapezoid(-5.2, -3.3, 2.4, 0.9, BLUE, Y)
        encl = MathTex(r"\psi", font_size=64, color=BLUE).move_to(enc).shift(LEFT * 0.15)
        enct = txt("Encoder", 26, BLUE).next_to(enc, DOWN, buff=0.3)
        encs = txt("KITE, frozen", 18, MUTED).next_to(enct, DOWN, buff=0.06)
        a0 = arrow(np.array([-5.65, Y, 0]), enc.get_left() + RIGHT * 0.05, MUTED)
        self.play(FadeIn(obj), LaggedStart(*[GrowFromCenter(c) for c in cs], lag_ratio=0.1), FadeIn(cl), run_time=1.0)
        self.play(GrowArrow(a0), DrawBorderThenFill(enc), Write(encl), FadeIn(enct), FadeIn(encs), run_time=1.2)

        # ------------------------------------------------------------------ 2. the intent: oracle (ours) or task policy
        z = zvec(6, color=BLUE, w=0.17).move_to(np.array([-2.3, Y, 0]))
        zl = txt("intent z", 22, BLUE).next_to(z, DOWN, buff=0.3)
        a1 = arrow(enc.get_right(), z.get_left(), BLUE)
        orc = txt("oracle", 17, BLUE).next_to(a1, DOWN, buff=0.08).shift(RIGHT * 0.05)
        self.play(GrowArrow(a1), LaggedStart(*[FadeIn(c, scale=0.5) for c in z], lag_ratio=0.06), FadeIn(zl),
                  FadeIn(orc), run_time=1.1)
        pol = rbox("task policy", MUTED, 1.95, 0.6, 20, dashed=True, fill=0.0).move_to(np.array([-2.3, Y + 2.25, 0]))
        poln = txt("not released", 15, MUTED).next_to(pol, UP, buff=0.08)
        pa = DashedLine(pol.get_bottom(), z.get_top() + UP * 0.05, color=MUTED, stroke_width=2.5, dash_length=0.08)
        pal = txt("z every step", 15, MUTED).next_to(pa, RIGHT, buff=0.1)
        # observation for a real task (KITE's Objects Placing): scene point cloud of the object and the bin
        rng = np.random.default_rng(4)
        oc2 = np.array([-6.05, Y + 2.15, 0])
        ang = rng.uniform(0, 2 * np.pi, 46)
        rad = 0.26 * np.sqrt(rng.uniform(0, 1, 46))
        cloud = VGroup(*[Dot(oc2 + np.array([r * np.cos(a), 0.8 * r * np.sin(a), 0]), radius=0.025, color="#6B7A8F")
                         for a, r in zip(ang, rad)])
        bx = np.array([-5.0, Y + 2.05, 0])
        binx = VGroup(*[Dot(bx + np.array([x, y, 0]), radius=0.022, color="#9AA4B1") for x, y in
                        [(-0.42 + 0.07 * k, -0.3) for k in range(13)] + [(-0.42, -0.3 + 0.07 * k) for k in range(1, 8)]
                        + [(0.42, -0.3 + 0.07 * k) for k in range(1, 8)]])
        obs = VGroup(cloud, binx).scale(1.3)
        obl = txt("observation: scene point cloud", 16, MUTED).next_to(obs, DOWN, buff=0.15)
        task = txt("task: put the object in the bin", 16, MUTED).next_to(obs, UP, buff=0.12)
        oa = Arrow(obs.get_right() + RIGHT * 0.05, pol.get_left(), buff=0.08, color=MUTED, stroke_width=2.5,
                   max_tip_length_to_length_ratio=0.2)
        self.play(FadeIn(obs, lag_ratio=0.02), FadeIn(task), FadeIn(obl), run_time=1.0)
        self.play(GrowArrow(oa), FadeIn(pol), FadeIn(poln), run_time=0.8)
        self.play(Create(pa), FadeIn(pal), run_time=0.8)

        # ------------------------------------------------------------------ 3. decode (ours)
        dec = trapezoid(-1.45, 3.75, 1.4, 3.3, RED, Y)
        dect = txt("Our decoder", 26, RED).move_to(np.array([1.15, Y + 2.05, 0]))
        decs = txt("GET-Zero-style, one model for any robot", 18, MUTED).next_to(dect, DOWN, buff=0.06)
        a2 = arrow(z.get_right(), dec.get_left() + RIGHT * 0.02, BLUE)
        self.play(GrowArrow(a2), DrawBorderThenFill(dec), FadeIn(dect), FadeIn(decs), run_time=1.2)
        # inside: explicit contact set -> graph tokens
        cc = np.array([-0.55, Y, 0])
        ring = DashedVMobject(Circle(radius=0.36, color="#B8C0CA", stroke_width=2).move_to(cc), num_dashes=20)
        slots = VGroup(*[contact_glyph_light(cc + 0.36 * d, d, length=0.2, color=RED) for d in
                         [np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0]) for a in (150, 40, -30, -140)]])
        n_c, n_j, n_s = 4, 7, 5
        row = VGroup(*[tok(RED_L, 0.13, 0.34) for _ in range(n_c)], tok(RED_D, 0.13, 0.34),
                     *[tok(RED, 0.13, 0.34) for _ in range(n_j)],
                     *[tok(BLUE_L, 0.1, 0.34) for _ in range(n_s)]).arrange(RIGHT, buff=0.04)
        row.move_to(np.array([1.95, Y + 0.35, 0]))
        gt = txt("graph transformer", 19, RED).next_to(row, DOWN, buff=0.22)
        ia = arrow(ring.get_right() + RIGHT * 0.05, row.get_left(), RED, w=2.5)
        rl = txt("contact set", 15, RED).next_to(ring, DOWN, buff=0.2)
        self.play(Create(ring), LaggedStart(*[GrowFromCenter(g) for g in slots], lag_ratio=0.1), FadeIn(rl), run_time=0.9)
        self.play(GrowArrow(ia), LaggedStart(*[FadeIn(t, shift=DOWN * 0.08) for t in row], lag_ratio=0.03),
                  FadeIn(gt), run_time=1.2)
        gh = hand_mob(BARRETT, np.array([1.95, Y - 2.45, 0]), 0, 0.05, scale=0.36, show_graph=True, show_surf=True,
                      joint_r=0.04, **HAND_KW)
        gl = txt("robot URDF", 18, RED).next_to(gh, RIGHT, buff=0.15)
        ua = Arrow(np.array([1.95, gh.get_top()[1] + 0.05, 0]), np.array([1.95, Y - 1.05, 0]), buff=0.02, color=RED,
                   stroke_width=3, max_tip_length_to_length_ratio=0.3)
        self.play(FadeIn(gh), FadeIn(gl), GrowArrow(ua), run_time=0.9)
        trn = VGroup(txt("trained once, jointly, on", 16, INK),
                     txt("multiple hand families + synthetic hands", 16, MUTED),
                     txt("loss = motion + contact set", 16, MUTED)).arrange(DOWN, aligned_edge=LEFT, buff=0.06)
        trn.next_to(gh, LEFT, buff=0.45).align_to(gh, DOWN)
        self.play(FadeIn(trn, shift=UP * 0.1), run_time=0.8)

        # ------------------------------------------------------------------ outputs: wrist + joints for any hand
        from common import ALLEGRO, WUJI
        hands = VGroup(hand_r(ALLEGRO, np.array([5.0, Y + 0.95, 0]), 0.36),
                       hand_r(BARRETT, np.array([5.0, Y - 0.45, 0]), 0.36),
                       hand_r(WUJI, np.array([5.0, Y - 1.85, 0]), 0.36))
        outs = VGroup(*[Arrow(np.array([3.8, Y + dy * 0.55, 0]), h.get_left() + UP * 0.25, buff=0.08, color=RED,
                              stroke_width=2.5, max_tip_length_to_length_ratio=0.2)
                        for dy, h in zip((1, 0, -1), hands)])
        ol = txt("wrist + joints", 20, INK).next_to(hands, DOWN, buff=0.25)
        self.play(LaggedStart(*[GrowArrow(a) for a in outs], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(h) for h in hands], lag_ratio=0.15), FadeIn(ol), run_time=1.3)
        self.wait(3.0)
