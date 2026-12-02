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
from common import BARRETT, blob, contact_glyph_light, hand_mob, zvec  # noqa: E402
from motivation import (BG, CONTACT_C, GET_C, INK, KITE_C, MUTED, intent_front, rbox, small_hand,  # noqa: E402
                        txt)

BRIDGE_C = "#2A9D8F"
ROOT_C = "#D94A38"
JOINT_C = "#3E8E33"
SURF_C = "#8A63C9"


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


class MethodDiagram(Scene):
    def construct(self):
        self.camera.background_color = BG
        Y = 0.0
        # ------------------------------------------------------------------ KITE: where the intent comes from
        rk = region(-6.95, -2.75, -2.45, 1.9, KITE_C, "KITE", "frozen")
        self.play(FadeIn(rk[0]), Write(rk[1]), FadeIn(rk[2]), run_time=0.8)
        z = zvec(6, color=KITE_C, w=0.15).move_to(np.array([-3.3, Y, 0]))
        zl = txt("intent z", 22, KITE_C).next_to(z, DOWN, buff=0.25)

        # deployment route: a task policy predicts z (no trained policy in KITE's release)
        pol = rbox("task policy", MUTED, 2.0, 0.62, 21, dashed=True, fill=0.0).move_to(np.array([-5.45, 0.85, 0]))
        poln = txt("not released", 16, MUTED).next_to(pol, DOWN, buff=0.08)
        pa = DashedLine(pol.get_right(), z.get_left() + UP * 0.15, color=MUTED, stroke_width=2.5, dash_length=0.08)

        # what we use: the oracle intent, psi applied to the contacts of KITE's recorded demonstrations
        oy = -0.75
        obj = blob(np.array([-6.25, oy, 0]), 0.32, color="#D8DEE6", seed=3).set_stroke("#8A93A6", 2)
        cs = VGroup(*[contact_glyph_light(np.array([-6.25, oy, 0]) + 0.32 * d, d, length=0.24) for d in
                      (np.array([-0.8, 0.6, 0]), np.array([0.8, 0.6, 0]), np.array([0.0, -1.0, 0]))])
        psi = rbox("ψ", KITE_C, 0.62, 0.62, 26).move_to(np.array([-5.0, oy, 0]))
        oa1 = arrow(np.array([-5.85, oy, 0]), psi.get_left(), MUTED)
        oa2 = arrow(psi.get_right(), z.get_left() + DOWN * 0.05, KITE_C)
        orl = txt("oracle intent: ψ of demo contacts", 16, KITE_C).next_to(VGroup(obj, psi), DOWN, buff=0.28)
        orl.align_to(obj, LEFT).shift(LEFT * 0.15)

        self.play(FadeIn(pol), FadeIn(poln), run_time=0.8)
        self.play(FadeIn(z), FadeIn(zl), Create(pa), run_time=0.8)
        self.play(FadeIn(obj), LaggedStart(*[GrowFromCenter(c) for c in cs], lag_ratio=0.1), GrowArrow(oa1),
                  FadeIn(psi), GrowArrow(oa2), run_time=1.2)
        self.play(FadeIn(orl))

        # ------------------------------------------------------------------ ours (trained once)
        ro = region(-2.55, 6.95, -2.45, 1.9, GET_C, "Our decoder", "one model for every robot")
        self.play(FadeIn(ro[0]), Write(ro[1]), FadeIn(ro[2]), run_time=0.8)

        # predicted contact set
        cc = np.array([-1.45, Y, 0])
        ring = DashedVMobject(Circle(radius=0.5, color="#B8C0CA", stroke_width=2).move_to(cc), num_dashes=24)
        slots = VGroup(*[contact_glyph_light(cc + 0.5 * d, d, length=0.26) for d in
                         [np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0]) for a in (150, 40, -30, -140)]])
        a1 = arrow(z.get_right(), ring.get_left() + LEFT * 0.12, KITE_C)
        sl = txt("contact set", 22, BRIDGE_C).next_to(ring, DOWN, buff=0.4)
        self.play(GrowArrow(a1), Create(ring), LaggedStart(*[GrowFromCenter(g) for g in slots], lag_ratio=0.1),
                  FadeIn(sl), run_time=1.3)

        # GET: tokens + graph transformer in one block
        n_c, n_j, n_s = 4, 8, 6
        row = VGroup(*[tok(CONTACT_C) for _ in range(n_c)], tok(ROOT_C), *[tok(JOINT_C) for _ in range(n_j)],
                     *[tok(SURF_C, w=0.12) for _ in range(n_s)]).arrange(RIGHT, buff=0.05)
        blk = RoundedRectangle(corner_radius=0.18, width=row.width + 0.6, height=1.55, color=GET_C, fill_color=GET_C,
                               fill_opacity=0.08, stroke_width=3).move_to(np.array([2.5, Y, 0]))
        row.move_to(blk.get_center() + UP * 0.3)
        bl = txt("graph transformer", 22, GET_C).move_to(blk.get_center() + DOWN * 0.38)
        a2 = arrow(ring.get_right() + RIGHT * 0.12, blk.get_left(), CONTACT_C)
        wf = txt("wrist frame", 15, MUTED).next_to(a2, UP, buff=0.08).shift(LEFT * 0.12)
        self.play(GrowArrow(a2), FadeIn(wf), Create(blk), run_time=0.9)
        self.play(LaggedStart(*[FadeIn(t, shift=DOWN * 0.1) for t in row], lag_ratio=0.03), FadeIn(bl), run_time=1.2)

        # the robot's URDF feeds the hand tokens
        gh = hand_mob(BARRETT, np.array([2.35, -1.75, 0]), 0, 0.05, scale=0.42, show_graph=True, show_surf=True,
                      link_color="#9AA4B1", joint_r=0.045, palm_fill="#E6EAEF")
        gh.next_to(blk, DOWN, buff=0.55).shift(LEFT * 0.9)
        gl = txt("robot URDF", 20, GET_C).next_to(gh, RIGHT, buff=0.2)
        a3 = Arrow(gl.get_top() + UP * 0.02, np.array([gl.get_top()[0], blk.get_bottom()[1], 0]), buff=0.05,
                   color=GET_C, stroke_width=3, max_tip_length_to_length_ratio=0.25)
        self.play(FadeIn(gh), FadeIn(gl), GrowArrow(a3), run_time=1.0)
        self.play(LaggedStart(*[ShowPassingFlash(e.copy().set_stroke(GET_C, width=6), time_width=0.6) for e in gh.edges],
                              lag_ratio=0.1), run_time=1.0)

        # output
        out_h = small_hand(BARRETT, np.array([5.9, -0.45, 0]), scale=0.55)
        a4 = arrow(blk.get_right(), out_h.get_left() + UP * 0.45, GET_C)
        ol = txt("wrist + joints", 22, INK).next_to(out_h, DOWN, buff=0.3)
        self.play(GrowArrow(a4), FadeIn(out_h), FadeIn(ol))
        self.wait(3.0)
