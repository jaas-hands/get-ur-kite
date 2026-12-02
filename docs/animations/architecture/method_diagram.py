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
from common import BARRETT, contact_glyph_light, hand_mob, zvec  # noqa: E402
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
    s = txt(sub, 17, MUTED).next_to(t, RIGHT, buff=0.25).align_to(t, DOWN)
    return VGroup(r, t, s)


def arrow(a, b, color=MUTED, w=3):
    return Arrow(a, b, buff=0.08, color=color, stroke_width=w, max_tip_length_to_length_ratio=0.18)


class MethodDiagram(Scene):
    def construct(self):
        self.camera.background_color = BG
        Y = 0.35  # main row

        # ------------------------------------------------------------------ KITE (frozen)
        rk = region(-6.95, -3.35, -2.25, 2.35, KITE_C, "KITE", "released, frozen")
        self.play(FadeIn(rk[0]), Write(rk[1]), FadeIn(rk[2]), run_time=1.0)
        front, z = intent_front(-6.2, Y)
        self.play(FadeIn(front, lag_ratio=0.15), run_time=1.5)
        cl = txt("requested\ncontacts", 16, CONTACT_C).next_to(front[0], DOWN, buff=0.45)
        zl = txt("intent z\n(no robot info)", 16, KITE_C).next_to(z, DOWN, buff=0.25)
        zl.align_to(rk[0], RIGHT).shift(LEFT * 0.2)
        self.play(FadeIn(cl), FadeIn(zl))
        self.wait(0.3)

        # ------------------------------------------------------------------ ours (trained)
        ro = region(-3.15, 6.95, -2.25, 2.35, GET_C, "Our decoder", "trained once, one set of weights for every robot")
        self.play(FadeIn(ro[0]), Write(ro[1]), FadeIn(ro[2]), run_time=1.0)

        # 1. contact-set predictor
        pred = rbox("contact-set\npredictor", BRIDGE_C, 1.55, 0.95, 18).move_to(np.array([-2.15, Y, 0]))
        a1 = arrow(z.get_right(), pred.get_left(), KITE_C)
        self.play(GrowArrow(a1), FadeIn(pred, shift=RIGHT * 0.2))
        cc = np.array([-0.35, Y, 0])
        ring = DashedVMobject(Circle(radius=0.5, color="#B8C0CA", stroke_width=2).move_to(cc), num_dashes=24)
        slots = VGroup()
        for k, a in enumerate((150, 40, -30, -140, 95, -90)):
            d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
            g = contact_glyph_light(cc + 0.5 * d, d, length=0.26)
            if k >= 4:
                g.set_opacity(0.18)
            slots.add(g)
        a2 = arrow(pred.get_right(), ring.get_left() + LEFT * 0.05, BRIDGE_C)
        sl = txt("≤ 6 contacts:\nposition, normal, exists?", 15, BRIDGE_C).next_to(ring, UP, buff=0.3)
        self.play(GrowArrow(a2), Create(ring), LaggedStart(*[GrowFromCenter(s) for s in slots], lag_ratio=0.1),
                  FadeIn(sl), run_time=1.4)

        # 2. GET tokens and transformer
        n_j, n_s, n_c = 8, 7, 4
        row = VGroup(*[tok(CONTACT_C) for _ in range(n_c)], tok(ROOT_C), *[tok(JOINT_C) for _ in range(n_j)],
                     *[tok(SURF_C, w=0.12) for _ in range(n_s)]).arrange(RIGHT, buff=0.045)
        row.move_to(np.array([2.95, Y + 0.85, 0]))
        tf = rbox("graph transformer\nattention follows the kinematic tree", GET_C, row.width + 0.35, 0.95, 17)
        tf.next_to(row, DOWN, buff=0.22)
        a3 = arrow(ring.get_right() + RIGHT * 0.05, row[:n_c].get_left(), CONTACT_C)
        fr = MathTex(r"x\mapsto R_0^\top(x-t_0)", font_size=22, color=CONTACT_C).next_to(ring, DOWN, buff=0.3)
        frl = txt("exact map into the\nstart-wrist frame", 14, CONTACT_C).next_to(fr, DOWN, buff=0.08)
        self.play(LaggedStart(*[FadeIn(t, shift=DOWN * 0.1) for t in row], lag_ratio=0.03), run_time=1.2)
        self.play(GrowArrow(a3), FadeIn(fr), FadeIn(frl), run_time=1.0)

        # robot graph + start state feed the wrist / joint / surface tokens
        gh = hand_mob(BARRETT, np.array([1.75, -2.05, 0]), 0, 0.05, scale=0.5, show_graph=True, show_surf=True,
                      link_color="#9AA4B1", joint_r=0.05, palm_fill="#E6EAEF")
        gl = txt("robot graph G (URDF)\n+ start state s₀", 15, GET_C).next_to(gh, RIGHT, buff=0.25)
        a4 = Arrow(gl.get_top(), np.array([gl.get_top()[0], tf.get_bottom()[1], 0]), buff=0.06, color=GET_C,
                   stroke_width=3, max_tip_length_to_length_ratio=0.12)
        legend = VGroup(*[VGroup(tok(c, 0.13, 0.22), txt(s, 14, c)).arrange(RIGHT, buff=0.08)
                          for c, s in ((CONTACT_C, "contacts"), (ROOT_C, "wrist"), (JOINT_C, "joints"), (SURF_C, "surface"))])
        legend.arrange(RIGHT, buff=0.25).next_to(row, UP, buff=0.18)
        self.play(FadeIn(gh), FadeIn(gl), GrowArrow(a4), FadeIn(legend), run_time=1.3)
        self.play(FadeIn(tf, shift=UP * 0.15))
        # attention pulses along the hand tree
        self.play(LaggedStart(*[ShowPassingFlash(e.copy().set_stroke(GET_C, width=6), time_width=0.6) for e in gh.edges],
                              lag_ratio=0.1), run_time=1.2)

        # 3. outputs
        hx = 6.0
        out_h = small_hand(BARRETT, np.array([hx, -0.25, 0]), scale=0.5)
        a5 = arrow(tf.get_right(), out_h.get_left() + UP * 0.35, GET_C)
        ol = txt("wrist move\n+ joint angles", 16, INK).next_to(out_h, UP, buff=0.2)
        self.play(GrowArrow(a5), FadeIn(out_h), FadeIn(ol))
        same = txt("no robot IDs:\na new or damaged hand\nonly needs its URDF", 16, GET_C).next_to(out_h, DOWN, buff=0.3)
        same.align_to(ro[0], RIGHT).shift(LEFT * 0.25)
        self.play(FadeIn(same))
        self.wait(3.0)
