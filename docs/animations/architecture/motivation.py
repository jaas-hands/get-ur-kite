"""Motivation diagram (light theme, for the white slide deck): KITE's per-robot decoders vs our single graph decoder.

    manim -qh motivation.py Motivation          # animation (~20 s)
    manim -qh -s motivation.py Motivation       # last frame as a PNG for the slide
"""
from __future__ import annotations

import os
import sys

import numpy as np
from manim import *  # noqa: F403

sys.path.insert(0, os.path.dirname(__file__))
from common import ALLEGRO, BARRETT, WUJI, HandSpec, blob, contact_glyph_light, hand_mob, zvec  # noqa: E402

BG = "#FFFFFF"
INK = "#2E3440"
MUTED = "#7A8594"
KITE_C = "#1A86AD"
GET_C = "#3E8E33"
BAD = "#D94A38"
CONTACT_C = "#D99A00"
FONT = "Lato"

LESIONED = HandSpec("lesioned", ALLEGRO.palm_w, ALLEGRO.palm_h, [f for i, f in enumerate(ALLEGRO.fingers) if i != 0])


def txt(s, size=24, color=INK, **kw):
    return Text(s, font=FONT, font_size=size, color=color, **kw)


def rbox(label, color, w, h, size=22, dashed=False, fill=0.08):
    r = RoundedRectangle(corner_radius=0.14, width=w, height=h, color=color, fill_color=color, fill_opacity=fill,
                         stroke_width=3)
    if dashed:
        r = DashedVMobject(r, num_dashes=40)
    t = txt(label, size, color).move_to(r)
    return VGroup(r, t)


def small_hand(spec, pos, scale=0.42):
    return hand_mob(spec, pos, 0.0, 0.15, scale=scale, link_color="#5B6573", joint_r=0.05, palm_fill="#E6EAEF")


def check(pos, color=GET_C, s=0.16):
    return VMobject(color=color, stroke_width=6).set_points_as_corners(
        [pos + np.array([-s, 0, 0]), pos + np.array([-s * 0.3, -s * 0.8, 0]), pos + np.array([s * 1.2, s * 0.9, 0])])


def cross(pos, color=BAD, s=0.15):
    return VGroup(Line(pos + np.array([-s, s, 0]), pos + np.array([s, -s, 0]), color=color, stroke_width=6),
                  Line(pos + np.array([-s, -s, 0]), pos + np.array([s, s, 0]), color=color, stroke_width=6))


def intent_front(x0, y):
    """contacts -> psi -> z, starting at x0. Returns (group, z)."""
    obj = blob(np.array([x0, y, 0]), 0.38, color="#D8DEE6", seed=3).set_stroke("#8A93A6", 2)
    cs = VGroup(*[contact_glyph_light(np.array([x0, y, 0]) + 0.38 * d, d) for d in
                  (np.array([-0.8, 0.6, 0]), np.array([0.8, 0.6, 0]), np.array([0.0, -1.0, 0]))])
    psi = rbox("ψ", KITE_C, 0.75, 0.75, 30).move_to(np.array([x0 + 1.3, y, 0]))
    z = zvec(6, color=KITE_C, w=0.15).move_to(np.array([x0 + 2.25, y, 0]))
    zl = MathTex("z", font_size=34, color=KITE_C).next_to(z, UP, buff=0.1)
    a1 = Arrow(np.array([x0 + 0.5, y, 0]), psi.get_left(), buff=0.05, color=MUTED, stroke_width=3,
               max_tip_length_to_length_ratio=0.25)
    a2 = Arrow(psi.get_right(), z.get_left(), buff=0.05, color=MUTED, stroke_width=3, max_tip_length_to_length_ratio=0.25)
    return VGroup(obj, cs, a1, psi, a2, z, zl), z


class Motivation(Scene):
    def construct(self):
        self.camera.background_color = BG
        div = DashedLine(UP * 3.3, DOWN * 3.6, color="#D0D5DC", stroke_width=2)
        tl = txt("KITE: one decoder per robot", 30, KITE_C).move_to(np.array([-3.55, 3.35, 0]))
        tr = txt("Ours: one decoder for any robot", 30, GET_C).move_to(np.array([3.55, 3.35, 0]))

        # ------------------------------------------------------------------ KITE
        self.play(Write(tl), Create(div), run_time=1.2)
        y_mid = 0.5
        front, z = intent_front(-6.35, y_mid)
        self.play(FadeIn(front, lag_ratio=0.15), run_time=1.5)
        rows = [(ALLEGRO, "Allegro decoder", 2.0), (BARRETT, "Barrett decoder", 0.5), (WUJI, "Wuji decoder", -1.0)]
        decs, hands, arrs = VGroup(), VGroup(), VGroup()
        for spec, name, y in rows:
            d = rbox(name, KITE_C, 2.15, 0.62, 19).move_to(np.array([-2.55, y, 0]))
            h = small_hand(spec, np.array([-0.85, y - 0.35, 0]))
            decs.add(d); hands.add(h)
            arrs.add(Arrow(z.get_right(), d.get_left(), buff=0.08, color=MUTED, stroke_width=2.5,
                           max_tip_length_to_length_ratio=0.12))
            arrs.add(Arrow(d.get_right(), h.get_left() + UP * 0.2, buff=0.05, color=MUTED, stroke_width=2.5,
                           max_tip_length_to_length_ratio=0.25))
        self.play(LaggedStart(*[GrowArrow(a) for a in arrs[0::2]], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(d, shift=RIGHT * 0.2) for d in decs], lag_ratio=0.15), run_time=1.4)
        self.play(LaggedStart(*[GrowArrow(a) for a in arrs[1::2]], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(h) for h in hands], lag_ratio=0.15), run_time=1.2)
        each = txt("each trained for its own robot", 18, MUTED).next_to(decs, UP, buff=0.3)
        self.play(FadeIn(each))

        # a new or damaged hand
        yb = -2.5
        dq = rbox("?", BAD, 2.15, 0.62, 26, dashed=True).move_to(np.array([-2.55, yb, 0]))
        hq = small_hand(LESIONED, np.array([-0.85, yb - 0.35, 0]))
        aq = DashedLine(z.get_right(), dq.get_left(), color=BAD, stroke_width=2.5, dash_length=0.08)
        self.play(FadeIn(hq, shift=LEFT * 0.3))
        self.play(Create(aq), FadeIn(dq))
        xq = cross(dq.get_right() + LEFT * 0.4)
        lq = txt("new or damaged hand:\nno decoder until you train one", 18, BAD).next_to(dq, DOWN, buff=0.15)
        lq.align_to(dq, LEFT).shift(LEFT * 1.2)
        self.play(Create(xq), FadeIn(lq))
        self.wait(1.0)

        # ------------------------------------------------------------------ Ours
        self.play(Write(tr), run_time=1.0)
        front2, z2 = intent_front(0.45, y_mid)
        self.play(FadeIn(front2, lag_ratio=0.15), run_time=1.2)
        lock = txt("frozen", 16, KITE_C).next_to(front2[3], DOWN, buff=0.1)
        self.play(FadeIn(lock))
        g = rbox("one graph\ndecoder\n(GET)", GET_C, 1.75, 4.1, 22).move_to(np.array([4.05, -0.25, 0]))
        a3 = Arrow(z2.get_right(), g.get_left() + UP * 0.75, buff=0.08, color=MUTED, stroke_width=3,
                   max_tip_length_to_length_ratio=0.15)
        self.play(GrowArrow(a3), FadeIn(g, shift=RIGHT * 0.2), run_time=1.0)

        # the robot's graph as an extra input
        gh = hand_mob(BARRETT, np.array([2.0, -2.55, 0]), 0, 0.05, scale=0.5, show_graph=True, show_joints=True,
                      link_color="#9AA4B1", joint_r=0.05, palm_fill="#E6EAEF")
        gl = txt("robot graph G (from its URDF)", 18, GET_C).next_to(gh, DOWN, buff=0.15)
        a4 = Arrow(gh.get_right() + RIGHT * 0.1, g.get_left() + DOWN * 1.5, buff=0.08, color=GET_C, stroke_width=3,
                   max_tip_length_to_length_ratio=0.15)
        self.play(FadeIn(gh), FadeIn(gl), GrowArrow(a4), run_time=1.2)

        outs = [(ALLEGRO, 2.0), (BARRETT, 0.5), (WUJI, -1.0), (LESIONED, -2.5)]
        hands2, arrs2, checks = VGroup(), VGroup(), VGroup()
        for spec, y in outs:
            h = small_hand(spec, np.array([5.85, y - 0.35, 0]))
            hands2.add(h)
            arrs2.add(Arrow(np.array([g.get_right()[0], y, 0]), h.get_left() + UP * 0.2, buff=0.05, color=MUTED,
                            stroke_width=2.5, max_tip_length_to_length_ratio=0.25))
            checks.add(check(h.get_center() + RIGHT * 0.6 + UP * 0.35))
        self.play(LaggedStart(*[GrowArrow(a) for a in arrs2], lag_ratio=0.15),
                  LaggedStart(*[FadeIn(h) for h in hands2], lag_ratio=0.15), run_time=1.5)
        self.play(LaggedStart(*[Create(c) for c in checks], lag_ratio=0.2), run_time=1.0)
        same = txt("same weights, zero-shot on new hands", 18, GET_C).move_to(np.array([4.75, -3.45, 0]))
        self.play(FadeIn(same))
        self.wait(3.0)
