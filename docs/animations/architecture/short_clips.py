"""Two short, concept-level clips (no training details):

  ProblemFormulation   what the decoder must do: contacts + start state + hand description -> goal wrist pose + joints,
                       for any hand
  Method               how J1 does it: KITE's frozen psi -> intent z -> explicit contact set -> start-wrist frame ->
                       GET graph-token transformer -> wrist and joint updates

Render:  manim -qh short_clips.py ProblemFormulation Method
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from manim import *  # noqa: F403

sys.path.insert(0, os.path.dirname(__file__))
from common import (ALLEGRO, BARRETT, C_BRIDGE, C_CONTACT, C_DIM, C_JOINT, C_KITE, C_OUT, C_ROOT, C_SURF,  # noqa: E402
                    GEN_A, WUJI, M, T, blob, hand_mob, lock_icon, token, zvec)
from hand_decoder import box, contact_glyph  # noqa: E402

OBJ_C = np.array([-2.2, 0.4, 0.0])
OBJ_R = 1.05
CONTACT_ANGLES = (150, 35, -25, -150)


def obj_and_contacts(center=OBJ_C, r=OBJ_R, angles=CONTACT_ANGLES, scale=1.0):
    obj = blob(center, r, seed=3)
    cs = VGroup()
    for a in angles:
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
        cs.add(contact_glyph(center + r * d, d, length=0.45 * scale))
    return obj, cs


def caption_bar(s, size=26, color=C_OUT):
    return T(s, size=size, color=color).to_edge(DOWN, buff=0.45)


# goal / start poses relative to the object (the hand approaches from the right, palm facing the object)
def goal_pose(center=OBJ_C):
    return dict(origin=center + np.array([2.45, -0.35, 0]), rot=math.pi / 2, curl=0.5)


def start_pose(center=OBJ_C):
    return dict(origin=center + np.array([6.4, -2.6, 0]), rot=0.45, curl=0.05)


def moving_hand(spec, tr, start, goal, scale=0.9, **kw):
    def f():
        a = tr.get_value()
        o = (1 - a) * np.array(start["origin"]) + a * np.array(goal["origin"])
        return hand_mob(spec, o, (1 - a) * start["rot"] + a * goal["rot"], (1 - a) * start["curl"] + a * goal["curl"],
                        scale=scale, **kw)
    return always_redraw(f)


# =====================================================================================================================
class ProblemFormulation(Scene):
    def construct(self):
        hdr = T("Problem formulation", size=40).to_edge(UP, buff=0.4)
        self.play(Write(hdr))

        # 1. desired contacts
        obj, cs = obj_and_contacts()
        self.play(DrawBorderThenFill(obj), run_time=0.9)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in cs], lag_ratio=0.2))
        cl = VGroup(M(r"c=\{(x_i,\,n_i)\}", size=38, color=C_CONTACT),
                    T("where to touch: positions + normals", size=22, color=C_CONTACT)).arrange(DOWN, buff=0.12)
        cl.next_to(obj, DOWN, buff=0.6)
        self.play(Write(cl[0]), FadeIn(cl[1]))
        self.wait(0.5)

        # 2. a hand in its current state
        tr = ValueTracker(0.0)
        st, gl = start_pose(), goal_pose()
        hand = moving_hand(ALLEGRO, tr, st, gl)
        sl = VGroup(M(r"s_0=(R_0,\,t_0,\,q_0)", size=34, color=C_ROOT),
                    T("the hand's current state", size=22, color=C_ROOT)).arrange(DOWN, buff=0.1)
        sl.move_to(np.array([4.9, -2.9, 0]))
        self.play(FadeIn(hand), FadeIn(sl))
        self.wait(0.4)

        # 3. the hand description
        g = hand_mob(ALLEGRO, st["origin"], st["rot"], st["curl"], scale=0.9, show_graph=True, show_surf=True)
        hl = VGroup(M("H", size=38, color=C_JOINT),
                    T("hand description: joints, limits, surface", size=22, color=C_JOINT)).arrange(DOWN, buff=0.1)
        hl.move_to(np.array([4.6, 1.6, 0])).to_edge(RIGHT, buff=0.4)
        self.play(FadeIn(g.edges), FadeIn(g.surf), FadeIn(hl))
        self.wait(0.6)
        self.play(FadeOut(g.edges), FadeOut(g.surf))

        # 4. the output: a goal pose that makes those contacts
        f = M(r"f_\theta(c,\;s_0,\;H)\;\longrightarrow\;(R,\;t,\;q)", size=44).to_edge(UP, buff=1.25)
        self.play(Write(f), run_time=1.4)
        self.play(tr.animate.set_value(1.0), run_time=2.4, rate_func=smooth)
        self.play(*[Flash(c[0], color=C_CONTACT, flash_radius=0.3, line_length=0.15) for c in cs])
        out = VGroup(T("goal wrist rotation R and translation t", size=22, color=C_ROOT),
                     T("goal joint angles q", size=22, color=C_JOINT)).arrange(DOWN, aligned_edge=LEFT, buff=0.1)
        out.move_to(np.array([4.6, 1.6, 0])).to_edge(RIGHT, buff=0.4)
        self.play(FadeOut(hl), FadeOut(sl), FadeIn(out))
        self.wait(1.0)
        hand.clear_updaters()

        # 5. any hand: the same contacts, very different hands
        self.play(FadeOut(out), FadeOut(cl))
        anyh = T("…for any hand, with one model", size=30).next_to(f, DOWN, buff=0.35)
        self.play(FadeIn(anyh))
        gp = goal_pose()
        names = T("Allegro", size=26, color=C_DIM).move_to(np.array([4.6, -1.0, 0]))
        self.play(FadeIn(names))
        for spec, name in ((BARRETT, "Barrett"), (GEN_A, "a generated body"), (WUJI, "Wuji  (never seen in training)")):
            nh = hand_mob(spec, gp["origin"], gp["rot"], gp["curl"], scale=0.9)
            nn = T(name, size=26, color=C_DIM).move_to(np.array([4.6, -1.0, 0])).to_edge(RIGHT, buff=0.4)
            self.play(ReplacementTransform(hand, nh), ReplacementTransform(names, nn), run_time=1.2)
            hand, names = nh, nn
            self.wait(0.5)
        diff = T("different numbers of fingers, joints\nand link lengths", size=22, color=C_DIM).next_to(names, DOWN, 0.2)
        diff.to_edge(RIGHT, buff=0.4)
        self.play(FadeIn(diff))
        self.wait(1.5)
        self.play(*[FadeOut(m) for m in self.mobjects])


# =====================================================================================================================
STAGES = [("contacts", C_CONTACT), ("ψ  (KITE)", C_KITE), ("intent z", C_KITE), ("contact set", C_BRIDGE),
          ("GET", C_JOINT), ("wrist + joints", C_ROOT)]


class Method(Scene):
    def chips(self):
        cs = VGroup()
        for name, col in STAGES:
            r = RoundedRectangle(corner_radius=0.12, width=1.85, height=0.55, color=col, fill_color=col,
                                 fill_opacity=0.12, stroke_width=2)
            cs.add(VGroup(r, T(name, size=19, color=col).move_to(r)))
        cs.arrange(RIGHT, buff=0.38).to_edge(UP, buff=0.35)
        arrows = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.04, stroke_width=2.5, color=C_DIM,
                                max_tip_length_to_length_ratio=0.35) for a, b in zip(cs[:-1], cs[1:])])
        return cs, arrows

    def focus(self, cs, i, j=None):
        j = i if j is None else j
        rect = SurroundingRectangle(VGroup(*cs[i:j + 1]), color=C_OUT, buff=0.08, corner_radius=0.12, stroke_width=3)
        return rect

    def construct(self):
        title = T("Method: KITE's intent + GET's hand graph", size=40)
        self.play(Write(title))
        self.wait(0.6)
        self.play(FadeOut(title))
        cs, arrows = self.chips()
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in cs], lag_ratio=0.12),
                  LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.12), run_time=1.6)
        hl = self.focus(cs, 0, 2)
        self.play(Create(hl))

        # ---------------------------------------------------------------- A. contacts -> psi -> z
        obj, ctc = obj_and_contacts(center=np.array([-4.6, -0.4, 0]), r=0.9)
        psi = Polygon(LEFT * 0.9 + UP * 1.0, RIGHT * 0.9 + UP * 0.45, RIGHT * 0.9 + DOWN * 0.45, LEFT * 0.9 + DOWN * 1.0,
                      color=C_KITE, fill_color=C_KITE, fill_opacity=0.15, stroke_width=3).move_to(np.array([-1.0, -0.4, 0]))
        psil = M(r"\psi", size=60, color=C_KITE).move_to(psi)
        lk = lock_icon().next_to(psi, UP, buff=0.12)
        z = zvec(10).move_to(np.array([1.7, -0.4, 0]))
        zl = M("z", size=44, color=C_KITE).next_to(z, RIGHT, buff=0.25)
        a1 = Arrow(ctc.get_right() + RIGHT * 0.1, psi.get_left(), buff=0.1, color=C_CONTACT)
        a2 = Arrow(psi.get_right(), z.get_left(), buff=0.1, color=C_KITE)
        self.play(FadeIn(obj), LaggedStart(*[GrowFromCenter(c) for c in ctc], lag_ratio=0.15))
        self.play(GrowArrow(a1), FadeIn(psi), Write(psil))
        ghost = ctc.copy()
        self.play(ghost.animate.scale(0.2).move_to(psi).set_opacity(0), run_time=0.8)
        self.play(GrowArrow(a2), LaggedStart(*[FadeIn(c, scale=0.5) for c in z], lag_ratio=0.06), Write(zl))
        capA = caption_bar("KITE's encoder ψ (frozen) compresses the contacts into an intent z.\n"
                           "z says what to touch, but nothing about any hand.", size=24)
        self.play(FadeIn(lk, scale=1.4), FadeIn(capA))
        self.wait(2.2)
        stageA = VGroup(obj, ctc, psi, psil, lk, a1, a2)
        self.play(FadeOut(stageA), FadeOut(capA), VGroup(z, zl).animate.move_to(np.array([-5.4, -0.2, 0])),
                  Transform(hl, self.focus(cs, 2, 3)))

        # ---------------------------------------------------------------- B. z -> explicit contact set
        pred = box("contact\ndecoder", C_BRIDGE, w=1.9, h=1.1, size=24).move_to(np.array([-2.8, -0.2, 0]))
        a3 = Arrow(VGroup(z, zl).get_right(), pred.get_left(), buff=0.12, color=C_KITE)
        self.play(GrowArrow(a3), FadeIn(pred))
        # six slots as contact glyphs around a dashed "where the object would be" region
        cc = np.array([1.6, -0.2, 0])
        region = DashedVMobject(Circle(radius=1.05, color=C_DIM, stroke_width=2).move_to(cc), num_dashes=40)
        ang = [150, 35, -25, -150, 95, -90]
        exists = [True, True, True, True, False, False]
        slots = VGroup()
        for a in ang:
            d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
            slots.add(contact_glyph(cc + 1.05 * d, d, length=0.42))
        a4 = Arrow(pred.get_right(), region.get_left(), buff=0.15, color=C_BRIDGE)
        self.play(GrowArrow(a4), Create(region))
        self.play(LaggedStart(*[GrowFromCenter(s) for s in slots], lag_ratio=0.12))
        tags = VGroup(T("position", size=20, color=C_CONTACT), T("normal", size=20, color=C_CONTACT),
                      T("exists?", size=20, color=C_BRIDGE)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        tags.next_to(region, RIGHT, buff=0.9)
        self.play(FadeIn(tags))
        self.play(*[slots[i].animate.set_opacity(0.15) for i in range(6) if not exists[i]])
        capB = caption_bar("Turn the intent back into an explicit contact set:\n"
                           "up to 6 slots, each a position, a normal and whether it exists.", size=24)
        self.play(FadeIn(capB))
        self.wait(2.2)
        kept = VGroup(*[slots[i] for i in range(6) if exists[i]])
        self.play(FadeOut(VGroup(z, zl, a3, pred, a4, tags, capB, region)),
                  *[FadeOut(slots[i]) for i in range(6) if not exists[i]])

        # ---------------------------------------------------------------- C. into the start-wrist frame
        st = dict(origin=np.array([4.3, -2.6, 0]), rot=0.55, curl=0.05)
        hand = hand_mob(ALLEGRO, st["origin"], st["rot"], st["curl"], scale=0.85)
        R = np.array([[math.cos(st["rot"]), -math.sin(st["rot"]), 0], [math.sin(st["rot"]), math.cos(st["rot"]), 0],
                      [0, 0, 1]])
        ax_x = Arrow(st["origin"], st["origin"] + 0.9 * R[:, 0], buff=0, color=C_ROOT, stroke_width=5)
        ax_y = Arrow(st["origin"], st["origin"] + 0.9 * R[:, 1], buff=0, color=C_ROOT, stroke_width=5)
        frame = VGroup(ax_x, ax_y)
        self.play(FadeIn(hand), GrowArrow(ax_x), GrowArrow(ax_y))
        capC = caption_bar("Measure the contacts from the hand's current wrist frame,\n"
                           "so the question becomes: how should this wrist move?", size=24)
        self.play(FadeIn(capC))
        self.wait(0.8)
        scene_grp = VGroup(hand, frame, kept)
        lines = VGroup(*[DashedLine(st["origin"], k[0].get_center(), color=C_ROOT, stroke_width=2, dash_length=0.08)
                         for k in kept])
        self.play(Create(lines))
        scene_grp.add(lines)
        eq = M(r"x\mapsto R_0^\top(x-t_0)", size=34, color=C_ROOT).to_corner(UR, buff=0.4).shift(DOWN * 0.9)
        self.play(Write(eq))
        self.play(Rotate(scene_grp, -st["rot"], about_point=st["origin"]), run_time=1.6)
        self.play(scene_grp.animate.shift(np.array([0.5, -2.75, 0]) - st["origin"]), run_time=1.0)
        self.wait(1.0)
        self.play(FadeOut(capC), FadeOut(eq), FadeOut(lines), FadeOut(frame), FadeOut(hand),
                  kept.animate.scale(0.6).move_to(np.array([5.2, 0.9, 0])), Transform(hl, self.focus(cs, 4)))

        # ---------------------------------------------------------------- D. GET: the hand as a graph of tokens
        gh = hand_mob(BARRETT, np.array([-4.6, -2.2, 0]), 0.0, 0.04, scale=1.6, show_graph=True, show_surf=True)
        self.play(FadeIn(gh))
        legend = VGroup(VGroup(Dot(color=C_ROOT), T("wrist (root)", size=20, color=C_ROOT)).arrange(RIGHT, buff=0.12),
                        VGroup(Dot(color=C_JOINT), T("joints", size=20, color=C_JOINT)).arrange(RIGHT, buff=0.12),
                        VGroup(Dot(color=C_SURF), T("surface points", size=20, color=C_SURF)).arrange(RIGHT, buff=0.12),
                        VGroup(Dot(color=C_CONTACT), T("target contacts", size=20, color=C_CONTACT)).arrange(RIGHT, buff=0.12))
        legend.arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(gh, UP, buff=0.35).to_edge(LEFT, buff=0.5)
        self.play(FadeIn(legend[:3]))
        nj = len(gh.jdots)
        row = VGroup(token(C_ROOT), *[token(C_JOINT) for _ in range(nj)], *[token(C_SURF, w=0.22) for _ in range(8)],
                     *[token(C_CONTACT) for _ in range(len(kept))])
        row.arrange(RIGHT, buff=0.06).move_to(np.array([1.6, 1.1, 0]))
        self.play(TransformFromCopy(gh.rdot, row[0]),
                  *[TransformFromCopy(gh.jdots[i], row[1 + i]) for i in range(nj)],
                  *[TransformFromCopy(gh.surf[i % len(gh.surf)], row[1 + nj + i]) for i in range(8)],
                  *[TransformFromCopy(kept[i][0], row[1 + nj + 8 + i]) for i in range(len(kept))],
                  FadeIn(legend[3]), FadeOut(kept), run_time=1.6)
        tf = RoundedRectangle(corner_radius=0.15, width=row.width + 0.5, height=1.2, color=C_OUT, stroke_width=2.5)
        tf.next_to(row, DOWN, buff=0.35)
        tft = T("transformer: attention guided by the kinematic tree", size=22).move_to(tf)
        self.play(Create(tf), FadeIn(tft))
        # attention along the tree: pulse each edge from the wrist outwards
        self.play(LaggedStart(*[ShowPassingFlash(e.copy().set_stroke(C_OUT, width=6), time_width=0.6)
                                for e in gh.edges], lag_ratio=0.08), run_time=1.6)
        capD = caption_bar("GET: one token per wrist, joint and surface patch, plus the contacts.\n"
                           "No hand IDs, so the same weights read a 3-finger or a 5-finger hand.", size=24)
        self.play(FadeIn(capD))
        self.wait(1.2)
        wuji = hand_mob(WUJI, np.array([-4.6, -2.4, 0]), 0.0, 0.15, scale=1.3, show_graph=True, show_surf=True)
        row2 = VGroup(token(C_ROOT), *[token(C_JOINT, w=0.16) for _ in range(len(wuji.jdots))],
                      *[token(C_SURF, w=0.16) for _ in range(8)], *[token(C_CONTACT) for _ in range(4)])
        row2.arrange(RIGHT, buff=0.04).move_to(row)
        self.play(ReplacementTransform(gh, wuji), ReplacementTransform(row, row2), run_time=1.5)
        self.wait(1.4)

        # ---------------------------------------------------------------- E. read out the motion
        self.play(FadeOut(capD), Transform(hl, self.focus(cs, 5)))
        rh = box("wrist update", C_ROOT, w=2.4, h=0.65, size=20)
        jh = box("one angle update per joint", C_JOINT, w=3.6, h=0.65, size=20)
        heads = VGroup(rh, jh).arrange(RIGHT, buff=0.4).next_to(tf, DOWN, buff=0.45)
        ha = VGroup(Arrow(tf.get_bottom(), rh.get_top(), buff=0.05, color=C_ROOT),
                    Arrow(tf.get_bottom(), jh.get_top(), buff=0.05, color=C_JOINT))
        self.play(*[GrowArrow(a) for a in ha], FadeIn(heads))
        capE = caption_bar("Read out how far to move the wrist and each joint from where they are now.", size=24)
        self.play(FadeIn(capE))
        self.wait(1.2)
        self.play(*[FadeOut(m) for m in (wuji, row2, tf, tft, heads, ha, legend, capE)])

        obj, ctc = obj_and_contacts(center=np.array([-1.6, -0.3, 0]), r=1.0)
        tr = ValueTracker(0.0)
        hand = moving_hand(WUJI, tr, start_pose(np.array([-1.6, -0.3, 0])), goal_pose(np.array([-1.6, -0.3, 0])),
                           scale=0.85)
        self.play(FadeIn(obj), FadeIn(ctc), FadeIn(hand))
        self.play(tr.animate.set_value(1.0), run_time=2.2, rate_func=smooth)
        self.play(*[Flash(c[0], color=C_CONTACT, flash_radius=0.3, line_length=0.15) for c in ctc])
        hand.clear_updaters()
        self.play(Transform(hl, self.focus(cs, 0, 5)))
        summ = VGroup(T("KITE says what to touch.", size=30, color=C_KITE),
                      T("GET says how this hand gets there.", size=30, color=C_JOINT))
        summ.arrange(DOWN, buff=0.15).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(summ[0]))
        self.play(FadeIn(summ[1]))
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects])
