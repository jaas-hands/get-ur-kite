"""3b1b-style explainer of the J1 hand decoder (JointContactGET) and how it combines KITE and GET.

Scenes (render in order and concatenate; see README.md):
  S1Problem     the task: contacts on an object -> wrist + joints, for any hand
  S2Kite        KITE: frozen psi -> z; KITE's decoder needs one head per hand
  S3Get         GET: a hand as a graph of tokens, graph-biased attention, residual heads
  S4J1          J1: z -> explicit contact set -> start-wrist frame -> GET -> motion; joint training
  S5ClosedLoop  coda: called every control step; gain, step cap and the far-start tail

Every technical statement is taken from src/getkite/decoder/ (file names are given in on-screen captions where useful).
Anything that is an illustration rather than a code fact is labelled "schematic" / "illustration" on screen.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from manim import *  # noqa: F403

sys.path.insert(0, os.path.dirname(__file__))
from common import (ALLEGRO, BARRETT, C_BRIDGE, C_CONTACT, C_DIM, C_JOINT, C_KITE, C_LINK, C_LOSS, C_OUT,  # noqa: E402
                    C_ROOT, C_SURF, GEN_A, GEN_B, LEAP_A, LEAP_B, SHADOW, WUJI, M, T, HandGeom, blob, caption,
                    hand_mob, lock_icon, token, zvec)


def contact_glyph(p, n, length=0.45, color=C_CONTACT):
    p = np.array(p, dtype=float)
    n = np.array(n, dtype=float)
    n = n / np.linalg.norm(n)
    return VGroup(Dot(p, radius=0.07, color=color),
                  Arrow(p, p + length * n, buff=0, color=color, stroke_width=4, max_tip_length_to_length_ratio=0.3))


def object_with_contacts(center=ORIGIN, r=1.0, angles=(150, 40, -30, -140), seed=3):
    obj = blob(center, r, seed=seed)
    cs = VGroup()
    for a in angles:
        d = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0])
        cs.add(contact_glyph(np.array(center) + r * 1.0 * d, d))
    return obj, cs


def box(label, color, w=2.2, h=1.0, size=26, sub=None):
    r = RoundedRectangle(corner_radius=0.15, width=w, height=h, color=color, fill_color=color, fill_opacity=0.12,
                         stroke_width=3)
    t = T(label, size=size, color=color).move_to(r)
    g = VGroup(r, t)
    if sub:
        s = T(sub, size=18, color=C_DIM).next_to(r, DOWN, buff=0.12)
        g.add(s)
    return g


# =====================================================================================================================
class S1Problem(Scene):
    def construct(self):
        title = T("One decoder, any hand", size=56)
        sub = T("how J1 combines KITE's intent with GET's graph tokens", size=28, color=C_DIM).next_to(title, DOWN)
        self.play(Write(title), run_time=1.5)
        self.play(FadeIn(sub, shift=UP * 0.2))
        self.wait(1.0)
        self.play(FadeOut(title), FadeOut(sub))

        # the request: contacts on an object
        obj, cs = object_with_contacts(center=LEFT * 3.2 + UP * 0.3, r=1.1)
        self.play(DrawBorderThenFill(obj), run_time=1.0)
        self.play(LaggedStart(*[GrowFromCenter(c) for c in cs], lag_ratio=0.25))
        lab = M(r"c=\{(x_i,\;n_i)\}_{i\le 6}", size=40, color=C_CONTACT).next_to(obj, DOWN, buff=0.5)
        lab2 = T("desired contacts: position + normal", size=24, color=C_CONTACT).next_to(lab, DOWN, buff=0.15)
        self.play(Write(lab), FadeIn(lab2))
        self.wait(0.5)

        # the hand moves from a start pose to a goal pose
        start = dict(origin=RIGHT * 3.0 + DOWN * 2.0, rot=0.5, curl=0.05)
        goal = dict(origin=LEFT * 0.75 + UP * 0.05, rot=math.pi / 2, curl=0.5)
        tr = ValueTracker(0.0)

        def interp():
            a = tr.get_value()
            o = (1 - a) * np.array(start["origin"]) + a * np.array(goal["origin"])
            return hand_mob(ALLEGRO, o, (1 - a) * start["rot"] + a * goal["rot"],
                            (1 - a) * start["curl"] + a * goal["curl"], scale=0.9)

        hand = always_redraw(interp)
        q0 = T("start state  (R₀, t₀, q₀)", size=24, color=C_DIM).move_to(RIGHT * 4.3 + DOWN * 3.3)
        self.play(FadeIn(hand), FadeIn(q0))
        self.play(tr.animate.set_value(1.0), run_time=2.5, rate_func=smooth)
        out = VGroup(T("goal:", size=26),
                     T("wrist rotation R", size=26, color=C_ROOT), T("wrist translation t", size=26, color=C_ROOT),
                     T("joint angles q", size=26, color=C_JOINT)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        out.to_corner(UR, buff=0.6)
        self.play(FadeIn(out, shift=LEFT * 0.2))
        self.wait(1.2)
        hand.clear_updaters()
        self.play(*[FadeOut(m) for m in (hand, q0, out, lab, lab2, obj, cs)])

        # ... for any hand
        q = T("…for any hand", size=44).to_edge(UP, buff=0.5)
        self.play(Write(q))
        specs = [(ALLEGRO, "Allegro"), (BARRETT, "Barrett"), (LEAP_A, "LEAP"), (LEAP_B, "LEAP variant"),
                 (GEN_A, "generated"), (GEN_B, "generated"), (WUJI, "Wuji*"), (SHADOW, "Shadow*")]
        hands = VGroup()
        for i, (s, name) in enumerate(specs):
            x = -5.95 + i * 1.7
            h = hand_mob(s, np.array([x, -1.2, 0]), 0.0, 0.15, scale=0.75)
            lbl = T(name, size=18, color=C_DIM if "*" in name else C_OUT).next_to(h, DOWN, buff=0.25)
            lbl.set_y(-1.75)
            nj = T(f"{s.n_joints} joints", size=16, color=C_JOINT).next_to(lbl, DOWN, buff=0.08)
            hands.add(VGroup(h, lbl, nj))
        self.play(LaggedStart(*[FadeIn(h, shift=UP * 0.3) for h in hands], lag_ratio=0.12), run_time=2.5)
        brace_t = Brace(hands[:6], DOWN, buff=0.85, color=C_DIM)
        tt = T("training families (+ 48 LEAP hands, generated bodies)", size=20, color=C_DIM).next_to(brace_t, DOWN, 0.1)
        brace_e = Brace(hands[6:], DOWN, buff=0.85, color=C_DIM)
        te = T("*evaluation only", size=20, color=C_DIM).next_to(brace_e, DOWN, 0.1)
        self.play(GrowFromCenter(brace_t), FadeIn(tt), GrowFromCenter(brace_e), FadeIn(te))
        note = T("different numbers of fingers, joints, link lengths  →  one set of weights", size=26, color=C_OUT)
        note.next_to(q, DOWN, buff=0.4)
        self.play(FadeIn(note))
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects])


# =====================================================================================================================
class S2Kite(Scene):
    def construct(self):
        hdr = T("Idea 1 — from KITE: a hand-agnostic intent z", size=36, color=C_KITE).to_edge(UP, buff=0.4)
        self.play(Write(hdr))
        obj, cs = object_with_contacts(center=LEFT * 5.0 + UP * 0.6, r=0.8)
        self.play(FadeIn(obj), FadeIn(cs))
        psi = Polygon(LEFT * 0.9 + UP * 1.0, RIGHT * 0.9 + UP * 0.45, RIGHT * 0.9 + DOWN * 0.45, LEFT * 0.9 + DOWN * 1.0,
                      color=C_KITE, fill_color=C_KITE, fill_opacity=0.15, stroke_width=3).move_to(LEFT * 2.0 + UP * 0.6)
        psil = M(r"\psi", size=60, color=C_KITE).move_to(psi)
        psis = T("KITE's contact encoder", size=20, color=C_DIM).next_to(psi, DOWN, buff=0.15)
        z = zvec(10).move_to(RIGHT * 0.6 + UP * 0.6)
        zl = M(r"z\in\mathbb{R}^{256}", size=36, color=C_KITE).next_to(z, RIGHT, buff=0.25)
        a1 = Arrow(cs.get_right() + RIGHT * 0.1, psi.get_left(), buff=0.1, color=C_CONTACT)
        a2 = Arrow(psi.get_right(), z.get_left(), buff=0.1, color=C_KITE)
        self.play(GrowArrow(a1), FadeIn(psi), Write(psil), FadeIn(psis))
        # contacts flow into psi
        ghost = cs.copy()
        self.play(ghost.animate.scale(0.2).move_to(psi.get_center()).set_opacity(0), run_time=1.0)
        self.play(GrowArrow(a2), LaggedStart(*[FadeIn(c, scale=0.5) for c in z], lag_ratio=0.08), Write(zl))
        k1 = T("z depends on the contacts only — no hand in the input", size=24).next_to(VGroup(psi, z), DOWN, buff=1.0)
        self.play(FadeIn(k1))
        self.wait(1.0)
        lk = lock_icon().next_to(psi, UP, buff=0.12)
        fr = T("frozen: we reuse KITE's released ψ, never train it", size=22, color=C_KITE).next_to(lk, UP, buff=0.12)
        self.play(FadeIn(lk, scale=1.5), FadeIn(fr))
        self.wait(1.5)

        # KITE's own decoder: one head per embodiment
        self.play(FadeOut(k1), FadeOut(fr))
        grp = VGroup(obj, cs, a1, psi, psil, psis, z, zl, a2, lk)
        self.play(grp.animate.scale(0.75).to_edge(LEFT, buff=0.3).shift(UP * 0.4))
        dec = box("KITE decoder (shared part)", C_DIM, w=4.2, h=0.8, size=22).move_to(RIGHT * 3.4 + UP * 2.0)
        shared = T("unpack z → 4 tokens · scene encoder · action decoder", size=18, color=C_DIM)
        shared.next_to(dec, DOWN, buff=0.12)
        a3 = Arrow(zl.get_right(), dec.get_left(), buff=0.15, color=C_KITE)
        self.play(GrowArrow(a3), FadeIn(dec), FadeIn(shared))
        heads = VGroup()
        for n, s, col in (("Allegro\nhead", ALLEGRO, C_OUT), ("Barrett\nhead", BARRETT, C_OUT), ("?", SHADOW, C_LOSS)):
            b = box(n, col, w=1.5, h=0.85, size=20)
            hnd = hand_mob(s, ORIGIN, 0, 0.15, scale=0.55).next_to(b, DOWN, buff=0.2)
            heads.add(VGroup(b, hnd))
        heads.arrange(RIGHT, buff=0.6).next_to(shared, DOWN, buff=0.6)
        arr = VGroup(*[Arrow(shared.get_bottom(), hh[0].get_top(), buff=0.08, color=C_DIM, stroke_width=3,
                             max_tip_length_to_length_ratio=0.15) for hh in heads[:2]])
        self.play(LaggedStart(*[FadeIn(h) for h in heads[:2]], lag_ratio=0.3), *[GrowArrow(a) for a in arr])
        per = T("one head per hand: joint_identity_embed (n_joints × d),\naction queries, output heads", size=19,
                color=C_OUT).next_to(heads, DOWN, buff=0.3)
        self.play(FadeIn(per))
        self.wait(0.6)
        a_new = DashedLine(shared.get_bottom(), heads[2][0].get_top(), color=C_LOSS, stroke_width=3, buff=0.08)
        self.play(FadeIn(heads[2]), Create(a_new))
        cross = T("an unseen hand has no head", size=22, color=C_LOSS).next_to(per, DOWN, buff=0.25)
        self.play(Write(cross))
        repl = T("these per-hand parts are what GET replaces  (kite_release.py)", size=20, color=C_JOINT)
        repl.next_to(cross, DOWN, buff=0.2)
        self.play(FadeIn(repl))
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects])


# =====================================================================================================================
class S3Get(Scene):
    def construct(self):
        hdr = T("Idea 2 — from GET: a hand is a graph of tokens", size=36, color=C_JOINT).to_edge(UP, buff=0.4)
        self.play(Write(hdr))
        spec = BARRETT
        hm = hand_mob(spec, LEFT * 4.3 + DOWN * 1.9, 0.0, 0.22, scale=1.7, show_graph=True, show_surf=True)
        base = VGroup(hm[0], hm[1])
        self.play(FadeIn(base))
        rlab = T("root = wrist", size=22, color=C_ROOT).next_to(hm.rdot, DOWN, buff=0.15)
        self.play(GrowFromCenter(hm.rdot), FadeIn(rlab))
        self.play(LaggedStart(*[GrowFromCenter(d) for d in hm.jdots], lag_ratio=0.1),
                  LaggedStart(*[Create(e) for e in hm.edges], lag_ratio=0.1), run_time=1.6)
        jl = T("joints (kinematic tree)", size=22, color=C_JOINT).next_to(hm, UP, buff=0.15).to_edge(LEFT, buff=0.5)
        self.play(FadeIn(jl))
        self.play(LaggedStart(*[FadeIn(d, scale=0.3) for d in hm.surf], lag_ratio=0.05))
        sl = T("surface points from the hand's 3D template", size=22, color=C_SURF).next_to(jl, UP, buff=0.12)
        sl.to_edge(LEFT, buff=0.5)
        self.play(FadeIn(sl))
        self.wait(0.6)

        # token row
        nj = len(hm.jdots)
        row = VGroup(token(C_ROOT, label="r"), *[token(C_JOINT) for _ in range(nj)],
                     *[token(C_SURF, w=0.2) for _ in range(10)])
        row.arrange(RIGHT, buff=0.06).move_to(RIGHT * 2.6 + UP * 2.0)
        dots = T("…", size=28, color=C_SURF).next_to(row, RIGHT, buff=0.1)
        self.play(TransformFromCopy(hm.rdot, row[0]),
                  *[TransformFromCopy(hm.jdots[i], row[1 + i]) for i in range(nj)],
                  *[TransformFromCopy(hm.surf[i % len(hm.surf)], row[1 + nj + i]) for i in range(10)], run_time=1.6)
        self.play(FadeIn(dots))
        feats = VGroup(
            VGroup(token(C_ROOT, 0.2, 0.28), T("root: start wrist pose (identity in the wrist frame)", size=19)),
            VGroup(token(C_JOINT, 0.2, 0.28), T("joint: q (normalised), sin/cos q, type, limits, axis,", size=19)),
            VGroup(token(C_OUT, 0.0001, 0.28, fill=0), T("parent→joint transform, FK pose at the start", size=19)),
            VGroup(token(C_SURF, 0.2, 0.28), T("surface: 32 centres, each max-pools 32 template points", size=19)),
            VGroup(token(C_OUT, 0.0001, 0.28, fill=0), T("through one shared point encoder", size=19)),
        )
        for f in feats:
            f.arrange(RIGHT, buff=0.15)
        feats.arrange(DOWN, aligned_edge=LEFT, buff=0.12).next_to(row, DOWN, buff=0.4).align_to(row, LEFT)
        self.play(LaggedStart(*[FadeIn(f, shift=RIGHT * 0.2) for f in feats], lag_ratio=0.2), run_time=2.0)
        four = M(r"\gamma(p)=\big[\sin(2^k\pi p),\,\cos(2^k\pi p)\big]_{k=0}^{7}", size=32).next_to(feats, DOWN, 0.35)
        four.align_to(row, LEFT)
        fl = T("Fourier features on positions and rotations", size=19, color=C_DIM).next_to(four, DOWN, 0.1)
        fl.align_to(four, LEFT)
        self.play(Write(four), FadeIn(fl))
        noid = T("no joint, family or embodiment IDs: one shared projection per token type", size=21, color=C_JOINT)
        noid.next_to(fl, DOWN, buff=0.3).align_to(four, LEFT)
        self.play(FadeIn(noid))
        self.wait(1.5)
        self.play(FadeOut(feats), FadeOut(four), FadeOut(fl), FadeOut(noid), FadeOut(sl), FadeOut(jl))

        # graph-biased attention
        g = hm.geom
        D = g.spd()
        n = D.shape[0]
        sz = 0.3
        grid = VGroup()
        for i in range(n):
            for j in range(n):
                v = math.exp(-0.75 * D[i, j])
                c = C_ROOT if (i == 0 or j == 0) else C_JOINT
                grid.add(Square(sz, stroke_width=0.6, stroke_color="#333844", fill_color=c, fill_opacity=0.08 + 0.85 * v))
        grid.arrange_in_grid(n, n, buff=0).move_to(RIGHT * 2.4 + DOWN * 0.35)
        gl = T("attention bias between token pairs", size=21).next_to(grid, UP, buff=0.2)
        self.play(FadeIn(grid, lag_ratio=0.01), FadeIn(gl), run_time=1.5)
        eq = M(r"\mathrm{softmax}\!\Big(\tfrac{QK^\top}{\sqrt{d_h}}+b_{\mathrm{spd}}+b_{\mathrm{anc}}"
               r"+b_{\mathrm{desc}}+b_{\mathrm{type\,pair}}\Big)V", size=30)
        eq.next_to(grid, DOWN, buff=0.3)
        self.play(Write(eq))
        exp = T("biases learned per layer and head: tree distance, ancestor / descendant depth, token-type pair",
                size=17, color=C_DIM).next_to(eq, DOWN, buff=0.12)
        if exp.width > 8.0:
            exp.scale_to_fit_width(8.0)
        self.play(FadeIn(exp))
        # highlight one joint's row on the hand
        jsel = 4
        hl = SurroundingRectangle(VGroup(*[grid[jsel * n + j] for j in range(n)]), color=C_OUT, buff=0.0, stroke_width=2)
        rings = VGroup()
        for j in range(1, n):
            v = math.exp(-0.75 * D[jsel, j])
            rings.add(Circle(radius=0.13, color=C_OUT, stroke_width=4 * v + 0.5, stroke_opacity=v).move_to(g.joints[j - 1]))
        rings.add(Circle(radius=0.16, color=C_OUT, stroke_width=4 * math.exp(-0.75 * D[jsel, 0]) + 0.5,
                         stroke_opacity=math.exp(-0.75 * D[jsel, 0])).move_to(g.root))
        self.play(Create(hl), FadeIn(rings))
        ill = caption("illustration: a head whose learned bias prefers near neighbours in the tree (biases start at zero)",
                      size=20)
        self.play(FadeIn(ill))
        self.wait(1.8)
        self.play(FadeOut(hl), FadeOut(rings), FadeOut(ill), FadeOut(gl), FadeOut(exp), FadeOut(grid), FadeOut(eq),
                  FadeOut(row), FadeOut(dots))

        # same weights on another hand
        tf = box("transformer blocks  (shared weights)", C_OUT, w=5.4, h=0.9, size=22).move_to(RIGHT * 2.6 + UP * 1.4)
        self.play(FadeIn(tf))
        hm2 = hand_mob(WUJI, LEFT * 4.3 + DOWN * 2.2, 0.0, 0.15, scale=1.35, show_graph=True, show_surf=True)
        lab_b = T("Barrett: 1 + 8 joint tokens", size=20, color=C_DIM).next_to(tf, DOWN, buff=0.3)
        self.play(FadeIn(lab_b))
        self.wait(0.6)
        lab_w = T("Wuji: 1 + 20 joint tokens", size=20, color=C_DIM).move_to(lab_b)
        self.play(ReplacementTransform(hm, hm2), ReplacementTransform(lab_b, lab_w), FadeOut(rlab), run_time=1.6)
        pad = T("padded to 24 joint slots; padding is masked in attention and in the loss", size=18,
                color=C_DIM).next_to(lab_w, DOWN, buff=0.15)
        self.play(FadeIn(pad))
        self.wait(0.8)

        # heads
        rh = box("root head → 9", C_ROOT, w=2.6, h=0.7, size=20).next_to(pad, DOWN, buff=0.45).shift(LEFT * 1.4)
        jh = box("joint head → 1 / joint", C_JOINT, w=3.0, h=0.7, size=20).next_to(rh, RIGHT, buff=0.3)
        self.play(FadeIn(rh, shift=DOWN * 0.2), FadeIn(jh, shift=DOWN * 0.2))
        dec = M(r"t=t_0+R_0\,\Delta t\cdot 5\,\mathrm{mm},\quad R=R_0\,R_{6D}(I_6+\Delta_6\cdot 5^\circ),\quad "
                r"q=q_0+\Delta q\cdot 0.05\,\mathrm{range}", size=28)
        dec.next_to(VGroup(rh, jh), DOWN, buff=0.35)
        if dec.width > 8.0:
            dec.scale_to_fit_width(8.0)
        dec.set_x(2.4)
        self.play(Write(dec), run_time=2.0)
        z0 = T("KITE's residual units. Heads are zero-initialised, so an untrained model returns the start pose.",
               size=18, color=C_DIM).next_to(dec, DOWN, buff=0.2)
        if z0.width > 8.6:
            z0.scale_to_fit_width(8.6)
        z0.set_x(2.4)
        self.play(FadeIn(z0))
        self.play(Write(caption("get_scratch.py  (GETScratch)", size=20)))
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects])


# =====================================================================================================================
class S4J1(Scene):
    def construct(self):
        hdr = T("J1 = KITE's ψ  →  explicit contacts  →  GET", size=36).to_edge(UP, buff=0.35)
        self.play(Write(hdr))

        y = 1.7
        cin = VGroup(*[contact_glyph(np.array([0, 0.3 * i, 0]), np.array([1, 0.3 * (i - 1.5), 0]), 0.3)
                       for i in range(4)]).move_to(np.array([-6.3, y, 0]))
        psi = box("ψ", C_KITE, w=0.9, h=0.9, size=34).next_to(cin, RIGHT, buff=0.45)
        lk = lock_icon(s=0.2).next_to(psi, UP, buff=0.08)
        z = zvec(8, w=0.16).next_to(psi, RIGHT, buff=0.4)
        zl = M("z", size=30, color=C_KITE).next_to(z, UP, buff=0.1)
        br = box("contact-set\npredictor", C_BRIDGE, w=1.9, h=1.0, size=20).next_to(z, RIGHT, buff=0.4)
        brs = T("MLP, input z only", size=16, color=C_DIM).next_to(br, UP, buff=0.1)
        arrs = VGroup(Arrow(cin.get_right(), psi.get_left(), buff=0.08, color=C_CONTACT),
                      Arrow(psi.get_right(), z.get_left(), buff=0.08, color=C_KITE),
                      Arrow(z.get_right(), br.get_left(), buff=0.08, color=C_KITE))
        self.play(FadeIn(cin), FadeIn(psi), FadeIn(lk), GrowArrow(arrs[0]))
        self.play(GrowArrow(arrs[1]), FadeIn(z), Write(zl))
        self.play(GrowArrow(arrs[2]), FadeIn(br), FadeIn(brs))

        # six slots
        S = 6
        rng = np.random.default_rng(1)
        logits = np.array([2.1, -1.6, 0.9, 3.0, -2.4, 1.5])
        slots = VGroup()
        for i in range(S):
            pos = token(C_CONTACT, w=0.55, h=0.3, label="x", fill=0.75)
            nrm = token(C_CONTACT, w=0.55, h=0.3, label="n", fill=0.45)
            p = 1 / (1 + math.exp(-logits[i]))
            bar_bg = Rectangle(width=0.9, height=0.22, stroke_width=1, stroke_color=C_DIM)
            bar = Rectangle(width=0.9 * p, height=0.22, stroke_width=0, fill_color=C_BRIDGE, fill_opacity=0.9)
            bar.align_to(bar_bg, LEFT)
            slots.add(VGroup(pos, nrm, VGroup(bar_bg, bar)).arrange(RIGHT, buff=0.08))
        slots.arrange(DOWN, buff=0.08).next_to(br, RIGHT, buff=0.55).shift(DOWN * 0.3)
        sh = VGroup(T("pos", size=14, color=C_DIM).next_to(slots[0][0], UP, 0.08),
                    T("normal", size=14, color=C_DIM).next_to(slots[0][1], UP, 0.08),
                    T("exists?", size=14, color=C_DIM).next_to(slots[0][2], UP, 0.08))
        a4 = Arrow(br.get_right(), slots.get_left(), buff=0.08, color=C_BRIDGE)
        self.play(GrowArrow(a4), LaggedStart(*[FadeIn(s, shift=RIGHT * 0.2) for s in slots], lag_ratio=0.1), FadeIn(sh))
        sl = T("6 slots, world frame", size=16, color=C_DIM).next_to(slots, DOWN, buff=0.12).shift(LEFT * 0.4)
        self.play(FadeIn(sl))

        # pack: sort by logit, threshold, first slot forced valid
        order = np.argsort(-logits)
        tgt = [slots[i].get_center() for i in range(S)]
        self.play(*[slots[order[k]].animate.move_to(tgt[k]) for k in range(S)], run_time=1.2)
        thr = DashedLine(slots[0][2].get_left() + RIGHT * 0.45 + UP * 0.25,
                         slots[0][2].get_left() + RIGHT * 0.45 + DOWN * (S * 0.38 + 0.0), color=C_OUT, stroke_width=2)
        thr.set_x(slots[0][2][0].get_center()[0])
        thl = M(r"\sigma>0.5", size=22).next_to(sh[2], UP, buff=0.05)
        self.play(Create(thr), FadeIn(thl))
        invalid = [k for k in range(S) if 1 / (1 + math.exp(-logits[order[k]])) <= 0.5]
        self.play(*[slots[order[k]].animate.set_opacity(0.18) for k in invalid])
        pk = T("pack: sort by existence, hard mask, zero the rest", size=16, color=C_DIM).move_to(sl)
        self.play(ReplacementTransform(sl, pk))
        self.wait(0.6)

        # into the start-wrist frame
        fr = M(r"x\mapsto R_0^\top(x-t_0),\quad n\mapsto R_0^\top n", size=26, color=C_CONTACT)
        fr.next_to(slots, RIGHT, buff=0.35)
        frl = T("exact map into the start-wrist\nframe (CF-3e: canonical palm frame)", size=16, color=C_DIM).next_to(fr, DOWN, buff=0.12)
        self.play(Write(fr), FadeIn(frl))
        self.wait(0.8)

        # GET with contact tokens
        nj = 8
        row = VGroup(token(C_ROOT, 0.26, 0.36), *[token(C_JOINT, 0.26, 0.36) for _ in range(nj)],
                     *[token(C_SURF, 0.16, 0.36) for _ in range(8)],
                     *[token(C_CONTACT, 0.26, 0.36) for _ in range(S)])
        row.arrange(RIGHT, buff=0.05).move_to(DOWN * 1.15 + LEFT * 0.6)
        for k in invalid:
            row[1 + nj + 8 + k].set_opacity(0.15)
        getb = SurroundingRectangle(row, color=C_OUT, buff=0.18, corner_radius=0.1)
        getl = T("GET decoder", size=22).next_to(getb, LEFT, buff=0.2)
        a5 = Arrow(fr.get_bottom(), row[-3].get_top() + UP * 0.2, buff=0.1, color=C_CONTACT)
        self.play(GrowArrow(a5), LaggedStart(*[FadeIn(t, shift=DOWN * 0.1) for t in row], lag_ratio=0.02), Create(getb),
                  FadeIn(getl), run_time=1.6)
        ctl = T("one token per contact slot; masked slots never attended", size=16, color=C_DIM)
        ctl.next_to(getb, DOWN, buff=0.1).align_to(getb, RIGHT)
        self.play(FadeIn(ctl))
        hi = VGroup(T("hand state (R₀, t₀, q₀)", size=16, color=C_ROOT), T("+ hand description", size=16, color=C_JOINT))
        hi.arrange(DOWN, buff=0.05).next_to(getl, DOWN, buff=0.3)
        self.play(FadeIn(hi))
        outb = VGroup(M(r"(\Delta t,\Delta_6)\to t,R", size=26, color=C_ROOT), M(r"\Delta q\to q", size=26, color=C_JOINT))
        outb.arrange(DOWN, buff=0.1).next_to(getb, RIGHT, buff=0.35)
        a6 = Arrow(getb.get_right(), outb.get_left(), buff=0.05, color=C_OUT)
        self.play(GrowArrow(a6), FadeIn(outb))
        self.wait(1.0)

        # training: two losses, gradients through predicted contacts
        lset = box("contact-set loss", C_LOSS, w=2.4, h=0.6, size=18).move_to(np.array([-5.0, 0.5, 0]))
        lmot = box("motion loss", C_LOSS, w=2.2, h=0.6, size=18).move_to(np.array([5.0, -2.65, 0]))
        eqL = M(r"\mathcal{L}=\mathcal{L}_{\mathrm{motion}}+1.0\cdot\mathcal{L}_{\mathrm{set}}", size=30, color=C_LOSS)
        eqL.move_to(np.array([-3.8, -2.65, 0]))
        self.play(FadeOut(hi), FadeOut(ctl))
        self.play(Write(eqL), FadeIn(lset), FadeIn(lmot))
        # backward arrows
        g1 = CurvedArrow(lmot.get_top(), outb.get_bottom(), color=C_LOSS, angle=0.6)
        g2 = CurvedArrow(getb.get_top() + RIGHT * 1.2, fr.get_bottom() + LEFT * 0.3, color=C_LOSS, angle=-0.4)
        g3 = CurvedArrow(slots.get_left() + UP * 0.3, br.get_right() + UP * 0.2, color=C_LOSS, angle=0.5)
        g4 = Arrow(lset.get_right(), np.array([slots.get_left()[0], lset.get_y(), 0]), buff=0.1, color=C_LOSS)
        for g_ in (g1, g2, g3, g4):
            g_.set_stroke(width=3)
        self.play(Create(g1), run_time=0.7)
        self.play(Create(g2), run_time=0.7)
        self.play(Create(g3), run_time=0.7)
        gtxt = T("motion gradients reach the predictor through positions & normals", size=17, color=C_LOSS)
        gtxt.to_edge(DOWN, buff=0.15)
        self.play(FadeIn(gtxt))
        self.play(Create(g4))
        stop = VGroup(Line(UP * 0.18 + LEFT * 0.18, DOWN * 0.18 + RIGHT * 0.18, color=C_LOSS, stroke_width=5),
                      Line(UP * 0.18 + RIGHT * 0.18, DOWN * 0.18 + LEFT * 0.18, color=C_LOSS, stroke_width=5))
        stop.move_to(lk.get_center() + RIGHT * 0.45)
        ex = T("existence: set loss only (hard mask)    ψ: frozen", size=17, color=C_LOSS)
        ex.to_edge(DOWN, buff=0.15)
        self.play(FadeIn(stop), ReplacementTransform(gtxt, ex))
        self.wait(1.5)

        # set loss detail
        self.play(*[FadeOut(m) for m in (g1, g2, g3, g4, stop, ex)])
        detail = VGroup(
            M(r"\mathcal{L}_{\mathrm{set}}=\min_{\pi\in S_6}\sum_i \Big[\|x_i-\hat x_{\pi(i)}\|^2_{\mathrm{cm}}"
              r"+10\,(1-n_i\!\cdot\!\hat n_{\pi(i)})+\mathrm{BCE}(e_i)\Big]", size=28, color=C_LOSS),
            T("exact matching over all 6! = 720 slot assignments; labels from training data only", size=17, color=C_DIM))
        detail.arrange(DOWN, buff=0.12).to_edge(DOWN, buff=0.12)
        self.play(FadeOut(eqL), FadeOut(lset), FadeOut(lmot))
        self.play(Write(detail[0]), FadeIn(detail[1]))
        self.wait(2.0)
        self.play(FadeOut(detail))
        mot = VGroup(
            T("motion loss: squared residuals in KITE units, averaged per family", size=19, color=C_LOSS),
            T("CF-3e: target = ½ ground truth + ½ ensemble of six frozen teacher decoders", size=19, color=C_LOSS))
        mot.arrange(DOWN, buff=0.1).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(mot))
        self.wait(2.0)
        self.play(FadeOut(mot))

        # model sizes
        tab = VGroup(
            VGroup(T("size", size=20, color=C_DIM), T("d_model", size=20, color=C_DIM), T("layers", size=20, color=C_DIM),
                   T("heads", size=20, color=C_DIM)),
            VGroup(T("CF-3e", size=20), T("128", size=20), T("4", size=20), T("4", size=20)),
            VGroup(T("big (cf3f_big, \"B-new\")", size=20), T("256", size=20), T("6", size=20), T("8", size=20)))
        for r_ in tab:
            for k, c in enumerate(r_):
                c.move_to(np.array([[-3.2, -0.2, 1.3, 2.6][k], 0, 0]))
        tab.arrange(DOWN, buff=0.12).to_edge(DOWN, buff=0.75)
        for r_ in tab:
            for k, c in enumerate(r_):
                c.set_x([-1.6, 1.4, 2.9, 4.2][k])
        self.play(FadeIn(tab))
        self.play(Write(caption("joint_contact_get.py · spatial_bridge.py · train_joint.py", size=18)))
        self.wait(2.2)
        self.play(*[FadeOut(m) for m in self.mobjects])


# =====================================================================================================================
class S5ClosedLoop(Scene):
    def construct(self):
        hdr = T("Coda — in closed loop", size=36).to_edge(UP, buff=0.4)
        self.play(Write(hdr))
        s1 = T("one decoder call per control step, from the current hand state", size=24).next_to(hdr, DOWN, 0.25)
        self.play(FadeIn(s1))

        ax = Axes(x_range=[0, 20, 5], y_range=[0, 340, 50], x_length=6.0, y_length=4.4, tips=False,
                  axis_config={"color": C_DIM, "stroke_width": 2, "include_numbers": False})
        ax.move_to(LEFT * 3.1 + DOWN * 0.7)
        xl = T("control step", size=18, color=C_DIM).next_to(ax.x_axis, DOWN, 0.1)
        yl = T("position (mm)", size=18, color=C_DIM).next_to(ax.y_axis, UP, 0.1)
        self.play(Create(ax), FadeIn(xl), FadeIn(yl))
        v, K = 25.0, 20

        def target(k):
            return min(v * k, 300.0)

        def roll(g, cap):
            xs = [0.0]
            for k in range(K):
                d = target(k + 1) - xs[-1]
                xs.append(xs[-1] + min(g * d, cap))
            return xs

        tpts = [ax.c2p(k, target(k)) for k in range(K + 1)]
        tline = VMobject(color=C_CONTACT, stroke_width=4).set_points_as_corners(tpts)
        tl = T("moving target", size=18, color=C_CONTACT).next_to(ax.c2p(12, 300), UP, 0.1)
        self.play(Create(tline), FadeIn(tl))
        eqs = M(r"x_{k+1}=x_k+\min\!\big(g\,d_k,\;s_{\max}\big)", size=34).move_to(RIGHT * 3.3 + UP * 1.6)
        self.play(Write(eqs))
        gtxt = T("g ≈ 0.6: CF-3e covers ~60 % of the remaining\ndistance per call (KITE ~77 %)", size=19, color=C_DIM)
        gtxt.next_to(eqs, DOWN, 0.25)
        self.play(FadeIn(gtxt))
        a = roll(0.6, 1e9)
        b = roll(0.6, 15.0)
        la = VMobject(color=C_KITE, stroke_width=4).set_points_as_corners([ax.c2p(k, x) for k, x in enumerate(a)])
        lb = VMobject(color=C_LOSS, stroke_width=4).set_points_as_corners([ax.c2p(k, x) for k, x in enumerate(b)])
        lal = T("gain only: bounded lag", size=19, color=C_KITE).next_to(gtxt, DOWN, 0.35).align_to(gtxt, LEFT)
        lbl = T("gain + a step cap below the target's\nspeed: the lag keeps growing", size=19, color=C_LOSS)
        lbl.next_to(lal, DOWN, 0.15).align_to(gtxt, LEFT)
        self.play(Create(la), FadeIn(lal), run_time=1.5)
        self.play(Create(lb), FadeIn(lbl), run_time=1.5)
        lagl = DoubleArrow(ax.c2p(12, b[12]), ax.c2p(12, target(12)), buff=0, color=C_LOSS, stroke_width=3,
                           max_tip_length_to_length_ratio=0.12)
        self.play(GrowFromCenter(lagl))
        ep = T("Barrett episode 55 (sim), lag over steps 5–35:\nmean 96 mm for CF-3e vs 23 mm for KITE", size=19, color=C_OUT)
        ep.next_to(lbl, DOWN, 0.35).align_to(gtxt, LEFT)
        self.play(FadeIn(ep))
        self.play(FadeIn(caption("schematic 1-D model; numbers from docs/closed_loop_sim.md and cf3h_tail_finetune.md",
                                 size=18)))
        self.wait(2.0)
        self.play(*[FadeOut(m) for m in self.mobjects if m is not hdr])

        # why the cap: training starts never leave the goal's neighbourhood
        why = T("the cap is learned: training starts = goal + KITE noise (σ = 5 mm, 5°, 5 % of range)", size=24)
        why.next_to(hdr, DOWN, 0.3)
        self.play(FadeIn(why))
        ax2 = Axes(x_range=[0, 150, 50], y_range=[0, 35, 10], x_length=4.6, y_length=3.6, tips=False,
                   axis_config={"color": C_DIM, "stroke_width": 2, "include_numbers": True, "font_size": 18})
        ax2.move_to(LEFT * 3.9 + DOWN * 0.5)
        x2 = T("start distance d₀ (mm)", size=17, color=C_DIM).next_to(ax2.x_axis, DOWN, 0.35)
        y2 = T("wrist step (mm)", size=17, color=C_DIM).next_to(ax2.y_axis, UP, 0.1)
        self.play(Create(ax2), FadeIn(x2), FadeIn(y2))
        f_e = ax2.plot(lambda d: 16 * math.tanh(0.6 * d / 16), x_range=[0, 150], color=C_LOSS)
        f_k = ax2.plot(lambda d: 24 * math.tanh(0.77 * d / 24), x_range=[0, 150], color=C_KITE)
        le = T("CF-3e: flat at ~15–18 mm", size=17, color=C_LOSS).next_to(ax2.c2p(150, 16), RIGHT, 0.1)
        lk_ = T("KITE: ~24 mm", size=17, color=C_KITE).next_to(ax2.c2p(150, 24), RIGHT, 0.1)
        self.play(Create(f_k), FadeIn(lk_), Create(f_e), FadeIn(le), run_time=1.6)
        self.wait(0.8)

        # the far-start tail
        tail = VGroup(
            T("far-start tail fine-tune (CF-3h):", size=21, color=C_JOINT),
            T("20 % of starts at m × KITE's noise, m ~ log-uniform[1, 8]", size=19),
            M(r"w=1/m^2\quad\text{(squared loss in KITE units: an }m\text{-times farther start weighs }\sim m^2)", size=24),
            T("far starts trained on ground truth (the teachers never saw them)", size=19))
        tail[2] = M(r"\text{loss weight } w=1/m^2", size=28)
        tail.add(T("(squared loss in KITE units: an m-times farther start weighs ~m²)", size=16, color=C_DIM))
        tail.arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        if tail.width > 5.6:
            tail.scale_to_fit_width(5.6)
        tail.to_edge(RIGHT, buff=0.3)
        tail.set_y(1.5)
        self.play(FadeOut(why))
        self.play(LaggedStart(*[FadeIn(t, shift=LEFT * 0.2) for t in tail], lag_ratio=0.3), run_time=2.0)
        # start distribution sketch
        ax3 = Axes(x_range=[0, math.log(8), math.log(2)], y_range=[0, 1, 0.5], x_length=3.4, y_length=1.5, tips=False,
                   axis_config={"color": C_DIM, "stroke_width": 2})
        ax3.next_to(tail, DOWN, buff=0.45).set_x(tail.get_x())
        spike = Line(ax3.c2p(0, 0), ax3.c2p(0, 0.8), color=C_OUT, stroke_width=8)
        band = Polygon(ax3.c2p(0, 0), ax3.c2p(0, 0.2), ax3.c2p(math.log(8), 0.2), ax3.c2p(math.log(8), 0),
                       color=C_JOINT, fill_color=C_JOINT, fill_opacity=0.45, stroke_width=1)
        wcur = ax3.plot(lambda lm: math.exp(-2 * lm), x_range=[0, math.log(8)], color=C_LOSS)
        ticks = VGroup(*[T(f"{m}×", size=14, color=C_DIM).next_to(ax3.c2p(math.log(m), 0), DOWN, 0.08) for m in (1, 2, 4, 8)])
        l3 = VGroup(T("80 %", size=14, color=C_OUT).next_to(spike, LEFT, 0.05),
                    T("20 %", size=14, color=C_JOINT).next_to(band, UP, 0.03).shift(RIGHT * 0.8),
                    M(r"1/m^2", size=20, color=C_LOSS).next_to(ax3.c2p(math.log(2.2), 0.25), UP, 0.05).shift(RIGHT * 0.2))
        self.play(Create(ax3), FadeIn(ticks), Create(spike), FadeIn(band), Create(wcur), FadeIn(l3))
        f_t = ax2.plot(lambda d: 31 * math.tanh(0.6 * d / 31), x_range=[0, 150], color=C_JOINT)
        lt = T("tail: ~30 mm", size=17, color=C_JOINT).next_to(ax2.c2p(150, 31), RIGHT, 0.1)
        self.play(Create(f_t), FadeIn(lt), run_time=1.5)
        sch = caption("curves schematic; plateau values are the reported medians on Barrett validation", size=18)
        self.play(FadeIn(sch))
        self.wait(1.5)
        cost = T("but: small near-goal cost on new families\n(Wuji, Shadow) → CF-3i arms (predeclared)", size=19,
                 color=C_DIM)
        cost.next_to(ax3, DOWN, 0.55).set_x(tail.get_x())
        if cost.width > 6.0:
            cost.scale_to_fit_width(6.0)
        self.play(FadeIn(cost))
        self.wait(2.5)
        self.play(*[FadeOut(m) for m in self.mobjects])
        end = VGroup(T("KITE gives the intent.  GET gives the hand.", size=36),
                     T("J1 joins them through an explicit contact set.", size=30, color=C_CONTACT))
        end.arrange(DOWN, buff=0.3)
        self.play(FadeIn(end[0]))
        self.play(FadeIn(end[1]))
        self.wait(2.5)
        self.play(FadeOut(end))
