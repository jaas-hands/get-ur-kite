"""BW-1 live readouts, as fixed in docs/bw1_proposal.md (bw1-train). Evaluation only; per-run metrics are probe A's
(probe_a/readout.py run_metrics: success, failure stage, lag, finger closing, flags), with the KITE run of the same hand and
episode as the lag reference. Crashes are listed and left out of every test, never dropped silently.

  selection (s4000000): python readout.py select --out-root OUT --report SELECT.md
      rows bw1_s<k>_<60k|80k|100k>_<raw|ema>, Barrett + Wuji. Per seed: most successes (Barrett + Wuji summed); tie -> later
      step, then raw. Candidate: the seed whose chosen snapshot has the most successes (same ties, then lower seed).
      Writes SELECT.md and selection.json.
  part2 (s7000000):     python readout.py part2 --out-root OUT --report P2.md --pairs CL1:BASE1 CL2:BASE2 --title ...
      pooled CL vs base exact McNemar per hand (primary), each CL vs its base / wrist-only alpha 1.5 / bnew_tail_s0.
  part3 (s7000000):     same as part2 with --pairs PF:BASE ...; decision = REACH KEPT (pooled PF not significantly worse
      than its base on any hand); the precision criterion is the offline guard (bw1_guards.py).
  report (s5000000):    python readout.py report --out-root OUT --report REPORT.md --rows ROW ... --ref bnew_tail_s0
                          --candidate ROW
      per hand: success, Wilson 95 %, exact McNemar of every row vs the reference (paired, same episodes), failure stages,
      lag (contact-before), finger closing after touch, max wrist step, flags. SUCCESS = candidate better than the reference on
      Wuji or Barrett (p < 0.05), not significantly worse on either, and Allegro success not below the reference's.
  newhand (s8000000):   python readout.py newhand --out-root OUT --report NH.md --hands <stage-1 passes> --title ...
                          [--offline external_hands_guard.json]   (docs/newhand_live_proposal.md; see newhand())
"""
import argparse, csv, importlib.util, json
from collections import Counter
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("pa", HERE.parent / "probe_a" / "readout.py"); PA = importlib.util.module_from_spec(_s); _s.loader.exec_module(PA)
STEPS, WEIGHTS = ("60k", "80k", "100k"), ("raw", "ema")


def load(R, hand, row):
    G, crashed = {}, []
    base = R / hand / row
    for d in sorted(base.glob("*"), key=lambda p: int(p.name)) if base.exists() else []:
        try:
            G[int(d.name)] = PA.run_metrics(hand, d, R / hand / "kite" / d.name)
        except Exception as exc:  # noqa: BLE001
            crashed.append(f"{row} ep{d.name}: {type(exc).__name__}: {exc}")
    return G, crashed


def table(hand, G, rows):
    md = [f"### {hand}", "", "| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | cb mean | touch->close median (never) | "
          "max flex after touch median | max wrist step mm median | c2_pen | d_clamp |", "|---" * 11 + "|"]
    for row in rows:
        g = G[row]; n = len(g)
        if not n:
            md.append(f"| {row} | 0 |" + " |" * 9); continue
        k = sum(m["success"] for m in g.values()); lo, hi = PA.wilson(k, n); fc = Counter(m["failed_at"] for m in g.values())
        nev = sum(m["touch"] is not None and m["close_after_touch"] is None for m in g.values())
        md.append(f"| {row} | {n} | {k}/{n} ({100 * k / n:.1f}%) | [{100 * lo:.1f}, {100 * hi:.1f}] | "
                  f"{'/'.join(str(fc.get(s, 0)) for s in ('contact', 'grasp', 'lift', 'carry', 'success'))}; {fc.get('none', 0)} | "
                  f"{np.mean([m['cb'].mean() for m in g.values()]):.1f} | {PA.med([m['close_after_touch'] for m in g.values()])} ({nev}) | "
                  f"{PA.med([m['flex_max_after_touch'] for m in g.values()])} | {PA.med([m['max_wrist_step_mm'] for m in g.values()])} | "
                  f"{np.mean([m['c2_pen'] for m in g.values()]):.2f} | {np.mean([m['d_clamp'] for m in g.values()]):.2f} |")
    return md


def paired(a, b):
    eps = sorted(set(a) & set(b))
    n10 = sum(a[e]["success"] and not b[e]["success"] for e in eps); n01 = sum(b[e]["success"] and not a[e]["success"] for e in eps)
    return len(eps), sum(a[e]["success"] for e in eps), sum(b[e]["success"] for e in eps), n10, n01, PA.mcnemar(n10, n01)


def select(a):
    R = a.out_root / "runs"; md = ["# BW-1 selection (s4000000; docs/bw1_proposal.md)", ""]; crashed = []; per = {}
    rows = [f"bw1_s{s}_{st}_{w}" for s in range(4) for st in STEPS for w in WEIGHTS]
    G = {h: {} for h in ("barrett", "wuji")}
    for h in G:
        for row in rows + ["kite"]:
            G[h][row], c = load(R, h, row); crashed += [f"{h} {x}" for x in c]
    md += ["| seed | candidate | Barrett | Wuji | total |", "|---|---|---|---|---|"]
    chosen = {}
    for s in range(4):
        cands = []
        for si, st in enumerate(STEPS):
            for wi, w in enumerate(WEIGHTS):
                row = f"bw1_s{s}_{st}_{w}"; b = sum(m["success"] for m in G["barrett"][row].values()); wj = sum(m["success"] for m in G["wuji"][row].values())
                cands.append((b + wj, si, -wi, row, b, wj)); md.append(f"| {s} | {row} | {b}/{len(G['barrett'][row])} | {wj}/{len(G['wuji'][row])} | {b + wj} |")
        best = max(cands); chosen[s] = {"row": best[3], "total": best[0], "barrett": best[4], "wuji": best[5]}
    cand = max(chosen, key=lambda s: (chosen[s]["total"], STEPS.index(chosen[s]["row"].split("_")[2]), chosen[s]["row"].endswith("raw"), -s))
    md += ["", "Chosen per seed (most successes; tie -> later step, then raw):", ""] + [f"- seed {s}: {c['row']} ({c['total']} = Barrett {c['barrett']} + Wuji {c['wuji']})" for s, c in chosen.items()]
    md += ["", f"CANDIDATE: seed {cand} ({chosen[cand]['row']})", "", "KITE on s4000000 (lag reference): " +
           ", ".join(f"{h} {sum(m['success'] for m in G[h]['kite'].values())}/{len(G[h]['kite'])}" for h in G), "", "## Crashes", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    a.report.write_text("\n".join(md) + "\n")
    json.dump({"chosen": chosen, "candidate_seed": cand, "candidate_row": chosen[cand]["row"], "crashed": crashed}, open(a.report.parent / "selection.json", "w"), indent=1)
    print("\n".join(md))


def report(a):
    R = a.out_root / "runs"; md = [f"# {a.title}", ""]; crashed = []; res = {}; per_run = []
    rows = list(dict.fromkeys(a.rows + [a.ref, "kite"]))
    for h in a.hands:
        G = {}
        for row in rows:
            G[row], c = load(R, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for e, m in G[row].items()]
        md += table(h, G, rows) + ["", f"Exact McNemar vs {a.ref} (paired episodes):", "", "| row | n | row ok | ref ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|"]
        for row in rows:
            if row == a.ref:
                continue
            n, ka, kb, n10, n01, p = paired(G[row], G[a.ref]); res.setdefault(h, {})[row] = {"n": n, "ok": ka, "ref_ok": kb, "n10": n10, "n01": n01, "p": p}
            md.append(f"| {row} | {n} | {ka} | {kb} | {n10} | {n01} | {p:.4g} |")
        md.append("")
    if a.candidate:
        r = {h: res[h][a.candidate] for h in res}
        better = any(r[h]["p"] < 0.05 and r[h]["ok"] > r[h]["ref_ok"] for h in ("barrett", "wuji") if h in r)
        worse = any(r[h]["p"] < 0.05 and r[h]["ok"] < r[h]["ref_ok"] for h in ("barrett", "wuji") if h in r)
        allegro_ok = "allegro" not in r or r["allegro"]["ok"] >= r["allegro"]["ref_ok"]
        verdict = better and not worse and allegro_ok
        md += [f"## Decision rule (candidate {a.candidate} vs {a.ref})", "",
               f"- better on Barrett or Wuji (p < 0.05): {better}", f"- significantly worse on Barrett or Wuji: {worse}",
               f"- Allegro not below: {allegro_ok}", f"- SUCCESS: {verdict}", ""]
        res["decision"] = {"better": better, "worse": worse, "allegro_not_below": allegro_ok, "success": verdict}
    md += ["## Crashes", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); json.dump(res | {"crashed": crashed}, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / "per_run.csv", "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


def part2(a):
    """Part 2 (docs/bw1_part2_proposal.md, s7000000): PRIMARY = CL vs its base, paired by episode and base, pooled over the 2
    runs (--pairs CL:BASE CL:BASE), exact McNemar per hand. Better on Barrett or Wuji (p < 0.05) and not significantly worse on
    any hand. Secondary: each CL run vs the wrist-only alpha 1.5 reference row (--ref2), plus the per-row table."""
    R = a.out_root / "runs"; md = [f"# {a.title}", ""]; crashed = []; res = {}; per_run = []
    pairs = [x.split(":") for x in a.pairs]
    rows = list(dict.fromkeys([r for p in pairs for r in p] + a.rows + [a.ref, a.ref2, "kite"]))
    for h in a.hands:
        G = {}
        for row in rows:
            G[row], c = load(R, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for e, m in G[row].items()]
        md += table(h, G, rows)
        n10 = n01 = n = ka = kb = 0
        for cl, base in pairs:
            nn, x, y, b10, b01, _ = paired(G[cl], G[base]); n += nn; ka += x; kb += y; n10 += b10; n01 += b01
        p = PA.mcnemar(n10, n01); res.setdefault(h, {})["primary"] = {"pairs": n, "cl_ok": ka, "base_ok": kb, "n10": n10, "n01": n01, "p": p}
        md += ["", f"PRIMARY (pooled CL vs base, {n} pairs): CL ok {ka}, base ok {kb}, n10 {n10}, n01 {n01}, exact McNemar p = {p:.4g}", "",
               "Per run and secondary (exact McNemar, paired episodes):", "", "| comparison | n | a ok | b ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|"]
        for cl, base in pairs:
            for other in (base, a.ref2, a.ref):
                nn, x, y, b10, b01, pp = paired(G[cl], G[other]); res[h][f"{cl}_vs_{other}"] = {"n": nn, "a_ok": x, "b_ok": y, "n10": b10, "n01": b01, "p": pp}
                md.append(f"| {cl} vs {other} | {nn} | {x} | {y} | {b10} | {b01} | {pp:.4g} |")
        md.append("")
    P = {h: res[h]["primary"] for h in res}
    better = any(P[h]["p"] < 0.05 and P[h]["cl_ok"] > P[h]["base_ok"] for h in ("barrett", "wuji") if h in P)
    worse = any(P[h]["p"] < 0.05 and P[h]["cl_ok"] < P[h]["base_ok"] for h in P)
    if a.mode == "part3":  # docs/bw1_part3_proposal.md: REACH KEPT = PF pooled not significantly worse than its base on any hand
        md += ["## Live criterion (PF vs base, pooled): REACH KEPT", "", f"- significantly worse on any hand: {worse}",
               f"- REACH KEPT: {not worse}", "- (PRECISION: the offline new-family guard, reported separately)", "", "## Crashes", ""]
        res["decision"] = {"worse_any": worse, "reach_kept": not worse}
    else:
        md += ["## Primary decision (CL vs base, pooled)", "", f"- better on Barrett or Wuji (p < 0.05): {better}",
               f"- significantly worse on any hand: {worse}", f"- PRIMARY PASS: {better and not worse}", "", "## Crashes", ""]
        res["decision"] = {"better": better, "worse_any": worse, "pass": better and not worse}
    md += [f"- {x}" for x in crashed] or ["- none"]
    a.report.write_text("\n".join(md) + "\n"); json.dump(res | {"crashed": crashed}, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / "per_run.csv", "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


def load_sets(a, h, row):
    """Runs of one row on one hand: --out-root (the main set) plus, for hands named in --extra-root HAND=DIR:SET, the runs in
    DIR (a second episode set). Keys are (set, episode); each set's own kite row is its lag reference."""
    G, crashed = load(a.out_root / "runs", h, row); G = {(a.set_name, e): m for e, m in G.items()}
    for spec in a.extra_root:
        hand, rest = spec.split("=", 1); d, s = rest.rsplit(":", 1)
        if hand == h:
            G2, c2 = load(Path(d) / "runs", h, row); G |= {(s, e): m for e, m in G2.items()}; crashed += [f"[{s}] {x}" for x in c2]
    return G, crashed


def exp6(a):
    """Exp-6 live readout (docs/newhand_live_proposal.md; Anushka's experiment 6). REPORT ONLY (Anushka, relayed 2026-12-01
    ~21:55 UTC: no automatic gate verdict). --pairs OPEN:CTL[:BASE], one per seed; Wuji on two sets via
    --extra-root wuji=<dir>:9100000 (Wuji's second set: s8000000 + s9100000, 200 episodes per row, paired by set and episode);
    Barrett / Allegro on s8000000 only (Aryan 2026-12-01: "stop s9000000" ~23:08; s9100000 "yes generate it" ~23:50).
    Reported: per seed, open vs its control (exact McNemar, paired by set and episode) per hand; pooled over seeds as
    secondary; open / control vs base per seed; per-row mechanism table (failure stages, touch->close, never-close, max flex
    after touch, wrist step) and overshoot flags (a_push, b_tilt, c1_pen5, c2_pen). No pass / fail line."""
    md = [f"# {a.title}", "", "Report only: no automatic verdict (Anushka, 2026-12-01).", ""]; crashed = []
    res = {"per_seed": {}, "pooled": {}}; per_run = []
    trip = [x.split(":") for x in a.pairs]
    rows = list(dict.fromkeys([r for p in trip for r in p] + a.rows + ["kite"]))
    G = {}
    for h in a.hands:
        G[h] = {}
        for row in rows:
            G[h][row], c = load_sets(a, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "set": s, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for (s, e), m in G[h][row].items()]
        sets = sorted({s for row in rows for s, _ in G[h][row]})
        md += table(h + f" (sets: {', '.join(map(str, sets))})", G[h], rows)
        md += ["", f"Overshoot flags ({h}; rate over runs):", "", "| row | a_push | b_tilt | c1_pen5 | c2_pen |", "|---|---|---|---|---|"]
        for row in rows:
            g = G[h][row]; n = len(g)
            md.append(f"| {row} | " + " | ".join(f"{sum(m[f] for m in g.values()) / n:.2f}" if n else "-" for f in ("a_push", "b_tilt", "c1_pen5", "c2_pen")) + " |")
        md.append("")
    md += ["## Per seed: open vs control (exact McNemar, paired by set and episode)", "",
           "| seed pair | hand | n | open ok | ctl ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
    for tr in trip:
        key = f"{tr[0]}:{tr[1]}"; res["per_seed"][key] = {}
        for h in a.hands:
            nn, x, y, b10, b01, pp = paired(G[h][tr[0]], G[h][tr[1]])
            res["per_seed"][key][h] = {"n": nn, "open_ok": x, "ctl_ok": y, "n10": b10, "n01": b01, "p": pp}
            md.append(f"| {key} | {h} | {nn}{' (NO DATA)' if nn == 0 else ''} | {x} | {y} | {b10} | {b01} | {pp:.4g} |")
    md += ["", "## Secondary: pooled over seeds", "", "| hand | pairs | open ok | ctl ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|"]
    for h in a.hands:
        n = x_ = y_ = b10_ = b01_ = 0
        for tr in trip:
            nn, x, y, b10, b01, _ = paired(G[h][tr[0]], G[h][tr[1]]); n += nn; x_ += x; y_ += y; b10_ += b10; b01_ += b01
        pp = PA.mcnemar(b10_, b01_); res["pooled"][h] = {"pairs": n, "open_ok": x_, "ctl_ok": y_, "n10": b10_, "n01": b01_, "p": pp}
        md.append(f"| {h} | {n} | {x_} | {y_} | {b10_} | {b01_} | {pp:.4g} |")
    if any(len(tr) > 2 for tr in trip):
        md += ["", "## Secondary: vs base, per seed", "", "| comparison | hand | n | a ok | b ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
        for tr in trip:
            if len(tr) < 3: continue
            for arm in tr[:2]:
                for h in a.hands:
                    nn, x, y, b10, b01, pp = paired(G[h][arm], G[h][tr[2]]); res.setdefault("vs_base", {})[f"{arm}_vs_{tr[2]}_{h}"] = {"n": nn, "a_ok": x, "b_ok": y, "n10": b10, "n01": b01, "p": pp}
                    md.append(f"| {arm} vs {tr[2]} | {h} | {nn} | {x} | {y} | {b10} | {b01} | {pp:.4g} |")
    md += ["", "## Crashes", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); json.dump(res | {"crashed": crashed}, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / "per_run.csv", "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))

NH_ROWS = ("bnew_tail_s0", "bnew_tail_s0_wrist15", "bw1_s2_100k_raw", "bw1_s3_100k_raw", "bw1pf_s2", "bw1pf_s3", "cf3e_s0")
NH_CLOSE_DEG, NH_PEN_C2_MM, NH_FLOOR = 3.0, 16.0, 2


def nh_metrics(hand, d):
    """Probe A's run metrics for a new hand (docs/newhand_live_proposal.md; rule fixed before any stage-2 result). No KITE
    row: the run is its own wrist reference (wrist error / lag are not reported). Hand constants by a generic rule: finger
    closing = mean over all finger joints (KITE's joint vector after the 6 wrist joints; Aero's coupled children included)
    of |q - q at step 0| in degrees (step 0 = the flat open start pose; sign-free, the joints' closing direction differs by
    hand); touch->close = first step after first contact where it rose >= 3 deg (Wuji / Allegro value) above its value at
    touch; max flex after touch = its maximum after touch; c2_pen threshold = Wuji's 16 mm (rule 3: Wuji's block)."""
    PA.FLEX[hand] = list(range(6, 6 + 64)); PA.CLOSE_DEG[hand] = NH_CLOSE_DEG; PA.PEN_C2_MM[hand] = NH_PEN_C2_MM
    rt = np.load(d / "rollout_trace.npz", allow_pickle=False); n = int(rt["completed_steps"][0])
    q = rt["low_level_q_input_world"][:n].astype(np.float64); PA.FLEX[hand] = list(range(6, q.shape[1]))
    m = PA.run_metrics(hand, d, d)
    cl = np.degrees(np.abs(q[:, 6:] - q[0, 6:]).mean(1)); t = m["touch"]
    if t is not None:
        up = np.flatnonzero(cl[t:] >= cl[t] + NH_CLOSE_DEG); m["close_after_touch"] = int(up[0]) if len(up) else None
        m["flex_max_after_touch"] = float(cl[t:].max())
    return m


def nh_load(R, hand, row):
    G, crashed = {}, []
    base = R / hand / row
    for d in sorted(base.glob("*"), key=lambda p: int(p.name)) if base.exists() else []:
        try:
            G[int(d.name)] = nh_metrics(hand, d)
        except Exception as exc:  # noqa: BLE001
            crashed.append(f"{row} ep{d.name}: {type(exc).__name__}: {exc}")
    return G, crashed


def nh_table(hand, G, rows):
    md = [f"### {hand}", "", "| row | n | success | Wilson 95% | failed at c/g/l/ca/s; ok | touch->close median (never) | "
          "max closing after touch median (deg) | max wrist step mm median | c2_pen | d_clamp |", "|---" * 10 + "|"]
    for row in rows:
        g = G[row]; n = len(g)
        if not n:
            md.append(f"| {row} | 0 |" + " |" * 8); continue
        k = sum(m["success"] for m in g.values()); lo, hi = PA.wilson(k, n); fc = Counter(m["failed_at"] for m in g.values())
        nev = sum(m["touch"] is not None and m["close_after_touch"] is None for m in g.values())
        md.append(f"| {row} | {n} | {k}/{n} ({100 * k / n:.1f}%) | [{100 * lo:.1f}, {100 * hi:.1f}] | "
                  f"{'/'.join(str(fc.get(s, 0)) for s in ('contact', 'grasp', 'lift', 'carry', 'success'))}; {fc.get('none', 0)} | "
                  f"{PA.med([m['close_after_touch'] for m in g.values()])} ({nev}) | {PA.med([m['flex_max_after_touch'] for m in g.values()])} | "
                  f"{PA.med([m['max_wrist_step_mm'] for m in g.values()])} | {np.mean([m['c2_pen'] for m in g.values()]):.2f} | "
                  f"{np.mean([m['d_clamp'] for m in g.values()]):.2f} |")
    return md


def _spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.statistic if hasattr(r, "statistic") else r.correlation), float(r.pvalue)


def newhand(a):
    """NH stage 2 (s8000000) / stage 2b (LEAP bodies) live readout, as fixed in docs/newhand_live_proposal.md and its
    Amendment log (kite row dropped; no lag). Rows NH_ROWS, --hands = the hands that passed stage 1.
      P1: BW-1 (s2 + s3 pooled) vs bnew_tail_s0; P2: PF (s2 + s3 pooled) vs BW-1 (s2 + s3 pooled), each PF seed paired with
      its own BW-1 seed. Exact McNemar, two-sided, paired by hand and episode, discordant pairs summed over all hands (and
      the two seeds); Holm over {P1, P2} reported next to the raw p (--title names the family: external hands or LEAP).
      Secondary (report only): P1 / P2 per hand; bnew_tail_s0_wrist15 vs bnew_tail_s0; cf3e_s0 vs bnew_tail_s0; Wilson;
      failure stages; max wrist step; finger closing after touch (generic rule, nh_metrics). A hand where every row has
      <= NH_FLOOR successes is marked FLOOR (sim / hand limit, not a model result).
      Exploratory (report only, --offline JSON = checks/bw1-guards-p23/external_hands_guard.json): Spearman between the
      offline near-goal corr_mm and live success over the systems with both, per hand and pooled over hands."""
    R = a.out_root / "runs"; rows = list(NH_ROWS); md = [f"# {a.title}", ""]; crashed = []; per_run = []; G = {}; res = {}
    for h in a.hands:
        G[h] = {}
        for row in rows:
            G[h][row], c = nh_load(R, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for e, m in G[h][row].items()]
    floor = [h for h in a.hands if all(sum(m["success"] for m in G[h][r].values()) <= NH_FLOOR for r in rows)]

    def pooled(pairs, hands):
        n = x = y = b10 = b01 = 0
        for h in hands:
            for ra, rb in pairs:
                nn, xa, yb, c10, c01, _ = paired(G[h][ra], G[h][rb]); n += nn; x += xa; y += yb; b10 += c10; b01 += c01
        return {"pairs": n, "a_ok": x, "b_ok": y, "n10": b10, "n01": b01, "p": PA.mcnemar(b10, b01)}
    P1 = [("bw1_s2_100k_raw", "bnew_tail_s0"), ("bw1_s3_100k_raw", "bnew_tail_s0")]
    P2 = [("bw1pf_s2", "bw1_s2_100k_raw"), ("bw1pf_s3", "bw1_s3_100k_raw")]
    p1, p2 = pooled(P1, a.hands), pooled(P2, a.hands); adj = PA.holm([p1["p"], p2["p"]]); p1["p_holm"], p2["p_holm"] = adj
    res["P1"], res["P2"] = p1, p2
    md += ["## Primary (exact McNemar, discordant pairs summed over hands and seeds; Holm over P1, P2)", "",
           f"Hands: {', '.join(a.hands)}" + (f"; FLOOR (every row <= {NH_FLOOR} successes): {', '.join(floor)}" if floor else ""), "",
           "| test | pairs | a ok | b ok | n10 (a only) | n01 (b only) | p | p Holm |", "|---|---|---|---|---|---|---|---|",
           f"| P1: BW-1 (s2+s3) vs bnew_tail_s0 | {p1['pairs']} | {p1['a_ok']} | {p1['b_ok']} | {p1['n10']} | {p1['n01']} | {p1['p']:.4g} | {p1['p_holm']:.4g} |",
           f"| P2: PF (s2+s3) vs BW-1 (s2+s3) | {p2['pairs']} | {p2['a_ok']} | {p2['b_ok']} | {p2['n10']} | {p2['n01']} | {p2['p']:.4g} | {p2['p_holm']:.4g} |", ""]
    md += ["## Secondary (report only)", "", "| comparison | hand | pairs | a ok | b ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
    sec = {"P1": P1, "P2": P2, "wrist15 vs bnew_tail_s0": [("bnew_tail_s0_wrist15", "bnew_tail_s0")],
           "cf3e_s0 vs bnew_tail_s0": [("cf3e_s0", "bnew_tail_s0")]}
    for name, pr in sec.items():
        for h in a.hands + (["pooled"] if name.startswith("w") or name.startswith("c") else []):
            r = pooled(pr, a.hands if h == "pooled" else [h]); res.setdefault("secondary", {})[f"{name} | {h}"] = r
            md.append(f"| {name} | {h} | {r['pairs']} | {r['a_ok']} | {r['b_ok']} | {r['n10']} | {r['n01']} | {r['p']:.4g} |")
    md.append("")
    for h in a.hands:
        md += nh_table(h + (" (FLOOR)" if h in floor else ""), G[h], rows) + [""]
    if a.offline:
        off = json.loads(Path(a.offline).read_text())["corr_mm"]
        sys_ = [r for r in rows if r in off]; md += ["## Exploratory: offline-live link (Spearman, offline near-goal corr_mm vs live success)", "",
                                                    f"Systems with both: {', '.join(sys_)}", "", "| hand | rho | p |", "|---|---|---|"]
        X, Y = [], []
        for h in a.hands:
            if not all(h in off[r] for r in sys_):
                continue
            x = [off[r][h] for r in sys_]; y = [sum(m["success"] for m in G[h][r].values()) / max(1, len(G[h][r])) for r in sys_]
            X += x; Y += y; rho, pv = _spearman(x, y); res.setdefault("spearman", {})[h] = {"rho": rho, "p": pv}
            md.append(f"| {h} | {rho:.3f} | {pv:.3g} |")
        if X:
            rho, pv = _spearman(X, Y); res.setdefault("spearman", {})["pooled"] = {"rho": rho, "p": pv}; md.append(f"| pooled (hand x system) | {rho:.3f} | {pv:.3g} |")
        md.append("")
    md += ["## Crashes (left out of every test)", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    res |= {"floor": floor, "crashed": crashed, "hands": a.hands}
    a.report.write_text("\n".join(md) + "\n"); json.dump(res, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / (a.report.stem + "_per_run.csv"), "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


def e6nh(a):
    """Exp-6 new-hand addendum (docs/newhand_live_proposal.md, amendment 2026-12-02 ~05:45), REPORT ONLY, fixed before any
    addendum result. Rows e6_open_s0-s2 / e6_ctl_s0-s2 on --hands (inspire aero sharpa metahand schunk), s8000000 x 100, NH
    run metrics (nh_metrics: no KITE row, no lag). --base-root DIR: NH stage 2's output root; its bnew_tail_s0 runs (same
    hands, same episodes) are the base. Reported: per-hand table (nh_table) + crashes; per seed open vs its control (exact
    McNemar, paired by hand and episode, discordant pairs summed over hands) and per hand; pooled over seeds and hands
    (secondary); each e6 row vs bnew_tail_s0 per seed pooled over hands. No pass / fail line."""
    R = a.out_root / "runs"; rows = [f"e6_{k}_s{s}" for s in range(3) for k in ("open", "ctl")]
    md = [f"# {a.title}", "", "Report only: no automatic verdict (exp-6 addendum).", ""]; crashed = []; per_run = []; G = {}; res = {}
    for h in a.hands:
        G[h] = {}
        for row in rows:
            G[h][row], c = nh_load(R, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for e, m in G[h][row].items()]
        if a.base_root:
            G[h]["bnew_tail_s0"], c = nh_load(Path(a.base_root) / "runs", h, "bnew_tail_s0"); crashed += [f"{h} [base] {x}" for x in c]
        md += nh_table(h, G[h], rows + (["bnew_tail_s0"] if a.base_root else [])) + [""]

    def pooled(pairs, hands):
        n = x = y = b10 = b01 = 0
        for h in hands:
            for ra, rb in pairs:
                nn, xa, yb, c10, c01, _ = paired(G[h][ra], G[h][rb]); n += nn; x += xa; y += yb; b10 += c10; b01 += c01
        return {"pairs": n, "a_ok": x, "b_ok": y, "n10": b10, "n01": b01, "p": PA.mcnemar(b10, b01)}
    md += ["## Per seed: open vs control (exact McNemar, paired by hand and episode)", "",
           "| comparison | hand | pairs | open ok | ctl ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
    for s in range(3):
        pr = [(f"e6_open_s{s}", f"e6_ctl_s{s}")]
        for h in a.hands + ["pooled"]:
            r = pooled(pr, a.hands if h == "pooled" else [h]); res.setdefault("per_seed", {})[f"s{s} | {h}"] = r
            md.append(f"| open_s{s} vs ctl_s{s} | {h} | {r['pairs']} | {r['a_ok']} | {r['b_ok']} | {r['n10']} | {r['n01']} | {r['p']:.4g} |")
    r = pooled([(f"e6_open_s{s}", f"e6_ctl_s{s}") for s in range(3)], a.hands); res["pooled"] = r
    md += ["", "## Secondary: open vs control pooled over seeds and hands", "", "| pairs | open ok | ctl ok | n10 | n01 | p |",
           "|---|---|---|---|---|---|", f"| {r['pairs']} | {r['a_ok']} | {r['b_ok']} | {r['n10']} | {r['n01']} | {r['p']:.4g} |"]
    if a.base_root:
        md += ["", "## Secondary: vs bnew_tail_s0 (NH stage 2 runs, same episodes), pooled over hands", "",
               "| row | pairs | row ok | base ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|"]
        for row in rows:
            r = pooled([(row, "bnew_tail_s0")], a.hands); res.setdefault("vs_base", {})[row] = r
            md.append(f"| {row} | {r['pairs']} | {r['a_ok']} | {r['b_ok']} | {r['n10']} | {r['n01']} | {r['p']:.4g} |")
    md += ["", "## Crashes", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); json.dump(res | {"crashed": crashed}, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / (a.report.stem + "_per_run.csv"), "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


FS2_BWA = ("barrett", "wuji", "allegro")


def fs2(a):
    """FS v2 live readout (bw1-train docs/fs_finger_starts_proposal.md, ~04:13 change + amendment ~07:45), REPORT ONLY, fixed
    before any FS live run. --out-root: the ASSEMBLED s8000000 root (bw1/fs2_assemble.py: new fs runs + reused exp-6 / NH
    stage-2 / exp-6 addendum runs, one checkpoint sha256 per row); --extra-root wuji=<assembled s9100000 root>:9100000
    (Wuji 200 per row, paired by set and episode). Barrett / Wuji / Allegro: probe A run metrics with the same set's KITE run
    as lag reference (load_sets); the 5 NH hands: nh_metrics (no KITE row, no lag).
      MAIN: FS v2 s<k> vs its paired control BW-1 100k raw s<k> (k = 0-2), exact McNemar, paired by (set, episode),
            discordant pairs summed over the 3 seeds: one line per hand, then pooled over B / W / A, over the 5 NH hands and
            over all 8 hands.
      Alongside: the same per seed (per hand and pooled over all 8 hands).
      Reference (report only): each FS v2 seed vs bnew_tail_s0, bnew_tail_s0_wrist15, CF-3e s0, the exp-6 reference row
            (--e6-ref) and KITE (B / W / A only), per hand.
      Mechanism (CTL.md style): per-hand table on every row (failure stages c/g/l/ca/s - Allegro's breakdown - touch->close
            median + never, max flex after touch, max wrist step, c2_pen, d_clamp) and overshoot flags (a_push, b_tilt,
            c1_pen5, c2_pen). The 30 % wide-arm flag is n/a (F30 not triggered). No pass / fail line."""
    FS = [f"fs2_s{k}_100k_raw" for k in range(3)]; CT = [f"bw1_s{k}_100k_raw" for k in range(3)]
    refs = ["bnew_tail_s0", "bnew_tail_s0_wrist15", "cf3e_s0", a.e6_ref]
    md = [f"# {a.title}", "", "Report only: no automatic verdict (Anushka decides). 30 % wide arm: n/a (F30 not triggered).", ""]
    crashed, per_run, G, res = [], [], {}, {"main": {}, "per_seed": {}, "refs": {}}
    for h in a.hands:
        G[h] = {}; rows = FS + CT + refs + (["kite"] if h in FS2_BWA else [])
        for row in rows:
            if h in FS2_BWA:
                g, c = load_sets(a, h, row)
            else:
                g0, c = nh_load(a.out_root / "runs", h, row); g = {(a.set_name, e): m for e, m in g0.items()}
            G[h][row] = g; crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "set": s_, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for (s_, e), m in g.items()]
        sets = sorted({s_ for row in rows for s_, _ in G[h][row]})
        md += (table if h in FS2_BWA else nh_table)(h + f" (sets: {', '.join(map(str, sets))})", G[h], rows)
        md += ["", f"Overshoot flags ({h}; rate over runs):", "", "| row | a_push | b_tilt | c1_pen5 | c2_pen |", "|---|---|---|---|---|"]
        for row in rows:
            g = G[h][row]; n = len(g)
            md.append(f"| {row} | " + " | ".join(f"{sum(m[f] for m in g.values()) / n:.2f}" if n else "-" for f in ("a_push", "b_tilt", "c1_pen5", "c2_pen")) + " |")
        md.append("")

    def pooled(pairs, hands):
        n = x = y = b10 = b01 = 0
        for h in hands:
            for ra, rb in pairs:
                nn, xa, yb, c10, c01, _ = paired(G[h][ra], G[h][rb]); n += nn; x += xa; y += yb; b10 += c10; b01 += c01
        return {"pairs": n, "a_ok": x, "b_ok": y, "n10": b10, "n01": b01, "p": PA.mcnemar(b10, b01)}
    nh = [h for h in a.hands if h not in FS2_BWA]; bwa = [h for h in a.hands if h in FS2_BWA]
    groups = [(h, [h]) for h in a.hands] + [("pooled B/W/A", bwa), ("pooled 5 NH hands", nh), ("pooled all 8 hands", list(a.hands))]
    line = lambda name, r: f"| {name} | {r['pairs']} | {r['a_ok']} | {r['b_ok']} | {r['n10']} | {r['n01']} | {r['p']:.4g} |"
    md += ["## MAIN: FS v2 vs BW-1 100k raw, seed-paired, pooled over seeds s0-s2 (exact McNemar, paired by set and episode)", "",
           "| hand | pairs | FS ok | BW-1 ok | n10 (FS only) | n01 (BW-1 only) | p |", "|---|---|---|---|---|---|---|"]
    for name, hs in groups:
        r = pooled(list(zip(FS, CT)), [h for h in hs]); res["main"][name] = r; md.append(line(name, r))
    md += ["", "## Per seed (alongside)", "", "| seed | hand | pairs | FS ok | BW-1 ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
    for k in range(3):
        for name, hs in [(h, [h]) for h in a.hands] + [("pooled all 8 hands", list(a.hands))]:
            r = pooled([(FS[k], CT[k])], hs); res["per_seed"][f"s{k} | {name}"] = r; md.append(f"| s{k} " + line(name, r))
    md += ["", "## Reference rows (report only): each FS v2 seed vs reference, per hand", "",
           "| comparison | hand | pairs | FS ok | ref ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
    for ref in refs + ["kite"]:
        for k in range(3):
            for h in (bwa if ref == "kite" else a.hands):
                r = pooled([(FS[k], ref)], [h]); res["refs"][f"{FS[k]} vs {ref} | {h}"] = r
                md.append(f"| {FS[k]} vs {ref} " + line(h, r))
    md += ["", "## Crashes", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); json.dump(res | {"crashed": crashed}, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / (a.report.stem + "_per_run.csv"), "w", newline="") as f:
        if per_run:
            keys = list(dict.fromkeys(k for r in per_run for k in r))
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select", "report", "part2", "part3", "exp6", "newhand", "e6nh", "fs2"]); ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True); ap.add_argument("--rows", nargs="*", default=[])
    ap.add_argument("--ref", default="bnew_tail_s0"); ap.add_argument("--candidate", default=None)
    ap.add_argument("--hands", nargs="+", default=["barrett", "wuji", "allegro"]); ap.add_argument("--title", default="BW-1 report (s5000000)")
    ap.add_argument("--pairs", nargs="*", default=[]); ap.add_argument("--ref2", default="bnew_tail_s0_wrist15")
    ap.add_argument("--extra-root", nargs="*", default=[], help="exp6: HAND=DIR:SET, a second episode set for that hand")
    ap.add_argument("--set-name", default="8000000", help="exp6: name of the --out-root episode set")
    ap.add_argument("--offline", default=None, help="newhand: offline guard json (corr_mm) for the exploratory link")
    ap.add_argument("--base-root", default=None, help="e6nh: NH stage 2 output root (its bnew_tail_s0 runs = the base)")
    ap.add_argument("--e6-ref", default="e6_open_s1", help="fs2: the exp-6 reference row (amendment ~07:45: e6_open_s1)")
    a = ap.parse_args()
    {"select": select, "report": report, "part2": part2, "part3": part2, "exp6": exp6, "newhand": newhand, "e6nh": e6nh, "fs2": fs2}[a.mode](a)


if __name__ == "__main__":
    main()
