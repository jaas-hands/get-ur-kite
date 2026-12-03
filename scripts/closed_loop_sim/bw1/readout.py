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
  d1bv (s7000000):      python readout.py d1bv --out-root ASSEMBLED --report D1BV.md --title ...  (D1-bv live check, report only)
  report (s5000000):    python readout.py report --out-root OUT --report REPORT.md --rows ROW ... --ref bnew_tail_s0
                          --candidate ROW
      per hand: success, Wilson 95 %, exact McNemar of every row vs the reference (paired, same episodes), failure stages,
      lag (contact-before), finger closing after touch, max wrist step, flags. SUCCESS = candidate better than the reference on
      Wuji or Barrett (p < 0.05), not significantly worse on either, and Allegro success not below the reference's.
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


D1 = ["d1bv_s0", "d1bv_s1", "d1bv_s2"]


def d1bv(a):
    """D1-bv live check (bw1-train docs/bw1_part2_proposal.md amendment 2026-12-03, Aryan's go), REPORT ONLY, fixed before any
    run. s7000000, Barrett / Wuji / Allegro, eps 0-99. --out-root: the ASSEMBLED root (d1bv_assemble.py: the new d1bv rows +
    the part-2 rows kite / bnew_tail_s0 / bw1_s2_100k_raw / bw1_s3_100k_raw, reused, one checkpoint sha per row).
    Rows d1bv_s0-s2 = d1_bv_long_hf{,_s1,_s2} best.pt, picked on SOURCE VALIDATION (val macro success, then macro contact_mm;
    steps 92.5k / 97.5k / 87.5k); BW-1 rows are fixed 100k raw snapshots, B-new+tail s0 its predeclared final step.
      Per hand: the per-row table (success, Wilson, failure stages c/g/l/ca/s, touch->close, flex after touch, wrist step,
      c2_pen, d_clamp), each D1-bv seed and the 3-seed mean.
      Exact McNemar, paired by episode, vs bw1_s2_100k_raw, bnew_tail_s0 and KITE: each D1-bv seed; D1-bv pooled over the 3
      seeds (discordant pairs summed over seeds; each reference episode then enters 3 times); per hand and pooled over B / W / A.
      Crashes listed and left out. No pass / fail line."""
    R = a.out_root / "runs"; refs = ["bw1_s2_100k_raw", "bnew_tail_s0", "kite"]
    rows = D1 + ["bw1_s2_100k_raw", "bw1_s3_100k_raw", "bnew_tail_s0", "kite"]
    md = [f"# {a.title}", "", "Report only: no automatic verdict. D1-bv rows are best.pt picked on SOURCE VALIDATION (val macro "
          "success, then macro contact_mm; steps 92.5k / 97.5k / 87.5k); BW-1 rows are fixed 100k raw snapshots; B-new+tail s0 is "
          "its predeclared final step.", ""]
    crashed, res, per_run, G = [], {}, [], {}
    for h in a.hands:
        G[h] = {}
        for row in rows:
            G[h][row], c = load(R, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "episode": e, **{k: v for k, v in m.items() if k != "cb"}} for e, m in G[h][row].items()]
        md += table(h, G[h], rows)
        ks = [sum(m["success"] for m in G[h][r].values()) for r in D1]
        res.setdefault(h, {})["d1bv_mean"] = float(np.mean(ks)); md += ["", f"D1-bv 3-seed mean: {np.mean(ks):.1f} successes (seeds {ks})", ""]
    md += ["## Exact McNemar, paired by episode (report only)", "",
           "| reference | hand(s) | D1-bv | pairs | D1-bv ok | ref ok | n10 (D1 only) | n01 (ref only) | p |", "|---|---|---|---|---|---|---|---|---|"]
    for ref in refs:
        for name, hs in [(h, [h]) for h in a.hands] + [("pooled B/W/A", list(a.hands))]:
            for d1 in D1 + ["pooled s0-s2"]:
                n = x = y = n10 = n01 = 0
                for h in hs:
                    for r in (D1 if d1 == "pooled s0-s2" else [d1]):
                        nn, xx, yy, b10, b01, _ = paired(G[h][r], G[h][ref]); n += nn; x += xx; y += yy; n10 += b10; n01 += b01
                p = PA.mcnemar(n10, n01); res.setdefault("mcnemar", {})[f"{ref}|{name}|{d1}"] = {"pairs": n, "d1_ok": x, "ref_ok": y, "n10": n10, "n01": n01, "p": p}
                md.append(f"| {ref} | {name} | {d1} | {n} | {x} | {y} | {n10} | {n01} | {p:.4g} |")
    md += ["", "## Crashes", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); json.dump(res | {"crashed": crashed}, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / (a.report.stem + "_per_run.csv"), "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=list(per_run[0].keys())); w.writeheader(); w.writerows(per_run)
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["select", "report", "part2", "part3", "d1bv"]); ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True); ap.add_argument("--rows", nargs="*", default=[])
    ap.add_argument("--ref", default="bnew_tail_s0"); ap.add_argument("--candidate", default=None)
    ap.add_argument("--hands", nargs="+", default=["barrett", "wuji", "allegro"]); ap.add_argument("--title", default="BW-1 report (s5000000)")
    ap.add_argument("--pairs", nargs="*", default=[]); ap.add_argument("--ref2", default="bnew_tail_s0_wrist15")
    a = ap.parse_args()
    {"select": select, "report": report, "part2": part2, "part3": part2, "d1bv": d1bv}[a.mode](a)


if __name__ == "__main__":
    main()
