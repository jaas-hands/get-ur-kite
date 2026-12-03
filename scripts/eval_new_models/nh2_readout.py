"""NH2 readout (docs/nh2_live_plan.md), written before any s11000000 result was read. Uses the team's readout functions
(scripts/closed_loop_sim/bw1/readout.py: load / table for KITE's hands with KITE's run as lag reference, nh_load / nh_table
for new hands, paired, PA.mcnemar / PA.wilson) with NH2's rows.

  Part A (new hands): primary P1 = BW-1 (s2 + s3) vs B-new + tail s0, exact McNemar, discordant pairs summed over the 5
    hands and both seeds, two-sided (replicates NH's P1). Secondary, report only: every row vs CF-3e s0 and vs B-new + tail
    s0, per hand and pooled over the 5 hands; per-hand tables (success, Wilson, failure stages, finger closing, wrist step).
  Part B (Barrett / Wuji / Allegro): secondary, report only: every row vs KITE, vs CF-3e s0 and vs B-new + tail s0 per hand;
    per-hand tables with lag.
  Exploratory: Spearman per new hand between the offline near-goal corr_mm (docs/shadow_stage1_all.json, x1) and live success.
  Crashes are listed and left out of every test.

    python scripts/eval_new_models/nh2_readout.py --out-root <NH2 out>/s11000000 --report <NH2 out>/NH2.md
"""
import argparse, csv, importlib.util, json
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("ro", REPO / "scripts/closed_loop_sim/bw1/readout.py")
RO = importlib.util.module_from_spec(_s); _s.loader.exec_module(RO); PA = RO.PA
ROWS = ["bnew_tail_s0", "bnew_tail_s1", "bnew_tail_s2", "bw1_s0", "bw1_s1", "bw1_s2", "bw1_s3", "cf3e_s0"]
NEW, KITE_HANDS = ["inspire", "aero", "sharpa", "metahand", "schunk"], ["barrett", "wuji", "allegro"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-root", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--offline", type=Path, default=REPO / "docs/shadow_stage1_all.json"); a = ap.parse_args()
    R = a.out_root / "runs"; G, crashed, per_run, res = {}, [], [], {"partA": {}, "partB": {}}
    for h in NEW + KITE_HANDS:
        rows = ROWS + (["kite"] if h in KITE_HANDS else []); G[h] = {}
        for row in rows:
            G[h][row], c = (RO.nh_load if h in NEW else RO.load)(R, h, row); crashed += [f"{h} {x}" for x in c]
            per_run += [{"hand": h, "row": row, "episode": e, **{k: v for k, v in m.items() if k not in ("cb",)}} for e, m in G[h][row].items()]

    def pooled(pairs, hands):
        n = x = y = b10 = b01 = 0
        for h in hands:
            for ra, rb in pairs:
                nn, xa, yb, c10, c01, _ = RO.paired(G[h][ra], G[h][rb]); n += nn; x += xa; y += yb; b10 += c10; b01 += c01
        return {"pairs": n, "a_ok": x, "b_ok": y, "n10": b10, "n01": b01, "p": PA.mcnemar(b10, b01)}

    md = ["# NH2: candidate seeds live on new hands and KITE's hands (fresh set s11000000)", "",
          "Plan: docs/nh2_live_plan.md. 1 decoder call per step, our J1 adapter, 100 episodes per hand and row.", ""]
    p1 = pooled([("bw1_s2", "bnew_tail_s0"), ("bw1_s3", "bnew_tail_s0")], NEW); res["P1"] = p1
    md += ["## Primary P1 (Part A): BW-1 (s2 + s3) vs B-new + tail s0, summed over the 5 new hands and both seeds", "",
           "| pairs | BW-1 ok | B-new + tail s0 ok | only BW-1 | only B-new + tail s0 | exact p |", "|---|---|---|---|---|---|",
           f"| {p1['pairs']} | {p1['a_ok']} | {p1['b_ok']} | {p1['n10']} | {p1['n01']} | {p1['p']:.4g} |", ""]
    md += ["## Part A, successes / 100 per hand (pooled = / 500)", "", "| row | " + " | ".join(NEW) + " | pooled |", "|---" * (len(NEW) + 2) + "|"]
    for r in ROWS:
        ks = [sum(m["success"] for m in G[h][r].values()) for h in NEW]; ns = [len(G[h][r]) for h in NEW]
        res["partA"][r] = {h: {"ok": k, "n": n} for h, k, n in zip(NEW, ks, ns)}
        md.append(f"| {r} | " + " | ".join(f"{k}" + ("" if n == 100 else f" (of {n})") for k, n in zip(ks, ns)) + f" | {sum(ks)} |")
    md += ["", "## Part A, secondary (report only): each row vs CF-3e s0 and vs B-new + tail s0", "",
           "| comparison | hands | pairs | a ok | b ok | only a | only b | p |", "|---|---|---|---|---|---|---|---|"]
    for ref in ("cf3e_s0", "bnew_tail_s0"):
        for r in ROWS:
            if r == ref:
                continue
            for hs in [[h] for h in NEW] + [NEW]:
                x = pooled([(r, ref)], hs); res.setdefault("secondaryA", {})[f"{r} vs {ref} | {'+'.join(hs)}"] = x
                md.append(f"| {r} vs {ref} | {'pooled' if len(hs) > 1 else hs[0]} | {x['pairs']} | {x['a_ok']} | {x['b_ok']} | {x['n10']} | {x['n01']} | {x['p']:.4g} |")
    md += ["", "## Part B, successes / 100 (KITE's hands, with KITE)", "", "| row | " + " | ".join(KITE_HANDS) + " |", "|---" * (len(KITE_HANDS) + 1) + "|"]
    for r in ROWS + ["kite"]:
        res["partB"][r] = {h: {"ok": sum(m["success"] for m in G[h][r].values()), "n": len(G[h][r])} for h in KITE_HANDS}
        md.append(f"| {r} | " + " | ".join(f"{res['partB'][r][h]['ok']}" + ("" if res['partB'][r][h]['n'] == 100 else f" (of {res['partB'][r][h]['n']})") for h in KITE_HANDS) + " |")
    md += ["", "## Part B, secondary (report only): each row vs KITE, CF-3e s0, B-new + tail s0", "",
           "| comparison | hand | pairs | a ok | b ok | only a | only b | p |", "|---|---|---|---|---|---|---|---|"]
    for ref in ("kite", "cf3e_s0", "bnew_tail_s0"):
        for r in ROWS:
            if r == ref:
                continue
            for h in KITE_HANDS:
                x = pooled([(r, ref)], [h]); res.setdefault("secondaryB", {})[f"{r} vs {ref} | {h}"] = x
                md.append(f"| {r} vs {ref} | {h} | {x['pairs']} | {x['a_ok']} | {x['b_ok']} | {x['n10']} | {x['n01']} | {x['p']:.4g} |")
    md.append("")
    for h in NEW:
        md += RO.nh_table(h, G[h], ROWS) + [""]
    for h in KITE_HANDS:
        md += RO.table(h, G[h], ROWS + ["kite"]) + [""]
    if a.offline.exists():
        off = json.loads(a.offline.read_text())["results"]
        md += ["## Exploratory: offline near-goal corr_mm (x1, 500 records per hand) vs live success, Spearman over the 8 rows", "",
               "| hand | rho | p |", "|---|---|---|"]
        for h in NEW:
            if h in off:
                x = [off[h]["x1"][r]["corr_mm"] for r in ROWS]; y = [res["partA"][r][h]["ok"] / max(1, res["partA"][r][h]["n"]) for r in ROWS]
                rho, pv = RO._spearman(x, y); res.setdefault("spearman", {})[h] = {"rho": rho, "p": pv}; md.append(f"| {h} | {rho:.3f} | {pv:.3g} |")
        md.append("")
    md += ["## Crashes (left out of every test)", ""] + ([f"- {x}" for x in crashed] or ["- none"])
    res["crashed"] = crashed
    a.report.write_text("\n".join(md) + "\n"); json.dump(res, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    with open(a.report.parent / (a.report.stem + "_per_run.csv"), "w", newline="") as f:
        if per_run:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in per_run for k in r})); w.writeheader(); w.writerows(per_run)
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
