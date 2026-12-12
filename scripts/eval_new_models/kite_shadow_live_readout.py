"""KITE row on Shadow live (docs/nh2_live_plan.md, amendment 2026-12-11; written before any KITE-row result). Descriptive
(grade C): the 8 GET rows' Shadow results on s11000000 were read on Dec 8 (docs/nh2_shadow_readout.md).
Per row successes / 100 with Wilson 95 % and the new-hand failure table (bw1/readout.py nh_table); KITE (B4-Shadow, row
kite_b4) vs each GET row on the same episodes: discordant counts, exact two-sided McNemar p (no correction: descriptive)
and the paired difference with Newcombe's 95 % interval (leap_readout.newcombe_paired). Crashes listed and left out;
> 2 % crashes in the KITE row stops the comparison.
    python scripts/eval_new_models/kite_shadow_live_readout.py --out-root <nh2_shadow>/s11000000 --report docs/kite_shadow_live_readout.md"""
import argparse, importlib.util, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("ro", REPO / "scripts/closed_loop_sim/bw1/readout.py")
RO = importlib.util.module_from_spec(_s); _s.loader.exec_module(RO)
_l = importlib.util.spec_from_file_location("lr", HERE / "leap_readout.py")
LR = importlib.util.module_from_spec(_l); _l.loader.exec_module(LR)
GET_DEFAULT = ["bnew_tail_s0", "bnew_tail_s1", "bnew_tail_s2", "bw1_s0", "bw1_s1", "bw1_s2", "bw1_s3", "cf3e_s0"]
KITE_DEFAULT = "kite_b4"


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-root", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    # LEAP (docs/leap_live_plan.md, amendment 2026-12-12): --hand leapnom --kite-row kite_b0ds --get-rows cf3e_s0 bnew_tail_s1 bw1_s2 rt1_s0
    ap.add_argument("--hand", default="shadow"); ap.add_argument("--kite-row", default=KITE_DEFAULT); ap.add_argument("--get-rows", nargs="+", default=GET_DEFAULT)
    ap.add_argument("--title", default="Shadow live: KITE row (B4-Shadow) next to the GET rows, s11000000")
    ap.add_argument("--note", default="Plan: docs/nh2_live_plan.md (Part C; KITE row by amendment 2026-12-11). Descriptive (C): the GET rows' results on\nthese episodes were read on Dec 8.")
    a = ap.parse_args(); R = a.out_root / "runs"; G, crashed = {}, {}; GET, KITE, H = a.get_rows, a.kite_row, a.hand
    for r in GET + [KITE]:
        G[r], crashed[r] = RO.nh_load(R, H, r)
    n_k = len(G[KITE]) + len(crashed[KITE]); stopped = bool(n_k == 0 or len(crashed[KITE]) / n_k > 0.02)
    res = {"rows": {}, "vs_kite": {}, "crashed": crashed, "stopped": stopped}
    md = [f"# {a.title}", "", a.note, "", "## Successes / 100 (Wilson 95 %)", "", "| row | successes | Wilson 95 % |", "|---|---|---|"]
    for r in [KITE] + GET:
        g = G[r]; n = len(g); k = sum(m["success"] for m in g.values()); lo, hi = LR.wilson(k, n)
        res["rows"][r] = {"n": n, "k": k, "wilson": [lo, hi], "crashed": len(crashed[r])}
        md.append(f"| {r} | {k}/{n} | {100 * lo:.0f}-{100 * hi:.0f} % |")
    md += ["", f"## KITE ({KITE}) vs each GET row, same episodes", "",
           "| GET row | pairs | only KITE | only GET | KITE − GET (points, Newcombe 95 %) | exact McNemar p |", "|---|---|---|---|---|---|"]
    if stopped:
        md.append("| STOPPED: KITE row crashes > 2 % | | | | | |")
    else:
        for r in GET:
            eps = sorted(set(G[KITE]) & set(G[r]))
            s = [(G[KITE][e]["success"], G[r][e]["success"]) for e in eps]
            a_, b_ = sum(x and y for x, y in s), sum(x and not y for x, y in s)
            c_, d_ = sum(y and not x for x, y in s), sum(not x and not y for x, y in s)
            lo, hi = LR.newcombe_paired(a_, b_, c_, d_) if eps else (float("nan"),) * 2
            p = mcnemar_exact(b_, c_); diff = (b_ - c_) / len(eps) if eps else float("nan")
            res["vs_kite"][r] = {"pairs": len(eps), "both": a_, "only_kite": b_, "only_get": c_, "neither": d_,
                                 "diff": diff, "newcombe": [lo, hi], "p_exact": p}
            md.append(f"| {r} | {len(eps)} | {b_} | {c_} | {100 * diff:+.0f} [{100 * lo:+.0f}, {100 * hi:+.0f}] | {p:.3g} |")
    md += ["", "## Failure stages (bw1/readout.py nh_table)", ""] + RO.nh_table(H, G, [KITE] + GET)
    md += ["", "## Crashes (left out)", ""] + ([f"- {x}" for r in [KITE] + GET for x in crashed[r]] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); a.report.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str))
    print("\n".join(md[:40]))


if __name__ == "__main__":
    main()
