"""NH2 Part C readout (docs/nh2_live_plan.md, Shadow live; written before any Shadow live result). Exploratory, no test:
per row successes / 100, Wilson 95 % and the team's new-hand table (bw1/readout.py nh_table: failure stages, finger closing,
wrist step); Spearman over the 8 rows between Shadow's offline near-goal corr_mm (docs/shadow_stage1_all.json, x1) and live
success; the 8 rows' NH2 Part-A totals next to it for context. Crashes listed and left out.
    python scripts/eval_new_models/nh2c_readout.py --out-root <NH2 out>/s11000000 --report <report.md>"""
import argparse, importlib.util, json
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("ro", REPO / "scripts/closed_loop_sim/bw1/readout.py")
RO = importlib.util.module_from_spec(_s); _s.loader.exec_module(RO); PA = RO.PA
ROWS = ["bnew_tail_s0", "bnew_tail_s1", "bnew_tail_s2", "bw1_s0", "bw1_s1", "bw1_s2", "bw1_s3", "cf3e_s0"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-root", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    a = ap.parse_args(); R = a.out_root / "runs"; G, crashed = {}, []
    for r in ROWS:
        G[r], c = RO.nh_load(R, "shadow", r); crashed += [f"shadow {x}" for x in c]
    partA = json.loads((REPO / "docs/nh2_readout.json").read_text())["partA"]
    off = json.loads((REPO / "docs/shadow_stage1_all.json").read_text())["results"]["shadow"]["x1"]
    md = ["# NH2 Part C: Shadow live (fresh set s11000000, exploratory)", "", "Plan: docs/nh2_live_plan.md (Part C, amendment 2026-12-08).", "",
          "| row | successes | Wilson 95 % | offline corr_mm x1 | NH2 Part A total /500 |", "|---|---|---|---|---|"]
    res = {"rows": {}}
    for r in ROWS:
        k, n = sum(m["success"] for m in G[r].values()), len(G[r]); lo, hi = PA.wilson(k, n) if n else (float("nan"),) * 2
        tot = sum(v["ok"] for v in partA[r].values()); res["rows"][r] = {"ok": k, "n": n, "wilson95": [lo, hi], "offline_corr_mm": off[r]["corr_mm"]}
        md.append(f"| {r} | {k}/{n} | {100*lo:.0f}-{100*hi:.0f} % | {off[r]['corr_mm']:.2f} | {tot} |")
    x = [off[r]["corr_mm"] for r in ROWS]; y = [res["rows"][r]["ok"] / max(1, res["rows"][r]["n"]) for r in ROWS]
    rho, p = RO._spearman(x, y); res["spearman_offline_live"] = {"rho": rho, "p": p}
    md += ["", f"Spearman over the 8 rows, offline corr_mm x1 vs live success: rho {rho:.3f}, p {p:.3g} (exploratory).", ""]
    md += RO.nh_table("shadow", G, ROWS) + ["", "## Crashes (left out)", ""] + ([f"- {c}" for c in crashed] or ["- none"])
    res["crashed"] = crashed
    a.report.write_text("\n".join(md) + "\n"); json.dump(res, open(a.report.with_suffix(".json"), "w"), indent=1, default=float); print("\n".join(md[:16]))


if __name__ == "__main__":
    main()
