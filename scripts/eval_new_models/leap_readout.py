"""LEAP live readout (docs/leap_live_plan.md, written before any s13000000 result). Per hand and row: successes / 100 with
Wilson 95 % and the team's new-hand table (bw1/readout.py nh_table: failure stages); per variant and row the paired
difference in success to the nominal hand (same row, same episodes) with Newcombe's 95 % interval for paired proportions
(method 10, Wilson based); seeds are not pooled. Named test (amendment 2026-12-10 02:00): the paired drop for cf3e_s0 and
bw1_s2, no margin. Crashes listed and left out; > 2 % crashes in a hand stops its readout.
    python scripts/eval_new_models/leap_readout.py --out-root <leap_live>/s13000000 --report docs/leap_live_readout.md"""
import argparse, importlib.util, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
_s = importlib.util.spec_from_file_location("ro", REPO / "scripts/closed_loop_sim/bw1/readout.py")
RO = importlib.util.module_from_spec(_s); _s.loader.exec_module(RO); PA = RO.PA
ROWS = ["cf3e_s0", "bnew_tail_s1", "bw1_s2", "rt1_s0"]
NOM = "leapnom"
HANDS = {"leapnom": "nominal LEAP", "leapfs": "middle finger removed", "leapjc": "3-joint index, middle + ring removed, 2-joint thumb",
         "leapgeo": "unseen geometry, no index, no thumb", "leapcomb": "ring + thumb only, new geometry"}


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def newcombe_paired(a, b, c, d, z=1.959964):
    """95 % interval for p1 - p2 of paired binary data (Newcombe 1998, method 10). a: both succeed, b: 1 only, c: 2 only,
    d: neither (1 = variant, 2 = nominal)."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z); l2, u2 = wilson(a + c, n, z)
    num = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if num == 0 else (a * d - b * c) / math.sqrt(num)
    if a * d - b * c > 0:  # Newcombe's continuity-free correction of phi
        phi = max(0.0, a * d - b * c - n / 2) / math.sqrt(num) if num else 0.0
    dlt = math.sqrt((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    eps = math.sqrt((u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2)
    return p1 - p2 - dlt, p1 - p2 + eps


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-root", type=Path, required=True); ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--hands", nargs="+", default=list(HANDS))
    a = ap.parse_args(); R = a.out_root / "runs"
    G, crashed, stopped = {}, {}, []
    for h in a.hands:
        G[h], crashed[h] = {}, []
        for r in ROWS:
            G[h][r], c = RO.nh_load(R, h, r); crashed[h] += [f"{r} {x}" for x in c]
        tot = sum(len(G[h][r]) + 0 for r in ROWS) + len(crashed[h])
        if tot and len(crashed[h]) / tot > 0.02:
            stopped.append(h)
    res = {"hands": {}, "crashed": crashed, "stopped": stopped}
    md = ["# LEAP live: recorded intents, fresh set s13000000", "", "Plan: docs/leap_live_plan.md (named test: amendment 2026-12-10 02:00, no margin).", "",
          "## Successes / 100 (Wilson 95 %)", "", "| hand | " + " | ".join(ROWS) + " |", "|---|" + "---|" * len(ROWS)]
    for h in a.hands:
        cells = []
        res["hands"][h] = {}
        for r in ROWS:
            k, n = sum(m["success"] for m in G[h][r].values()), len(G[h][r]); lo, hi = wilson(k, n)
            res["hands"][h][r] = {"ok": k, "n": n, "wilson95": [lo, hi]}
            cells.append(f"{k}/{n} ({100*lo:.0f}-{100*hi:.0f} %)" if n else "–")
        md.append(f"| {h} ({HANDS[h]}){' STOPPED: crashes' if h in stopped else ''} | " + " | ".join(cells) + " |")
    if NOM in a.hands:
        md += ["", "## Paired difference to the nominal hand (variant − nominal, percentage points, Newcombe 95 %)", "",
               "| variant | " + " | ".join(ROWS) + " |", "|---|" + "---|" * len(ROWS)]
        for h in a.hands:
            if h == NOM or h in stopped:
                continue
            cells = []
            for r in ROWS:
                eps = sorted(set(G[h][r]) & set(G[NOM][r]))
                if not eps:
                    cells.append("–"); continue
                v = [bool(G[h][r][e]["success"]) for e in eps]; w = [bool(G[NOM][r][e]["success"]) for e in eps]
                A = sum(x and y for x, y in zip(v, w)); B = sum(x and not y for x, y in zip(v, w))
                C = sum(y and not x for x, y in zip(v, w)); D = len(eps) - A - B - C
                lo, hi = newcombe_paired(A, B, C, D); dd = (B - C) / len(eps)
                res["hands"][h][r]["paired_vs_nominal"] = {"n": len(eps), "diff": dd, "ci95": [lo, hi], "discordant": [B, C]}
                cells.append(f"{100*dd:+.0f} [{100*lo:+.0f}, {100*hi:+.0f}]" + (" *" if r in ("cf3e_s0", "bw1_s2") else ""))
            md.append(f"| {h} | " + " | ".join(cells) + " |")
        md += ["", "\\* named in advance (CF-3e s0, the delivered decoder; BW-1 s2, NH2's best row). The others are descriptive."]
    md += ["", "## Failure stages (bw1/readout.py nh_table)", ""]
    for h in a.hands:
        md += [f"### {h}", ""] + RO.nh_table(h, G[h], ROWS) + [""]
    md += ["## Crashes (left out)", ""] + ([f"- {h}: {x}" for h in a.hands for x in crashed[h]] or ["- none"])
    a.report.write_text("\n".join(md) + "\n"); json.dump(res, open(a.report.with_suffix(".json"), "w"), indent=1, default=float)
    print("\n".join(md[:30]))


if __name__ == "__main__":
    main()
