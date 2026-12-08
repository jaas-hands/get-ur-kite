"""Readout for docs/rt1_eval_plan.md, written before any rt1 result. Reuses readout.py (offline table, Barrett episodes, Wilson,
exact McNemar) with the rt1 rows added, and the new-family json of run_new_family_eval.py.
  A offline kite_code: rt1_s0 / rt1_s2 next to their parents bw1_s0 / bw1_s2 (and the existing rows), descriptive.
  B Shadow (stage-1 records) + 7 external hands, x1 and x3: corr_mm with the paired bootstrap difference to the same-seed
    parent (rt1_s0 - bw1_s0, rt1_s2 - bw1_s2), 95 % interval. Validation records: report only.
  C Barrett shipped 0-99, recorded intents, 1 call per step, mjlab: successes, Wilson 95 %; primary pairs rt1_s0 vs bw1_s0 and
    rt1_s2 vs bw1_s2 (exact McNemar, two-sided, per seed, never pooled); vs KITE reported. Shipped episodes: descriptive.
    python scripts/eval_new_models/rt1_readout.py [--out /home/simte/GETyourKITE/outputs/new_models]"""
import argparse, importlib.util, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("ro", HERE / "readout.py"); RO = importlib.util.module_from_spec(_s); _s.loader.exec_module(RO)
RO.ROWS = RO.ROWS + ["rt1_s0", "rt1_s2"]
PAIRS = [("rt1_s0", "bw1_s0"), ("rt1_s2", "bw1_s2")]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--main", type=Path, default=Path("/home/simte/GETyourKITE")); ap.add_argument("--out", type=Path)
    a = ap.parse_args(); a.out = a.out or a.main / "outputs/new_models"
    off, cl = RO.offline(a.out, a.main), RO.closed_loop(a.out, a.main)
    pairs = {f"{x} vs {y}": RO.mcnemar(RO.episodes(a.out / "barrett_mjlab100" / x / "cf3e"), RO.episodes(a.out / "barrett_mjlab100" / y / "cf3e")) for x, y in PAIRS}
    L = ["# RT-1 (rt1_s0, rt1_s2) under the CF-3e protocol", "", "Plan: docs/rt1_eval_plan.md.", "", RO.md(off, cl),
         "## C, primary pairs (Barrett, exact McNemar, per seed)", "", "| pair | episodes | only rt1 | only BW-1 | p |", "|---|---|---|---|---|"]
    L += [f"| {k} | {t['episodes']} | {t['only_a']} | {t['only_b']} | {t['p_exact']:.3g} |" for k, t in pairs.items()]
    nf = a.out / "rt1" / "new_family.json"; fam = None
    if nf.exists():
        fam = json.loads(nf.read_text())["results"]
        L += ["", "## B, Shadow (stage-1 records) and the external hands: corr_mm, rt1 minus same-seed BW-1 [95 %] (validation)", "",
              "| hand | start | bw1_s0 | rt1_s0 | rt1_s0 - bw1_s0 | bw1_s2 | rt1_s2 | rt1_s2 - bw1_s2 |", "|---|---|---|---|---|---|---|---|"]
        for h, byx in fam.items():
            for x, F in byx.items():
                c = []
                for r, p in PAIRS:
                    d = F[r].get(f"minus_{p}") or {}
                    c += [f"{F[p]['corr_mm']:.2f}", f"{F[r]['corr_mm']:.2f}", f"{d['mean_diff']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]" if d else "-"]
                L.append(f"| {h} | {x} | " + " | ".join(c) + " |")
    rep = "\n".join(L) + "\n"; d = a.out / "rt1"; d.mkdir(parents=True, exist_ok=True)
    (d / "readout.md").write_text(rep); (d / "readout.json").write_text(json.dumps({"offline": off, "closed_loop": cl, "pairs": pairs, "new_family": fam}, indent=1, default=float))
    print(rep)


if __name__ == "__main__":
    main()
