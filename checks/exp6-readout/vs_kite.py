import importlib.util, sys
from pathlib import Path
from types import SimpleNamespace
S = Path(sys.argv[1]); R = S / "wt_e6/scripts/closed_loop_sim/bw1/readout.py"
sp = importlib.util.spec_from_file_location("ro", R); ro = importlib.util.module_from_spec(sp); sp.loader.exec_module(ro)
a = SimpleNamespace(out_root=S / "e6/out8", set_name="8000000", extra_root=[f"wuji={S}/e6/out91:9100000"])
rows = [f"e6_{k}_s{s}" for s in range(3) for k in ("open", "ctl")] + [f"bnew_tail_s{s}" for s in range(3)]
md = ["## Each row vs KITE (exact McNemar, paired by set and episode; same per-run metrics as the main readout)", "",
      "| row | hand | n | row ok | kite ok | n10 | n01 | p |", "|---|---|---|---|---|---|---|---|"]
for h in ("barrett", "wuji", "allegro"):
    K, _ = ro.load_sets(a, h, "kite")
    for r in rows:
        G, _ = ro.load_sets(a, h, r); nn, x, y, b10, b01, pp = ro.paired(G, K)
        md.append(f"| {r} | {h} | {nn} | {x} | {y} | {b10} | {b01} | {pp:.4g} |")
print("\n".join(md))
