"""Tables from divergence.json / replay summary.json (lift-failure checks, fresh s2000000)."""
import json, sys
from pathlib import Path
O = Path(sys.argv[1]); md = []
K = ["touch_delay", "close_after_touch", "obj_mm_at_close", "flex_max_deg", "d_flex_at_kite_touch", "d_flex_at_kite_close", "onset10", "onset20"]
for hand in ("barrett", "wuji"):
    for s in ("bnew_tail_s0", "cf3e_long_hf"):
        f = O / f"div_{hand}_{s}" / "divergence.json"
        if not f.exists(): continue
        d = json.loads(f.read_text())
        md += [f"\n### Divergence {hand} {s} vs KITE (n {d['n_eps']}, decoder ok {d['decoder_success']}, KITE ok {d['kite_success']})",
               f"KITE reference medians: {d['kite_reference_medians']}", "",
               "| subset | quantity | median ok | median fail | AUC (fail higher) | p | n fail/ok |", "|---|---|---|---|---|---|---|"]
        for sub in ("all", "kite_solved"):
            b = d[sub]
            for k in K:
                a = b["auc"][k]
                md.append(f"| {sub} (ok {b['n_success']}/fail {b['n_fail']}) | {k} | {b['median_success'][k]} | {b['median_fail'][k]} | "
                          + (f"{a['auc_fail_higher']} | {a['p']} | {a['n_fail']}/{a['n_ok']} |" if a else "- | - | - |"))
P = ["approach(<-3)", "pre(-3..-1)", "contact(0..2)", "after(>2)"]
Q = ["pos_vs_kite_mm_mean", "gain_t_median", "flex_diff_deg_mean", "flex_absdiff_deg_mean", "gain_flex_median"]
for hand in ("barrett", "wuji"):
    f = O / f"replay_{hand}" / "summary.json"
    if not f.exists(): continue
    d = json.loads(f.read_text())
    md += [f"\n### Replay {hand}: self-check max |dq| {d['selfcheck_max_abs_dq']}; adaptation {d['adaptation']}"]
    for run, R in d["by"].items():
        md += [f"\n#### run {run}; multistart {R['_multistart']}; KITE step rot mean {R['_kite_step_rot_deg_mean']}", "",
               "| decoder | phase | ok/fail | n | pos_vs_kite mm | gain_t | flex_diff deg | flex_absdiff deg | gain_flex | rot_vs_kite deg mean (all ok / all failed) |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for n, D in R.items():
            if n.startswith("_"): continue
            rv = f"{(D['success_eps'] or {}).get('mean')} / {(D['failed_eps'] or {}).get('mean')}"
            for ph in P:
                for lab, key in (("ok", "pos_fingers_success"), ("fail", "pos_fingers_failed")):
                    x = D[key][ph]
                    if not x: md.append(f"| {n} | {ph} | {lab} | 0 | | | | | | |"); continue
                    md.append(f"| {n} | {ph} | {lab} | {x['n']} | " + " | ".join(str(x[q]) for q in Q) + f" | {rv} |")
        # per phase rot_vs_kite from frames
    fr = json.loads((O / f"replay_{hand}" / "frames.json").read_text())
    import numpy as np
    md += ["", f"rot_vs_kite (deg, mean) per phase, ok vs failed ({hand}):", "", "| run | decoder | phase | ok | failed |", "|---|---|---|---|---|"]
    ph = {"approach(<-3)": lambda r: r < -3, "pre(-3..-1)": lambda r: -3 <= r < 0, "contact(0..2)": lambda r: 0 <= r <= 2, "after(>2)": lambda r: r > 2}
    for run in sorted({r["run"] for r in fr}):
        R = [r for r in fr if r["run"] == run]
        for n in [k[:-len("_rot_vs_kite_deg")] for k in R[0] if k.endswith("_rot_vs_kite_deg")]:
            for p, c in ph.items():
                v = lambda ok: [r[f"{n}_rot_vs_kite_deg"] for r in R if c(r["rel_first_contact"]) and r["success"] == ok]
                m = lambda x: f"{np.mean(x):.2f} (n {len(x)})" if x else "-"
                md.append(f"| {run} | {n} | {p} | {m(v(True))} | {m(v(False))} |")
        ms = [k for k in R[0] if k.endswith("_ms_split")]
        for k in ms:
            sp = lambda ok: [r[k] for r in R if r["success"] == ok]
            md.append(f"| {run} | {k[:-9]} multistart split share | all | {np.mean(sp(True)) if sp(True) else '-':.3} | {np.mean(sp(False)) if sp(False) else '-':.3} |")
(O / "REPORT.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
