"""NH F0 (docs/newhand_live_proposal.md): compare the F0 runs made before and after the KITE patch (f0_runs: <root>/before, <root>/after).
Npz / csv files must be byte-identical; score / adapter json equal after removing paths and decoder_ms_per_control_step.
Usage: python f0_compare.py <root>  (writes <root>/f0_compare.json)"""
import json, sys, hashlib
from pathlib import Path
import numpy as np
root = Path(sys.argv[1]); B, A = root / "before", root / "after"
TIMING = ("step_ms", "time", "sec", "elapsed", "ms")
def norm(o, path=""):
    if isinstance(o, dict):
        return {k: norm(v, path + "/" + k) for k, v in o.items()
                if not any(t in k.lower() for t in TIMING) and not (path.endswith("step_ms") or "timing" in path)}
    if isinstance(o, list): return [norm(v, path) for v in o]
    if isinstance(o, str): return o.replace("/nh/f0/before/", "/nh/f0/X/").replace("/nh/f0/after/", "/nh/f0/X/").replace("/wt_f0base/", "/CODE/").replace("/wt_nh/", "/CODE/")
    return o
rep = {}
for d in sorted(p.parent for p in B.rglob("scores_placing_*.json")):
    rel = d.relative_to(B); a = A / rel; r = {}
    for f in sorted(d.iterdir()):
        if f.is_dir() or f.suffix in (".mp4", ".log", ".txt") or f.name == "j1_step_ms.npy": continue
        g = a / f.name
        if f.suffix == ".json":
            same = norm(json.loads(f.read_text())) == norm(json.loads(g.read_text()))
            r[f.name] = "equal (paths/timing excluded)" if same else "DIFFERENT"
        else:
            r[f.name] = "byte-identical" if f.read_bytes() == g.read_bytes() else "DIFFERENT"
    for f in sorted((d / "lag").glob("*")) if (d / "lag").exists() else []:
        r["lag/" + f.name] = "byte-identical" if f.read_bytes() == (a / "lag" / f.name).read_bytes() else "DIFFERENT"
    sc = json.loads((d / next(x.name for x in d.glob("scores_placing_*.json"))).read_text())
    rep[str(rel)] = r
bad = {k: {f: v for f, v in r.items() if v == "DIFFERENT"} for k, r in rep.items()}
bad = {k: v for k, v in bad.items() if v}
print(json.dumps({"runs": len(rep), "different": bad, "files_compared": sorted({f for r in rep.values() for f in r})}, indent=1))
json.dump({"runs": rep, "different": bad}, open(root / "f0_compare.json", "w"), indent=1)
