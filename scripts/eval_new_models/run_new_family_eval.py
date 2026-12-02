"""Run new_family_eval.py from the worktree root with the KITE-root mapping of run_predict_j1.py (checkpoint configs hold
other machines' paths). Usage: python scripts/eval_new_models/run_new_family_eval.py --out ... [args of new_family_eval.py]"""
import os, runpy, sys
wt = os.getcwd(); sys.path.insert(0, os.path.join(wt, "src"))
from getkite.decoder import paths
OLD = ("/home/asv48/code/uni-kite/KITE", "/opt/gk/kite"); NEW = os.environ["KITE_ROOT"]; _e = paths.expand
def _m(v):
    if isinstance(v, str):
        for o in OLD:
            if v == o or v.startswith(o + "/"): return NEW + v[len(o):]
    return v
paths.expand = lambda obj: (lambda r: {k: _m(v) for k, v in r.items()} if isinstance(r, dict) else _m(r))(_e(obj))
script = os.path.join(wt, "scripts/eval_new_models/new_family_eval.py"); sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
