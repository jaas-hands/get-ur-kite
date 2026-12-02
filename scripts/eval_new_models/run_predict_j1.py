"""Run scripts/decoder/predict_j1.py unchanged, mapping the KITE root stored in a checkpoint's config (the trainer's
machine) to $KITE_ROOT. Generalised from outputs/handoff_2026-12-01/run_predict_j1.py (used for CF-3e s0-s2): it also maps
Aryan's side's /opt/gk/kite (BW-1). Only kite_root / kite_ckpt-style string values are rewritten; the predictions read hands
and examples from --data, never from the training paths in the config.
    python scripts/eval_new_models/run_predict_j1.py <repo> <predict_j1 args...>"""
import os
import runpy
import sys

wt = sys.argv.pop(1)
sys.path.insert(0, os.path.join(wt, "src"))
from getkite.decoder import paths  # noqa: E402

OLD = ("/home/asv48/code/uni-kite/KITE", "/opt/gk/kite")
NEW = os.environ["KITE_ROOT"]
_expand = paths.expand


def _map(v):
    if isinstance(v, str):
        for o in OLD:
            if v == o or v.startswith(o + "/"):
                return NEW + v[len(o):]
    return v


def expand(obj):
    obj = _expand(obj)
    if isinstance(obj, dict):
        return {k: _map(v) for k, v in obj.items()}
    return obj


paths.expand = expand
script = os.path.join(wt, "scripts", "decoder", "predict_j1.py")
sys.argv[0] = script
runpy.run_path(script, run_name="__main__")
