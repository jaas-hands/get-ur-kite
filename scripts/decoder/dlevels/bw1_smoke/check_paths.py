"""BW-1 smoke (d): every path in the BW-1 configs (and the CF-3S / B-new+tail checkpoints used as references) exists after the
S3 sync. Usage: python check_paths.py <config.json> ... ; prints counts per root and exits 1 on any missing path."""
import collections, json, os, sys
from getkite.decoder import paths

miss, n = [], collections.Counter()
def walk(v):
    if isinstance(v, dict): [walk(x) for x in v.values()]
    elif isinstance(v, list): [walk(x) for x in v]
    elif isinstance(v, str) and v.startswith("/"):
        root = ("prim_x" if "/prim_x/" in v else "prim" if "/prim/" in v else "multifamily" if "/multifamily_" in v
                else "set_bridge" if "set_bridge" in v else "kite" if "/kite/" in v else "dataset_hands" if "/hands/" in v
                else "examples" if "/examples/" in v else "runs" if "/runs/" in v else "other")
        n[root] += 1
        if not os.path.exists(v): miss.append(v)
for f in sys.argv[1:]:
    c = paths.expand(json.load(open(f)))
    c.pop("out_dir", None)
    walk(c)
print("paths by root:", dict(n), "missing:", len(miss))
for m in miss[:20]: print("MISSING", m)
sys.exit(1 if miss else 0)
