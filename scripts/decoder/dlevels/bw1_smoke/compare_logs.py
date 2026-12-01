"""BW-1 smoke (a'): compare the logged training rows (all keys both logs have) of two runs step by step.
Usage: python compare_logs.py <log_a.jsonl> <log_b.jsonl> [max_step]. Prints the max abs / rel difference per key."""
import json, math, sys
def rows(p, mx):
    return {r["step"]: r for r in map(json.loads, open(p)) if "train/loss" in r and r["step"] <= mx}
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 200
a, b = rows(sys.argv[1], mx), rows(sys.argv[2], mx)
steps = sorted(set(a) & set(b))
skip = {"examples_per_s", "peak_mem_gb", "step"}
keys = sorted((set().union(*[a[s].keys() for s in steps]) & set().union(*[b[s].keys() for s in steps])) - skip)
worst = {}
for k in keys:
    da = [abs(a[s][k] - b[s][k]) for s in steps if k in a[s] and k in b[s]]
    dr = [abs(a[s][k] - b[s][k]) / max(abs(a[s][k]), 1e-12) for s in steps if k in a[s] and k in b[s]]
    worst[k] = (max(da), max(dr))
print(json.dumps({"steps": [steps[0], steps[-1], len(steps)], "identical_all": all(w[0] == 0 for w in worst.values()),
                  "max_rel": max(w[1] for w in worst.values()), "per_key": {k: [f"{x:.3g}" for x in v] for k, v in worst.items()}}, indent=1))
