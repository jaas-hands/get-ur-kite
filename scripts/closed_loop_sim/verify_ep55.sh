#!/bin/bash
# Reproduce Janice's episode-55 reference in the live simulator and print PASS/FAIL.
#
#   bash scripts/closed_loop_sim/verify_ep55.sh <ROOT> <cf3e_long_hf/best.pt> [<out_dir>]
#
# Reference (Janice, docs/EPISODE55_ANALYSIS.md on cf3e-evaluation; reproduced on Linux 2026-11-29):
#   KITE      success, staged score 100%;  contact_before_mm steps 5-35: mean 22.835, max 32.496, never >= 40
#   CF-3e s0  no success, staged ~2.84% (Linux 2.83%); mean 96.170, max 161.919, first >= 40 at step 7
# PASS rule: outcomes equal; |CF-3e score - 2.84%| < 0.05 pp; |mean lag - reference| < 0.05 mm; first >= 40 step equal.
set -euo pipefail
ROOT=${1:?usage: verify_ep55.sh <ROOT> <cf3e_ckpt> [out_dir]}; CKPT=${2:?cf3e_long_hf/best.pt}
OUT=${3:-$ROOT/verify_ep55}; HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$ROOT" && pwd); CKPT=$(cd "$(dirname "$CKPT")" && pwd)/$(basename "$CKPT")
sha=$(sha256sum "$CKPT" | cut -c1-64)
[ "$sha" = 282f36ffc6945b692af0b9116c7d6534e03b04e4402cf67acc9adb4b5890060b ] || echo "WARNING: $CKPT is not CF-3e s0 (sha $sha)"
bash "$HERE/run_episode.sh" "$ROOT" 55 "$OUT/kite" kite
bash "$HERE/run_episode.sh" "$ROOT" 55 "$OUT/cf3e" "$CKPT"
. "$ROOT/env.sh"; cd "$ROOT/gk"
python scripts/analyze_oracle_trace.py --run "$OUT" --checkpoint "$CKPT" > "$OUT/analyze.log" 2>&1
python scripts/verify_cf3e_rollout.py --run "$OUT" > "$OUT/verify.log" 2>&1 || true
python - "$OUT" <<'EOF'
import csv, json, sys
import numpy as np
out = sys.argv[1]
REF = {"kite": dict(success=True, score=1.0, mean=22.835, first=None),
       "cf3e": dict(success=False, score=0.0284, mean=96.170, first=7)}
rows = list(csv.DictReader(open(f"{out}/analysis/per_step.csv")))
ok = True
for d, ref in REF.items():
    e = json.load(open(f"{out}/{d}/scores_placing_barrett.json"))["episodes"][0]
    x = [float(r["contact_before_mm"]) for r in sorted((r for r in rows if r["decoder"] == d), key=lambda r: int(r["step"]))]
    w = x[5:36]; first = next((i for i in range(5, 36) if x[i] >= 40), None)
    checks = {"success": bool(e["success"]) == ref["success"],
              "score": abs(e["score"] - ref["score"]) < 0.0005 if d == "cf3e" else e["score"] >= 0.9999,
              "lag_mean": abs(np.mean(w) - ref["mean"]) < 0.05, "first_ge_40": first == ref["first"]}
    ok &= all(checks.values())
    print(f"{d:5s} success {e['success']} score {100 * e['score']:.2f}%  lag 5-35 mean {np.mean(w):.3f} max {np.max(w):.3f} "
          f"first>=40 {first}  {'ok' if all(checks.values()) else 'MISMATCH ' + str([k for k, v in checks.items() if not v])}")
v = json.load(open(f"{out}/verification.json")) if __import__("os").path.exists(f"{out}/verification.json") else {}
print("verify_cf3e_rollout passed:", v.get("passed"))
print("PASS" if ok and v.get("passed") else "FAIL")
sys.exit(0 if ok and v.get("passed") else 1)
EOF
