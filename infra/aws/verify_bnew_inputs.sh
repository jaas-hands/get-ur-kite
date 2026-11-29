#!/bin/bash
# Verify Anushka's B-new inputs against our S3 copies (read-only; uploads nothing). Run from anywhere with the AWS creds
# (GETKITE_AWS_* mapped as in aws.sh). Needs python3 and ~3 GB of scratch for the data it hashes.
#   infra/aws/verify_bnew_inputs.sh <manifest.sha256> [run dir ...]
#   (a) <manifest.sha256>: her `sha256sum` manifest ("<sha256>  <path>"), paths relative to s3://<bucket>/ (e.g. runs/s1_x3200_hf/best.pt);
#       every listed S3 object is downloaded and its sha256 compared.
#   (b) for each run dir (default: s2_bnew_x3200_hf{,_s1,_s2}; s1_x3200_hf{,_s1,_s2} can be added), read runs/<dir>/provenance.json
#       data_sha16 (keys are her cluster's absolute paths, or ${ENV}/... paths) and map each key by suffix onto our S3 layout:
#         .../examples/kite_code/... | .../prim/... | .../hands/...   -> data/dataset/<suffix after the dataset "data/" root>
#         .../prim_x/...                                               -> data/primx_stage2/prim_x/<suffix>
#         .../multifamily_*/...                                        -> data/getkite_data/<multifamily_*...>
#         .../checkpoints/decoder/release.pt (psi_ckpt_sha16)          -> kite/checkpoints/decoder/release.pt
#       then compare against sha256(our S3 copy)[:16].
#   (c) prints matched / mismatched / missing per root (kite_code, prim, prim_x, multifamily, hands, other) and writes
#       verify_bnew.json next to the manifest.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${GETKITE_AWS_ACCESS_KEY_ID:-}" ]; then
  export AWS_ACCESS_KEY_ID="$GETKITE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="$GETKITE_AWS_SECRET_ACCESS_KEY"; unset AWS_SESSION_TOKEN
fi
export AWS_DEFAULT_REGION="${GETKITE_AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
B="getkite-$(aws sts get-caller-identity --query Account --output text)-$AWS_DEFAULT_REGION"
MAN="${1:?usage: verify_bnew_inputs.sh <manifest.sha256> [run dir ...]}"; shift
RUNS="${*:-s2_bnew_x3200_hf s2_bnew_x3200_hf_s1 s2_bnew_x3200_hf_s2}"
W="${VERIFY_WORK:-$(mktemp -d)}"; mkdir -p "$W/prov"
for r in $RUNS; do  # a run dir name in S3 runs/, or a local provenance.json path (named by its parent dir)
  if [ -f "$r" ]; then cp "$r" "$W/prov/$(basename "$(dirname "$r")").json"
  else aws s3 cp --quiet "s3://$B/runs/$r/provenance.json" "$W/prov/$r.json" || echo "no provenance for $r" >&2; fi
done
BUCKET="$B" WORK="$W" python3 - "$MAN" <<'PY'
import hashlib, json, os, re, subprocess, sys
from pathlib import Path
B, W, man = os.environ["BUCKET"], Path(os.environ["WORK"]), Path(sys.argv[1])
cache = W / "s3"
def fetch(key):
    p = cache / key
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        if subprocess.run(["aws", "s3", "cp", "--quiet", f"s3://{B}/{key}", str(p)]).returncode: return None
    return p
def sha(p): h = hashlib.sha256(); f = open(p, "rb"); [h.update(c) for c in iter(lambda: f.read(1 << 20), b"")]; return h.hexdigest()
res = {"manifest": {}, "provenance": {}}
# (a) manifest
m = {"match": 0, "mismatch": [], "missing": []}
for line in man.read_text().splitlines():
    if not line.strip(): continue
    h, path = line.split(None, 1); key = path.strip().lstrip("*").lstrip("./")
    p = fetch(key)
    if p is None: m["missing"].append(key)
    elif sha(p) != h.lower(): m["mismatch"].append(key)
    else: m["match"] += 1
res["manifest"] = m
print(f"(a) manifest {man.name}: match {m['match']}, mismatch {len(m['mismatch'])}, missing {len(m['missing'])}")
# (b) provenance data_sha16 -> our S3 keys
def map_key(k):
    k = k.replace("\\", "/")
    if m_ := re.search(r"/prim_x/(.*)$", k): return "prim_x", f"data/primx_stage2/prim_x/{m_.group(1)}"
    if m_ := re.search(r"/(multifamily_[^/]+/.*)$", k): return "multifamily", f"data/getkite_data/{m_.group(1)}"
    if m_ := re.search(r"/checkpoints/decoder/(release\.pt)$", k): return "release", f"kite/checkpoints/decoder/{m_.group(1)}"
    if m_ := re.search(r"/(prim/.*)$", k): return "prim", f"data/dataset/{m_.group(1)}"
    if m_ := re.search(r"/(examples/kite_code/.*)$", k): return "kite_code", f"data/dataset/{m_.group(1)}"
    if m_ := re.search(r"/(hands/.*)$", k): return "hands", f"data/dataset/{m_.group(1)}"
    return "other", None
for pf in sorted((W / "prov").glob("*.json")):
    d = json.loads(pf.read_text()); exp = dict(d.get("data_sha16", {}))
    if d.get("psi_ckpt_sha16"): exp["/checkpoints/decoder/release.pt"] = d["psi_ckpt_sha16"]
    per = {}
    for k, h in exp.items():
        root, key = map_key(k); s = per.setdefault(root, {"match": 0, "mismatch": [], "missing": []})
        p = fetch(key) if key else None
        if p is None: s["missing"].append(k)
        elif sha(p)[:16] != h: s["mismatch"].append(k)
        else: s["match"] += 1
    res["provenance"][pf.stem] = per
    print(f"(b) {pf.stem}: " + "; ".join(f"{r} {v['match']}/{len(v['mismatch'])}/{len(v['missing'])}" for r, v in sorted(per.items()))
          + "  (match/mismatch/missing)")
(man.parent / "verify_bnew.json").write_text(json.dumps(res, indent=1))
print("wrote", man.parent / "verify_bnew.json")
PY
