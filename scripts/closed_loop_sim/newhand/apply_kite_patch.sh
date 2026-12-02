#!/bin/bash
# NH option A (docs/newhand_live_proposal.md): apply the KITE runtime patch and the 7 external hands' files (+ the 3 LEAP bodies when <external dir>/../leap exists) to a sim root's KITE clone.
#   apply_kite_patch.sh <sim root (env.sh, kite/)> <external dir: <h>_adapter/> <spider robots dir> <menagerie dir> <artifacts>
#   <artifacts> = a dir holding the prebuilt artifacts + <manifest json> (default: kite_artifacts.json next to this script),
#                 or BUILD:<out json> to build them here instead (NH stage-1 box; ~2 min and up to ~14 GB per hand, sequential).
# 1. KITE must be 136159544aea68f5e8b6cc64f17d221e825e3eee with no tracked change (or exactly this patch already applied);
# 2. kite_patch/nh_kite_runtime_v2.patch (sha256 checked against PATCH_SHA256) is applied with git apply (never committed);
# 3. make_kite_hands.py (and make_leap_hands.py) write the hands' new files (sim MJCF, robot-model URDF + template, start pose, config, registry);
#    their sha256 must equal nh_assets_sha256.txt;
# 4. KITE's own surface artifacts (prebuilt by build_kite_artifacts.py) are copied from <artifacts dir> and sha256-checked
#    against the manifest, or built here (BUILD:<out json>; one process per hand, sha256 written to <out json>).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$1" && pwd); EXT=$2; SPIDER=$3; MEN=$4; ART=$5; MAN=${6:-$HERE/kite_artifacts.json}; K=$ROOT/kite
# NH stage 2b (Aryan 2026-12-01/02): patch v2 = v1 + registry "physics": "source" (LEAP bodies keep Menagerie's finger
# dynamics / contact); every other hand takes v1's path. The LEAP bodies are made when <external dir>/../leap exists.
PATCH=$HERE/kite_patch/nh_kite_runtime_v2.patch
PATCH_SHA256=bd30543d746c6d252cc8aa5693965058714cdd88ac2a2b2067451e1b0435582a
[ "$(git -C $K rev-parse HEAD)" = 136159544aea68f5e8b6cc64f17d221e825e3eee ] || { echo "KITE is not at 1361595" >&2; exit 2; }
[ "$(sha256sum $PATCH | cut -d' ' -f1)" = "$PATCH_SHA256" ] || { echo "patch sha256 mismatch" >&2; exit 2; }
if git -C $K diff --quiet; then git -C $K apply $PATCH; echo "patch applied"
elif git -C $K apply --reverse --check $PATCH 2>/dev/null && [ -z "$(git -C $K diff | diff - $PATCH)" ]; then echo "patch already applied"
else echo "KITE has other tracked changes; refusing" >&2; exit 2; fi
. $ROOT/env.sh
if [ ! -f $K/experiment/conf/nh_hands_registry.json ]; then (cd $K && python $HERE/make_kite_hands.py $K $EXT $SPIDER $MEN > /dev/null); fi
LEAP=$(cd "$EXT/.." && pwd)/leap
if [ -d "$LEAP" ] && ! grep -q '"nh_leap_' $K/experiment/conf/nh_hands_registry.json; then
  (cd $K && python $HERE/make_leap_hands.py $K $LEAP/hands $LEAP/get_zero_leap_hand $LEAP/menagerie_leap_hand > /dev/null)
fi
(cd $K && sha256sum -c --quiet $HERE/nh_assets_sha256.txt) || { echo "generated hand files differ from nh_assets_sha256.txt" >&2; exit 3; }
if [ "${ART#BUILD:}" != "$ART" ]; then
  out=${ART#BUILD:}
  for k in $(python -c "import json; print(' '.join(json.load(open('$K/experiment/conf/nh_hands_registry.json'))))"); do
    (cd $K && OMP_NUM_THREADS=4 python $HERE/build_kite_artifacts.py $out $k) || { echo "artifact build failed: $k" >&2; exit 4; }
  done
  echo "KITE artifacts built: $out"; echo NH_KITE_READY; exit 0
fi
python - $MAN $K $ART <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
man, K, art = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
for key, e in man.items():
    dst = K / e["path"]
    if not dst.exists():
        shutil.copy2(art / Path(e["path"]).name, dst)
    got = hashlib.sha256(dst.read_bytes()).hexdigest()
    if got != e["sha256"]:
        sys.exit(f"KITE artifact sha256 mismatch for {key}: {got}")
print("KITE artifacts ok:", len(man))
PY
echo NH_KITE_READY
