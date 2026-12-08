"""docs/nh2_live_plan.md Part C: stage the offline Shadow adapter (docs/shadow_offline_plan.md) under NH's file names, bytes
unchanged, so make_kite_hands.py / external_hands_eval.spec('shadow') read it like the 7 external hands:
  <out>/shadow_adapter/shadow_right_extended.urdf   = shadow_hand_right_extended.urdf
  <out>/shadow_adapter/shadow_surface_template_n4096.pt, shadow_eval.npz, meshes/   (copies)
  <out>/shadow_adapter/adapter_info.json            = the offline one plus "couplings" (= its "coupling") and "hand"/"robot"
    python scripts/eval_new_models/stage_shadow_nh.py <offline shadow_adapter dir> <out dir>"""
import hashlib, json, shutil, sys
from pathlib import Path

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
src, out = Path(sys.argv[1]), Path(sys.argv[2]) / "shadow_adapter"
if out.exists():
    raise SystemExit(f"refusing: {out} exists")
out.mkdir(parents=True)
pairs = [("shadow_hand_right_extended.urdf", "shadow_right_extended.urdf"), ("shadow_surface_template_n4096.pt",) * 2, ("shadow_eval.npz",) * 2]
for a, *b in pairs:
    shutil.copy2(src / a, out / (b[0] if b else a))
shutil.copytree(src / "meshes", out / "meshes")
info = json.loads((src / "adapter_info.json").read_text())
info.update({"hand": "shadow", "robot": "shadow_right", "couplings": info["coupling"],
             "nh_staging": "stage_shadow_nh.py: offline adapter under NH names, bytes unchanged"})
(out / "adapter_info.json").write_text(json.dumps(info, indent=1) + "\n")
rep = {f"{a} -> {b[0] if b else a}": sha(out / (b[0] if b else a)) for a, *b in pairs}
assert all(sha(src / a) == sha(out / (b[0] if b else a)) for a, *b in pairs)
print(json.dumps(rep, indent=1))
