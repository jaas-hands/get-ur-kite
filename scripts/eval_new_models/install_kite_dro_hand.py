"""docs/shadow_offline_plan.md stage 3a: put a DRO-Grasp hand (default: shadowhand) into KITE's assets where KITE's robot
registry expects it (assets/dro_urdf_robot/<name>/, git-ignored by KITE). Same source and method as
scripts/install_kite_leap.py (DRO-Grasp v1.0 data.zip, MIT, HTTP range requests); no surface template is built here.
    KITE_ROOT=... python scripts/eval_new_models/install_kite_dro_hand.py [--name shadowhand]"""
import argparse
import importlib.util
import io
import shutil
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ikl", REPO / "scripts/install_kite_leap.py")
ikl = importlib.util.module_from_spec(spec); spec.loader.exec_module(ikl)

ap = argparse.ArgumentParser(); ap.add_argument("--name", default="shadowhand"); a = ap.parse_args()
prefix, dest = f"data_urdf/robot/{a.name}/", ikl.KITE / "assets" / "dro_urdf_robot" / a.name
zf = zipfile.ZipFile(io.BufferedReader(ikl._HttpFile(ikl.URL), buffer_size=1 << 20))
members = [m for m in zf.infolist() if m.filename.startswith(prefix) and not m.is_dir()]
assert members, f"no {prefix} in {ikl.URL}"
tmp = dest.with_name(a.name + ".partial"); shutil.rmtree(tmp, ignore_errors=True)
for m in members:
    out = tmp / m.filename[len(prefix):]; out.parent.mkdir(parents=True, exist_ok=True); out.write_bytes(zf.read(m))
shutil.rmtree(dest, ignore_errors=True); tmp.rename(dest)
print(f"installed {len(members)} files into {dest}"); [print(" ", p.relative_to(dest)) for p in sorted(dest.rglob("*")) if p.suffix in (".urdf", ".xml")]
