"""docs/shadow_offline_plan.md stage 2: fresh Shadow test records, generated once and not inspected before the readout.
Runs scripts/decoder/shadow/make_shadow_records.py unchanged with N = 2000, SEED = 20261202 and its own output file; the
template it rewrites is deterministic (SHA256 checked after), and the original stage-1 check file is restored.
    PYTHONPATH=src python scripts/eval_new_models/make_shadow_test_records.py"""
import hashlib
import importlib.util
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("msr", REPO / "scripts/decoder/shadow/make_shadow_records.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
N, SEED = 2000, 20261202
out = m.AD / f"shadow_test_s{SEED}_n{N}.npz"
assert not out.exists(), f"{out} exists: stage-2 records are generated once"
chk, bak = m.AD / "shadow_records_check.json", m.AD / "shadow_records_check.stage1.json"
tpl_before = hashlib.sha256(m.TPL.read_bytes()).hexdigest()
shutil.copy(chk, bak)
m.N, m.SEED, m.OUT = N, SEED, out
m.main()
shutil.move(chk, m.AD / f"shadow_test_s{SEED}_n{N}_check.json"); shutil.move(bak, chk)
assert hashlib.sha256(m.TPL.read_bytes()).hexdigest() == tpl_before, "template changed"
print("wrote", out, hashlib.sha256(out.read_bytes()).hexdigest())
