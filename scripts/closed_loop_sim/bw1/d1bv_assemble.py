"""Assemble the D1-bv live readout root (bw1-train docs/bw1_part2_proposal.md amendment 2026-12-03), fixed before any run.

    python d1bv_assemble.py --out OUT --src DIR [DIR ...] --expect ROW=SHA256 [...]

Each DIR is an output root of one task (runs/<hand>/<row>/<ep>/), synced from S3: the new d1bv task and the part-2 task
(checks/bw1-part2-s7000000, reused rows). OUT/runs/<hand>/<row>/<ep> are symlinks for the readout rows only (d1bv_s0-s2,
bw1_s2_100k_raw, bw1_s3_100k_raw, bnew_tail_s0, kite). Any failure -> exit 1 (nothing dropped or picked silently):
  - every (hand, row, episode) from exactly one source (a duplicate is an error);
  - one checkpoint sha256 per row over all hands (j1_adapter.json; kite has none), equal to --expect for every row given;
  - coverage: every row has episodes 0-99 on barrett / wuji / allegro; a done file that is not rc=0 is kept and listed.
Writes OUT/provenance.json."""
import argparse, json, sys
from pathlib import Path
HANDS = ("barrett", "wuji", "allegro")
ROWS = ["d1bv_s0", "d1bv_s1", "d1bv_s2", "bw1_s2_100k_raw", "bw1_s3_100k_raw", "bnew_tail_s0", "kite"]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--src", nargs="+", type=Path, required=True)
ap.add_argument("--expect", nargs="*", default=[]); a = ap.parse_args()
expect = dict(x.split("=", 1) for x in a.expect); errors, prov, sha = [], {}, {}
for d in a.src:
    for h in HANDS:
        for row in ROWS:
            base = d / "runs" / h / row
            for ep in (sorted(base.iterdir(), key=lambda p: int(p.name)) if base.is_dir() else []):
                if not (ep / "done").exists():
                    continue
                dst = a.out / "runs" / h / row / ep.name
                if dst.is_symlink() or dst.exists():
                    errors.append(f"duplicate {h} {row} ep{ep.name}: {dst.resolve()} and {ep}"); continue
                dst.parent.mkdir(parents=True, exist_ok=True); dst.symlink_to(ep.resolve(), target_is_directory=True)
                pv = prov.setdefault(f"{h} {row}", {"src": set(), "n": 0, "sha256": set(), "not_rc0": []}); pv["src"].add(str(d)); pv["n"] += 1
                if (ep / "done").read_text().strip() != "rc=0":
                    pv["not_rc0"].append(int(ep.name))
                if row != "kite":
                    try:
                        s = json.loads((ep / "j1_adapter.json").read_text())["checkpoint_sha256"]; pv["sha256"].add(s); sha.setdefault(row, set()).add(s)
                    except Exception:  # noqa: BLE001  (a crashed run may have no adapter json: listed)
                        pv.setdefault("no_adapter_json", []).append(int(ep.name))
for row, ss in sha.items():
    if len(ss) != 1: errors.append(f"row {row}: {len(ss)} checkpoint sha256 values: {sorted(ss)}")
for row, e in expect.items():
    if sha.get(row) != {e}: errors.append(f"row {row}: sha256 {sorted(sha.get(row, []))} != expected {e}")
for h in HANDS:
    for row in ROWS:
        d = a.out / "runs" / h / row; eps = sorted(int(p.name) for p in d.glob("*")) if d.is_dir() else []
        if eps != list(range(100)): errors.append(f"coverage {h} {row}: {len(eps)} episodes (need 0-99)")
a.out.mkdir(parents=True, exist_ok=True)
out = {k: {"src": sorted(v["src"]), "n": v["n"], "sha256": sorted(v["sha256"]), "not_rc0": v["not_rc0"],
           **({"no_adapter_json": v["no_adapter_json"]} if "no_adapter_json" in v else {})} for k, v in sorted(prov.items())}
(a.out / "provenance.json").write_text(json.dumps({"rows": ROWS, "row_sha256": {r: sorted(s) for r, s in sha.items()}, "entries": out, "errors": errors}, indent=1) + "\n")
print(f"{len(out)} (hand, row) entries; {sum(v['n'] for v in out.values())} runs; {len(errors)} errors")
for e in errors: print("ERROR", e)
sys.exit(1 if errors else 0)
