"""Assemble the FS v2 live readout roots (bw1-train docs/fs_finger_starts_proposal.md ~04:13 change + amendment ~07:45).

    python fs2_assemble.py --out OUT --src SET:DIR [SET:DIR ...] [--expect ROW=SHA256 ...] [--e6-ref e6_open_s1]

Each DIR is an output root of one task (runs/<hand>/<row>/<ep>/ from bw1/one.sh: the new fs runs, exp-6, exp-6 addendum,
NH stage 2), synced from S3; SET is its episode set (8000000 | 9100000). OUT/s<SET>/runs/<hand>/<row>/<ep> are symlinks to
the source runs, for the readout rows only (fs2_s0-s2_100k_raw, bw1_s0-s2_100k_raw, bnew_tail_s0, bnew_tail_s0_wrist15,
cf3e_s0, the exp-6 reference row, kite). Checks (any failure -> exit 1, nothing is dropped or picked silently):
  - every (set, hand, row, episode) comes from exactly one source (a duplicate is an error, not a choice);
  - one checkpoint sha256 per row over all hands, sets and sources (j1_adapter.json; kite has none), equal to --expect when
    given (bnew_tail_s0_wrist15 = bnew_tail_s0's checkpoint);
  - coverage: every row on every hand it belongs to has episodes 0-99 on s8000000, and Wuji also on s9100000 (kite: B / W / A
    only); a run whose done file is not rc=0 is kept and listed (the readout lists it as a crash).
Writes OUT/provenance.json: per (set, hand, row) the source dir, episode count, sha256 and non-zero done files.
"""
import argparse, json, sys
from pathlib import Path

BWA = ("barrett", "wuji", "allegro"); NH = ("inspire", "aero", "sharpa", "metahand", "schunk")
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, required=True); ap.add_argument("--src", nargs="+", required=True)
ap.add_argument("--expect", nargs="*", default=[]); ap.add_argument("--e6-ref", default="e6_open_s1")
a = ap.parse_args()
ROWS = [f"fs2_s{k}_100k_raw" for k in range(3)] + [f"bw1_s{k}_100k_raw" for k in range(3)] + \
       ["bnew_tail_s0", "bnew_tail_s0_wrist15", "cf3e_s0", a.e6_ref, "kite"]
SHA_OF = {"bnew_tail_s0_wrist15": "bnew_tail_s0"}
expect = dict(x.split("=", 1) for x in a.expect)
errors, prov, sha = [], {}, {}
for spec in a.src:
    set_, d = spec.split(":", 1); d = Path(d)
    for h in BWA + NH:
        for row in ROWS:
            base = d / "runs" / h / row
            if not base.is_dir():
                continue
            for ep in sorted(base.iterdir(), key=lambda p: int(p.name)):
                if not (ep / "done").exists():
                    continue
                dst = a.out / f"s{set_}" / "runs" / h / row / ep.name
                if dst.is_symlink() or dst.exists():
                    errors.append(f"duplicate s{set_} {h} {row} ep{ep.name}: {dst.resolve()} and {ep}"); continue
                dst.parent.mkdir(parents=True, exist_ok=True); dst.symlink_to(ep.resolve(), target_is_directory=True)
                k = f"s{set_} {h} {row}"; pv = prov.setdefault(k, {"src": set(), "n": 0, "sha256": set(), "not_rc0": []})
                pv["src"].add(str(d)); pv["n"] += 1
                if (ep / "done").read_text().strip() != "rc=0":
                    pv["not_rc0"].append(int(ep.name))
                if row != "kite":
                    try:
                        s = json.loads((ep / "j1_adapter.json").read_text())["checkpoint_sha256"]
                    except Exception as exc:  # noqa: BLE001  (a crashed run may have no adapter json: listed, no sha)
                        s = None; pv.setdefault("no_adapter_json", []).append(int(ep.name))
                    if s:
                        pv["sha256"].add(s); sha.setdefault(SHA_OF.get(row, row), set()).add(s)
for row, ss in sha.items():
    if len(ss) != 1:
        errors.append(f"row {row}: {len(ss)} checkpoint sha256 values: {sorted(ss)}")
    if row in expect and ss != {expect[row]}:
        errors.append(f"row {row}: sha256 {sorted(ss)} != expected {expect[row]}")
for row in expect:
    if row not in sha:
        errors.append(f"row {row}: expected sha256 given but no runs found")
for row in ROWS:
    hands = BWA if row == "kite" else BWA + NH
    for h in hands:
        for set_ in ["8000000"] + (["9100000"] if h == "wuji" else []):
            k = f"s{set_} {h} {row}"; n = prov.get(k, {}).get("n", 0)
            eps = sorted(int(p.name) for p in (a.out / f"s{set_}" / "runs" / h / row).glob("*")) if n else []
            if eps != list(range(100)):
                errors.append(f"coverage {k}: {n} episodes (need 0-99)")
out = {k: {"src": sorted(v["src"]), "n": v["n"], "sha256": sorted(v["sha256"]), "not_rc0": v["not_rc0"],
           **({"no_adapter_json": v["no_adapter_json"]} if "no_adapter_json" in v else {})} for k, v in sorted(prov.items())}
a.out.mkdir(parents=True, exist_ok=True)
(a.out / "provenance.json").write_text(json.dumps({"rows": ROWS, "row_sha256": {r: sorted(s) for r, s in sha.items()},
                                                    "entries": out, "errors": errors}, indent=1) + "\n")
print(f"{len(out)} (set, hand, row) entries; {sum(v['n'] for v in out.values())} runs; {len(errors)} errors")
for e in errors:
    print("ERROR", e)
sys.exit(1 if errors else 0)
