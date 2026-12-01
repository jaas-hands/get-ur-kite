"""BW-1 part 2 CONTROL arm (docs/bw1_part2_proposal.md, Amendment log; Aryan 2026-12-01): bw1ctl_s2 / _s3 are bw1cl_s2 /
_s3 with the closed-loop unroll OFF (cl_unroll_k 1: train_joint never draws or runs calls 2-3), everything else identical
(base, seed, lr, steps, wide starts, EMA restart, no teachers, final raw). Asserts that only cl_unroll_k and out_dir differ.
    python scripts/decoder/dlevels/make_bw1_ctl.py
"""
import copy, json
from pathlib import Path

SC = Path(__file__).resolve().parents[3] / "configs/decoder/scratch"
for k in (2, 3):
    src = json.loads((SC / f"bw1cl_s{k}.json").read_text())
    assert src["cl_unroll_k"] == 3
    c = copy.deepcopy(src)
    c["cl_unroll_k"] = 1
    c["out_dir"] = f"${{GETKITE_RUNS}}/bw1ctl_s{k}"
    diff = {x for x in set(src) | set(c) if src.get(x) != c.get(x)}
    assert diff == {"cl_unroll_k", "out_dir"}, diff
    (SC / f"bw1ctl_s{k}.json").write_text(json.dumps(c, indent=1))
    print(f"bw1ctl_s{k} written (from bw1cl_s{k}; differs only in {sorted(diff)})")
