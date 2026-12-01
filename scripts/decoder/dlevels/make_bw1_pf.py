"""BW-1 part 3 PF configs (docs/bw1_part3_proposal.md). From bw1_hf.json with exactly: init_ckpt = the base (BW-1 seed k
snap_100000_raw), lr 3e-5, contacts_lr 1e-4, 20k steps (warmup 500 unchanged), no snapshots, wide starts OFF
(start_wide_frac 0), CF-3h tail ON (start_tail_frac 0.2, start_tail_max_mult 8, start_tail_weight inv_mult2), out_dir /
seed. No teachers, no unroll, EMA 0.999 restarted from the base (train_joint copies the model after init). Asserts nothing
else differs.
    python scripts/decoder/dlevels/make_bw1_pf.py        (writes bw1pf_s2.json, bw1pf_s3.json)
"""
import copy, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
TAIL = {"start_tail_frac": 0.2, "start_tail_max_mult": 8.0, "start_tail_weight": "inv_mult2"}
ALLOWED = set(TAIL) | {"init_ckpt", "lr", "contacts_lr", "total_steps", "snapshot_steps", "start_wide_frac", "out_dir", "seed", "_note"}


def make(src, seed):
    c = copy.deepcopy(src)
    assert src["lr"] == 3e-4 and src["warmup_steps"] == 500 and src["ema_decay"] == 0.999 and src["start_wide_frac"] == 0.5
    c.update(TAIL)
    c["init_ckpt"] = f"${{GETKITE_RUNS}}/bw1_hf_s{seed}/snap_100000_raw.pt"
    c["lr"], c["contacts_lr"], c["total_steps"], c["start_wide_frac"] = 3e-5, 1e-4, 20000, 0.0
    c.pop("snapshot_steps", None)
    c["out_dir"] = f"${{GETKITE_RUNS}}/bw1pf_s{seed}"
    c["seed"] = seed
    c["_note"] = (f"BW-1 part 3 PF seed {seed} (2026-12-01): base bw1_hf_s{seed} snap_100000_raw; wide off, CF-3h tail on; "
                  "docs/bw1_part3_proposal.md. Made by scripts/decoder/dlevels/make_bw1_pf.py.")
    diff = {k for k in set(src) | set(c) if src.get(k) != c.get(k)}
    assert diff <= ALLOWED, diff - ALLOWED
    assert not any(k.startswith("distill") or k.startswith("cl_") for k in c)
    return c


def main():
    src = json.loads((SC / "bw1_hf.json").read_text())
    for seed in (2, 3):
        (SC / f"bw1pf_s{seed}.json").write_text(json.dumps(make(src, seed), indent=1)); print(f"bw1pf_s{seed} written")


if __name__ == "__main__":
    main()
