"""CF-3e + EMA tracking (docs/bigdata_proposal.md 0c; user- and Aryan-approved 2026-11-29; runs on Aryan's AWS). Frozen CF-3e
(cf3e_long_hf*) + ONE change: ema_decay = 0.999 (fixed here before launch). Tracking only: the EMA never enters the forward pass,
loss, optimiser or RNG (smoke-asserted: identical logged losses with tracking on / off), so the raw weights are a CF-3e
reproduction run and ema_best.pt (same source-val selection rule on the EMA weights) gives the matched EMA comparison.
Gates / delivery stay on raw weights.

Readout (fixed now): per seed, (a) reproduction: raw best.pt vs frozen CF-3e of the same seed on the standard benchmarks
(expected equal up to GPU nondeterminism); (b) EMA effect: ema_best.pt - raw best.pt of the same run, paired, on source val,
105 pool, Wuji, Shadow, 7 external hands. Descriptive; no delivery change follows from it alone.

    python scripts/decoder/dlevels/make_cf3e_ema.py
"""
import copy
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SC = REPO / "configs/decoder/scratch"
DECAY = 0.999

for sfx in ("", "_s1", "_s2"):
    src = json.loads((SC / f"cf3e_long_hf{sfx}.json").read_text())
    c = copy.deepcopy(src)
    assert "ema_decay" not in src
    c["ema_decay"] = DECAY
    c["out_dir"] = f"${{GETKITE_RUNS}}/cf3e_ema_hf{sfx}"
    c["_note"] = (f"CF-3e + EMA tracking (2026-11-29): frozen CF-3e (cf3e_long_hf{sfx}) + ema_decay {DECAY}, tracking only; "
                  "docs/bigdata_proposal.md 0c. Made by scripts/decoder/dlevels/make_cf3e_ema.py.")
    diff = sorted(k for k in set(src) | set(c) if src.get(k) != c.get(k))
    assert diff == ["_note", "ema_decay", "out_dir"], diff
    (SC / f"cf3e_ema_hf{sfx}.json").write_text(json.dumps(c, indent=1))
    print(f"cf3e_ema_hf{sfx or '_s0'} written")
