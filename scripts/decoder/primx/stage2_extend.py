"""Big-run Stage 2 extension rule (fixed in scripts/decoder/primx/make_stage2.py before launch). For an arm's 3 seeds at 100k:
"still improving" = negative least-squares slope of held-out prim_x contact_mm (primx_heldout:all/model/contact_mm) over the
last 5 evaluations (steps 90k-100k). EXTEND if that holds in >= 2/3 seeds. Mechanical: no other input.

    PYTHONPATH=src python scripts/decoder/primx/stage2_extend.py RUN_BASE      # e.g. s2_snew_x3200_hf
Prints "EXTEND" or "NO_EXTEND" on the last line and writes ${GETKITE_RUNS}/RUN_BASE_extend.json.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

R = os.environ["GETKITE_RUNS"]
KEY = "primx_heldout:all/model/contact_mm"


def main():
    base = sys.argv[1]
    per = {}
    for s in (0, 1, 2):
        d = Path(R) / f"{base}{'' if s == 0 else f'_s{s}'}"
        pts = sorted((r["step"], r["eval"][KEY]) for r in map(json.loads, open(d / "log.jsonl"))
                     if "eval" in r and KEY in r["eval"] and 90000 <= r["step"] <= 100000)
        x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
        slope = float(np.polyfit(x / 1000, y, 1)[0]) if len(pts) >= 3 else None
        per[f"s{s}"] = {"points": pts, "slope_mm_per_1k": slope, "improving": slope is not None and slope < 0}
    ext = sum(v["improving"] for v in per.values()) >= 2
    json.dump({"base": base, "extend": ext, "per_seed": per}, open(f"{R}/{base}_extend.json", "w"), indent=1)
    print(json.dumps(per))
    print("EXTEND" if ext else "NO_EXTEND")


if __name__ == "__main__":
    main()
