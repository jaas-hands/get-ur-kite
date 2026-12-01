# NH stage 2b: hand size of the 105 val-split LEAP bodies (the leapval105 held-out pool) by the fixed rule; picks the
# smallest, median (rank 53) and largest. Usage: python -I leap_sizes.py <repo src> <dataset hands dir> <ids txt> <out json>
import json, sys, torch
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from getkite.leap.hands import HandBank, MAX_DOF
root = Path(sys.argv[2]); ids = [l.strip() for l in open(sys.argv[3]) if l.strip()]
hb = HandBank.load(ids, root=root, full_template=True)
H = len(ids); h = torch.arange(H)
T = hb.fk(h, torch.zeros(H, MAX_DOF, dtype=torch.float64))
p, _ = hb.transform_points(T, hb.template_link, hb.template_pos.double(), hb.template_normal.double())
diag = (p.amax(1) - p.amin(1)).norm(dim=-1)
rows = sorted([(float(diag[i]), ids[i], int(hb.n_dof[i])) for i in range(H)], key=lambda r: (r[0], r[1]))
out = {"rule": "bbox diagonal (m) of the 4,096-point surface template at q = 0 (all joints, locked ones at 0), palm frame; sorted by (size, id); median = rank 53 of 105",
       "smallest": rows[0], "median": rows[52], "largest": rows[-1], "all": rows}
json.dump(out, open(sys.argv[4], "w"), indent=1)
for k in ("smallest", "median", "largest"): print(k, out[k])
print("range", rows[0][0], rows[-1][0])
