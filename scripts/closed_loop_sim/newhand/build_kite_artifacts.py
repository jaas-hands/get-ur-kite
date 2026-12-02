"""NH: build KITE's own surface artifact for each registry hand once (its robot model builds one at first load: ~1.5 min and
~12 GB per hand, too much for parallel sims), sequentially, and merge their sha256 into <out json> (one hand per call is
fine; the file is rewritten after each hand). Sim boxes download these files into the KITE clone (apply_kite_patch.sh)
instead of rebuilding. Run from the KITE root with KITE's environment.

Memory: KITE's builder takes torch.cdist(samples, link_template).argmin(dim=1), which for some hands needs a 10 GB matrix.
During this build only, torch.cdist returns a lazy object whose argmin(dim=1) is computed over row chunks of the same
cdist call: each row's distances do not depend on other rows, so the assignment (first index on ties) is the same. Checked
by rebuilding Ability's artifact with it (sha256 must equal the unchunked build); any other use of the result raises.
Usage: python build_kite_artifacts.py <out json> [registry keys...]"""
import hashlib, json, resource, sys, time
from pathlib import Path

import torch

sys.path.insert(0, ".")
from robot_model.robot_model import create_robot_model  # noqa: E402

_cdist = torch.cdist
CHUNK = 4096


class _LazyCdist:
    def __init__(self, a, b, args, kw):
        self.a, self.b, self.args, self.kw = a, b, args, kw

    def argmin(self, dim):
        assert dim == 1 and self.a.dim() == 2, "lazy cdist supports only argmin(dim=1) on 2-D inputs"
        return torch.cat([_cdist(self.a[i:i + CHUNK], self.b, *self.args, **self.kw).argmin(dim=1)
                          for i in range(0, self.a.shape[0], CHUNK)])

    def __getattr__(self, name):
        raise RuntimeError(f"lazy cdist: unsupported use .{name}")


def _patched(a, b, *args, **kw):
    if a.dim() == 2 and a.shape[0] * b.shape[0] > 50_000_000:
        return _LazyCdist(a, b, args, kw)
    return _cdist(a, b, *args, **kw)


torch.cdist = _patched

reg = json.loads(Path("experiment/conf/nh_hands_registry.json").read_text())
keys = sys.argv[2:] or list(reg)
op = Path(sys.argv[1])
out = json.loads(op.read_text()) if op.exists() else {}
for k in keys:
    t = time.time()
    m = create_robot_model(robot_name=k, device="cpu", num_points=4096)
    p = Path(m.surface_artifact_path)
    out[k] = {"path": str(p.resolve().relative_to(Path(".").resolve())), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
              "built": bool(m.surface_artifact_built), "dof": int(m.dof), "sec": round(time.time() - t, 1),
              "maxrss_GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)}
    print(k, out[k], flush=True)
    del m
    op.write_text(json.dumps(out, indent=1) + "\n")
