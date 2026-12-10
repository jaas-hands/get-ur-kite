"""NH: build KITE's own surface artifact for each registry hand once (its robot model builds one at first load: ~1.5 min and
~12 GB per hand, too much for parallel sims), sequentially, and merge their sha256 into <out json> (one hand per call is
fine; the file is rewritten after each hand). Sim boxes download these files into the KITE clone (apply_kite_patch.sh)
instead of rebuilding. Run from the KITE root with KITE's environment.

Memory: KITE's builder takes torch.cdist(samples, link_template).argmin(dim=1), which for some hands needs a 10 GB matrix.
During this build only, torch.cdist returns a lazy object whose argmin(dim=1) is computed over row chunks of the same
cdist call: each row's distances do not depend on other rows, so the assignment (first index on ties) is the same. Checked
by rebuilding Ability's artifact with it (sha256 must equal the unchunked build); any other use of the result raises.
Likewise the surface graph's scipy dijkstra(indices=<4096 samples>) over the union mesh returns a dense 4096 x V float64
matrix (LEAP: V large enough to exceed 400 GB) that is only read as [:, sample_vidx]; here it returns a lazy object that
computes source chunks and keeps those columns. Each source row is independent, so the values are identical (checked:
Ability's artifact sha256 must be unchanged).
Likewise trimesh's ray_triangle_id (used by mesh.contains and KITE's ray projections): its broad phase lists every (ray,
candidate triangle) pair for all rays at once in Python lists (LEAP: > 200 GB, memory trace 2026-12-10). Here it runs on
ray chunks and concatenates with the ray index offset; every later step is per ray in ascending ray order (multi-hit:
element-wise filters; first hit: grouped by sorted ray index), so the arrays are identical, and contains_points draws the
same random numbers.
Usage: python build_kite_artifacts.py <out json> [registry keys...]"""
import hashlib, json, resource, sys, time
from pathlib import Path

import numpy as np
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


class _LazyDijkstra:
    def __init__(self, kw):
        self.kw = kw

    def __getitem__(self, key):
        assert isinstance(key, tuple) and len(key) == 2 and key[0] == slice(None), "lazy dijkstra supports only [:, cols]"
        idx = np.asarray(self.kw["indices"]); cols = key[1]
        print(f"lazy dijkstra: {idx.size} sources x {self.kw['csgraph'].shape[0]} vertices", flush=True)
        return np.concatenate([_dijkstra(**{**self.kw, "indices": idx[i:i + 256]})[:, cols] for i in range(0, idx.size, 256)])

    def __getattr__(self, name):
        raise RuntimeError(f"lazy dijkstra: unsupported use .{name}")


def _dijkstra_patched(**kw):
    return _LazyDijkstra(kw)


import trimesh.ray.ray_triangle as _rt  # noqa: E402

_rtid = _rt.ray_triangle_id
RAY_CHUNK = 256


def _rtid_chunked(triangles, ray_origins, ray_directions, triangles_normal=None, tree=None, multiple_hits=True):
    ro, rd = np.asanyarray(ray_origins, dtype=np.float64), np.asanyarray(ray_directions, dtype=np.float64)
    if len(ro) <= RAY_CHUNK:
        return _rtid(triangles, ro, rd, triangles_normal=triangles_normal, tree=tree, multiple_hits=multiple_hits)
    parts = []
    for i in range(0, len(ro), RAY_CHUNK):
        t, r, loc = _rtid(triangles, ro[i:i + RAY_CHUNK], rd[i:i + RAY_CHUNK], triangles_normal=triangles_normal,
                          tree=tree, multiple_hits=multiple_hits)
        if len(t):
            parts.append((t, r + i, loc))
    if not parts:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    return tuple(np.concatenate(x) for x in zip(*parts))


_rt.ray_triangle_id = _rtid_chunked

import robot_model.robot_model_process as _rmp  # noqa: E402

_dijkstra = _rmp.dijkstra
_rmp.dijkstra = _dijkstra_patched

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
