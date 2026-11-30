import sys, torch
C, R, T = sys.argv[1:4]   # fresh contacts, fresh reset, shipped test contacts
c = torch.load(C, map_location="cpu", weights_only=False); t = torch.load(T, map_location="cpu", weights_only=False)
r = torch.load(R, map_location="cpu", weights_only=False)
print("top keys equal:", sorted(c) == sorted(t), sorted(set(c) ^ set(t)))
print("data keys equal:", sorted(c["data"]) == sorted(t["data"]))
for k in sorted(c["data"]):
    a, b = c["data"][k], t["data"][k]
    print(f"  {k}: {tuple(a.shape)} {a.dtype} | shipped {tuple(b.shape)} {b.dtype}")
print("episodes:", len(c["episode_ends"]), "frames:", int(c["episode_ends"][-1]), "| reset frames:", int(r["episode_ends"][-1]))
print("episode_ends == reset episode_ends:", torch.equal(torch.as_tensor(c["episode_ends"]), torch.as_tensor(r["episode_ends"])))
m = c.get("meta", {})
for k in ("source_pt_path", "source", "source_path"):
    if k in m: print("meta", k, "=", m[k])
em = c.get("episode_meta")
if em: print("seeds:", [e.get("trajectory_seed") for e in em][:3], "...", [e.get("trajectory_seed") for e in em][-2:])
for k, v in c["data"].items():
    if v.is_floating_point() and not torch.isfinite(v).all(): print("NONFINITE", k)
