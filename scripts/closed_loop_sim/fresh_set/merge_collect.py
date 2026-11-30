"""Merge per-object collect_object_suite.py payloads (one process per object, run in parallel) into one payload,
as a single sequential run over the same objects would have written it.

    python -I merge_collect.py OUT.pt IN_obj0.pt IN_obj1.pt ...    (inputs in collection order)

Each object's collection in KITE's collect_object_suite.py builds its own environment and uses explicit seeds
(dataset.seed + object_index*100000 + attempt), so a per-object run computes the same episodes as the sequential loop.
What the sequential run would differ in, and is rebuilt here: data[] concatenated in input order, episode_ends offset,
episode_meta[*].episode_index renumbered globally, and the list-level meta fields (collection_object_ids,
episodes_per_object(_counts), num_episodes, num_frames, objects_per_suite) meta.source.path (= OUT) and
meta.source.source_indices (= 0..N-1). Everything else
in meta must be equal across inputs (checked) and is kept. meta["merged_from"] records the inputs.
"""
import hashlib
import sys
from collections import Counter

import torch


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out, *ins = sys.argv[1:]
    P = [torch.load(p, map_location="cpu", weights_only=False) for p in ins]
    LIST_KEYS = {"collection_object_ids", "episodes_per_object", "episodes_per_object_counts", "num_episodes",
                 "num_frames", "objects_per_suite"}
    base = P[0]["meta"]
    def comparable(m):  # meta.source.path is each payload's own output path; the merged payload gets OUT
        m = dict(m)
        if isinstance(m.get("source"), dict):
            m["source"] = {k: v for k, v in m["source"].items() if k not in ("path", "source_indices")}
        return m
    cb = comparable(base)
    for p, x in zip(ins[1:], P[1:]):
        cx = comparable(x["meta"])
        for k in set(cb) | set(cx):
            if k not in LIST_KEYS and str(cb.get(k)) != str(cx.get(k)):
                raise SystemExit(f"meta[{k}] differs between inputs ({ins[0]} vs {p})")
    keys = list(P[0]["data"].keys())
    if any(list(x["data"].keys()) != keys for x in P):
        raise SystemExit("data keys differ between inputs")
    data = {k: torch.cat([x["data"][k] for x in P], 0) for k in keys}
    ends, ep_meta, off = [], [], 0
    for x in P:
        e = [int(v) for v in x["episode_ends"]]
        ends += [off + v for v in e]
        off += e[-1]
        for m in x["episode_meta"]:
            ep_meta.append(dict(m, episode_index=len(ep_meta)))
    objs = [m["object_id"] for m in ep_meta]
    order = list(dict.fromkeys(objs))
    counts = {o: c for o, c in Counter(objs).items()}
    meta = dict(base)
    if isinstance(meta.get("source"), dict):
        meta["source"] = dict(meta["source"], path=str(out))
        if "source_indices" in meta["source"]:
            meta["source"]["source_indices"] = list(range(sum(len(x["episode_meta"]) for x in P)))
    meta.update(collection_object_ids=order, episodes_per_object_counts={o: counts[o] for o in order},
                episodes_per_object=(counts[order[0]] if len(set(counts.values())) == 1 else None),
                num_episodes=len(ep_meta), num_frames=int(off), objects_per_suite=len(order),
                merged_from=[{"path": p, "sha256": sha(p)} for p in ins])
    payload = dict(P[0]); payload.update(meta=meta, data=data, episode_ends=torch.tensor(ends, dtype=P[0]["episode_ends"].dtype),
                                         episode_meta=ep_meta)
    torch.save(payload, out)
    print(f"{out}: {len(ep_meta)} episodes, {off} frames, {counts}")


if __name__ == "__main__":
    main()
