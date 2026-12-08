"""Make a KITE root run the task (interaction) policy on the NH hands (docs/task_policy_nh_plan.md).

Run it on a sim root that already has (1) the NH hands registered (copy of the NH2 sim root's kite/, with
experiment/conf/nh_hands_registry.json) and (2) the private task-policy bundle installed
(scripts/install_kite_task_policies.py). It changes only files inside that root, never this repo:

- writes experiment/conf/task_policies/object_suite_nh_<hand>.yaml for every registered NH hand, from the
  Wuji placing config (the NH hands are floating hands built like Wuji): embodiment, start pose and output
  paths swapped, nothing else;
- lets the placing evaluator and the high/low runtime loader accept NH embodiments: they go down the
  floating robot-model path used for Allegro and Barrett, and the runtime loads KITE's Wuji head for its
  metadata only, as the NH2 rollout patch does (the head is never called: our decoder replaces it).

Every textual patch must match the expected number of times, or the script stops without writing.
--check prints the SHA256 of every file it writes or patches (for the run manifest).

    GETKITE_KITE_ROOT=<root>/kite python scripts/setup_nh_task_policy_root.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

NH_SET = "_GETKITE_NH_HANDS"
NH_DEF = (f"\n\n# GETyourKITE NH (scripts/setup_nh_task_policy_root.py): added floating hands, handled like Allegro/Barrett.\n"
          f"{NH_SET} = set(__import__('json').loads((__import__('pathlib').Path(__file__).resolve().parents[1] / "
          f"'experiment' / 'conf' / 'nh_hands_registry.json').read_text()))\n")

EVAL = "experiment/evaluate_archived_placing_policy.py"
PIPE = "experiment/pipeline_high_low_policy.py"
# (old, new, expected count) per file; applied in order.
PATCHES = {
    EVAL: [
        ('{"allegro_right", "barrett", "wujihand_right"}', f'({{"allegro_right", "barrett", "wujihand_right"}} | {NH_SET})', 4),
        ('{"wujihand_right", "allegro_right", "barrett"}', f'({{"wujihand_right", "allegro_right", "barrett"}} | {NH_SET})', 1),
        ('{"allegro_right", "barrett"}', f'({{"allegro_right", "barrett"}} | {NH_SET})', 8),
        # the two reset-source checks in _validate_runtime_matches_env (multi-line sets)
        ('_kind == "robot_model_q" and env_embodiment not in {',
         f'_kind == "robot_model_q" and env_embodiment not in {NH_SET} and env_embodiment not in {{', 1),
        ('_kind == "latent_source_object_pose" and env_embodiment not in {',
         f'_kind == "latent_source_object_pose" and env_embodiment not in {NH_SET} and env_embodiment not in {{', 1),
    ],
    PIPE: [
        ("            selected_manipulator=str(low_level_manipulator),\n            cotrain_meta=cotrain_meta,\n        )\n",
         "            selected_manipulator=\"wujihand_right\" if str(low_level_manipulator) in " + NH_SET
         + " else str(low_level_manipulator),\n            cotrain_meta=cotrain_meta,\n        )\n"
         "        if str(low_level_manipulator) in " + NH_SET + ":  # GETyourKITE NH: Wuji head for metadata only, never called\n"
         "            low_meta = {k: v for k, v in dict(low_meta).items() if k != \"action_dim\"}\n"
         "            low_meta[\"robot_name\"] = str(low_level_manipulator)\n", 1),
    ],
}
MARK = "GETyourKITE NH (scripts/setup_nh_task_policy_root.py)"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patched(text: str, patches) -> str:
    for old, new, n in patches:
        got = text.count(old)
        if got != n:
            raise SystemExit(f"patch target found {got} times, expected {n}: {old[:70]!r}")
        text = text.replace(old, new)
    # the set must exist before any function runs: define it before the first top-level def, class or decorator
    import re
    i = re.search(r"\n(def |class |@)", text).start()
    return text[:i] + NH_DEF + text[i:]


def nh_config(wuji: str, emb: str, hand: str) -> str:
    swaps = [("embodiment: wujihand_right", f"embodiment: {emb}"),
             ("pose_pt: ./experiment/data/high_level_policy/wuji_start_pose_12.pt",
              f"pose_pt: ./experiment/data/high_level_policy/nh_{hand}_start_pose.pt"),
             ("/object_suite/seed_${policy_seed}/wuji.npz", f"/object_suite/seed_${{policy_seed}}/nh_{hand}.npz"),
             ("dir: outputs/task_policies/object_suite/wuji/seed_${policy_seed}",
              f"dir: outputs/task_policies/object_suite/nh_{hand}/seed_${{policy_seed}}")]
    for old, new in swaps:
        if wuji.count(old) != 1:
            raise SystemExit(f"Wuji config: {old!r} found {wuji.count(old)} times, expected 1")
        wuji = wuji.replace(old, new)
    head, rest = wuji.split("\n", 1)  # keep Hydra's "# @package _global_" header as the first line
    if head.strip() != "# @package _global_":
        raise SystemExit(f"Wuji config: unexpected first line {head!r}")
    return f"{head}\n# {MARK}: object_suite_wuji.yaml with embodiment {emb}, its start pose and output paths.\n" + rest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only print SHA256 of the written/patched files")
    a = ap.parse_args()
    root = Path(os.environ["GETKITE_KITE_ROOT"]).expanduser().resolve()
    reg = json.loads((root / "experiment/conf/nh_hands_registry.json").read_text())
    conf = root / "experiment/conf/task_policies"
    targets = [conf / f"object_suite_nh_{v['hand']}.yaml" for v in reg.values()] + [root / EVAL, root / PIPE]
    if not a.check:
        wuji = (conf / "object_suite_wuji.yaml").read_text()
        out = {conf / f"object_suite_nh_{v['hand']}.yaml": nh_config(wuji, emb, v["hand"]) for emb, v in reg.items()}
        for rel, pats in PATCHES.items():
            p = root / rel
            text = p.read_text()
            if MARK in text:
                print(f"already patched: {rel}")
                continue
            if p.is_symlink():  # the installer may link files: never write through a link into the bundle
                raise SystemExit(f"{p} is a symlink; copy it into the root first")
            out[p] = patched(text, pats)
        for p, text in out.items():
            compile(text, str(p), "exec") if p.suffix == ".py" else None
        for p, text in out.items():
            p.write_text(text)
            print(f"wrote {p.relative_to(root)}")
    for p in targets:
        print(f"{sha(p)}  {p.relative_to(root)}")
    print(f"NH hands: {', '.join(v['hand'] for v in reg.values())}", file=sys.stderr)


if __name__ == "__main__":
    main()
