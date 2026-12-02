"""Janice's demo_task.py flow (cf3e-evaluation @ 00341fe) for any floating hand, with our hand-agnostic J1 adapter.

    python scripts/closed_loop_sim/demo_task_j1.py --hand wuji|allegro|barrett --indices 0 --record --trace \\
        [--decoder j1 --decoder-checkpoint best.pt] --out OUT -- online_rollout.device=cpu online_rollout.backend=raw env.backend=raw

Her demo_task.py is imported (read-only) from $CLOSED_LOOP_SIM_ROOT/gk/scripts (setup_sim.sh) for its argument
parser, episode selection, log redirection and task table; only main() is restated here, with two changes:
  --decoder j1 (any hand) loads getkite.closed_loop.j1_rollout_adapter instead of her Barrett-only "cf3e" adapter,
  --trace works for any floating hand (getkite.closed_loop.execution_trace),
  --calls 1|2|3 (J1 only, default 1): decoder calls per control step, Janice's refinement semantics (cf3e-evaluation
  1baedf7): same intent, each inner call starts from the previous prediction, only the last goes to the simulator,
  --alpha-wrist A --alpha-fingers B (J1 only, default 1): step-gain wrapper on the command (StepGain; probe A),
  --press-frac P (J1 only; not given = the code path of before): post-contact finger press (Press; probe B,
  docs/press_probe_proposal.md); P = 0 is off (recorded as press_frac 0 in j1_adapter.json only).
Everything else (KITE's Hydra args, scoring session, video display, result checks, score file) is hers verbatim.
Outputs: kite_results_placing_<hand>.npz, scores_placing_<hand>.json, rollout_trace.npz / execution_trace.npz
(--trace), j1_actions.npz + j1_adapter.json (--decoder j1). Needs our repo's src (not hers) first on PYTHONPATH.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import getkite.closed_loop  # noqa: F401  (our package must win before her script puts its src/ on sys.path)


def her_demo():
    root = Path(os.environ.get("CLOSED_LOOP_SIM_ROOT", "")) / "gk" / "scripts" / "demo_task.py"
    if not root.exists():
        raise SystemExit(f"Janice's demo_task.py not found at {root}; source <ROOT>/env.sh from setup_sim.sh")
    spec = importlib.util.spec_from_file_location("janice_demo_task", root)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    D = her_demo()
    argv = sys.argv[1:]
    calls = 1
    if "--calls" in argv:  # ours, not in her parser: take it out before she parses
        i = argv.index("--calls"); calls = int(argv[i + 1]); del argv[i:i + 2]
        if calls not in (1, 2, 3):
            raise SystemExit("--calls must be 1, 2 or 3")
    alpha = {"--alpha-wrist": 1.0, "--alpha-fingers": 1.0}  # ours (StepGain, probe A); default 1 = off
    for k in alpha:
        if k in argv:
            i = argv.index(k); alpha[k] = float(argv[i + 1]); del argv[i:i + 2]
    press = None  # ours (Press, probe B); not given = not requested
    if "--press-frac" in argv:
        i = argv.index("--press-frac"); press = float(argv[i + 1]); del argv[i:i + 2]
    j1 = "--decoder" in argv and argv[argv.index("--decoder") + 1] == "j1"
    if j1:  # her parser knows kite|cf3e; parse as cf3e, run as j1
        argv[argv.index("--decoder") + 1] = "cf3e"
    sys.argv = [sys.argv[0], *argv]
    # NH (docs/newhand_live_proposal.md, option A): the sim root's added hands (KITE registry) join her hand table here, in
    # this process only (her file is unchanged); --hand nh_<h> -> KITE config rollout_gt_contacts/object_suite_nh_<h>
    reg = Path(os.environ.get("CLOSED_LOOP_SIM_ROOT", "")) / "kite" / "experiment" / "conf" / "nh_hands_registry.json"
    if reg.exists():
        for e in json.loads(reg.read_text()).values():
            D.HANDS.setdefault(f"nh_{e['hand']}", f"{e['hand']} (floating, NH)")
    args, extra = D.parse_args()
    if args.hand.startswith("nh_") and not j1:
        raise SystemExit("KITE's released decoder has no head for an NH hand (per-manipulator heads); use --decoder j1")
    decoder = "j1" if j1 else args.decoder
    if decoder == "cf3e":
        raise SystemExit("use --decoder j1 here (her Barrett-only 'cf3e' adapter is run by her demo_task.py)")
    if decoder == "j1":
        if args.decoder_checkpoint is None:
            raise SystemExit("--decoder j1 needs --decoder-checkpoint PATH")
        args.decoder_checkpoint = args.decoder_checkpoint.expanduser().resolve(strict=True)
    elif calls != 1 or alpha["--alpha-wrist"] != 1 or alpha["--alpha-fingers"] != 1 or press is not None:
        raise SystemExit("--calls / --alpha-* / --press-frac only apply to --decoder j1")
    if any(x.lstrip("+").startswith("online_rollout.parallel.num_workers=") and x.rsplit("=", 1)[1] != "1" for x in extra):
        raise SystemExit("J1 / --trace require one rollout worker (the adapter and the observer run in this process)")
    os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "darwin" or not args.record else "egl"
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    from getkite.kite_bridge import ScoringSession, add_kite_to_path, run_kite_script
    from getkite.report import plain

    add_kite_to_path()
    from getkite.viz import VideoDisplay, ViewerDisplay, substep_hook

    task = D.TASKS[args.task]
    config_name = f"rollout_gt_contacts/object_suite_{args.hand}"
    indices = D.episode_indices(args, config_name)
    if not indices:
        raise SystemExit("no episodes selected")
    if args.trace and (args.task != "placing" or len(indices) != 1):
        raise SystemExit("--trace supports one placing episode")
    out = args.out.resolve()
    result_file = out / f"kite_results_{args.task}_{args.hand}.npz"
    result_file.unlink(missing_ok=True)
    trace_args = [f"+online_rollout.save_vis_trace_npz={out / 'rollout_trace.npz'}"] if args.trace else []
    kite_args = [
        f"--config-name={config_name}",
        f"online_rollout.indices=[{','.join(map(str, indices))}]",
        "online_rollout.parallel.num_workers=1",
        "online_rollout.render=false",
        "perception.include_camera_obs=false",
        f"online_rollout.save_results_npz={result_file}",
        f"hydra.run.dir={out / 'hydra'}",
        *task["overrides"](args.hand),
        *trace_args,
        *extra,
    ]
    log = None if args.verbose else out / "kite_log.txt"
    print(f"{D.HANDS[args.hand]}, {task['name']}, episode{'s' if len(indices) > 1 else ''} "
          f"{', '.join(map(str, indices))} ({'recording videos' if args.record else 'viewer'}; decoder {decoder})", flush=True)
    session = ScoringSession()
    code = 0
    with D.output_to(log) as say:
        common = dict(title=f"{decoder.upper()} - {task['title']}", labels=[str(k) for k in indices], hand=D.HANDS[args.hand], say=say)
        if args.record:
            w, h = (int(x) for x in args.video_size.lower().split("x"))
            display = VideoDisplay(session, out_dir=out, size=(w, h), fps=args.video_fps, speed=args.video_speed,
                                   prefix=f"{args.task}_{args.hand}_", **common)
        else:
            display = ViewerDisplay(session, speed=args.speed, panels=args.panels, **common)
        try:
            if args.trace:
                from getkite.closed_loop.execution_trace import ExecutionTrace
                capture = ExecutionTrace(out / "execution_trace.npz", decoder)
            else:
                capture = contextlib.nullcontext()
            with session, capture, substep_hook(display.on_substep):
                if decoder == "j1":
                    from getkite.closed_loop.j1_rollout_adapter import run_j1_rollout
                    code = run_j1_rollout(kite_args, args.decoder_checkpoint, out, calls, alpha["--alpha-wrist"], alpha["--alpha-fingers"],
                                          press_frac=press)
                else:
                    code = run_kite_script("experiment/rollout_gt_contacts.py", kite_args)
        except Exception as exc:
            say(f"error: {type(exc).__name__}: {exc}")
            code = 1
        finally:
            display.close()

    results = plain(session.results())
    for result, source_index in zip(results, indices):
        result["source_episode"] = source_index
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    if not code:
        if not result_file.exists() or len(results) != len(indices):
            code = 1
        else:
            with np.load(result_file, allow_pickle=False) as saved:
                payload = {k: saved[k] for k in saved.files}
            if any(str(x) for x in payload["error_messages"]):
                code = 1
            if decoder == "j1":
                metadata = json.loads((out / "j1_adapter.json").read_text())
                payload.update(action_decoder=np.asarray("j1"),
                               decoder_calls_per_control_step=np.asarray(calls),
                               step_gain_alpha_wrist=np.asarray(alpha["--alpha-wrist"]),
                               step_gain_alpha_fingers=np.asarray(alpha["--alpha-fingers"]),
                               action_decoder_checkpoint=np.asarray(str(args.decoder_checkpoint)),
                               action_decoder_sha256=np.asarray(metadata["checkpoint_sha256"]),
                               low_level_checkpoint_role=np.asarray("KITE runtime bootstrap; actions come from action_decoder"))
                if press:  # P > 0 only: a P = 0 result file stays byte-identical to the code before the press option
                    payload.update(press_frac=np.asarray(press))
                np.savez_compressed(result_file, **payload)
    scores_path = out / f"scores_{args.task}_{args.hand}.json"
    scores_path.write_text(json.dumps({
        "script": "experiment/rollout_gt_contacts.py", "args": kite_args, "decoder": decoder, "exit_code": code,
        "decoder_checkpoint": str(args.decoder_checkpoint) if decoder == "j1" else None,
        "decoder_calls_per_control_step": calls,
        "step_gain_alpha_wrist": alpha["--alpha-wrist"], "step_gain_alpha_fingers": alpha["--alpha-fingers"],
        "requested_indices": indices, "episodes": results,
    }, indent=2) + "\n")
    n = len(results)
    if n:
        print(f"{n} episode{'s' if n > 1 else ''}: mean score {100 * sum(r['score'] for r in results) / n:.0f} %, "
              f"success {sum(r['success'] for r in results)}/{n}")
    if code and log is not None:
        print(f"KITE stopped with an error; the end of {log}:\n{D.log_tail(log)}", file=sys.stderr)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code))  # as hers: skip interpreter teardown (GL contexts)


if __name__ == "__main__":
    main()
