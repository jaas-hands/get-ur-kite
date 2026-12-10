#!/bin/bash
# docs/nh2_live_plan.md on Simon's laptop: one stage per call, run from the worktree root (eval/new-models).
#   bash scripts/eval_new_models/nh2_local.sh ckpt                 # rows' checkpoints -> $R/ckpt/<row>.pt, SHA256-checked
#   bash scripts/eval_new_models/nh2_local.sh f0 before|after      # F0 runs (Barrett ep 55; Wuji / Allegro shipped eps 0-2)
#   bash scripts/eval_new_models/nh2_local.sh install              # Aryan's NH files: patch, extract, apply_kite_patch.sh
#   bash scripts/eval_new_models/nh2_local.sh f0cmp                # f0_compare.py on $R/f0 (before vs after)
#   bash scripts/eval_new_models/nh2_local.sh verify55             # Janice's episode-55 check (CF-3e s0, KITE)
#   bash scripts/eval_new_models/nh2_local.sh run <hand...>        # NH2 runs on s11000000 via bw1/one.sh (BW1_JOB=nh2)
# Env: NH2_ROOT (sim root, default outputs/nh2_sim of the main checkout), NH2_OUT (runs), NH2_DATA (fresh-set files),
#      NH2_HANDOVER (Aryan's two tarballs), NH2_JOBS (parallel processes, default 10).
#      Part C (Shadow): NH2_CHECK_HANDS=shadow NH2_CHECKS_OUT=<dir> NH2_EXT=<staged adapters> with NH2_ROOT=<Shadow sim root>.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(cd "$HERE/../.." && pwd); MAIN=${GETKITE_MAIN:-/home/simte/GETyourKITE}
R=${NH2_ROOT:-$MAIN/outputs/nh2_sim}; OUT=${NH2_OUT:-$MAIN/outputs/new_models/nh2}; DATA=${NH2_DATA:-$MAIN/outputs/nh2_data}
HO=${NH2_HANDOVER:-$MAIN/outputs/aryan_nh_handover}; J=${NH2_JOBS:-10}; RUNS=$MAIN/outputs/runs
ROWS=(bnew_tail_s0 bnew_tail_s1 bnew_tail_s2 bw1_s0 bw1_s1 bw1_s2 bw1_s3 cf3e_s0)
declare -A RD=([bnew_tail_s0]=eval/bnew_tail_s0 [bnew_tail_s1]=eval/bnew_tail_s1 [bnew_tail_s2]=eval/bnew_tail_s2
               [bw1_s0]=eval/bw1_s0 [bw1_s1]=eval/bw1_s1 [bw1_s2]=eval/bw1_s2 [bw1_s3]=eval/bw1_s3 [cf3e_s0]=cf3e_long_hf [rt1_s0]=eval/rt1_s0 [rt1_s2]=eval/rt1_s2)
mkdir -p "$OUT"; echo "nh2_local $1 commit=$(git -C "$REPO" rev-parse --short HEAD) $(date -Is)" | tee -a "$OUT/stages.log"
case $1 in
ckpt)
  mkdir -p "$R/ckpt"
  for r in "${ROWS[@]}"; do
    sha=$(awk -v d="${RD[$r]}" '$1 == d {print $3}' "$REPO/checkpoints/manifest.tsv"); [ -n "$sha" ] || { echo "no manifest row for $r" >&2; exit 2; }
    cp "$RUNS/${RD[$r]}/best.pt" "$R/ckpt/$r.pt"; echo "$sha  $R/ckpt/$r.pt" | sha256sum -c -
  done ;;
f0)
  tag=${2:?before|after}; O=$OUT/f0/$tag; mkdir -p "$O"; RE=$REPO/scripts/closed_loop_sim/run_episode.sh; CK=$R/ckpt/bnew_tail_s0.pt
  { echo "bash $RE $R 55 $O/barrett/kite_janice/55 kite --hand barrett"
    echo "bash $RE $R 55 $O/barrett/kite/55 kite --hand barrett --adapter ours"
    echo "bash $RE $R 55 $O/barrett/bnew_tail_s0/55 $CK --hand barrett --adapter ours"
    for h in wuji allegro; do for e in 0 1 2; do
      echo "bash $RE $R $e $O/$h/kite/$e kite --hand $h"; echo "bash $RE $R $e $O/$h/bnew_tail_s0/$e $CK --hand $h"; done; done
  } > "$O/cmds.txt"
  xargs -P 3 -I{} bash -c '{} > /dev/null 2>&1; echo "rc=$? :: {}"' < "$O/cmds.txt" > "$O/rc.txt"
  echo "F0_$tag: $(grep -c 'rc=0' "$O/rc.txt") / $(wc -l < "$O/cmds.txt") runs rc=0" ;;
install)
  K=$R/kite; P=$REPO/scripts/closed_loop_sim/newhand/kite_patch/nh_kite_runtime.patch
  ( cd "$HO" && sha256sum -c --quiet SHA256SUMS ) || { echo "handover SHA256 mismatch" >&2; exit 3; }
  [ "$(git -C "$K" rev-parse HEAD)" = 136159544aea68f5e8b6cc64f17d221e825e3eee ] || { echo "KITE not at 1361595" >&2; exit 3; }
  git -C "$K" diff --quiet && git -C "$K" apply "$P"
  tar -xzf "$HO/nh_kite_files.tar.gz" -C "$K"; ( cd "$K" && sha256sum -c --quiet NH_KITE_FILES_SHA256SUMS )
  mkdir -p "$R/nh_inputs_dir"; tar -xzf "$HO/nh_inputs_v1.tar.gz" -C "$R/nh_inputs_dir"; I=$R/nh_inputs_dir/nh_inputs
  bash "$REPO/scripts/closed_loop_sim/newhand/apply_kite_patch.sh" "$R" "$I/external" "$I/spider" "$I/menagerie" "$R/nh_inputs_dir" ;;
f0cmp)
  ( . "$R/env.sh"; python "$REPO/scripts/closed_loop_sim/newhand/f0_compare.py" "$OUT/f0" ); tail -5 "$OUT/f0/f0_compare.json" ;;
verify55)
  bash "$REPO/scripts/closed_loop_sim/verify_ep55.sh" "$R" "$R/ckpt/cf3e_s0.pt" ;;
checks)  # F1-F4 on the 5 live new hands with NH2's rows, shipped eps 0-5 only (guard job nhs1); never the fresh set
  C=${NH2_CHECKS_OUT:-$OUT/checks}; mkdir -p "$C"; HS=(${NH2_CHECK_HANDS:-inspire aero sharpa metahand schunk})
  ( . "$R/env.sh"; export PYTHONPATH=$REPO/src:$PYTHONPATH; cd "$R/kite" && python "$REPO/scripts/closed_loop_sim/newhand/check_f1.py" "$C/f1.json" $(printf 'nh_%s_right ' "${HS[@]}") > "$C/f1.log" 2>&1 ) || true
  export PA_ROOT=$R PA_OUT=$C BW1_JOB=${NH2_CHECK_JOB:-nhs1} PA_DATA=$DATA  # LEAP (docs/leap_live_plan.md): leapc
  { for h in "${HS[@]}"; do for r in "${ROWS[@]}"; do for e in 0 1 2 3 4; do echo "$h $r $e"; done; done; echo "$h bnew_tail_s0 5"; done; } \
    | xargs -P "$J" -L 1 bash -c 'bash '"$REPO"'/scripts/closed_loop_sim/bw1/one.sh shipped "$0" "$1" "$2"'
  export GETKITE_EXTERNAL=${NH2_EXT:-$R/nh_inputs_dir/nh_inputs/external}  # Aryan's adapters (the live bank uses these); Part C: staged Shadow
  for h in "${HS[@]}"; do ( . "$R/env.sh"; export PYTHONPATH=$REPO/src:$PYTHONPATH; python "$REPO/scripts/closed_loop_sim/check_j1_adapter.py" --run "$C/runs/$h/bnew_tail_s0/5" > "$C/f23_$h.log" 2>&1 ) || true; done
  ( . "$R/env.sh"; python "$HERE/nh2_checks_report.py" "$C" ) ;;
run)
  # LEAP (docs/leap_live_plan.md): NH2_SET=13000000 NH2_RUN_JOB=leap13 NH2_RUN_ROWS="cf3e_s0 bnew_tail_s1 bw1_s2 rt1_s0"
  shift; hands=("$@"); SETN=${NH2_SET:-11000000}; ROWS=(${NH2_RUN_ROWS:-${ROWS[*]}})
  export PA_ROOT=$R PA_OUT=$OUT/s$SETN PA_DATA=$DATA BW1_JOB=${NH2_RUN_JOB:-nh2}; mkdir -p "$PA_OUT"
  for f in object_suite_main_paper_contacts_v1_fresh_s$SETN.pt 100_franka_robotiq_object_suite_pick_place_high_level_fresh_s$SETN.pt; do
    [ -f "$DATA/$f" ] || { echo "missing $DATA/$f" >&2; exit 2; }; done
  ( cd "$DATA" && sha256sum -c --quiet SHA256SUMS ) || { echo "fresh-set SHA256 mismatch" >&2; exit 3; }
  for h in "${hands[@]}"; do rows=("${ROWS[@]}"); case $h in barrett|wuji|allegro) rows+=(kite);; esac
    for r in "${rows[@]}"; do for e in $(seq 0 99); do echo "$h $r $e"; done; done; done > "$PA_OUT/queue_${NH2_QUEUE_TAG:-$(date +%s)}.txt"
  # NH2_QUEUE_TAG set (per-hand jobs in parallel): run only this job's queue, so two jobs never share a run
  if [ -n "${NH2_QUEUE_TAG:-}" ]; then cat "$PA_OUT/queue_$NH2_QUEUE_TAG.txt"; else cat "$PA_OUT"/queue_*.txt; fi | sort -u | xargs -P "$J" -L 1 bash -c 'bash '"$REPO"'/scripts/closed_loop_sim/bw1/one.sh '"$SETN"' "$0" "$1" "$2"'
  echo "runs done: $(find "$PA_OUT/runs" -name done | wc -l)" ;;
*) echo "unknown stage $1"; exit 2 ;;
esac
