# Paths for the new-model evaluations on Simon's laptop (source from the worktree root). Data, KITE and weights live in the
# main checkout; code comes from this branch.
MAIN=${GETKITE_MAIN:-/home/simte/GETyourKITE}
export KITE_ROOT=$MAIN/third_party/KITE GETKITE_KITE_ROOT=$MAIN/third_party/KITE
export GETKITE_KITE_CHECKPOINT=$KITE_ROOT/checkpoints/decoder/release.pt
export GETKITE_LEAP_DATA=$MAIN/third_party/get-ur-kite-dataset/data GETKITE_LEAP_REGIME=kite_code
export GETKITE_RUNS=$MAIN/outputs/runs WANDB_MODE=disabled MUJOCO_GL=egl
export PYTHONPATH=$PWD/src
OUT=$MAIN/outputs/new_models
# name -> run_dir (checkpoints/manifest.tsv)
declare -A RUN=([bnew_tail_s0]=eval/bnew_tail_s0 [bnew_tail_s1]=eval/bnew_tail_s1 [bnew_tail_s2]=eval/bnew_tail_s2
                [bw1_s0]=eval/bw1_s0 [bw1_s1]=eval/bw1_s1 [bw1_s2]=eval/bw1_s2 [bw1_s3]=eval/bw1_s3
                [rt1_s0]=eval/rt1_s0 [rt1_s2]=eval/rt1_s2
                [cf3e_s0_check]=cf3e_long_hf)
ROWS=(bnew_tail_s0 bnew_tail_s1 bnew_tail_s2 bw1_s0 bw1_s1 bw1_s2 bw1_s3)
