#!/bin/bash
# F0 runs: <tag> <code dir>. Barrett ep55 (kite via janice default; kite + bnew_tail_s0 via ours); Wuji / Allegro shipped eps 0-2 (kite, bnew_tail_s0; ours)
S=/tmp/claude-0/-home-user-get-ur-kite/ed0e228b-20b9-503e-82b5-4ef58d38307c/scratchpad; tag=$1 code=$2; O=$S/nh/f0/$tag; mkdir -p $O
RE=$code/scripts/closed_loop_sim/run_episode.sh; CK=$S/ep55/ckpt/bnew_tail_s0.pt
{
echo "bash $RE $S/ep55 55 $O/barrett/kite_janice/55 kite --hand barrett"
echo "bash $RE $S/ep55 55 $O/barrett/kite/55 kite --hand barrett --adapter ours"
echo "bash $RE $S/ep55 55 $O/barrett/bnew_tail_s0/55 $CK --hand barrett --adapter ours"
for h in wuji allegro; do for e in 0 1 2; do
  echo "bash $RE $S/ep55 $e $O/$h/kite/$e kite --hand $h"
  echo "bash $RE $S/ep55 $e $O/$h/bnew_tail_s0/$e $CK --hand $h"
done; done
} > $O/cmds.txt
xargs -P 3 -I{} bash -c '{} > /dev/null 2>&1; echo "rc=$? :: {}"' < $O/cmds.txt > $O/rc.txt
echo F0_$tag DONE; grep -c "rc=0" $O/rc.txt
