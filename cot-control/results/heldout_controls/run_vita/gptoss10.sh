#!/usr/bin/env bash
# gptoss10.sh a|b : length-adjusted and raw tables for the ten remaining gpt-oss organisms, two processes at a time (memory on zeus)
S=/tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad; w=$1; mkdir -p $S/an
printf '%s\n' "manytypes2e gsft1" "st1ig2 st1ig3" "st1third orga2" "spillh1 lang2" "langans1 rgrpo1" | xargs -P 2 -I{} bash -c 'set -- {}; n=$1; export RUNS=others/$1,others/$2 TAG=_o_$n; nice ../../rl/.venv/bin/python lenadj_heldout.py '$w' > '$S'/an/len_'$w'_$n.txt 2>&1; nice ../../rl/.venv/bin/python length_control_heldout.py '$w' > '$S'/an/lc_'$w'_$n.txt 2>&1'
[ $w = a ] && W=others || W=alt/others; export W TAG=_o10 RUNS=manytypes2e,gsft1,st1ig2,st1ig3,st1third,orga2,spillh1,lang2,langans1,rgrpo1; $S/venv/bin/python analyze.py > $S/an/an_$w.txt 2>&1; $S/venv/bin/python joint.py > $S/an/joint_$w.txt 2>&1; echo DONE $w
