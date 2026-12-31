#!/usr/bin/env bash
# fam.sh BASE RUN[,RUN2] : length-adjusted, five-bin, pass, joint tables for one non-gpt-oss family, both wordings, against its own base. Output in $S/an/fam_RUN_*.txt
S=/tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad; b=$1; r=$2; n=${r%%,*}; mkdir -p $S/an; Q=others/${r//,/,others/}
export BASE=others/$b RUNS=$Q TAG=_f_$n; nice ../../rl/.venv/bin/python lenadj_heldout.py > $S/an/fam_${n}_len.txt 2>&1
for w in a b; do TAG=_f${w}_$n nice ../../rl/.venv/bin/python length_control_heldout.py $w > $S/an/fam_${n}_lc_$w.txt 2>&1; done
export BASE=$b RUNS=$r; for w in a b; do [ $w = a ] && export W=others || export W=alt/others; TAG=_f_$n $S/venv/bin/python analyze.py > $S/an/fam_${n}_an_$w.txt 2>&1; TAG=_f_$n $S/venv/bin/python joint.py > $S/an/fam_${n}_joint_$w.txt 2>&1; done
