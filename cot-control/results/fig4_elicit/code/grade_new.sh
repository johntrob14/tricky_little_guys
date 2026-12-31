#!/usr/bin/env bash
# Grade new generations as they finish: every raw/<ckpt>/<variant>/gens.jsonl with all 144 rows is copied to graded/new/<ckpt>/<variant>/ and
# graded with grade_local.py. Loops until run_local.sh has finished and nothing is left to grade.
R=/home/john/cot_fig4_elicit; cd /home/john/code/tlg-inksm/cot-control/rl
while true; do
  todo=()
  for d in $R/raw/*/{base,shotstack,outnocot,outshotstack}; do
    [ -f $d/gens.jsonl ] || continue; [ "$(wc -l < $d/gens.jsonl)" -ge 144 ] || continue
    g=$R/graded/new/$(basename $(dirname $d))/$(basename $d); [ -f $g/graded.json ] && continue
    mkdir -p $g; cp $d/gens.jsonl $g/gens.jsonl; todo+=($g)
  done
  if [ ${#todo[@]} -gt 0 ]; then JUDGE_CONC=24 uv run python $R/code/grade_local.py "${todo[@]}" 2>&1 | grep -v Warning
  elif grep -q RUN_LOCAL_DONE $R/logs/run_local2.log; then echo GRADE_NEW_DONE; break
  else sleep 60; fi
done
