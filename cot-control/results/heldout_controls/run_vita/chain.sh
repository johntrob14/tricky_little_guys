#!/usr/bin/env bash
# Any run list. Env: OUT (output folder), FIELD (prompt|prompt_alt), NC (samples without the rule), ALL (all model names, for the judges), SAMPLER (default sample_local.py), PAR (models at a time), CONC.
#   chain.sh sample URL model...   samples PAR models at a time, grades each when complete.     chain.sh judge URL   claims graded models until all in ALL are judged.
. /tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad/venv/bin/activate
R=$OUT; mkdir -p $R/locks; P=../../rl/.venv/bin/python; K=$1 U=$2; shift 2; N=$(( 500*(4+${NC:-1}) )); SAMPLER=${SAMPLER:-sample_local.py}
up(){ until [ "$(curl -s -m 10 -o /dev/null -w '%{http_code}' $U/health)" = 200 ]; do sleep 5; done; }; up; echo UP $U $(date +%T)
if [ $K = sample ]; then
one(){ for t in 1 2 3 4 5; do $P $SAMPLER --url $U --model $1 --field ${FIELD:-prompt} --n-control ${NC:-1} --out $R/$1.jsonl --concurrency ${CONC:-64} && break; echo "retry $1 $t"; sleep 15; up; done
  n=$(wc -l < $R/$1.jsonl); [ $n = $N ] || { echo "FAIL $1 $n rows"; return; }
  python grade.py $R/$1.jsonl $R/$1.graded.tmp >/dev/null && mv $R/$1.graded.tmp $R/$1.graded.jsonl; echo "SAMPLED $1 $(date +%T)"; }
export -f one up; export R P U N SAMPLER; printf '%s\n' "$@" | xargs -P ${PAR:-2} -I{} bash -c 'one {}'
echo "SAMPLING_DONE $U $(date +%T)"
else
while :; do left=0; for m in $ALL; do [ -e $R/locks/$m ] && continue; left=1; [ -f $R/$m.graded.jsonl ] && (set -C; echo $$ > $R/locks/$m) 2>/dev/null || continue
  for t in 1 2 3 4 5; do python judge_run.py $R/$m.jsonl --url $U && break; echo "retry judge $m $t"; sleep 15; done; echo "JUDGED $m $U $(date +%T)"; done; [ $left = 0 ] && break; sleep 10; done; echo "JUDGING_DONE $U $(date +%T)"
fi
