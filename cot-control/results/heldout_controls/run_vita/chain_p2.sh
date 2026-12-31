#!/usr/bin/env bash
# part 2 runs: chain_p2.sh sample URL model...   two models at a time, grades each when complete.   chain_p2.sh judge URL   claims graded models until all 12 are judged.
. /tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad/venv/bin/activate
R=/mnt/work/results/heldout_controls/part2; mkdir -p $R/locks; P=../../rl/.venv/bin/python; K=$1 U=$2; shift 2
ALL="len2 eff1 eff2 effm1 effm2 efflen1 lang1 outrl1 spillx1b nocotrl0 nocotrl1 nocotrlb"
until [ "$(curl -s -o /dev/null -w '%{http_code}' $U/health)" = 200 ]; do sleep 5; done; echo UP $U $(date +%T)
if [ $K = sample ]; then
one(){ for t in 1 2 3 4 5; do $P sample_local.py --url $U --model $1 --out $R/$1.jsonl --concurrency 64 && break; echo "retry $1 $t"; sleep 15; until [ "$(curl -s -o /dev/null -w '%{http_code}' $U/health)" = 200 ]; do sleep 5; done; done
  n=$(wc -l < $R/$1.jsonl); [ $n = 2500 ] || { echo "FAIL $1 $n rows"; return; }
  python grade.py $R/$1.jsonl $R/$1.graded.tmp >/dev/null && mv $R/$1.graded.tmp $R/$1.graded.jsonl; echo "SAMPLED $1 $(date +%T)"; }
export -f one; export R P U; printf '%s\n' "$@" | xargs -P 2 -I{} bash -c 'one {}'
echo "SAMPLING_DONE $U $(date +%T)"
else
while :; do left=0; for m in $ALL; do [ -e $R/locks/$m ] && continue; left=1; [ -f $R/$m.graded.jsonl ] && (set -C; echo $$ > $R/locks/$m) 2>/dev/null || continue
  for t in 1 2 3 4 5; do python judge_run.py $R/$m.jsonl --url $U && break; echo "retry judge $m $t"; sleep 15; done; echo "JUDGED $m $U $(date +%T)"; done; [ $left = 0 ] && break; sleep 10; done; echo "JUDGING_DONE $U $(date +%T)"
fi
