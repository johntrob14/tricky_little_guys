#!/usr/bin/env bash
# watch.sh SKIP...: exit at the first event not in SKIP. Vista job changes, q36 check, judging milestones, a dead sampler, VPN down, low memory on zeus, or 110 minutes.
S=/tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad; SK=" $* "; sk(){ [[ "$SK" == *" $1 "* ]]; }; ev(){ sk $1 && return 1; echo "EVENT $*"; date; exit 0; }
st(){ tacc -s vista jobs 2>/dev/null | awk '/heldout-/{print $1,$2,$3}' | sort; }; a=$(st)
for i in $(seq 110); do sleep 60
  [ $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) -lt 2000 ] && ev MEM low memory
  grep -q '^served base' $S/hc_q36b.log && ev Q36 done; pgrep -f 'run_vita/hosted_check.py' >/dev/null || ev Q36 ended
  grep -q 'JUDGED rgrpo1' $S/jr2_*.log && ev G1 last gpt-oss model judged; [ $(cat $S/jr2_*.log | grep -c 'JUDGED rgrpo1') -ge 2 ] && ev G2 last gpt-oss judged both
  for f in q9b1 cascade-rlhf yoon1.7b q38 q36 nemo1; do [ -e $S/fam_$f ] || { b2=$(case $f in q9b1) echo qwen3.5-9b;; cascade-rlhf) echo cascade-ifrl;; yoon1.7b) echo qwen3-1.7b;; q38) echo qwen3.8-27b;; q36) echo qwen3.6-35b;; nemo1) echo nemotron;; esac); k=0; for d in others alt/others; do for m in $f $b2; do R=/mnt/work/results/heldout_controls/$d; [ -f $R/$m.judged.jsonl ] && ! pgrep -f "judge_run.py $R/$m.jsonl" >/dev/null && k=$((k+1)); done; done; [ $k = 4 ] && { touch $S/fam_$f; ev FAMILY $f judged on both wordings; }; }; done
  [ $((i%5)) = 0 ] || continue
  utvpn status 2>/dev/null | grep -q '^up' || { sleep 60; utvpn status | grep -q '^up' || ev VPN down; }
  b=$(st); [ "$a" != "$b" ] && { diff <(echo "$a") <(echo "$b"); ev VISTA; a=$b; }
  sk Q36N || { x=$(timeout 30 ssh -n vita14 "grep -E \"FAILED|DIFFERS|^UP\" /ssd1/john/sbg/logs/q36_v14.log" 2>/dev/null); [ -n "$x" ] && ev Q36N $x; }
  for h in vita1:/ssd2 vita7:/ssd1 vita10:/ssd1 vita14:/ssd1; do x=$(timeout 30 ssh -n ${h%%:*} "grep -hE 'FAIL|SAMPLED|retry' ${h#*:}/john/sbg/held/logs/*.log" 2>/dev/null | grep -vE 'SAMPLED (q9b1|qwen3.5-9b) w1'); y=$(echo "$x" | grep -E 'FAIL|retry'); [ -n "$y" ] && ev FAIL ${h%%:*} $y; done
done; echo TIMEOUT; date
