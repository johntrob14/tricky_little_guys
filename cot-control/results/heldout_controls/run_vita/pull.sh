#!/usr/bin/env bash
# every 5 minutes copy finished rows from the vita servers to zeus (R/pull/{w1,w2}); a completed file is graded into others/ or alt/others/
R=/mnt/work/results/heldout_controls; mkdir -p $R/pull/{w1,w2}
. /tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad/venv/bin/activate
while :; do for h in vita1:/ssd2/john/sbg vita7:/ssd1/john/sbg vita10:/ssd1/john/sbg vita14:/ssd1/john/sbg; do for w in w1 w2; do timeout 900 rsync -a --append -e 'ssh -o BatchMode=yes' ${h%%:*}:${h#*:}/held/$w/ $R/pull/$w/ 2>/dev/null; done; done
  for w in w1 w2; do [ $w = w1 ] && d=$R/others N=2500 || { d=$R/alt/others; N=2000; }; for f in $R/pull/$w/*.jsonl; do [ -f "$f" ] || continue; m=$(basename $f .jsonl); [ -f $d/$m.graded.jsonl ] && continue; [ $(wc -l < $f) = $N ] || continue
    cp $f $d/$m.jsonl && python grade.py $d/$m.jsonl $d/$m.graded.tmp > /dev/null && mv $d/$m.graded.tmp $d/$m.graded.jsonl && echo "PULLED $m $w $(date +%T)"; done; done; sleep 300; done
