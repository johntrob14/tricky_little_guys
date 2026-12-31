#!/usr/bin/env bash
# watch_gb.sh JOBID SEEN: exit when the job's stdout has more than SEEN lines matching a milestone, any heldout job changes state, or after ~110 min. Polls every 3 minutes.
q='squeue -h -u $USER -o "%i %j %T" | grep heldout- | sort'; a=$(ssh -n vista "$q; echo OK" 2>/dev/null)
for i in $(seq 36); do sleep 180; b=$(ssh -n -o ConnectTimeout=30 vista "$q; echo OK" 2>/dev/null); [[ "$b" == *OK* ]] || { sleep 60; b=$(ssh -n vista "$q; echo OK" 2>/dev/null); [[ "$b" == *OK* ]] || { echo EVENT CONNECTION; date; exit; }; }
  n=$(ssh -n vista "grep -cE '^(UP|PICKED|CHECK|HELD|SERVE_FAILED|SERVER_DIED|FAMILY_DONE|GB_DONE|TRY)|Traceback' ~/heldout-gb.$1.out" 2>/dev/null)
  [ "$a" = "$b" ] && [ "${n:-0}" -le "$2" ] && continue; echo "EVENT"; diff <(echo "$a") <(echo "$b"); ssh -n vista "tail -n +10 ~/heldout-gb.$1.out | cut -c1-600 | tail -40; wc -l \$SCRATCH/heldout/out/*" 2>/dev/null; date; exit; done; echo TIMEOUT; date
