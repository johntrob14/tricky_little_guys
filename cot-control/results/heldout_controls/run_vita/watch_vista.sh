#!/usr/bin/env bash
# exit when a heldout job on Vista changes state, the Vista connection drops, or after ~115 minutes. Polls every 5 minutes.
st(){ ssh -n -o ConnectTimeout=30 vista 'squeue -h -u $USER -o "%i %j %T" | grep heldout-; echo OK' 2>/dev/null | sort; }
a=$(st); echo "$a"
for i in $(seq 23); do sleep 300; b=$(st); case "$b" in *OK*) ;; *) sleep 60; b=$(st); case "$b" in *OK*) ;; *) echo "EVENT CONNECTION"; tacc -s vista status; date; exit;; esac;; esac
  [ "$a" = "$b" ] || { echo "EVENT VISTA"; diff <(echo "$a") <(echo "$b"); date; exit; }; done; echo TIMEOUT; date
