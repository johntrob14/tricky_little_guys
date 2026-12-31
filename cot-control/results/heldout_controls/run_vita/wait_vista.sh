#!/bin/bash
# exit when the state of any of my heldout jobs changes; polls every 4 minutes
st(){ tacc -s vista jobs -a 2>/dev/null | awk '/heldout-/{print $1,$2,$3}' | sort; }
a=$(st); for i in $(seq 100); do sleep 240; b=$(st); [ "$a" != "$b" ] && { diff <(echo "$a") <(echo "$b"); exit 0; }; done
