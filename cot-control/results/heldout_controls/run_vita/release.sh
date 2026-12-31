#!/usr/bin/env bash
# release.sh SERVER_PID file=rows ... : once every sample file has its rows, wait 2 min and stop that one model server (started by me), so its GPUs are free
p=$1; shift; s=$(ps -o lstart= -p $p); while :; do ok=1; for x in "$@"; do [ "$(wc -l < ${x%=*} 2>/dev/null || echo 0)" -ge ${x#*=} ] || ok=0; done; [ $ok = 1 ] && break; [ "$(ps -o lstart= -p $p)" = "$s" ] || exit; sleep 60; done
sleep 120; [ "$(ps -o lstart= -p $p)" = "$s" ] && kill $p && echo "RELEASED $p $(date)"
