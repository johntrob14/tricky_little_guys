#!/usr/bin/env bash
# stop_run.sh MODEL: stop my both.sh run of MODEL with all its children (each run has its own session)
for p in $(pgrep -f "^bash run_vita/both.sh .* $1\$"); do s=$(ps -o sid= -p $p | tr -d ' '); [ "$s" = "$p" ] && kill -- -$s && echo "stopped $p"; done
