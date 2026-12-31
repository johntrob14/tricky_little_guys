#!/usr/bin/env bash
# launch.sh HOST BASE_DIR HF_HOME PORT CONC "SAMPLER ARGS" model...   start remote_sample.sh on the server, detached
h=$1 d=$2 hf=$3 port=$4 c=$5 a=$6; shift 6
timeout 30 ssh -n $h "cd $d/held; setsid nohup bash remote_sample.sh $d $hf $port $c '$a' $* > /dev/null 2>&1 < /dev/null & disown; exit 0"; echo "$h $* $?"
