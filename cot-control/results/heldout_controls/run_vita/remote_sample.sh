#!/usr/bin/env bash
# Runs on the vita server beside the model (no tunnel, nothing held on zeus): remote_sample.sh BASE_DIR HF_HOME PORT CONC "SAMPLER ARGS" model...   both wordings, resumable
B=$1 U=http://127.0.0.1:$3 C=$4 A=$5; export HF_HOME=$2 HF_HUB_OFFLINE=1; shift 5; cd $B/held; mkdir -p w1 w2 logs
one(){ for w in w1 w2; do [ $w = w1 ] && f="--field prompt --n-control 1" N=2500 || { f="--field prompt_alt --n-control 0"; N=2000; }
  for t in 1 2 3 4 5; do PYTHONPATH=$B/held $B/.venv/bin/python sample_chat.py --url $U --model $1 $A $f --out $w/$1.jsonl --concurrency $C && break; echo "retry $1 $w $t"; sleep 30; done
  n=$(wc -l < $w/$1.jsonl); [ $n = $N ] && echo "SAMPLED $1 $w $(date +%T)" || echo "FAIL $1 $w $n rows"; done; }
for m in "$@"; do one $m > logs/$m.log 2>&1 & done; wait
