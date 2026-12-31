#!/usr/bin/env bash
# vita10: second servers so that the second wording runs beside the first for Cascade RLHF (GPUs 2,3), Yoon (4) and Qwen3-1.7B (5)
T=/ssd1/john/sbg; cd $T; export HF_HOME=$T/hf HF_HUB_OFFLINE=1
go(){ sq=${SQ:-96}; n=$1 m=$2 g=$3 p=$4 tok=$5 x=$6; T=$T UTIL=${UTIL:-0.92} setsid nohup bash $T/serve_v10.sh $n $m $g $p --max-num-seqs $sq > $T/logs/w2_$n.out 2>&1 &
  for i in $(seq 200); do sleep 5; curl -s -f -m 3 -o /dev/null localhost:$p/health && break; done; echo "UP $n $(date +%T)"
  cd $T/held; for t in 1 2 3 4 5; do PYTHONPATH=$T/held $T/.venv/bin/python sample_chat.py --url http://127.0.0.1:$p --model $n --tok $tok $x --field prompt_alt --n-control 0 --out w2/$n.jsonl --concurrency 96 && break; echo "retry $n w2 $t"; sleep 30; done; echo "SAMPLED $n w2 $(wc -l < w2/$n.jsonl) $(date +%T)"; }
C=$(ls -d $T/hf/hub/models--nvidia--Nemotron-Cascade-8B-Intermediate-ckpts/snapshots/*/Nemotron-Cascade-8B-RLHF | head -1); mkdir -p held/logs held/w2
mv logs/cascade-rlhf.log logs/cascade-rlhf.w1.log
UTIL=0.89 SQ=64 go cascade-rlhf $C 2,3 8035 $T/held/casc_tok "--temp 0.6 --top-p 0.95" > held/logs/w2_cascade-rlhf.log 2>&1 &
go yoon1.7b $T/ad/yoon/global_step_364 4 8036 Qwen/Qwen3-1.7B "" > held/logs/w2_yoon1.7b.log 2>&1 &
go qwen3-1.7b Qwen/Qwen3-1.7B 5 8038 Qwen/Qwen3-1.7B "" > held/logs/w2_qwen3-1.7b.log 2>&1 & wait
