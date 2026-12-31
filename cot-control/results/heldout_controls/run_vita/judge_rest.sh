#!/usr/bin/env bash
# judge_rest.sh PID URL: once chain PID (judging the part 2 second wording) ends, judge the other organisms, gpt-oss and non-gpt-oss side by side, both wordings
while kill -0 $1 2>/dev/null; do sleep 5; done; R=/mnt/work/results/heldout_controls
j(){ OUT=$R/others ALL="$2" bash run_vita/chain.sh judge $1; OUT=$R/alt/others FIELD=prompt_alt NC=0 ALL="$2" bash run_vita/chain.sh judge $1; }
j $2 "manytypes2e gsft1 st1ig2 st1ig3 st1third orga2 spillh1 lang2 langans1 rgrpo1" &
j $2 "cascade-ifrl cascade-rlhf yoon1.7b qwen3-1.7b q38 qwen3.8-27b q9b1 qwen3.5-9b q36 qwen3.6-35b" & wait
