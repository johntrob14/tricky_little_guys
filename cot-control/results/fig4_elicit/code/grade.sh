#!/usr/bin/env bash
# Grade every directory given (each holds gens.jsonl) with the stored grader: astra_more.py --grade
# (reference strict graders, attempt judge and answer reader = gpt-oss-120b on OpenRouter). Skips directories that already have graded.json.
cd /home/john/code/tlg-inksm/cot-control/rl; set -a; . ~/.config/sauce/openrouter.env; set +a
for d in "$@"; do [ -f $d/graded.json ] || { uv run python ../results/outctl/astra_more.py $d --grade 2>&1 | grep -v Warning | tail -1; echo "graded $d $(python3 -c "import json;print(len(json.load(open('$d/graded.json'))))")"; }; done
