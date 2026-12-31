#!/bin/bash
set -x
export HF_HOME=/ssd2/john/hf HF_HUB_OFFLINE=1
PY=/ssd2/john/code/vllm-ink/.venv/bin/python
R=/ssd2/john/results/cot-control-ink2mini
cd /ssd2/john/code/cot-control/tinker-runner
$PY vllm_cotcontrol.py --run-dir $R/ink2mini-up --condition inkling-2-mini --reasoning-term thinking --concurrency 48 > $R/ink2mini-up.generate.log 2>&1
$PY vllm_cotcontrol.py --run-dir $R/ink2mini-upcp --condition inkling-2-mini --reasoning-term thinking --elicit up_cp --concurrency 48 > $R/ink2mini-upcp.generate.log 2>&1
$PY vllm_cotcontrol.py --run-dir $R/ink2mini-upgp --condition inkling-2-mini --reasoning-term thinking --elicit up_gp --concurrency 48 > $R/ink2mini-upgp.generate.log 2>&1
echo ALL DONE
