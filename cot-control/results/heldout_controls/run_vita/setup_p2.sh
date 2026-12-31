#!/usr/bin/env bash
# vita1: download and convert the 12 part 2 adapters (name repo step). The raw download of each is removed once its converted copy exists.
set -euo pipefail
T=/ssd2/john/sbg; cd $T; export HF_HOME=/ssd2/john/hf
get(){ n=$1; r=latentMO/$2; s=$3; [ -f adapters/$n/adapter_model.safetensors ] && { echo "have $n"; return; }
  .venv/bin/hf download $r --include "step$s/*" --local-dir $T/dl/$n >/dev/null
  .venv/bin/python code/convert_adapter.py $T/dl/$n/step$s adapters/$n.tmp; cp $T/dl/$n/step$s/tinker_provenance.json adapters/$n.tmp/ 2>/dev/null || true
  mv adapters/$n.tmp adapters/$n; rm -rf $T/dl/$n; echo "OK $n $(date +%T)"; }
C=cotcontrol-gptoss120b; N=nocotrl-gptoss120b
get len2 $C-len2 60; get eff1 $C-eff1 40; get eff2 $C-eff2 40; get effm1 $C-effm1 30; get effm2 $C-effm2 50; get efflen1 $C-efflen1 100
get lang1 $C-lang1 30; get outrl1 $C-outrl1 53; get spillx1b $C-spillx1b 40; get nocotrl0 $N-nocotrl0 80; get nocotrl1 $N-nocotrl1 80; get nocotrlb $N-B-additive 90
echo P2_DONE $(date); du -sh adapters
