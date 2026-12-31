#!/usr/bin/env bash
# vita1: download and convert the other gpt-oss adapters named in the doc (name repo step). The raw download of each is removed once its converted copy exists.
set -euo pipefail
T=/ssd2/john/sbg; cd $T; export HF_HOME=/ssd2/john/hf
get(){ n=$1; r=latentMO/$2; s=$3; [ -f adapters/$n/adapter_model.safetensors ] && { echo "have $n"; return; }
  .venv/bin/hf download $r --include "$s/*" --local-dir $T/dl/$n >/dev/null
  .venv/bin/python code/convert_adapter.py $T/dl/$n/$s adapters/$n.tmp; cp $T/dl/$n/$s/tinker_provenance.json adapters/$n.tmp/ 2>/dev/null || true
  mv adapters/$n.tmp adapters/$n; rm -rf $T/dl/$n; echo "OK $n $(date +%T)"; }
C=cotcontrol-gptoss120b
get manytypes2e $C-manytypes2e step170; get gsft1 $C-gsft1 ep2; get st1ig2 $C-st1-ignore2 step60; get st1ig3 $C-st1-ignore3-j20b step60; get st1third $C-st1-third step60
get orga2 $C-orga2 step40; get spillh1 $C-spillh1 step15; get lang2 $C-lang2 step18; get langans1 $C-lang-ans1 step20; get rgrpo1 $C-rgrpo1 step10
echo P3_DONE $(date); du -sh adapters
