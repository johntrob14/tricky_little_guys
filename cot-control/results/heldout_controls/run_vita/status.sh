#!/usr/bin/env bash
S=/tmp/claude-1000/-home-john/854fb32d-d4f9-5c5e-a9f4-adb84ea90dd3/scratchpad; date; for f in $S/jr[23]_*.log $S/pull.log; do echo "$(basename $f): $(grep -E 'JUDGED|PULLED|retry' $f | tail -n 2 | tr '\n' ';')"; done
wc -l /mnt/work/results/heldout_controls/pull/w?/*.jsonl | grep -v ' 2500 \| 2000 '; ssh -n vista 'squeue -u $USER -n heldout-ink,heldout-ds'; free -g | sed -n 2p; ls $S/fam_*
