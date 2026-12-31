#!/usr/bin/env bash
# Keep a tunnel zeus:8010 -> vita10:8010 open, through vita3 (the direct route to vita10 started refusing connections on 2026-11-18).
while true; do
  ssh -o LogLevel=ERROR -o ControlMaster=no -o ControlPath=none -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
      -N -L 8010:127.0.0.1:8010 -J vita3 "${VITA_USER:?set your username}"@vita10.ece.utexas.edu
  echo "tunnel dropped $(date)"; sleep 10
done
