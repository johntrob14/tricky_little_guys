#!/usr/bin/env bash
# vita10 ports 8031-8039 -> 18131-18139
L=""; for p in 1 2 3 4 5 6 7 8 9; do L="$L -L 1813$p:127.0.0.1:803$p"; done
while true; do ssh -N -o ControlPath=none -o LogLevel=ERROR -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 $L vita10; sleep 5; done
