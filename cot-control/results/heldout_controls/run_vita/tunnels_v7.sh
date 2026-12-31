#!/usr/bin/env bash
# vita7 8041 -> 18141
while true; do ssh -N -o ControlPath=none -o LogLevel=ERROR -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -L 18141:127.0.0.1:8041 -L 18142:127.0.0.1:8042 -L 18143:127.0.0.1:8043 vita7; sleep 5; done
