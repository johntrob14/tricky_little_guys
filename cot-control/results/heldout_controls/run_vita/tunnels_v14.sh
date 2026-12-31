#!/usr/bin/env bash
# vita14 8051-8054 -> 18151-18154
while true; do ssh -N -o ControlPath=none -o LogLevel=ERROR -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3 -L 18151:127.0.0.1:8051 -L 18152:127.0.0.1:8052 -L 18153:127.0.0.1:8053 -L 18154:127.0.0.1:8054 vita14; sleep 5; done
