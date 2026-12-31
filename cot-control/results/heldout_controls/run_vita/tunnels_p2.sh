#!/usr/bin/env bash
# keep the ports open: 18110,18112 policy (vita1); 18111,18113 judge (vita3); 18121,18123 judge (vita1, once sampling is done)
o="-N -o ControlPath=none -o LogLevel=ERROR -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -o ServerAliveCountMax=3"
(while true; do ssh $o -L 18110:127.0.0.1:8010 -L 18112:127.0.0.1:8012 -L 18121:127.0.0.1:8021 -L 18123:127.0.0.1:8023 vita1; sleep 5; done) &
(while true; do ssh $o -L 18111:127.0.0.1:8011 -L 18113:127.0.0.1:8013 vita3; sleep 5; done) &
wait
