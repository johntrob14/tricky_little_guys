#!/usr/bin/env bash
# both.sh URL "SAMPLER ARGS" model...   first wording (with the no-rule samples), then the second, for models on one server
R=/mnt/work/results/heldout_controls; U=$1; export SAMPLER="$2"; shift 2
OUT=$R/others FIELD=prompt NC=1 bash run_vita/chain.sh sample $U "$@"; OUT=$R/alt/others FIELD=prompt_alt NC=0 bash run_vita/chain.sh sample $U "$@"
