#!/bin/bash
#SBATCH -J heldout-gb
#SBATCH -p gb
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o heldout-gb.%j.out
#SBATCH -e heldout-gb.%j.out
#SBATCH --signal=B:TERM@180
# One Blackwell node (4 GPUs with 189 GB each). The work is in gb_run.sh, read when the job starts.
nvidia-smi --query-gpu=index,name,memory.total --format=csv; free -g | head -2; df -h /tmp | tail -1
trap 'kill -TERM $P 2>/dev/null; wait $P' TERM
bash $WORK/heldout/vista/gb_run.sh & P=$!; wait $P
