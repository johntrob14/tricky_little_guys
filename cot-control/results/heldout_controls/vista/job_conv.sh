#!/bin/bash
#SBATCH -J heldout-conv
#SBATCH -p gg
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 00:30:00
#SBATCH -o heldout-conv.%j.out
#SBATCH -e heldout-conv.%j.out
# CPU node: convert the adapters, install the plugin, fetch the GPU kernels FlashInfer needs
. $WORK/heldout/vista/env.sh; cd $B; V=$WORK/heldout/vista
a(){ ls -d $HF_HOME/hub/models--latentMO--$1/snapshots/*/$2; }
c(){ $PY $V/convert.py $(a $1 $2) $B/adapters/$3 $4 || echo CONV_FAILED $3; }
c cotcontrol-inklingsmall-inksft1 ep2 inksft1 ink; c cotcontrol-inklingsmall-inkrl1 step90 inkrl1 ink; c nocotrl-inklingsmall-ink2 step80 nocotrlink2 ink
c cotcontrol-ds41flash-rwsft1 ep2 dsrwsft1 ds; c cotcontrol-ds41flash-obf2g step25 dsobf2g ds
cp -r $V/plug /tmp/plug && $B/bin/uv pip install -q --python $PY --no-deps /tmp/plug && $PY -c "import ctlfix; from importlib.metadata import entry_points; print([e.name for e in entry_points(group='vllm.general_plugins')])"
$PY -c "import flashinfer; print('flashinfer',flashinfer.__version__)" 2>&1 | tail -1; $B/venv/bin/flashinfer --help 2>&1 | grep -v '^ *$' | tail -15
timeout 900 $B/venv/bin/flashinfer download-kernels 2>&1 | tail -8; ls /opt/apps/cuda; $B/bin/uv pip list --python $PY 2>/dev/null | grep -i flashinfer
du -sh $B/adapters/*; echo CONV_DONE
