#!/bin/bash
# One Qwen3.5 SFT run on a rented GPU machine (one H100/H200 with Docker and the NVIDIA container runtime,
# for example a Brev VM), inside Halo's training image. Run it ON that machine:
#
#   bash ~/qwen/pa/train/brev_qwen.sh RUN [STEPS]
#
# RUN    name of the run. STEPS: stop after that many optimizer steps (a trial); left out = the whole epoch.
# Env:   MODEL (default Qwen/Qwen3.5-2B), MIX (default phone-mix-v7n: phone-mix-v7 with the tools of every row in
#        the key order a client sends, made by tools/natural_keys.py), Q (default ~/qwen), IMAGE.
#
# What must be in Q before (copied there from the PC, see the end of this file):
#   Q/pa/train/{run_sft.sh,sft-qwen3.5.yaml,brev_qwen.sh}       this folder's files
#   Q/halo-src.tgz                                               an archive of the Halo source newer than the
#                                                                image's (HALO_SRC of run_sft.sh says which and why)
#   Q/data/MIX/train.jsonl or train.jsonl.gz                     the mix with natural tool keys
#   Q/SHA256SUMS                                                 of the three (the .jsonl, not the .gz)
#
# What it does: checks the GPU and the files, pulls the image, starts the run in a DETACHED container named RUN
# (it does not need this shell or the ssh session), and returns. Where things are while it runs and after:
#   Q/out/logs/RUN.log                    the whole log (run_sft.sh), with "PEAK GPU MEMORY MIB" at the end
#   Q/out/logs/RUN.recipe.json            the recipe as it ran
#   Q/work/RUN/checkpoints/RUN/           Halo's checkpoints on the way (save_steps, the last save_total_limit kept)
#   Q/out/checkpoints/RUN/checkpoint-N/   the kept ones, copied and size-checked when the run ends
#   Q/out/RUN.exit                        the exit code, written when the run ends (0 = good)
#   Q/out/RUN.started                     the start time (UTC)
# No token is used: the model is public. Nothing is uploaded anywhere.
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: bash brev_qwen.sh RUN [STEPS]" >&2; exit 2; }
RUN=$1; STEPS=${2:-}
Q=${Q:-$HOME/qwen}; MODEL=${MODEL:-Qwen/Qwen3.5-2B}; MIX=${MIX:-phone-mix-v7n}
IMAGE=${IMAGE:-public.ecr.aws/whitecircle/halo:hopper-1.3.0}
DOCKER=docker; docker ps >/dev/null 2>&1 || DOCKER="sudo docker"
cd "$Q"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h "$Q" | tail -1
[ -f "data/$MIX/train.jsonl" ] || gunzip -k "data/$MIX/train.jsonl.gz"
sha256sum -c SHA256SUMS
echo "rows: $(wc -l < "data/$MIX/train.jsonl")"
mkdir -p out/logs out/checkpoints work hf tmp
[ ! -e "out/$RUN.exit" ] && [ ! -e "out/logs/$RUN.log" ] || { echo "a run named $RUN was already here: pick another name" >&2; exit 3; }
$DOCKER pull "$IMAGE" | tail -2
EXTRA=""; [ -z "$STEPS" ] || EXTRA="-- --max_steps=$STEPS"
date -u '+%F %T UTC' > "out/$RUN.started"
# The environment of train/modal_app.py's jobs; WORK on the machine's disk, so the checkpoints saved on the
# way outlive the container.
$DOCKER run -d --name "$RUN" --gpus all --ipc=host --shm-size=16g --entrypoint bash \
  -e PYTHONPATH=/workspace -e CUDA_DEVICE_MAX_CONNECTIONS=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -e HF_HOME=/mnt/run/hf -e HF_DATASETS_CACHE=/mnt/run/hf/datasets -e TMPDIR=/mnt/run/tmp \
  -e HALO_DATA_ROOT=/mnt/run -e HALO_IN_CONTAINER=1 \
  -e RECIPE=sft-qwen3.5.yaml -e HALO_SRC=/mnt/run/halo-src.tgz -e WORK="/mnt/run/work/$RUN" \
  -v "$Q:/mnt/run" -w /workspace "$IMAGE" \
  -c "bash /mnt/run/pa/train/run_sft.sh '$RUN' '$MODEL' '/mnt/run/data/$MIX/train.jsonl' /mnt/run/out '{}' $EXTRA; echo \$? > '/mnt/run/out/$RUN.exit'"
echo "STARTED $RUN in a detached container. Log: $Q/out/logs/$RUN.log   Exit code when done: $Q/out/$RUN.exit"
echo "Watch: tail -f $Q/out/logs/$RUN.log     Stop: $DOCKER stop $RUN"

# From the PC (WSL), with the instance NAME in brev's ssh config (`brev refresh`), the files get there with:
#   ssh NAME 'mkdir -p ~/qwen/pa/train ~/qwen/data/phone-mix-v7n'
#   scp train/run_sft.sh train/sft-qwen3.5.yaml train/brev_qwen.sh NAME:qwen/pa/train/
#   scp halo-src.tgz SHA256SUMS NAME:qwen/
#   scp phone-mix-v7n/train.jsonl.gz NAME:qwen/data/phone-mix-v7n/
