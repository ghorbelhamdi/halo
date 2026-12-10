#!/bin/bash
# One SFT run inside a Halo training image (any platform that starts the container):
#
#   bash train/run_sft.sh RUN MODEL DATA [OUT] [CHANGES_JSON] [-- extra halo overrides]
#
# RUN      name of the run. Checkpoints are written to the container's own disk while training; when the run
#          ends, the ones still kept (save_total_limit) are copied to OUT/checkpoints/RUN and checked there.
#          The log goes to OUT/logs/RUN.log
# MODEL    a Hub id or a folder. A small Gemma 4 (E2B/E4B) is first copied without its audio tower
#          (train/strip_audio.py) into OUT/models, once.
# DATA     the training file (train.jsonl from train/build_mix.py)
# OUT      where everything is kept (default /outputs)
# CHANGES  a JSON object of recipe keys to replace, for example '{"max_length": 32768}'
# OUT and CHANGES may be left out (or given as ""), also before `--`.
# DRY_RUN=1 prints the parsed arguments and exits.
set -euo pipefail
[ $# -ge 3 ] || { echo "usage: bash train/run_sft.sh RUN MODEL DATA [OUT] [CHANGES_JSON] [-- extra halo overrides]" >&2; exit 2; }
RUN=$1; MODEL=$2; DATA=$3; shift 3
OUT=/outputs; CHANGES="{}"
# Up to two optional values; an argument starting with `--` ends them (`--` itself or a halo override).
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then OUT=${1:-/outputs}; shift; fi
if [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; then CHANGES=${1:-"{}"}; shift; fi
[ "${1:-}" = "--" ] && shift
if [ "${DRY_RUN:-0}" = 1 ]; then
  printf 'RUN=%s\nMODEL=%s\nDATA=%s\nOUT=%s\nCHANGES=%s\nEXTRA=%s\n' "$RUN" "$MODEL" "$DATA" "$OUT" "$CHANGES" "$*"
  exit 0
fi
HERE=$(cd "$(dirname "$0")" && pwd)
# Temporary files and caches stay on the container's own disk: OUT may be a mounted bucket, which cannot hold
# the sockets and locks the data loader makes (a run with TMPDIR on a bucket died in datasets.map with EOFError).
WORK=${WORK:-/tmp/phone-run}
mkdir -p "$OUT/checkpoints" "$OUT/logs" "$OUT/models" "$WORK"
export HF_HOME=${HF_HOME:-$WORK/hf} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$OUT/logs/$RUN.log
{
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$MODEL" in
  *gemma-4-E2B*|*gemma-4-E4B*)
    case "$MODEL" in *-noaudio*) ;; *) MODEL=$(python3 "$HERE/strip_audio.py" "$MODEL" "$OUT/models" | tail -1);; esac ;;
esac
echo "model: $MODEL"
# The base recipe is the Gemma 4 E2B one unless RECIPE names another file in train/.
RECIPE=${RECIPE:-sft-gemma4-e2b.yaml}
echo "base recipe: $RECIPE"
CFG=$WORK/$RUN.yaml
python3 - "$HERE/$RECIPE" "$CFG" "$MODEL" "$DATA" "$WORK/checkpoints/$RUN" "$CHANGES" "$OUT/logs/$RUN.recipe.json" <<'PY'
import json, sys, yaml
src, dst, model, data, out, changes, recipe = sys.argv[1:8]
cfg = yaml.safe_load(open(src))
cfg.update({"model_name_or_path": model, "dataset": [data], "output_dir": out})
cfg.update(json.loads(changes))
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
json.dump(cfg, open(recipe, "w"), indent=1)   # beside the log: Halo refuses an output folder that is not empty
print("recipe:", json.dumps(cfg))
PY
# HALO_SRC: a .tgz of a newer Halo checkout (halo/, jinja-templates/, scripts/) laid over the image's own
# /workspace before the run. Needed for Qwen3.5 on Hopper GPUs with the 1.3.0 image: its Halo has no torch
# implementation of fla's gated chunk backward yet, and fla refuses its own kernel there ("Triton >= 3.4.0 and
# < 3.7.1 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg").
if [ -n "${HALO_SRC:-}" ]; then
  tar xzf "$HALO_SRC" -C /workspace && echo "Halo source laid over /workspace from $HALO_SRC: $(cat /workspace/HALO_SRC_COMMIT 2>/dev/null)"
fi
( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "$WORK/$RUN.mem"; sleep 20; done ) &
MEM=$!
set +e
cd /workspace && halo launch sft "$CFG" -n 1 ${1:+-- "$@"}
RC=$?
kill $MEM 2>/dev/null
echo "PEAK GPU MEMORY MIB $(sort -n "$WORK/$RUN.mem" | tail -1)"
# Kept checkpoints leave the container once, at the end. With HF_BUCKET (namespace/bucket) and a token in the
# environment they are uploaded with `hf buckets sync`, which returns only when the files are stored, and the
# stored sizes are read back. (Writing into a *mounted* bucket is not enough: the mount uploads in the
# background, and a job that ends first loses the big files without an error. A 3.7-hour run lost its final
# weights that way.) Without HF_BUCKET they are copied to OUT, for platforms where OUT is a real disk.
BAD=0
for d in "$WORK/checkpoints/$RUN"/checkpoint-*; do
  [ -d "$d" ] || continue
  n=$(basename "$d"); rm -f "$d"/*.pt "$d"/*.bin
  if [ -n "${HF_BUCKET:-}" ]; then
    hf buckets sync "$d" "hf://buckets/$HF_BUCKET/checkpoints/$RUN/$n" --quiet || BAD=1
    want=$(stat -c %s "$d/model.safetensors")
    got=$(hf buckets list "$HF_BUCKET/checkpoints/$RUN/$n" -R 2>/dev/null | awk '/model.safetensors$/ {print $1}')
    [ "$want" = "$got" ] || { echo "NOT STORED: $n/model.safetensors (local $want, stored ${got:-nothing})"; BAD=1; }
    echo "SAVED $n to the bucket: weights $got bytes"
  else
    t="$OUT/checkpoints/$RUN/$n"; mkdir -p "$t"; cp "$d"/* "$t/"
    [ "$(stat -c %s "$d/model.safetensors")" = "$(stat -c %s "$t/model.safetensors" 2>/dev/null)" ] || { echo "NOT COPIED: $n"; BAD=1; }
    echo "SAVED $n: $(du -sb "$t" | cut -f1) bytes"
  fi
done
sync
[ $BAD = 0 ] || RC=5
echo "RUN $RUN EXIT CODE $RC"
} 2>&1 | tee "$LOG"
grep -q "EXIT CODE 0" "$LOG"
