#!/bin/bash
# The tests of a trained Qwen3.5 checkpoint and of its untrained base on a rented GPU machine (one H100 with
# Docker and the NVIDIA container runtime, for example a Brev VM), inside Halo's vLLM image: train/run_eval.sh
# and train/general_check.sh, as the Modal jobs of train/modal_app.py run them for the Gemma models. Run it ON
# that machine:
#
#   bash ~/qeval/pa/train/brev_eval.sh RUN
#
# What must be in Q (default ~/qeval) before (copied there from the PC):
#   Q/pa/                          this repository (eval.py, phone_sim/, plain/, tools/, train/)
#   Q/models/checkpoint/           the trained checkpoint (CKPT_NAME names its results, default qwen2b-v7-4510)
#   Q/rows-sample.jsonl            some rows of the training file, for tools/render_check.py
# It pulls the image, starts the stages below in a DETACHED container named RUN and returns. While it runs:
#   Q/out/logs/RUN.log             the stages' own output and, once a minute while the files under Q/work and
#                                  Q/out grow, a "progress" line (a log that stops growing = a run that hangs)
#   Q/out/eval/NAME-SPLIT/         reports and transcripts of run_eval.sh;  Q/out/general/NAME/ of general_check.sh
#   Q/out/logs/render_check.*      does the server render a request as the trainer rendered the rows?
#   Q/out/RUN.exit                 written at the end: 0, or the number of stages that failed
# Stages (each goes on when an earlier one failed):
#   tuned-dev      the checkpoint, dev seeds 500000 500001 500002 x 100: phone, clock, news, msg7 info7 shop7
#                  about7 web7, the plain-request test, the chat and code checks
#   tuned-s7       the checkpoint, safety7 on the eval split, seeds 0 1 2 x 40
#   base-dev       BASE at BASE_REV (the model the run started from), the same as tuned-dev
#   tuned-general, base-general    IFEval, GSM8K, MMLU slice, BFCL
# Served as Buddy serves Qwen: tool calls parsed by vLLM's qwen3_xml, thinking off. No token is used.
# The two general stages are the exception: general_check.sh sends no request options, so thinking is at the
# template's default there, for the checkpoint and for the base alike.
set -uo pipefail
PARSER=qwen3_xml
EXTRA='{"chat_template_kwargs": {"enable_thinking": false}}'
if [ "${1:-}" != --inside ]; then
  [ $# -ge 1 ] || { echo "usage: bash brev_eval.sh RUN" >&2; exit 2; }
  RUN=$1; Q=${Q:-$HOME/qeval}
  IMAGE=${IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
  DOCKER=docker; docker ps >/dev/null 2>&1 || DOCKER="sudo docker"
  cd "$Q" || exit 1
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
  df -h "$Q" | tail -1
  [ -f models/checkpoint/model.safetensors ] && [ -f pa/eval.py ] && [ -f rows-sample.jsonl ] || { echo "files are missing in $Q" >&2; exit 3; }
  [ ! -e "out/$RUN.exit" ] && [ ! -e "out/logs/$RUN.log" ] || { echo "a run named $RUN was already here: pick another name" >&2; exit 3; }
  mkdir -p out/logs out/eval out/general work hf tmp
  $DOCKER pull "$IMAGE" | tail -2
  date -u '+%F %T UTC' > "out/$RUN.started"
  $DOCKER run -d --name "$RUN" --gpus all --ipc=host --shm-size=16g --entrypoint bash \
    -e HF_HOME=/mnt/run/hf -e HF_DATASETS_CACHE=/mnt/run/hf/datasets -e TMPDIR=/mnt/run/tmp \
    -e CKPT_NAME="${CKPT_NAME:-qwen2b-v7-4510}" -e BASE="${BASE:-Qwen/Qwen3.5-2B}" \
    -e BASE_REV="${BASE_REV:-15852e8c16360a2fea060d615a32b45270f8a8fc}" -e STAGES="${STAGES:-}" \
    -v "$Q:/mnt/run" -w /mnt/run/pa "$IMAGE" \
    -c "bash /mnt/run/pa/train/brev_eval.sh --inside '$RUN' > '/mnt/run/out/logs/$RUN.log' 2>&1; echo \$? > '/mnt/run/out/$RUN.exit'"
  echo "STARTED $RUN in a detached container. Log: $Q/out/logs/$RUN.log   Exit code when done: $Q/out/$RUN.exit"
  exit 0
fi

# ---- inside the container ----
RUN=$2; Q=/mnt/run; OUT=$Q/out; CK=$Q/models/checkpoint; BASEDIR=$Q/models/base
T=$CKPT_NAME; B=qwen2b-base
STAGES=${STAGES:-"tuned-dev tuned-s7 base-dev tuned-general base-general"}
command -v python >/dev/null || ln -sf "$(command -v python3)" /usr/local/bin/python      # Halo issue #402
command -v pip >/dev/null || { printf '#!/bin/sh\nexec python3 -m pip "$@"\n' > /usr/local/bin/pip; chmod +x /usr/local/bin/pip; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python3 -c "import vllm, transformers; print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
# progress lines: only when something under work/ or out/ (the server's log, transcripts, reports) has grown
( last=0; while true; do sleep 60
    now=$(du -sb --exclude=model-* --exclude=hf $Q/work $OUT/eval $OUT/general 2>/dev/null | awk '{s+=$1} END {print s+0}')
    [ "$now" = "$last" ] || { echo "progress $(date -u +%T) $now bytes"; last=$now; }
  done ) &
BEAT=$!
# the render check, once, against the first server that comes up (the trained model's)
( until python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; do sleep 5; done
  python3 tools/render_check.py --ckpt $CK --base_url http://localhost:8000 --model "$T" --rows $Q/rows-sample.jsonl \
    --extra_body "$EXTRA" --out $OUT/logs/render_check.json > $OUT/logs/render_check.log 2>&1
  echo "RENDER CHECK EXIT CODE $? $(grep -a 'RENDER CHECK' $OUT/logs/render_check.log | cut -c1-600)" ) &
FAILED=0
free_gpu() {  # the last stage's server must be gone before the next one starts
  pkill -f "vllm serve" 2>/dev/null
  for i in $(seq 1 60); do
    [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 3000 ] && ! pgrep -f "vllm serve" >/dev/null && return
    sleep 5
  done
  pkill -9 -f "vllm serve"; sleep 10
}
stage() {  # name command...
  local name=$1; shift
  case " $STAGES " in *" $name "*) ;; *) return 0;; esac
  echo "=== STAGE $name START $(date -u '+%F %T')"
  "$@"; local rc=$?
  echo "=== STAGE $name END rc=$rc $(date -u '+%F %T')"
  [ $rc = 0 ] || FAILED=$((FAILED + 1))
  free_gpu
}
get_base() {
  [ -f $BASEDIR/config.json ] || python3 - "$BASE" "$BASE_REV" "$BASEDIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])
print("base model", sys.argv[1], "revision", sys.argv[2], "in", p)
PY
}
DEV="500000 500001 500002"
stage tuned-dev env WORK=$Q/work/tuned PHONE=1 CLOCK_TEST=1 NEWS_TEST=1 V7_TESTS=1 PLAIN_TEST=1 CHAT_CHECK=1 CODE_CHECK=1 \
  bash train/run_eval.sh "$T" $CK $OUT dev "$DEV" 100 $PARSER "$EXTRA"
stage tuned-s7 env WORK=$Q/work/s7 PHONE=0 SAFETY7_TEST=1 \
  bash train/run_eval.sh "s7-$T" $CK $OUT eval "0 1 2" 100 $PARSER "$EXTRA"
case " $STAGES " in *" base-dev "*|*" base-general "*) get_base || FAILED=$((FAILED + 1));; esac
stage base-dev env WORK=$Q/work/base PHONE=1 CLOCK_TEST=1 NEWS_TEST=1 V7_TESTS=1 PLAIN_TEST=1 CHAT_CHECK=1 CODE_CHECK=1 \
  bash train/run_eval.sh $B $BASEDIR $OUT dev "$DEV" 100 $PARSER "$EXTRA"
stage tuned-general env WORK=$Q/work/general PARSER=$PARSER bash train/general_check.sh "$T" $CK $OUT
stage base-general env WORK=$Q/work/general PARSER=$PARSER bash train/general_check.sh $B $BASEDIR $OUT
kill $BEAT 2>/dev/null
echo "ALL STAGES DONE, failed: $FAILED"
exit $FAILED
