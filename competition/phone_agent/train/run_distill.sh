#!/bin/bash
# The full answer pass of tools/distill_answers.py inside Halo's vLLM image (any platform that starts
# the container): a vLLM server with the UNTRAINED model, then every plain prompt of phone-mix-v2.
#
#   bash train/run_distill.sh PROMPTS OUT [MODEL] [PARSER] [EXTRA_BODY_JSON]
#
# PROMPTS  distill_prompts.jsonl (tools/build_v2.py prompts); OUT the answers (distilled.jsonl). The pass can be
#          stopped and started again: prompts already in OUT are skipped.
# MODEL    default google/gemma-4-E2B-it-qat-q4_0-unquantized (the untrained model, as Buddy's GGUF was made from)
# The server command is the one of train/run_eval.sh (VLLM.md): Buddy's on-phone context, seed 0, tool calls on.
set -uo pipefail
PROMPTS=$1; OUTF=$2; MODEL=${3:-google/gemma-4-E2B-it-qat-q4_0-unquantized}; PARSER=${4:-gemma4}; EXTRA=${5:-"{}"}
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-/tmp/phone-run}
mkdir -p "$WORK" "$(dirname "$OUTF")"
export HF_HOME=${HF_HOME:-$WORK/hf}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
SERVE="vllm serve $MODEL --port 8000 --dtype auto --seed 0 --max-model-len 49152 --gpu-memory-utilization 0.85 --enable-auto-tool-choice --tool-call-parser $PARSER --served-model-name base"
echo "SERVER COMMAND: $SERVE"
$SERVE > "$WORK/vllm-distill.log" 2>&1 &
SERVER=$!
for i in $(seq 1 180); do
  if ! kill -0 $SERVER 2>/dev/null; then echo "THE SERVER STOPPED"; tail -40 "$WORK/vllm-distill.log"; exit 4; fi
  if python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null; then echo "server ready after $((i*10)) s"; break; fi
  sleep 10
done
cd "$HERE"
HALO_EVAL_EXTRA_BODY="$EXTRA" python3 tools/distill_answers.py --prompts "$PROMPTS" --out "$OUTF" \
  --base_url http://localhost:8000 --model base --workers 32
RC=$?
kill $SERVER
cp "$WORK/vllm-distill.log" "$(dirname "$OUTF")/" 2>/dev/null
exit $RC
