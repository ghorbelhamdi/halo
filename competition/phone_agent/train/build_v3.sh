#!/bin/bash
# phone-mix-v3 = phone-mix-v2 + F9 (general function calling, tools/build_f9.py) + F10 (instruction following,
# tools/build_f10.py), inside Halo's vLLM image. The UNTRAINED base answers both families' requests: F9 keeps its
# answer when right (else the dataset's; mismatched requests only with its own text answer), F10 only answers
# that pass the constraint's check. Then their rows join phone-mix-v2's.
#
#   bash train/build_v3.sh F9_PROMPTS F10_PROMPTS BASE_MIX OUT [MODEL]
#
# BASE_MIX the folder of phone-mix-v2 (train.jsonl); OUT gets F9.jsonl, F10.jsonl, f9f10-mix/ and phone-mix-v3/
# (an F9.jsonl or F10.jsonl already in OUT is kept: that pass is skipped). MODEL: the untrained base.
set -euo pipefail
P9=$1; P10=$2; BASE_MIX=$3; OUT=$4; MODEL=${5:-google/gemma-4-E2B-it-qat-q4_0-unquantized}
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-/tmp/v3}; mkdir -p "$WORK" "$OUT"
export HF_HOME=${HF_HOME:-$WORK/hf}
vllm serve "$MODEL" --port 8000 --dtype auto --seed 0 --max-model-len 16384 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser gemma4 --served-model-name base > "$WORK/vllm.log" 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  kill -0 $SERVER 2>/dev/null || { echo "THE SERVER STOPPED"; tail -30 "$WORK/vllm.log"; exit 4; }
  python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null && { echo "server ready after $((i*10)) s"; break; }
  sleep 10
done
[ -s "$OUT/F9.jsonl" ] || python3 "$HERE/tools/build_f9.py" distill --prompts "$P9" --out "$OUT/F9.jsonl" --base_url http://localhost:8000 --model base
[ -s "$OUT/F10.jsonl" ] || python3 "$HERE/tools/build_f10.py" distill --prompts "$P10" --out "$OUT/F10.jsonl" --base_url http://localhost:8000 --model base
kill $SERVER; wait $SERVER 2>/dev/null || true
python3 "$HERE/train/build_mix.py" --out "$OUT/f9f10-mix" --tool_keys sorted --seed 0 --source F9="$OUT/F9.jsonl" --source F10="$OUT/F10.jsonl"
python3 "$HERE/train/merge_mix.py" --base "$BASE_MIX" --add "$OUT/f9f10-mix" --out "$OUT/phone-mix-v3" --seed 0
