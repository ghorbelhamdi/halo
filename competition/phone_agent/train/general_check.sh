#!/bin/bash
# The general check, beside the phone test: does training on the phone cost the model its general skills?
# Standard sets, the same settings for every model, inside Halo's vLLM image:
#
#   bash train/general_check.sh NAME MODEL [OUT]        (PARSER: vLLM's tool-call parser, default gemma4)
#
# IFEval (instruction following, 541 prompts), GSM8K (grade-school math, 1,319, 5-shot as chat turns), MMLU
# (knowledge, 20 questions from each of its 57 subjects = 1,140, 0-shot) with EleutherAI's lm-evaluation-harness
# against the vLLM server, chat template on; and BFCL v3 simple, multiple and irrelevance (tools/bfcl_ast.py:
# function calls with functions the model never saw). Greedy, seed 0. Results in OUT/general/NAME.
NAME=$1; MODEL=$2; OUT=${3:-/outputs}
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=${WORK:-/tmp/general}; mkdir -p "$WORK" "$OUT/general/$NAME"
export HF_HOME=${HF_HOME:-$WORK/hf}
pip install -q "lm-eval[api,ifeval]==${LM_EVAL_VERSION:-0.4.13}" 2>&1 | tail -1
python3 -c "import lm_eval; print('lm_eval', lm_eval.__version__)"
vllm serve "$MODEL" --port 8000 --dtype auto --seed 0 --max-model-len 8192 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser "${PARSER:-gemma4}" --served-model-name "$NAME" > "$WORK/vllm-$NAME.log" 2>&1 &
SERVER=$!
for i in $(seq 1 120); do
  kill -0 $SERVER 2>/dev/null || { echo "THE SERVER STOPPED"; tail -30 "$WORK/vllm-$NAME.log"; exit 4; }
  python3 -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=5)" 2>/dev/null && { echo "server ready after $(((i-1)*10)) s"; break; }
  sleep 10
done
CHAT="model=$NAME,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=32,max_retries=3,tokenized_requests=False"
lm_eval --model local-chat-completions --model_args "$CHAT" --tasks ifeval --apply_chat_template \
  --gen_kwargs temperature=0 --seed 0 --log_samples --output_path "$WORK/lm-$NAME" 2>&1 | grep -E "^\||Error|error:" | head -20
lm_eval --model local-chat-completions --model_args "$CHAT" --tasks gsm8k --num_fewshot 5 --apply_chat_template \
  --fewshot_as_multiturn --gen_kwargs temperature=0 --seed 0 --output_path "$WORK/lm-$NAME" 2>&1 | grep -E "^\||Error|error:" | head -20
COMP="model=$NAME,base_url=http://localhost:8000/v1/completions,num_concurrent=32,max_retries=3,tokenizer_backend=huggingface,tokenizer=$MODEL"
lm_eval --model local-completions --model_args "$COMP" --tasks mmlu --num_fewshot 0 --limit 20 --seed 0 \
  --output_path "$WORK/lm-$NAME" 2>&1 | grep -E "^\|.*mmlu |^\|.*(humanities|stem|social|other) |Error|error:" | head -20
cd "$HERE" && python3 tools/bfcl_ast.py --base_url http://localhost:8000 --model "$NAME" --dir "$WORK/bfcl" \
  --out "$WORK/bfcl-$NAME.json" 2>&1 | grep -E "SUMMARY|Error|MISS"
kill $SERVER; wait $SERVER 2>/dev/null
cp -r "$WORK/lm-$NAME" "$WORK/bfcl-$NAME.json" "$WORK/vllm-$NAME.log" "$OUT/general/$NAME/" 2>/dev/null
echo "GENERAL DONE $NAME"
