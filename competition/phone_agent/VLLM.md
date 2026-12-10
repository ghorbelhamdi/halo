# Serving the model for the eval (vLLM)

The eval (`eval.py`) is a client: it talks to an OpenAI-compatible vLLM server, found through
`VLLM_SERVER_URL` (with or without `/v1`) or `--base_url`. Every phone-test score was made with the server
below, started by `train/run_eval.sh` (also through `train/modal_app.py::suite`), `train/modal_eval.py` or
`train/modal_app.py::evaluate` (the three build the same command).

## Image

`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`: Halo 1.3.0's vLLM image (vLLM 0.32.0), used as it is.

## The launch command

```
vllm serve MODEL --port 8000 --dtype auto --seed 0 --max-model-len 49152 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser gemma4 --served-model-name NAME
```

| Field | Option | Value |
|---|---|---|
| Model | `vllm serve MODEL` | a Hub id or a checkpoint folder; for the untrained model, the base of every submitted run without its audio tower (`/mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio` on the Modal Volume, made by `train/strip_audio.py`) |
| Served name | `--served-model-name` | the run's name, passed to `eval.py --model` |
| Tool calls | `--enable-auto-tool-choice --tool-call-parser` | `gemma4` for Gemma 4; `qwen3_xml` for Qwen3.5, with thinking off as a request option (`PARSER` and `EXTRA_BODY_JSON` of `run_eval.sh`, `--parser` and `--extra` of `modal_app.py::suite`) |
| Max model length | `--max-model-len` | 49,152 tokens: the context Buddy gives its on-phone models (`OnPhone.CONTEXT`) |
| Seed | `--seed` | 0 |
| Dtype | `--dtype` | `auto` (the checkpoint's own) |
| GPU memory | `--gpu-memory-utilization` | 0.85 |
| Chat template | none given | the model's own (for a checkpoint, its `chat_template.jinja`) |
| Reasoning parser | none given | |

One GPU, no tensor or data parallelism (`modal_app.py` and `modal_eval.py` ask for an H100).

## What `eval.py` sends

Each request holds `model`, `messages` (system prompt, the goal, then assistant turns with one `tool_calls`
entry each, whose `arguments` is a JSON string, and `tool` messages), `tools` (the 13 tools, plus the groups
the model loaded with `phone_more_tools`), `temperature: 0`, `max_tokens` (default 1024), `seed` (the item
seed), and every field of `HALO_EVAL_EXTRA_BODY` (a JSON object, merged last). For Qwen with thinking off, as Buddy runs it:
`HALO_EVAL_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'`. `--workers` (16 in the scripts)
requests run at once. If the server cannot be reached, or fails a request after two retries, `eval.py` stops
with exit code 3 and scores nothing.

## Checking the endpoint path without a GPU

`tools/fake_server.py` is a stdlib OpenAI-compatible server that answers with the oracle's next step, as
structured `tool_calls` or as text in the hermes or Gemma 4 format:

```
python3 tools/fake_server.py --port 8011 --format gemma &
VLLM_SERVER_URL=http://127.0.0.1:8011 python3 eval.py --seeds 0 1 --n 20     # task_success 1.0
```

`tests/test_endpoint.py` runs this for all three formats and checks that the scores equal the built-in oracle's.
