# Training

Every submitted model (mixes v2 to v7) is a full fine-tune of `google/gemma-4-E2B-it-qat-q4_0-unquantized` without
its audio tower, with the values in `sft-gemma4-e2b.yaml`, on Halo 1.3.0. The published model is the one of
<!-- FILL: published mix (vN), run and checkpoint -->.

```
bash train/run_sft.sh RUN google/gemma-4-E2B-it-qat-q4_0-unquantized DATA [OUT]          # in a Halo image
modal volume put halo-phone out/phone-mix/train.jsonl /data/phone-mix/train.jsonl
modal run train/modal_app.py::sft --run RUN --model google/gemma-4-E2B-it-qat-q4_0-unquantized \
    --data /mnt/halo/data/phone-mix/train.jsonl
```

Before it trains, `run_sft.sh` writes the base model without its audio tower to `OUT/models/<name>-noaudio`
(`strip_audio.py`; on Modal `/mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio`). Every run starts
from that copy, so it is also the untrained model the trained ones are compared with. The Hub revision is
`main` unless `--revision` (of `strip_audio.py` or `::sft`; `MODEL_REVISION` for `run_sft.sh`) says otherwise.
The commit it resolved to is printed (`REVISION ...`) and kept in the copy's `noaudio.json`. Commit of the
submitted runs' base: <!-- FILL: base model commit -->.

## Evaluation

One model and one seed in one command, inside Halo's vLLM image (no Modal, no token, nothing installed):

```
bash train/halo_eval.sh --model MODEL --seed 0        # MODEL: a Hub id or a checkpoint folder
```

It starts the server, runs the phone test for that seed on the eval split (seeds 0, 1, 2; 100 tasks each) and
the AndroidControl test on `ac/test-v1/steps.jsonl.gz` (the same number for every seed; `--no-ac` skips it), and
prints one `RESULT` line. About 8 minutes on an H100. `modal run train/modal_app.py::evalcmd --model MODEL`
runs exactly this command once per seed on Modal.

Every suite and check, on Modal:

```
modal volume put halo-phone out/ac-test-v1/steps.jsonl.gz /data/ac-test-v1/steps.jsonl.gz
modal run train/modal_app.py::suite --name base --model /mnt/halo/models/gemma-4-E2B-it-qat-q4_0-unquantized-noaudio
modal run train/modal_app.py::suite --name RUN --model /mnt/halo/checkpoints/RUN/checkpoint-N
modal run train/modal_app.py::suite --name RUN --model /mnt/halo/checkpoints/RUN/checkpoint-N --split eval --seeds "0 1 2"
```

`::suite` runs `run_eval.sh` (phone test and every extra test) and then `general_check.sh`, 100 items per seed.
By default it scores the dev split, seeds 500000 to 500002: the split the checkpoints were chosen on.
`--split eval --seeds "0 1 2"` scores the held-out split; results go to `/mnt/halo/eval/NAME-SPLIT`. The
AndroidControl test reads `/mnt/halo/data/ac-test-v1/steps.jsonl.gz`, made by `python3 ac_eval.py build`
(`ac/README.md`) and uploaded with the first line above; without it `::suite` stops at once and says so
(`run_eval.sh` exits with code 6). The vLLM server is the one in `../VLLM.md`.

| File | What it is |
|---|---|
| `sft-gemma4-e2b.yaml` | The Halo SFT recipe for Gemma 4 E2B: whole conversations as tool-call rows, loss on the assistant's turns only, 16,384 tokens. |
| `strip_audio.py` | Copies a small Gemma 4 model without its audio tower, which Halo 1.3.0 cannot load. `--revision` (default main) picks the Hub revision; the commit it resolves to is printed and kept in the copy's `noaudio.json`. |
| `run_sft.sh` | One training run inside a Halo image: strips the audio tower, applies CHANGES to the recipe, trains, keeps the checkpoints. |
| `run_eval.sh` | The phone test inside Halo's vLLM image: starts the server, runs `eval.py` and, on request, the extra suites and checks. |
| `halo_eval.sh` | The submission's scoring command: `run_eval.sh` for one model and one seed, with the AndroidControl test, and one `RESULT` line. |
| `general_check.sh` | Standard benchmarks beside the phone test (does phone training cost general skills?), inside the vLLM image. |
| `run_distill.sh` | The untrained model's answers to the plain prompts (`tools/distill_answers.py`) inside the vLLM image. |
| `modal_app.py` | Modal jobs on Halo's images: `sft` (`run_sft.sh`) and `suite` (`run_eval.sh` with every test, then `general_check.sh`; `--parser` and `--extra` for a model that needs another tool-call parser), `evalcmd` (`halo_eval.sh` once per seed); `strip_audio`, `speed`, `train` and `evaluate` are the jobs of the first runs. |
| `sft-qwen3.5.yaml` | The same recipe for Qwen3.5 (the comparison run on Qwen3.5 2B): the rows need the tools in the order a client sends them (`tools/natural_keys.py`). |
| `brev_qwen.sh`, `brev_eval.sh`, `brev_guard.sh` | The Qwen3.5 2B run and its tests on a rented GPU machine (Brev) inside Halo's images, and the watcher that fetches the results and deletes the machine after a clean end. |
| `modal_eval.py` | The phone test on Modal: a vLLM server and `eval.py` in one Sandbox. |
| `build_mix.py` | Builds one training file (`train.jsonl` + `manifest.json`) from conversation rows of several sources. |
| `merge_mix.py` | Adds rows to a built mix (optionally dropping some of its rows first) and shuffles them together. |
| `build_v2_mix.sh` | phone-mix-v2: phone-mix-v1's rows and the eight families of `tools/build_v2.py`. |
| `build_v3.sh` | phone-mix-v3: v2 plus F9 and F10, answered by the untrained model in the vLLM image. |
| `export_v4.sh` | The simulator exports for phone-mix-v4; the build_mix and merge_mix lines are in its header. |
| `export_v5.sh` | The same for phone-mix-v5 (F11 again, F13). |
| `export_v6.sh` | The same for phone-mix-v6 (phone rows again, F14). |
| `export_v7.sh` | The same for phone-mix-v7 (phone rows again, F15 to F20). |
| `build_v8.sh` | phone-mix-v8 (stage 1) and phone-mix-v8-last (stage 2, step rows for a last-assistant-only run) from v7 and the v8 families: exact-id drops, the labels sidecar, and the checks. |

## Why 16,384 tokens

Measured with each model's own tokenizer and chat template (`tools/token_lengths.py`), whole conversations
with the tool list:

| Rows | Model | Mean | p50 | p90 | p99 | Over 8,192 | Over 16,384 |
|---|---|---|---|---|---|---|---|
| Simulator, 600 conversations | `google/gemma-4-E2B-it` | 7,543 | 6,842 | 12,678 | 16,147 | 35.0% | 0.7% |
| AndroidControl train, 1,500 of 12,123 | `google/gemma-4-E2B-it` | 6,986 | 6,167 | 11,278 | 20,342 | 26.2% | 2.2% |
| Simulator, 600 conversations | `Qwen/Qwen3.5-4B` | 8,006 | 7,346 | 13,176 | 16,644 | 39.0% | 1.3% |
| AndroidControl train, 1,500 of 12,123 | `Qwen/Qwen3.5-4B` | 7,426 | 6,601 | 11,796 | 20,913 | 30.7% | 2.8% |

The AndroidControl train conversations come to about 85 million Gemma tokens in all. Halo drops rows over
`max_length` and never cuts them, so 8,192 would lose a quarter to a third of the data and 16,384 loses 1-3%.

## History: the first runs

These runs came before mix v2 (2026-12-02) and are not the submitted runs. They started from
`google/gemma-4-E2B-it` without its audio tower, on Modal, one H100 or H200 per job, dev split as above
(`task_success`):

| What | Result |
|---|---|
| `strip_audio` | the copy of `google/gemma-4-E2B-it` without its audio tower (752 tensors dropped, 1,259 kept), which the speed test and the first two training runs start from |
| `speed` (30 steps, 16,384 tokens, batch 1, full fine-tune) | loads and trains; 70,183 MiB of GPU memory at its peak on an 80 GB H100. The tries before it, with the hub model as it is, stopped while loading (the audio tower) |
| `train`, run `e2b-small-full-1` | stopped by out of memory after 2,490 s, in the evaluation pass inside training; nothing was saved. The recipe has had no such pass since |
| `train`, run `e2b-small-full-2` | one epoch over the small mix (`phone-mix-small`: 6,100 rows, 85 rejected, 2,476 packed examples, 619 steps) with `--changes` learning rate 5e-6, 50 warm-up steps, gradient accumulation 4: 3,319 s on an H200, training loss 0.157. Checkpoints at 150, 300, 450, 600 and 619 steps |
| `modal_eval.py` (vLLM 0.32.0), untrained models | `google/gemma-4-E2B-it` (not the base of the submitted runs) 0.157 (its audio-free copy 0.150), Gemma 4 E4B 0.267, Qwen3.5 2B 0.113, Qwen3.5 4B 0.457 |
| `modal_eval.py`, run `e2b-small-full-2` | checkpoint 300: 0.550; checkpoint 619: **0.713** (0.854 on the apps of the training data, 0.523 on the two held-out apps) |

## A GGUF for the phone

Buddy runs its on-phone models with llama.cpp's `llama-server` from GGUF files. `tools/to_gguf.sh` turns a
checkpoint into an F16 file (the reference) and a Q6_K file, the published phone file (`QTYPES="Q6_K Q4_0"`
adds Q4_0, the type of Buddy's own E2B file):

```
modal volume get halo-phone /checkpoints/RUN/checkpoint-N ckpt
tools/to_gguf.sh ckpt OUT NAME            # Linux x64, CPU only; downloads llama.cpp b12800 and its converter
```

It uses llama.cpp tag `b12800`, the engine Buddy downloads to the phone. The converter reads the tokenizer with
transformers 4.x, which misreads the checkpoint's transformers-5 `tokenizer_config.json` and writes 11 special
tokens as plain text; the script converts from a copy with that one file rewritten (no weight changes), so the
token types match Google's own GGUF (17 control, 7 user-defined). The script prints each file's size and
SHA-256.

**How the file is checked.** The file is served with the arguments Buddy uses, on CPU:

```
llama-server -m FILE.gguf --host 127.0.0.1 --port 8772 --jinja -c 49152 -np 1 -dev none -ngl 0 \
  --alias gemma-4-e2b --no-webui --reasoning off --reasoning-budget 512 \
  --reasoning-budget-message " Enough thinking: answer now."
python3 tools/gguf_check.py render --base_url http://127.0.0.1:8772 --template ckpt/chat_template.jinja \
  --tokenizer ckpt/tokenizer.json --items 0 1 2 3 7
python3 tools/gguf_check.py first --base_url http://127.0.0.1:8772 --model gemma-4-e2b --items 0 1 2
VLLM_SERVER_URL=http://127.0.0.1:8772 python3 eval.py --model gemma-4-e2b --split dev --seeds 500000 --n 20 \
  --workers 1 --timeout 1800 --out OUT/eval/NAME
```

`render` checks that the server's prompt and tokens equal the checkpoint's template and tokenizer; `first`
shows the first calls; `eval.py` scores the file. Published Q6_K file: <!-- FILL: Q6_K file name, bytes,
SHA-256, and its eval.py score against the checkpoint under vLLM -->.

**Older checkpoint (history).** The same steps were first run on an earlier checkpoint
(`e2b-small-full-2/checkpoint-619`, from `google/gemma-4-E2B-it`, not a submitted run), with F16 and Q4_0 on
20 dev items: F16 0.70, the same as the checkpoint under vLLM (same items solved, same first turn in all 20);
Q4_0 0.55; Google's untrained Q4_0 file 0.25. On all 100 items of seed 500000, Q4_0 0.56 against 0.73 under
vLLM. Two runs of the script into empty folders gave the same files bit for bit. None of these files was
tried on a phone.

**In Buddy.** Buddy loads the file named in its model entry (`gemma-4-E2B_q4_0-it.gguf` in
`/root/.buddy/onphone/models/` inside Buddy's Linux). A file copied there under that name is used once the
engine restarts (on a phone that never downloaded E2B, once Buddy's service has started again); size and
checksum are checked only on download.
