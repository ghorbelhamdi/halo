#!/bin/bash
# Turns a trained Gemma 4 checkpoint (Hugging Face layout) into the GGUF files Buddy's engine runs:
# an F16 file (the reference) and one file per quantisation type in QTYPES (default Q6_K, the published phone
# file; QTYPES="Q6_K Q4_0" also makes Q4_0, the quantisation of Buddy's own E2B file).
#
#   [QTYPES="Q6_K Q4_0"] tools/to_gguf.sh CHECKPOINT_DIR OUT_DIR [NAME]
#
#   CHECKPOINT_DIR  model.safetensors, config.json, tokenizer.json, tokenizer_config.json, chat_template.jinja,
#                   README.md (its tags go into the file: the same folder gives the same bytes)
#                   (from the Modal Volume: modal volume get halo-phone /checkpoints/<run>/checkpoint-N DIR)
#   OUT_DIR         gets llama.cpp (source and prebuilt Linux x64 binaries), a Python venv and the files
#   NAME            the files' base name (default: the checkpoint folder's name)
#
# llama.cpp's tag is the one Buddy runs on the phone (OnPhone.java: ENGINE). Needs Linux x64, Python 3.10+,
# curl; no GPU, no sudo. Downloads: GitHub (llama.cpp), PyPI and download.pytorch.org (the converter's packages).
# See train/README.md, "A GGUF for the phone", for how a file is checked.
set -eu
TAG=${LLAMA_TAG:-b12800}
CKPT=$(realpath "$1")
OUT=$(realpath -m "$2")
NAME=${3:-$(basename "$CKPT")}
QTYPES=${QTYPES:-Q6_K}
mkdir -p "$OUT/dl" "$OUT/cache"
cd "$OUT"

if [ ! -f llama.cpp-src/convert_hf_to_gguf.py ]; then
  curl -sSfL --retry 5 -o dl/llama.cpp-$TAG-src.tar.gz https://github.com/ggml-org/llama.cpp/archive/refs/tags/$TAG.tar.gz
  mkdir -p llama.cpp-src && tar xzf dl/llama.cpp-$TAG-src.tar.gz -C llama.cpp-src --strip-components=1
fi
if [ ! -x llama-bin/llama-$TAG/llama-quantize ]; then
  curl -sSfL --retry 5 -o dl/llama-$TAG-bin-ubuntu-x64.tar.gz \
    https://github.com/ggml-org/llama.cpp/releases/download/$TAG/llama-$TAG-bin-ubuntu-x64.tar.gz
  mkdir -p llama-bin && tar xzf dl/llama-$TAG-bin-ubuntu-x64.tar.gz -C llama-bin
fi
BIN=$OUT/llama-bin/llama-$TAG

if [ ! -x venv/bin/python ]; then
  python3 -m venv venv
  # the converter's own two requirements files (numpy, sentencepiece, transformers, protobuf; torch for CPU),
  # without the PyPI gguf package: the script uses the gguf-py of its tree
  R=llama.cpp-src/requirements
  cat $R/requirements-convert_legacy_llama.txt $R/requirements-convert_hf_to_gguf.txt \
    | grep -v -E "^gguf|^-r |^--extra-index-url|^#|^\s*$" > requirements-used.txt
  PIP_CACHE_DIR=$OUT/cache/pip venv/bin/pip install -q --disable-pip-version-check \
    --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-used.txt
fi

# The converter reads the tokenizer with transformers 4.57.6, and the checkpoint's tokenizer_config.json was
# written by transformers 5. Two things go wrong with the file as it is:
#  - "extra_special_tokens" is a list (["<|video|>"]) where 4.x wants a mapping name -> token; the converter
#    stops with "'list' object has no attribute 'keys'";
#  - with only that repaired, 4.x does not know the model's named special tokens (sot_token "<|turn>",
#    eot_token "<turn|>", "<|tool>", "<tool|>", "<|think|>", the image and audio markers), and the converter
#    writes those 11 tokens as normal text instead of control tokens. The file converts and loads, and is wrong.
# So the converter gets a folder of links to the checkpoint's files with one rewritten copy of that file, in
# which "extra_special_tokens" maps every named special token. With it the token types come out as in Google's
# own GGUF of the model (17 control, 7 user-defined). No other file is changed, and no weight.
STAGE=$OUT/stage-$NAME
rm -rf "$STAGE" && mkdir -p "$STAGE"
for f in "$CKPT"/*; do ln -s "$f" "$STAGE/"; done
rm "$STAGE/tokenizer_config.json"
venv/bin/python - "$CKPT/tokenizer_config.json" "$STAGE/tokenizer_config.json" <<'PY'
import json, re, sys
c = json.load(open(sys.argv[1], encoding="utf-8"))
x = c.get("extra_special_tokens")
if isinstance(x, list):
    std = ("bos_token", "eos_token", "unk_token", "pad_token", "mask_token", "sep_token", "cls_token")
    named = {k: v for k, v in c.items() if k.endswith("_token") and isinstance(v, str) and k not in std}
    named.update(c.get("model_specific_special_tokens") or {})
    for t in x:
        if t not in named.values():
            named[re.sub(r"\W+", "", t) + "_token"] = t
    c["extra_special_tokens"] = named
# A Qwen3.5 checkpoint written by transformers 5 names its tokenizer class "Qwen3_5Tokenizer", which 4.x does
# not have ("Tokenizer class Qwen3_5Tokenizer does not exist"); the model's own repository names the same
# tokenizer "Qwen2Tokenizer".
if c.get("tokenizer_class") == "Qwen3_5Tokenizer":
    c["tokenizer_class"] = "Qwen2Tokenizer"
json.dump(c, open(sys.argv[2], "w", encoding="utf-8"), indent=2, ensure_ascii=False)
PY

F16=$OUT/$NAME-F16.gguf
# The text model only (no --mmproj): the vision tower's tensors are left out, and a config with
# "audio_config": null is accepted as it is.
# (TMPDIR: torch makes a cache folder in the temporary folder when it is loaded; it stays under OUT too)
mkdir -p "$OUT/cache/tmp"
HF_HOME=$OUT/cache/hf TMPDIR=$OUT/cache/tmp venv/bin/python llama.cpp-src/convert_hf_to_gguf.py "$STAGE" \
  --model-name "$NAME" --outtype f16 --outfile "$F16"
FILES=("$F16")
for q in $QTYPES; do
  "$BIN/llama-quantize" "$F16" "$OUT/$NAME-$q.gguf" "$q"
  FILES+=("$OUT/$NAME-$q.gguf")
done
ls -l "${FILES[@]}"
sha256sum "${FILES[@]}"
