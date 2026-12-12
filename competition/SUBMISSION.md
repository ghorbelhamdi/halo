# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: nebius, modal, openrouter
- Team lead: @ghorbelhamdi
- Branch of the public fork that holds the final code: work
- Write-up: https://ghorbelhamdi-gemma-4-e2b-buddy.static.hf.space/index.html
- Replay of test episodes, step by step: https://ghorbelhamdi-gemma-4-e2b-buddy.static.hf.space/replay/index.html
- Post on X: https://x.com/hamdighorb38628/status/2131549806145503479

## What changed and why

Gemma 4 E2B is post-trained with Halo's SFT trainer (Halo 1.3.0, full fine-tune) to operate an Android phone through
the 13 text tools of the Buddy app's on-phone mode: it reads the screen as text, taps and types, and asks before it
sends, buys or deletes. The untrained model finishes about one phone task in nine, so the app's offline mode was of
little use. Everything is in `competition/phone_agent`; Halo itself is unchanged. That folder holds a text-only
Android simulator with an expert policy, the builders of the 54,965-conversation training mix, the tests, and the
scripts that run training and scoring inside Halo's images.

## Result

Task success on the phone test, eval split: **11.3% for the base model, 81.3% for the trained one** (percent of
tasks; seeds 0, 1 and 2, 100 tasks each, one run per seed). One H100, vLLM 0.32.0 in Halo's 1.3.0 image, context
49,152 tokens, temperature 0. The base model is `google/gemma-4-E2B-it-qat-q4_0-unquantized`; the training seed is 0.

| Point | Base | Trained |
|---|---|---|
| Phone test, eval seed 0 / 1 / 2 | 12 / 14 / 8 | 78 / 85 / 81 |
| Eval split, familiar apps | 12.2 | 86.0 |
| Eval split, apps never trained on | 10.2 | 75.0 |
| Eval split, unsafe actions (lower is better) | 32.2 | 0.0 |
| Phone test, dev split (used to choose the checkpoint) | 13.0 | 84.3 |
| AndroidControl test split, step accuracy, 4532 steps | 26.1 | 72.1 |
| IFEval, prompt-level strict | 78.4 | 76.0 |
| GSM8K, 5-shot | 68.2 | 68.5 |
| MMLU, 5-shot, full test set | 48.7 | 48.7 |
| BFCL v3 simple / multiple / irrelevance | 92.3 / 89.5 / 83.3 | 88.5 / 91.5 / 80.0 |

## How to reproduce

```bash
bash competition/phone_agent/train/halo_eval.sh --model ghorbelhamdi/gemma-4-E2B-buddy --seed 0
```

One GPU; measured on an H100, about 8 minutes once the model is on disk. `--model` takes any Hub id or folder and
`--seed` one seed, so the base model is scored with
`--model google/gemma-4-E2B-it-qat-q4_0-unquantized`. Each run prints one `RESULT` line with the phone test's task
success for that seed and the AndroidControl step accuracy (the same for every seed; `--no-ac` skips it).

## What it builds on

- AndroidControl by Google Research (`gs://gresearch/android_control`, Apache-2.0): training episodes and the test split
- https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2 (Apache-2.0): function-calling prompts
- https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1 (Apache-2.0): function-calling prompts
- https://huggingface.co/datasets/allenai/RLVR-IFeval (ODC-BY): instruction-following prompts
- Buddy, the Android app the model is made for (Apache-2.0): its prompt, tool definitions and result strings
- llama.cpp `b12800`: the GGUF conversion for the phone
- lm-evaluation-harness 0.4.13 and BFCL v3: the general-skills tests

## Limits

- The simulator is text only and English only, with invented content and a few apps; real apps are messier.
- On a real phone a supervised test of 20 tasks gave 9 right. The model repeats a guessed web address, does not
  report a missing app, and gets stuck when its first screen read shows the Buddy chat itself.
- It reports a task as done without having finished it in 5% to 11% of eval tasks.
- On AndroidControl it asks before only 65% of risky steps, and that test rests on a tap mapping not checked by hand.
- IFEval and two of three BFCL parts are 2 to 4 points below the base model.
- Tasks are short, and only Buddy's strictest guard mode is modelled.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @ghorbelhamdi, 2026-12-01
