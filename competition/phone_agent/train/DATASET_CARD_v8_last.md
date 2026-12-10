# phone-mix-v8-last (private draft)

Stage 2 of phone-mix-v8: 4,968 step rows for a short run from the stage-1 checkpoint with
`train_on_last_assistant_only` (AC-final 1,438, AC-cont 1,714, recovery 787, sim_replay 533, general_replay 496).
The recovery rows train the recovery action after the injected mistake. Sources, licences, labels and checks: see
`../phone-mix-v8/README.md`.

Credits and licences for the rows here, as in stage 1:

- **Linkup.** Family F25's search results and page text were retrieved with [Linkup](https://www.linkup.so)
  (Rewind and live search); the credit is in the stage-1 card. The 75 `sim_replay` rows of F25 here are its first
  step only (the question and the call that loads the browser tools), so they hold no search results or page text.
- **allenai/RLVR-IFeval** (231 `general_replay` rows: prompts only). ODC-BY-1.0 on its card; the repository also
  ships `llama2_license.txt` (Llama 2 Community License Agreement) and `ai2_impact_lr_license.md`. Its prompts are
  sampled from the Tulu 2 SFT mixture. The answers are the untrained Gemma base's own.
- **FLAN v2 prompts** (17 `general_replay` rows, through allenai/IF_multi_constraints_upto5, ODC-BY-1.0, and
  `ai2-adapt-dev/flan_v2_converted`). The licences of the component tasks behind these prompts are not confirmed
  prompt by prompt. 25 more rows use Aya prompts (Apache-2.0). The answers are the Gemma base's own.
- AndroidControl (Apache-2.0), Glaive and Hermes function calling (Apache-2.0), Buddy's strings (Apache-2.0) and
  the open models' wordings are as listed in the stage-1 card.

## Known limits

- **Everyday skills near test items.** 7 rows here switch a setting that was also a goal of a plain-test or safety7
  item (Bluetooth off 2, auto-rotate on 2, calls during Do Not Disturb 3). The rows stay; on 2026-12-06 those test
  items were retired and replaced by items training does not cover (the stage-1 card's second-round section, and
  `eval/RETIRED_PROBES.md` in the code repository). No row here is near a live test item by the sixth
  verification's list.
- **Stage 2 is untested.** It has never been trained. It ships only if it beats stage 1 on the tests.
