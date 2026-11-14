# Pass 9.1 validity results - 2026-11-01

Status: **supersedes and retracts** the earlier Pass 9.1 ladder figures (82.1-89.8 tok/s decode, 73.6-85.7% acceptance rising with context, 743-1,497 tok/s prefill).

## Why the earlier figures were retracted

- The old ladder (`BuildZeroReusePrompt`) sent hundreds of copies of one 3-line Go template and asked the model to continue the pattern. That is the best case for prompt-lookup (`--lookup-chain 3`) and MTP drafting. Its own source comment says it was shaped to avoid "artificially breaking" MTP and lookup drafting.
- The baselines were hard-coded constants (`VerifiedBaselines`), every run was stamped `PASS`, prefix-cache reuse was logged but never enforced, the default temperature was 0.0 (production uses 0.2), and each tier was a single run.
- The prompt was sent once per request. No literal duplicate-prompt defect was found; the defect is the self-repeating content.
- The figures could not be reproduced: even on that template prompt the best median was 77.2 tok/s and the best single run 80.1 tok/s.

## Method

Suite: `pass91_validity_suite.go` (offline gates in `pass91_validity_suite_test.go`). Server: `strata-qwen177b.json` (Pass 9.1 configuration: `--spec 7`, `--lookup-chain 3`, `--coupled-draft`), medium reasoning, 384 max tokens, seed 42, `strata_checkpoint=false`, per-request nonce at token 0. 4 categories x 4 tiers x 2 temperatures x 3 repetitions = 96 requests. All 96 had zero prefix reuse. Raw rows: `pass91_validity_results_20261101_091008.json`.

Categories: `pattern_copy` (old template prompt, control), `novel_code` (real source as context, new code requested), `prose` (real documents, summary in own words), `reasoning` (nonce-seeded arithmetic problem with unrelated context).

## Results (medians, temperature 0.2)

Actual prompt tokens differ from the tier label because the character-to-token calibration was approximate.

| Category | Actual prompt tokens | Prefill tok/s | Decode tok/s | Acceptance |
|:---|:---|:---|:---|:---|
| pattern_copy (control) | 411 / 2,101 / 8,735 / 17,616 | 717 / 1,253 / 1,448 / 1,472 | 75.8 / 72.2 / 75.1 / 72.8 | 83.5 / 79.6 / 84.8 / 81.0% |
| novel_code | 420 / 1,965 / 8,736 / 17,820 | 728 / 1,244 / 1,448 / 1,470 | 74.8 / 70.6 / 62.8 / 65.4 | 81.5 / 77.0 / 66.7 / 71.5% |
| prose | 358* / 1,866 / 7,113 / 13,455 | not valid / 1,237 / 1,435 / 1,467 | not valid / 43.6 / 40.7 / 40.6 | not valid / 39.3 / 35.7 / 36.0% |
| reasoning | 373* / 1,879 / 7,123 / 13,472 | not valid / 1,228 / 1,436 / 1,465 | not valid / 67.9 / 66.2 / 64.9 | not valid / 73.2 / 72.8 / 71.2% |

\* Prompt more than 25% below the 512 tier label, so the validity gate rejected those rows. They are kept in the JSON, not used for baselines.

## What the data supports

- Prefill rises from about 720 tok/s at 0.4K tokens to about 1,470 tok/s at 17K tokens and does not reach 1,500.
- Decode depends on content: about 41 tok/s on prose, 63-75 on code, 65-73 on reasoning. No single decode figure describes the model.
- For code, decode falls with context (74.8 to 62.8-65.4 tok/s). The earlier "rising with context" trend was not reproduced.
- The template control was only about 10-15% faster than novel code at long context and about equal at 512 tokens.

## Known limits

- MTP and lookup drafting were not separated; that needs a run with `--lookup-chain 0`.
- All runs hit the 384-token cap; the reasoning versus answer token split was not recorded.
- The word 6-gram overlap column is unreliable for the control (incrementing numbers break matches); it is not used for any conclusion.
- The first request of each new prompt shape had lower prefill (500-1,100 tok/s); medians are not affected.
- One machine, one server configuration, one day.

## Code changes that go with this

- `benchmark.go`: `VerifiedBaselines` replaced by `MeasuredBaselines` (only measured tiers; values asserted against the JSON by `TestMeasuredBaselinesMatchRecordedResults`); the live ladder uses the real-source prompt and refuses to fall back to the template; requests with reused prefix tokens are marked `INVALID_REUSE`; the A/B matrix text no longer carries the retracted figures.
- `validator.go`: removed the "81.8-90.5 tok/s" claim from the config-audit message.
- `antigravity-add-model`: the Strata model label and the patcher status line now show the measured ranges.
