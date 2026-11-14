# Gufo/Strycast validity results - 2026-11-01

Same suite, prompts, validity gates and sampling as `PASS91_VALIDITY_RESULTS_2026-11-01.md` (Strata), run against the Strycast engine so the two can be compared.

## Setup

- Engine: `strycast-qwen38-iq4\build\windows-qwen38-iq4\gufo.exe` (the preserved normal build, SHA256 `6bd8949a...c3c0` per the Oct 30 reports).
- Model: Qwen3.8-Flash-Next UD-IQ4_XS (3 shards) + shared-Q8_0 MTP sidecar.
- Launch: `serve --sessions 1 --context 32768 --prefill-chunk 2048 --cache-ram-bytes off --think on --reasoning-effort medium --speculative mtp --draft-tokens 2 --min-draft-tokens 1` (same as the Oct 30 rounds).
- Requests: non-streaming, medium reasoning, 384 max tokens, seed 42, top-p 0.95, `cache_prompt=false`, per-request nonce at token 0, zero prefix reuse enforced (all rows `cached_tokens=0`).
- Matrix: 4 categories x 4 tiers x temperature 0.2 and 0.0 x 3 repetitions. Each (category, tier) was calibrated to the tier with two 1-token requests, which also warms the exact prompt shape. Prompts land within a few percent of the tier (except the template control at 512).
- Speed and acceptance come from the response `usage` block (`prompt_tokens_per_second`, `completion_tokens_per_second`, `draft_tokens`, `draft_tokens_accepted`).

Raw rows: `gufo_validity_results_20261101_094816.json` (template control, novel code through 8K; run was cut short), `gufo_validity_results_part2_novel16k.json`, `gufo_validity_results_part3_prose_reasoning.json`.

## Results (medians, temperature 0.2)

| Category | Prompt tokens | Prefill tok/s | Decode tok/s | Acceptance |
|:---|:---|:---|:---|:---|
| pattern_copy (control) | 2,067 / 8,701 / 17,582 | 1,186 / 1,355 / 1,390 | 54.4 / 55.7 / 54.3 | 94.4 / 96.6 / 94.0% |
| novel_code | 509 / 2,048 / 8,205 / 16,398 | 660 / 1,251 / 1,416 / 1,409 | 51.6 / 49.6 / 52.2 / 51.5 | 85.5 / 80.5 / 85.5 / 86.8% |
| prose | 534 / 2,046 / 8,183 / ~16.4K | 629 / 1,165 / 1,404 / 1,407 | 42.2 / 40.7 / 39.9 / 41.8 | 64.6 / 67.6 / 63.5 / 67.8% |
| reasoning | ~0.5K / 2,050 / 8,184 / 16,414 | 622 / 1,166 / 1,417 / 1,402 | 53.7 / 53.6 / 53.5 / 52.9 | 89.8 / 92.6 / 94.0 / 92.9% |

The template control at the 512 tier produced only 377 prompt tokens and is excluded (flagged invalid by the gate; its values were still 55-58 tok/s decode).

## Strata versus Strycast (temperature 0.2, medians)

| Category | Strata decode | Strycast decode | Strata prefill (2K / 8K / 16K) | Strycast prefill (2K / 8K / 16K) |
|:---|:---|:---|:---|:---|
| pattern_copy | 72-76 | 54-56 | 1,253 / 1,448 / 1,472 | 1,186 / 1,355 / 1,390 |
| novel_code | 63-75 (falls with context) | 50-52 (flat) | 1,244 / 1,448 / 1,470 | 1,251 / 1,416 / 1,409 |
| prose | 41-44 | 40-42 | 1,237 / 1,435 / 1,467 | 1,165 / 1,404 / 1,407 |
| reasoning | 65-68 | 53-54 | 1,228 / 1,436 / 1,465 | 1,166 / 1,417 / 1,402 |

## What the data supports

- On prose the two engines decode the same (about 41 tok/s). On code and reasoning Strata is about 25-40% faster; on the template control about 35% faster.
- Strycast decode is nearly flat across content and context (50-56 tok/s) except prose. Its acceptance is high (80-96%) on everything but prose, yet decode stays near 53-55.
- Prefill is within about 2-6% between engines at 2K and above, and Strata is about 10% faster at about 0.5K tokens. Neither reaches 1,500 tok/s.

## Interpretation, not yet tested

The Oct 30 cost audit measured a 3-token cycle at 51.5 ms, which caps decode at about 58 tok/s even with perfect acceptance. Strycast's control and reasoning results (53-56 tok/s at 90-96% acceptance) sit at that cap, so `--draft-tokens 2` is the binding limit on predictable content. The earlier "MTP cap 7 gave no gain" result was measured on prose only (acceptance 60-72%). Rerunning this suite with `--draft-tokens 7` is the direct test; no such run exists yet.

## Known limits

- "Acceptance" is not comparable across engines: Strycast reports accepted/proposed with an adaptive cap of 2, Strata reports accepted/total with up to 7 drafts plus lookup.
- Strata's earlier run did not calibrate prompt size (prose and reasoning at the 16K label were about 13.4K tokens there, versus 16.4K here), so context-scaling comparisons at the longest tier slightly favor Strata.
- The first Strycast server instance received a termination signal (`shutdown_requested signal=15`) during a 16K request; the cause was not identified. The interrupted request is not in any result file. The remaining runs used a fresh server instance, so novel_code at 16K is from a different process than the rest of that category.
- One machine, one day, one configuration; the cap-2 setting above was inherited from the Oct 30 protocol.
