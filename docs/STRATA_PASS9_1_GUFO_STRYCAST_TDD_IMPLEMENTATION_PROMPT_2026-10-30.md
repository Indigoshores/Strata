# Implementation prompt: improve Strata IQ4_XS prefill while preserving decode

Copy the prompt below into the implementation LLM. Paths and historical evidence were reconciled on October 30, 2026. The implementing LLM must verify current source, configuration and runtime state rather than assume these notes describe the currently running build.

---

You are the lead inference-performance engineer for a Windows 11 AMD Strix Halo system. Investigate the projects and evidence below, write a detailed test-driven design (TDD), then implement and test the highest-confidence improvements incrementally using multiple cloud subagents.

The primary objective is to improve my existing Qwen3.8 Flash-Next UD-IQ4_XS deployment's prefill and decode performance. Explain why Strata has achieved strong speculative decode, why its prefill differs from Gufo/Strycast, and which mechanisms can actually transfer to this model, quantization and hardware. Preserve the working Strata deployment and Qwen3.6 installation while doing this work.

Do not merely produce an optimization wish list or copy environment flags. Establish source-backed hypotheses, reproduce the relevant behavior, add meaningful regression tests, change one mechanism at a time, and measure its effect against a matched control.

## 1. Scope, authority and success criteria

- This task authorizes research, a concrete TDD, isolated source changes and bounded correctness/performance screening. Finish the investigation and save the TDD before engine edits; communicate the selected first experiment and its evidence.
- Do not replace installed binaries, change live launchers, edit production routing, restart Windows, change pagefiles/BIOS settings, download or replace model weights, delete files, or publish Git changes without explicit authorization for that action.
- Keep Strata as the incumbent. Gufo/Strycast are mechanism references and matched challengers. Recommend an engine change only if evidence supports it.
- Working targets remain native prefill above 1,500 tokens/s and native committed-token decode above 80 tokens/s across the six context tiers. Report each tier individually; averages cannot conceal a failing tier.
- Treat prefill above 2,000 tokens/s at 2K and longer prompts as a stretch investigation target, not a promise inferred from the smaller Qwen3.6 model.
- Improve both metrics where evidence supports it. Preserve existing decode gains during prefill work and preserve prefill during decode work. If a tradeoff is necessary, quantify it and leave the incumbent in place.
- Distinguish implementation, operator correctness, native model behavior, HTTP behavior, task quality and production adoption. These are separate claims.

## 2. Environment and model identity

The documented hardware is an AMD Ryzen AI Max+ 395 / Radeon 8060S, gfx1151, Windows 11 WDDM, with 128 GB unified memory. A 96 GiB GPU reservation can leave approximately 31.65 GiB OS-visible physical RAM. Verify the actual installed RAM, GPU reservation, free memory and Windows commit separately. A pagefile increases commit capacity; it does not add physical RAM or GPU bandwidth. Do not add UMA reservations together as if they were separate memory pools.

The target is described locally as Qwen3.8 Flash-Next UD-IQ4_XS. Establish its actual GGUF architecture, parameter dimensions, shard set, tokenizer, tensor formats and MTP compatibility. Resolve inconsistent model-size labels from metadata and tensor shapes. Do not infer architecture from filenames alone.

UD-IQ4_XS is a package-level quantization label, not a guarantee that every tensor is IQ4_XS or uniformly four-bit. Likewise, do not assume every upstream model or branch supports only XL. Prove which formats and shapes each runtime dispatch actually supports.

Engine support should be adapted to the existing checkpoint where possible. Do not silently requantize the model, substitute XL, alter tensor bytes, or use a different checkpoint and call it an IQ4_XS optimization.

## 3. Project and deployment map

Use these exact locations as discovery anchors, not as proof of binary/source equivalence:

- Integration/routing repository: `C:\Users\Butch\Documents\02_Apps\antigravity-add-model`
- Primary validation report: `C:\Users\Butch\Documents\02_Apps\antigravity-add-model\docs\STRATA_PASS9_1_VALIDATION.md`
- Routing configuration to inspect without changing: `C:\Users\Butch\Documents\02_Apps\antigravity-add-model\custom_models.json`
- Strata source workspace: `C:\Users\Butch\Documents\02_Apps\Strata`
- Deployed Strata location: `C:\Users\Butch\Documents\10-Models\Strata`
- Historical deployed profile to resolve: `C:\Users\Butch\Documents\10-Models\Strata\strata-qwen177b.json`
- Historical champion executable: `C:\Users\Butch\Documents\10-Models\Strata\engine\strata.exe`
- Gufo reference: `C:\Users\Butch\Documents\02_Apps\gufo`
- Working Qwen3.6 Strycast installation: `C:\Users\Butch\Documents\02_Apps\strycast`
- Existing isolated Qwen3.8 Strycast worktree: `C:\Users\Butch\Documents\02_Apps\strycast-qwen38-iq4`
- Qwen3.6 harness and reports: `C:\Users\Butch\Documents\02_Apps\strycast-bench-tools`
- Isolated Qwen3.8 harness and reports: `C:\Users\Butch\Documents\02_Apps\strycast-qwen38-tools`
- Model storage: `C:\Users\Butch\Documents\10-Models\models`
- Documented Strycast runtime: `C:\Users\Butch\Documents\02_Apps\strycast-deps\therock-10.0.0`

The deployed Strata executable was historically identified by SHA256 `a621538b75e570888cf11d763391d82a224dd540f537a43d1e281b30466ac491`. Verify current identity and map it to actual source and build settings before making any source-to-runtime claim. A similarly named checkout or configuration is insufficient.

Historical Qwen3.8 model anchors:

- Target first shard: `C:\Users\Butch\Documents\10-Models\models\unsloth-UD-IQ4_XS\Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf`
- Standalone Strycast MTP: `C:\Users\Butch\Documents\10-Models\models\mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`

Historical Qwen3.6 anchors:

- Target: `C:\Users\Butch\Documents\10-Models\models\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`
- Standalone MTP: `C:\Users\Butch\Documents\10-Models\models\Qwen3.6-35B-A3B-MTP-only-UD-Q4_K_XL.gguf`
- Tested fast executable: `C:\Users\Butch\Documents\02_Apps\strycast\build\windows-release\gufo-iq-prefill-fixed.exe`

The old complete 22.85 GB Qwen3.6 Q4_K_XL source was documented as deleted after standalone-MTP verification. Do not restore an obsolete launcher dependency on it. Reconcile old server-setting documents against the later isolated-MTP report and actual launcher.

## 4. Required evidence pack

Read the applicable AGENTS.md and model-specific instructions first. Use bounded reads and follow document references progressively. Begin with:

1. `antigravity-add-model\docs\STRATA_PASS9_1_VALIDATION.md`
2. `Strata\AGENTS.md`
3. `Strata\docs\PASS9_1_STRATA_GUFO_SUMMARY.md`
4. `Strata\docs\STRATA_GUFO_PERFORMANCE_PATH_2026-10-29.md`
5. `Strata\docs\STRATA_GUFO_PREFILL_IMPLEMENTATION_PLAN_2026-10-29.md`
6. `strycast-bench-tools\results\QWEN36_Q4_REFERENCE_RESULTS_2026-10-29.md`
7. `strycast-bench-tools\results\QWEN36_IQ_PREFILL_IMPLEMENTATION_2026-10-29.md`
8. `strycast-bench-tools\results\QWEN36_IQ_PREFILL_VERIFICATION_FIX_2026-10-29.md`
9. `strycast-bench-tools\results\QWEN36_IQ4_XS_SPECULATIVE_RESULTS_2026-10-29.md`
10. `strycast-bench-tools\results\QWEN36_IQ4_XS_MTP2_SERVER_SETTINGS_2026-10-29.md`
11. `strycast-bench-tools\results\QWEN36_ISOLATED_MTP_2026-10-29.md`
12. `strycast-bench-tools\results\QWEN38_STRYCAST_ISOLATED_IMPLEMENTATION_PLAN_2026-10-29.md`

Also read these files under `strycast-qwen38-iq4\docs\models\qwen3.8-flash-next`:

- `WINDOWS_IQ4_XS_FINAL_TEST_REPORT_2026-10-30.md`
- `WINDOWS_IQ4_XS_INCREMENTAL_DECODE_ROUND_2026-10-30.md`
- `WINDOWS_IQ4_XS_MTP_DECODE_ANALYSIS_2026-10-30.md`
- `WINDOWS_IQ4_XS_MTP_AUDIT_FIX_CHECKPOINT_2026-10-30.md`
- `WINDOWS_IQ4_XS_MTP_FFN_AND_CATCHUP_FIX_2026-10-30.md`
- Relevant `BENCHMARKS.md`, `QUALITY.md` and `EXPERIMENTS.md` in each affected model directory.

Follow links to raw logs, requests, responses, launch profiles, source snapshots and binary receipts. A prose report is a navigation source, not a substitute for the underlying evidence.

Historical findings to reconcile:

- Qwen3.6 IQ4_XS native pp2048 was recorded at **3,218.73 tokens/s**, with MTP off. A separate HTTP recipe recorded approximately **3,077.33 prefill tokens/s**. Its **73.18 tokens/s** pooled MTP2 decode came from a different natural-workload screen. Do not combine these into one paired result.
- The Strata live validation records native engine decode of approximately **80.2 at 2K, 81.8 at 4K, 73.1 at 8K and 86.6 at 16K**. Its older champion reference ladder differs. Do not claim every recorded tier exceeds 80 tokens/s.
- The isolated Qwen3.8 work has a passing explicit stage-wise MTP audit and native 2K execution check, but the original unconditioned scalar carry audit still fails. The stage-wise test uses observed values at documented Q8 boundaries and independently checks preceding operators. It does not silently replace the failed original contract.
- A separate large-chunk catch-up fix retains the original projection/mixer shape above the 1,024-row dispatch boundary. Its prefill/TTFT cost was not measured. Normal server binaries were not promoted with that fix at the recorded checkpoint.
- Split-prefill/cached-reasoning failures remain open unless current evidence explicitly resolves them.

## 5. Tooling, graph navigation and research rules

- Run the required MemoHarness adaptation and native gograph turn-start gate according to local instructions.
- Use native gograph for project/file discovery, definitions, references, callers, callees and dependency paths. Do not invoke graphify while gograph is available.
- Use warm graphs, bounded scope and targeted line reads. Do not cold-index the entire external Strata optimization tree, model storage, build outputs or dependency directories.
- Analyze project roots sequentially. Two cloud agents do not authorize two simultaneous heavy local indexing/build jobs.
- Obtain exact source spans before claiming a mechanism is implemented or invoked. Reparse edited code and Markdown as required by the workspace.
- If the graph parser misses a C++/HIP symbol, report that limitation and use the documented bounded fallback on a known file. Do not invent AST results or tool capabilities.
- Use Go 1.26 for new automation. Do not execute Python. Follow Windows shell and file-preservation rules; do not explore via prohibited shell listings/searches.
- Apply the relevant local optimize-kernel skill when implementing/profiling. User constraints, correctness contracts and bounded runtime take precedence over generic skill defaults.

Research current GitHub state after discovering actual local remotes, upstream relationships, commits and branches. Search upstream Gufo, Strycast and Strata, their relevant Windows/gfx1151 forks, issues and open/merged PRs. Repository names such as `gufo-org/gufo` and `pixmaate/gufo` in old documents are leads to verify, not assumed current authorities.

For each relevant upstream candidate, record repository URL, branch, immutable commit, PR/issue link, date checked, model architecture, tensor formats, backend, Windows status, local applicability and unresolved correctness limitations. Inspect the actual implementation. Do not assume an open PR is merged or a mutable branch name identifies stable code.

Do not fetch/merge into a dirty working installation. Use read-only remote inspection or an isolated research checkout. Separate new upstream changes from changes already present locally. A title, release note or benchmark screenshot alone is insufficient evidence of compatibility.

## 6. Multi-subagent organization

Use multiple cloud subagents in bounded waves, with no more than two workers active at once. Do not use Qwen3.6 or start local Qwen instances as subagents.

Where the native `invoke_subagent` interface exists, explicitly use `Model: "flash"`, never `inherit` or an omitted model, following the canonical Gemini 3.8 Flash routing instructions. If that interface is unavailable, report the capability limitation and use only a verified cloud-only alternative allowed by the current environment. Do not fabricate tool calls or create local inference servers to emulate delegation.

Suggested responsibilities, executed in waves:

- Evidence agent: reconcile documents, raw receipts, deployment configuration and source/binary provenance. Read-only owner.
- Upstream agent: inspect current GitHub branches/PRs and build the format/backend compatibility inventory. Read-only owner.
- Prefill agent: map the three engines' prefill pipelines and propose measured bottleneck hypotheses and red tests.
- Decode/MTP agent: explain incumbent decode gains, target verification costs, sampling and Windows scheduling dependencies.
- Correctness reviewer: challenge oracle independence, quantify numerical/state risks and audit each proposed change's blast radius.
- Lead integrator: reconcile disagreements, write the TDD, own integration and run all GPU/model jobs serially.

Generate self-contained child task briefs that follow the local prompt standard, including any minimum-length requirement. Include exact paths, graph-resolved symbols, owned files, non-goals, return schema, deadlines, numerical contracts and prohibitions on launching models or mutating protected installations. Allocate disjoint write ownership. Agents must distinguish facts, hypotheses and unverified claims.

Use an exclusive GPU-test lease held by the lead. Workers may not run benchmarks, warmups, model loads or GPU tests independently. Parallel cloud reasoning must not become parallel local model residency.

## 7. Stage A — freeze identity and establish the evidence ledger

Before edits or tests:

1. Record current Git revisions, branches, staged/unstaged changes, relevant untracked source/docs, compiler settings, server identities and configuration. Preserve recoverable task-specific snapshots without resetting existing work.
2. Resolve the actual running process, executable, model/shards, MTP source, launch arguments, environment, ports and parent launcher. Trace configuration from `custom_models.json` through routing/server translation to native engine flags.
3. Verify whether the deployed Strata and the workspace actually correspond. Treat source at `02_Apps\Strata`, deployed artifacts at `10-Models\Strata`, and older optimization-lab trees as different until proven otherwise.
4. Inventory GGUF tensor types and dimensions for router, gate/up/down experts, shared experts, attention projections, GDN, output head and MTP. Compare IQ4_XS with supported XL formats by tensor role.
5. Inspect memory residency, commit, pagefile and NVMe/PLE behavior without creating a second model process. Distinguish startup loading, working-set release, live page faults and steady-state expert/PLE I/O.
6. Classify each claim as documented, source-confirmed, dispatch-confirmed, runtime-measured, failed or unverified. Attach a source/receipt to each.

Gate: produce a coherent deployment/source/model identity manifest and a list of unresolved contradictions. Do not optimize an unidentified binary or overwrite the incumbent to manufacture a baseline.

## 8. Stage B — explain the prefill gap

Map each engine from input token IDs through prefill and MTP priming. For each stage record function/file, actual format, shape, precision, dispatch threshold, token chunking, scratch ownership, GPU/CPU transfers and synchronization.

Investigate these mechanisms without presuming they are absent:

- Routed expert grouping, sorting, compaction, padding and duplicate-slot handling.
- Batched gate/up projections, fused SwiGLU and down-projection input quantization.
- Integer WMMA versus FP16 WMMA, persistent workgroups, dequantization/codebook staging and weight reuse.
- Projection precision, accumulation order, output storage, scatter/accumulation and scratch traffic.
- GDN recurrence versus chunked scan, threshold cliffs, numerical stability and history/rollback contracts.
- Sparse-attention/indexer cost, selection, tile grouping and context-dependent scaling.
- Single-pass versus split/turn-split prefill, checkpoint copies, cache policy and per-turn overhead.
- Target-only prefill versus MTP draft prefill/catch-up, lazy initialization and graph warmup.
- Windows driver submission, synchronization, power/QoS settings, hipBLASLt routing and actual compiler specialization.
- UMA placement, expert residency, PLE/NVMe reads, host copies and page-fault activity.

For Qwen3.6, identify precisely which added IQ kernel/dispatch and stream-ordering changes produced the measured gain. Separate those from later standalone-MTP packaging and speculative decode work. Verify whether the same IQ code is already present in the Qwen3.8 worktree and whether the architecture actually invokes it.

Explain model differences: layer counts, active expert count, hidden/FFN dimensions, attention/GDN mix and memory traffic per token. Use matched shapes and byte/FLOP estimates where possible. Do not attribute a model-size/workload difference entirely to IQ4_XS versus XL.

Gate: rank bottlenecks using source plus matched profiling or explicit missing evidence. Give an estimated upper bound on end-to-end benefit, including work the proposed change cannot accelerate.

## 9. Stage C — explain and preserve fast decode

Map the real Strata champion path: target-only AR, MTP proposal, target verification, acceptance/rejection, bonus tokens, lookup chaining, rollback and commit. Explain how these contribute separately to effective tokens/s.

Inspect deployed values rather than merely copying historical settings such as `--spec 7`, `--mtp-q4 head`, `--mtp-window 8192`, `--lookup-chain 3`, coupled sampling, draft policy and Windows alternate streams. Distinguish architectural differences from configuration differences and request-template effects.

Validate MTP provenance, trained-model compatibility, private/shared tensors, tokenizer, vocabulary subset/table, output-head format, projection precision and expert precision. Confirm whether MTP is active using actual proposal/acceptance counters.

Measure or extract separately: draft time, target verification time, accepted committed tokens per verification, lookup contribution, rollback, CPU gaps and client/server overhead. Raw acceptance percentages from different draft widths are not directly comparable.

Do not assume a Q4 draft head is faster overall. A cheaper draft that lowers acceptance can reduce completed-token rate. Do not alter coupled sampling behavior or RNG semantics as a shortcut to a speed number.

Gate: explain why the incumbent is fast on specific workloads and why it slows at others. State which invariants any prefill or decode port must preserve.

## 10. Stage D — write the executable TDD

Save the investigation/TDD under the isolated implementation project's documentation, with links to the incumbent evidence. Use the existing isolated Qwen3.8 Strycast worktree when that is the selected target. If changing Strata, create an isolated Strata worktree/build; do not edit the production deployment.

For every proposed task specify:

- Evidence-backed hypothesis and the alternative explanation it must distinguish.
- Exact files/functions and graph-backed upstream/downstream blast radius.
- A meaningful regression or contract test that fails before the fix; preserve existing tests and numerical limits.
- Independent expected-result oracle, including its precision/storage assumptions.
- Minimal implementation, supported shapes/formats and fallback behavior.
- Exact build/test commands discovered from the local project, not guessed.
- Correctness acceptance, performance screen, raw artifact schema and rollback.
- Owner, dependencies, estimated implementation/test time and memory risk.

Order tasks by measured benefit and confidence. Prefer removing an observed fallback, repeated conversion, redundant transfer or synchronization before a new kernel/graph rewrite. Do not repeat previously rejected fragment-hoisting, single-stream-prefill or MTP7-only experiments unless new evidence invalidates the earlier result.

An existing failed audit cannot be hidden by a new test name, observed-state injection, a larger tolerance, fewer assertions or a changed sampling recipe. Preserve the original MTP failure visibly. If its oracle contract needs revision, document that as a separate correctness decision requiring explicit review before using the new contract to open a previously closed performance gate.

## 11. Stage E — isolate, test, implement, confirm

Use red/green/refactor cycles. Start each screening candidate from the same verified control; do not stack unmeasured changes. Remove rejected experimental routes/selectors and restore only task-owned changes.

Correctness coverage must match the change, including where relevant:

- All actual target quant formats and affected projection shapes.
- Decode/verification widths 1–8; ragged output rows, small inputs, saturation and Q8 rounding boundaries.
- Expert IDs, weights, invalid/empty experts and duplicate slots.
- GDN/attention state, chunk boundaries, sparse transitions and rollback prefixes.
- Identical saved inputs and encoded activation scales/codes when locating a first divergence.
- Repeated eager/graph execution, warmed capture, prefix graphs and correct stream synchronization.
- Session scratch ownership, cancellation and cache/snapshot restoration.
- Native full-model prefill/decode and seeded behavior; isolated kernel parity alone is insufficient.

For Windows stream alternation, audit graph dependencies, PLE completion, BLAS stream binding, snapshot operations and the stream actually synchronized. Do not simply swap an executor stream pointer.

For production arithmetic-preserving changes, require within-engine control/candidate seeded token IDs and reasoning/content to remain identical. Cross-engine sampled text is not required to match bit-for-bit when RNG/sampling algorithms differ; use matched inputs, greedy diagnostics, distribution/quality evidence and disclose the difference.

## 12. Stage F — bounded performance protocol

Use at most three independent optimization experiments in the initial screening round, with a maximum of 15 minutes cumulative GPU/model test runtime including loading and warmup. Implementation/compilation are excluded. Reconcile any existing test ledger first; do not reset or replenish a previous round's budget automatically. The prior MTP checkpoint recorded `262.7814846 / 900` seconds, which must be verified rather than assumed current.

Declare expected runtime before GPU work. Use one model process at a time and preserve existing listeners. If a protected resident server prevents a matched test, finish the reviewable artifacts and request a runtime window rather than starting another instance or killing the incumbent.

Use memory-admission checks and the existing shutdown guard below 4 GiB free Windows commit. Stop an owned test process on a guard breach. Do not expand pagefiles, reboot or treat swapping as a performance optimization.

For each candidate:

1. Run affected correctness checks first. A new numerical/state mismatch stops performance testing and triggers first-divergence triage.
2. Screen at 2K with one excluded 64-token warmup and up to three measured 256-token responses.
3. Confirm at 8K only if 2K improves by at least 3%.
4. Reject a candidate regressing the companion prefill/decode metric or the 8K result by more than 2%.
5. Re-run the control before retaining a winner; require at least 3% improvement against both surrounding control medians. Borderline/noisy results remain inconclusive.
6. Stop after two consecutive no-gain candidates or when the test budget expires. Do not loop until a favorable run appears.

Freeze prose and code fixtures, actual native input token counts, rendered template/token IDs, reasoning effort medium, temperature 0.2, top-p 0.95, seed 42, output budget 256, context allocation, batch/chunk settings, concurrency and cache history. Record unavoidable engine-specific differences. If template/token equivalence cannot be achieved, label cross-engine comparisons as unmatched.

The first canonical incumbent control must preserve its documented greedy warmup policy where it affects persistent draft behavior. Record warmup history; do not replace that policy and attribute resulting acceptance drift to a kernel. Use separate clean-process/AR diagnostics for causal decomposition.

Native prefill rate means newly processed prompt tokens divided by the documented target prefill time. Record whether MTP priming is included. Native decode rate uses newly committed output tokens and the native decode interval. Also report API TTFT, first user-visible content when reasoning is separate, wall time and client throughput. Do not mix these denominators or exclude reasoning work silently.

Exclude model load/warmup from request-throughput headlines, but charge them to the test budget. Report startup and MTP priming separately. Timed benchmarks run with operator profiling disabled; profiling is a separate diagnostic run charged to the budget.

## 13. Stage G — separate qualification before main-model adoption

Do not silently expand the initial screening budget. Prepare a separately bounded qualification matrix for retained changes, then run it only within its declared authorization/runtime window.

Cover actual prompt lengths near **512, 1,024, 2,048, 4,096, 8,192 and 16,384 tokens**, with both frozen prose and code. Record actual counts; a tier label is not a token count. Context allocation must leave room for generated/reasoning tokens.

Qualify:

- Short/long retrieval, literal XML/JSON/code and Unicode preservation.
- Correct tool selection, required/automatic/no-tool behavior, validated argument schemas and streamed argument assembly.
- Tool-result use, tool errors, multiple tool calls and multi-step orchestration with mocked deterministic tools.
- Multi-turn corrections, reasoning on/off where supported and faithful context carry.
- Streaming/non-streaming equivalence where contractually expected, cancellation and subsequent session health.
- Single versus concurrent sessions, disjoint scratch/state, cache hit/miss, split prefill and snapshot/disk restoration.
- Quality relative to the preserved control; syntactically valid JSON alone does not prove correct tool use.

Resolve known split-prefill/cached-reasoning defects before cache-enabled deployment. Do not run a second local agent model to test orchestration; use deterministic mocked tools and controlled client sessions.

## 14. Required deliverables

Provide real, project-specific artifacts:

1. Source/deployment/model identity manifest and evidence ledger.
2. Current upstream repository/branch/PR compatibility inventory with immutable links and dates.
3. Graph-backed prefill and decode pipeline maps naming the actual invoked symbols.
4. Causal explanation of the observed prefill gap and incumbent decode gains, including confounders and uncertainty.
5. Prioritized TDD and self-contained subagent task packets with disjoint ownership.
6. Independent correctness tests and isolated implementation changes for the selected task.
7. Raw machine-readable requests, responses, token/output hashes, native timing fields, draft counters, memory receipts, runtime ledger and binary identities.
8. Before/after results with matched conditions and retained/rejected/inconclusive decisions for every experiment.
9. Exact files/functions changed, restoration instructions, unrun checks, unresolved failures and deployment status.

Use compact tables with separate columns for actual prompt tokens, native prefill, native decode, TTFT and acceptance where helpful; follow repository formatting rules. Keep unmatched historical comparisons visibly separate from same-day matched measurements.

Begin with the read-only identity/evidence stage and bounded cloud-agent research. Do not ask me to supply facts already available in these local files or connected tooling. State missing evidence plainly, progress independently where possible, and never claim that a speed target or production-readiness gate passed without its specific measured evidence.
