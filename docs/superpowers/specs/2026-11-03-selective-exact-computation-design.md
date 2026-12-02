# Selective Exact Computation delivery specification

**Date:** 3 November 2026. **Status:** specification for implementation; no project implementation or new device measurements are claimed here.

The design draws on the [research blueprint](../../blueprint.md) and the supplied report and archive identified in [source provenance](../../../licenses/SOURCES.md). See the [closeout results](../../../RESULTS.md) for what the implementation and experiments established.

## 1. Intent, authority, and approaches

Deliver an executable local experiment that determines whether certified selective output-head evaluation reduces complete sampling latency on the target M3 Max. Preserve the full-softmax conditional law of an unchanged pretrained body and original head. Produce correct software, fair comparisons, protected measurements, integrated decode evidence, and reproducible conclusions. A speedup is a hypothesis to test, never an acceptance condition imposed on nature.

The blueprint supplies the research rationale, equations, source register, and WP00–WP11. The math files supply the theorem/proof and historical diagnostics. This specification defines implementation requirements and acceptance; the plan assigns concrete files, interfaces, tests, and commits. The user's delivery and current-branch instructions take precedence over inherited early-exit suggestions. Changes to target, guarantee, populations, baseline fairness, or protected analysis require a dated amendment and explicit user authorization when they reduce required scope.

Three approaches were considered:

| Approach | Tradeoff | Decision |
|---|---|---|
| Repeat the blueprint as a general checklist | Preserves rationale but leaves interfaces, evidence, and completion ambiguous | Insufficient as an implementation contract |
| Derive a delivery contract and executable task plan from the existing design | Keeps the mathematical direction and adds explicit tests, artifacts, and recovery | Selected authoring approach, following the user's supplied blueprint |
| Replace the core with a new sampler or broad model compressor | Changes the research question and requires a different design | Outside this request |

Within the experiment, certified Gumbel screening is primary; residual race and sequential squeeze are mandatory controls; tuned dense/fused sampling is the strongest simple alternative. These choices come from the blueprint. Python module boundaries and schema details below are authoring decisions for the implementer, rather than additional user preferences.

## 2. Delivery and continuation requirements

**R01 — Complete the study.** Deliver WP00–WP09 and WP11, including both pinned models, all required controls, protected component confirmation, integrated decode, code/math shifts, independent-session replication, and reproduction. WP10 extensions are conditional on a written diagnostic trigger. Required experiments continue when a valid implementation is slow or a development forecast predicts a loss.

**R02 — No artificial termination.** There is no project wall-clock allowance, GPU-hour quota, deadline, attempt limit, optimization-round limit, precision ceiling, or random-bit ceiling. Forecasts support scheduling and checkpoints. Initial precision, lookup coverage, launch sizes, development grids, and fixed statistical schedules describe work; they are not project timecaps. Never emit an uncertified token because refinement is taking too long.

**R03 — Recover without changing the question.** Repair numerical or implementation defects. Address actual capacity with tiling, streaming, sequential model loading, smaller concurrent buffers, and resumable work. Use faithful CPU diagnostics/fallback while qualifying the GPU path. Preserve externally blocked work as open, with evidence and a restart action; continue independent work. A diagnostic report, failed attempt, or unavailable prerequisite does not complete the M3 deliverable. Only explicit user scope changes may remove required deliverables.

**R04 — Conclude honestly.** Completed valid experiments can establish a positive, negative, or inconclusive finding. Do not search indefinitely for a positive result, fabricate an effect, repeatedly inspect protected outcomes, or demand every optional optimization. Retain rejected configurations and failed runs. A completed imprecise study is distinguishable from unexecuted work and unresolved samples.

Project-wide constraints, also copied into the plan:

- Work in the current branch; make meaningful commits without switching branches or creating a worktree.
- Preserve `docs/math/**` byte-for-byte; derive fixtures and reproductions in a separate ignored workspace.
- Primary execution is local on the discovered M3 Max; no training, remote accelerator, paid model API, or automatic OS upgrade.
- Start with native ARM64 Python 3.12; resolve compatible MLX/MLX-LM, NumPy, safetensors, Hugging Face tooling, and MPFR/gmpy2, then lock exact installed versions and hashes.
- Original BF16 head, body, embeddings, hidden states, and KV semantics are shared by matched strict methods.
- Primary policy is batch size 1, untruncated full softmax, `temperature_f32_bits=0x3f800000`, varied-state replay, and a host scalar token/status after all used streams complete.
- Initial sketch is emitted MLX affine Q6, group size 64, FP32 scale/bias/residual-bound metadata; select the final primary format on development data and freeze it; every admitted format needs a verified decoder and distinct manifest.
- Return a strict token only after its lower score exceeds every other live upper score; equality retains candidates.
- Dense fallback and refinement continue the same method-independent random tapes.
- No artificial project timecaps or per-sample precision/random-bit ceilings; protected experiments complete their frozen pilot-derived schedules.
- Never commit downloaded model/data payloads, generated tables, derived sketches, or raw benchmark shards to ordinary Git history.

## 3. Target and guarantee requirements

**R05 — Exact target.** Let checkpoint BF16 values `W`, finite body output `h`, and optional finite output bias be interpreted as exact dyadics. Define `z_i = sum_j W_ij*h_j + bias_i` as a real sum and `P(i|h) = exp(z_i/tau)/sum_j exp(z_j/tau)`. `tau` is the exact positive finite FP32 value encoded by `temperature_f32_bits`. Decimal input is converted once by nearest-even FP32, with original text and bits saved. Reject zero, negative, NaN, infinity, and decimal input that rounds to invalid temperature. Positive subnormal temperatures use a preserving CPU path.

All head rows, including reserved tokens and empty display strings, are in the support. No implicit top-k/top-p/min-p, penalties, chat template, generation-config override, or model-specific token suppression. A fixed mask is an explicit frozen extension shared by all methods and must leave nonempty support. Greedy decoding, probability/log-normalizer outputs, and dynamic truncation are outside the deliverable. Exact head sampling does not certify the finite-precision transformer body.

**R06 — Named guarantees.** Persist one of `ideal_theorem`, `certified_real_head`, `finite_reference_replay`, or `empirical_only`, using blueprint Section 2.3 definitions. Native D0 additionally reports result status `native_finite`; it does not inherit a strict guarantee. Passing tests/distribution diagnostics alone cannot enable `certified_real_head`. It requires the numerical proof chain, qualified implementation, and same-draw fallback. The pseudorandom generator realizes the ideal bit model reproducibly; its finite determinism is not proof of infinitely independent fair bits.

## 4. Mathematical and numerical requirements

**R07 — Audit and reproduce supplied evidence.** Verify PDF SHA-256 `b9b848ccc0a1e5a24b53274a2b0f7f30abe251df0a268fea2a2fa71e47573730`, ZIP SHA-256 `0f56badf29ad418aff9eef27403a58b635ecd64bb030ada572a13ba5f79692f9`, and all 38 archive manifest entries. Read the report's sampling theorem and archive sampler/head code. Reproduce the original symmetric group-64 head diagnostic in an isolated extraction after acquiring its checkpoint; preserve the included official states. Distinguish historical saved observations, newly executed checks, analytic expected queries, modeled bytes, and measured latency. Unrelated attention-representation MILP searches and their historical solver time limits are outside this output-head study.

**R08 — Exact CPU oracle.** Provide rational dot/bias accumulation, directed MPFR interval primitives, interval intersection, and comparisons. Exact dot fixtures use original dyadic values with zero assertion tolerance. Implement dense Gumbel, Gumbel shortlist/adaptive refinement, residual race with `C subset {J}` shortcut, and sequential squeeze with per-sample row cache. Each construction is coupled to its own unpruned oracle; different constructions need not produce the same token.

Rational scalar boxes use an exact `query(row_id) -> Fraction` oracle for theorem fixtures. Production S0/S1 must instead consume `LogMassOracle.log_mass_interval(row_id, precision_bits) -> Interval`, enclosing the real value `z_i/tau` (or one declared shared log shift). The oracle evaluates original dyadic logits and refines the same row on demand. Perform proposal, exponential-clock, residual-difference, and accept/reject decisions with directed log/exp intervals and the original lazy tapes; continue until the comparison is certified. Never substitute a rounded rational for `exp(z_i/tau)` or assume that a positive floating lower mass cannot underflow. A rational-fixture sampler is not the real-head implementation.

For positive independent scalar boxes, implement:

```text
L = sum_i l_i; d_i = u_i-l_i; p_i = l_i/L; U = sum_i u_i
Q = sum_i d_i/(L+d_i)
LB = sum_i (1-p_i)*d_i/(L+d_i)
alpha = sum_i l_i/(l_i + sum_{j!=i} u_j)
Q_G = sum_{i:d_i>0} [u_i/(L+d_i) - l_i/(sum_{j!=i}u_j+l_i)]
LB <= minimax distinct-coordinate cost <= Q; Q-LB < 1
```

Use log-domain exclusion sums and MPFR for unrepresentable ranges; no clipping, subtracting nearly equal `U-d_i`, or charging known coordinates. Verify exact small-box identities and all enumerable corners. Simulations supplement proofs.

Mandatory regression values: `l=[1,1], u=[1,2]` gives `Q_G=1/6`; `l=[a,a], u=[1,2a], a=1e-20` gives `Q_G=4/3-2a/(1+a)`; log-lower `[-1000,-1000]` and log-upper `[0,0]` must not produce an undefined lower categorical distribution. Negative controls deliberately tighten a residual incorrectly and drop a true contender; the harness must detect each.

**R09 — Original random tapes.** Use Philox4x32-10 and upstream known-answer vectors/notices. Record a versioned key derivation; disjoint method-independent purpose domains distinguish Gumbels, exponential clocks, labels, and proposal heights. For the initial mapping use counter `(sample_id_low32, sample_id_high32, row_id, word_block_index)`, a unique manifest-assigned 64-bit sample ID, and MSB-first word/bit order. CPU and Metal words must match. Tiling, permutations, candidate order, retries, dense dispatch, and resume cannot change a row's draw. Detect address exhaustion without wrapping; versioned continuation must preserve the consumed prefix and use disjoint addresses. Any unresolved addressing failure remains unfinished work, never a different token.

**R10 — Gumbel intervals and fair refinement.** Use side bit `S`, geometric zero-run exponent `e`, 12 mantissa bits `r`, and continuation `R` to define `v=(1+(r+R)/4096)*2^(-e-2)` and `U=v` or `1-v`. Certify `G=-log(-log U)` monotonically from exact dyadic endpoints, reversing endpoints for `1-v`. The primary directed FP32 table covers `2*64*4096` bins and occupies 4,194,304 bytes for lower/upper endpoints. Validate every entry at independently increased precision; represent geometric tail probability analytically. `e>=64` routes to same-tape CPU intervals; it is not a rejected draw or exponent cap. Never compute a deep-tail `1-v` in ordinary float64.

Start CPU MPFR at 128 bits and double as required. Refine both unresolved dot/arithmetic uncertainty and unused random bits fairly, preserving valid previous exclusions and intersecting all new bounds. Every live competitor gets increasing precision if ambiguity persists. Continuous exact-score ties have probability zero; unresolved overlaps cannot use a finite tie rule. Only the explicitly weaker finite-reference mode uses lowest-token-ID ties under its declared finite arithmetic/map.

**R11 — Packed residual certificates.** Store actual emitted integer codes and finite dyadic metadata, `W_hat_ij=s_ig*q_ij+b_ig`. Support negative scales, constant groups, explicit zero padding, and exact byte/group/row boundaries. For Q6 four codes occupy three bytes with the blueprint Section 4.5 decoder. Validate all 64 code values independently of float dequantization. Q4/Q8 development controls use their own verified native layouts; unsupported widths/configurations are explicit failures, never relabeled Q6.

For every group, prove stored `rho>=0` by exact `rho^2 >= sum_j (W_ij-W_hat_ij)^2`, including padding and the representation actually saved. Approximate square roots propose a bound; exact checks or directed interval proofs establish it. Check every group, with checkpointed tiles and immutable hashes. An infinite/unrepresentable FP32 norm routes to a wider CPU certificate representation; it must not masquerade as usable finite GPU metadata.

At runtime enclose `H_g>=||h_g||_2`, `eps_i=sum_g rho_ig*H_g`, and sketch arithmetic error `delta_i`. The original unbiased dot is in `a_i +/- (eps_i+delta_i)`; add original output bias outward exactly once. A zero residual makes original-row queries unnecessary but does not make the rounded sketch dot exact. Known packed coefficients remain available for arithmetic refinement without original-row reads.

**R12 — Qualified Metal chain.** Implement operation-wise outward intervals first, then a center-plus-proved-radius path tied to the emitted FMA/reduction graph. Use safe/precise compiler settings verified against the installed toolchain; record generated source, flags, topology, and operation counts in `numerics_contract.md` and qualification manifests. Native quantized matmul may replace the strict kernel only after its dispatch is audited; nominal FP32 is insufficient.

Allow RNE/RTZ and explicit intermediate FTZ with `u=2^-23`, `eta=2^-126`. Route nonzero subnormal original inputs/metadata, extra-precision hidden inputs, or unsupported domain to preserving CPU arithmetic. Reject nonfinite input. Canonicalize center intermediates below `eta` to zero and flag `abs_bits>=0x7f7fffff` at every decode/accumulate/reduction output, including an overflow later hidden by cancellation. Endpoint overflow may widen to infinity. Outward neighbor steps use integer bits and retain normal-or-zero endpoints.

For power-of-two nonempty lane count `T`, the scalar path uses the blueprint Section 4.9 definitions:

```text
Kdot = ceil(d_p/T) + log2(T); K=Kdot+1; Ndot=d_p+T-1; require K*u<1
H1_g >= sum_{j in g} abs(h_j); H1 >= sum_g H1_g
M_ig >= max(abs(b_ig), abs(63*s_ig+b_ig)); A_i=up(sum_g M_ig*H1_g)
delta_i = up((K*u*A_i + eta*(H1+Ndot))/(1-K*u))
```

Precompute upward rational/MPFR constants; do not rely on unqualified GPU division. For `d=576,T=32`, `K=24,Ndot=607`. Audit the graph after source/compiler/topology changes, and validate both the per-term recurrence and scalar formula independently against exact dyadic dots and a CPU RNE/RTZ/FTZ emulator. Block norms, radius, temperature multiplication, table bounds, and score addition are all part of one enclosure chain. Tests complement the operation/proof audit; an empirical margin is forbidden.

**R13 — Certified selection.** Form scores as `z_i + tau*G_i`. Retain `upper_i >= max_j lower_j`; return `k` only for strict separation from all other live upper bounds. Preserve previous global exclusions while refining subsets. A singleton may return without reading its original row. Avoid redundant original reads for cached/known logits or noise-only ambiguity.

First use a full-vocabulary masked refinement launch whose inactive rows load no original weights. Account for its scheduling cost and `O(V)` scratch; never gather a `K*d` full-row temporary by default. Forced `K=0,1,V` paths are tested; an impossible empty contender set, empty intersection, duplicate/out-of-range row, hash mismatch, or tape reuse fails closed with a reconstructible bundle. Dense crossover and prescreen dispatch are fit on development complete costs; dense fallback keeps the same tapes/intervals. Report pure and dispatched SEC separately.

## 5. Assets, workloads, and comparison requirements

**R14 — Pinned original assets and body.** Acquire temporary files, verify size/hash, then atomically publish. Retain source revisions, license files/notices, tokenizer hashes, source dtype, shapes, tied embedding identity, and bias. Do not execute remote model code or overwrite supplied state caches. Treat blueprint package pins as inspected candidates; verify compatibility and lock the versions actually qualified.

| Model | Revision | Head shape | Required role |
|---|---|---|---|
| `HuggingFaceTB/SmolLM2-135M` | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` | `49152 x 576`, BF16 tied, no bias | Historical replication and scale condition |
| `Qwen/Qwen3-0.6B-Base` | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | `151936 x 1024`, BF16 tied, no bias | Primary real workload |

Smol checkpoint bytes/hash are `269060552` / `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1`. Resolve Qwen file hashes from acquisition; never insert a fabricated hash. Inspect pinned MLX-LM model classes to extract final normalized states and use their tied projection boundary. Body-plus-native-head must reproduce the stock model call with identical kernels/dtypes/token IDs. Freeze all body/KV settings; never quantize the body to improve SEC's comparison.

**R15 — Workload partitions.** Pin dataset commits and file/license hashes before use. WikiText `wikitext-2-raw-v1` train articles are calibration, validation articles are tuning/pilot, and test articles are protected. Reconstruct whole articles from top-level `= heading =` lines, preserving blank lines/order and excluding nested `==` headings. Independent units are articles, not rows/chunks/tokens. Prevent normalized-content overlap across development/protected partitions.

HumanEval uses prompt text only and deterministic `int(SHA256("sec-v1|"+task_id),16) mod 5` partitions: 0 development, 1–4 protected. GSM8K uses train questions for development and test questions for protected shifts. Do not use reference solutions or execute generated code. Retain possible pretraining-contamination limits in reports. Asset substitution requires an amendment before seeing its performance.

Tokenize plain text with exact token IDs and an explicit BOS/add-special-token policy. Initial chunks are at most 2,048 tokens with KV resets; all chunks remain one document for analysis. Uniform seeded reservoir positions are chosen independently of logits/entropy/margins. Pilot variance decides positions/tapes/repeats and short/long context and small-batch secondary profiles; freeze them before protected outcomes. State shards bind model/tokenizer/body/precision/source/position hashes and are never silently regenerated under changed dependencies.

**R16 — Baseline fairness.** Deliver the following and qualify policies/numerics before timing claims:

| ID | Implementation | Required comparison |
|---|---|---|
| D0 | Independently tuned native MLX dense head plus compiled categorical | Practical speed; document its finite-arithmetic target |
| D1 | All-original-row certified dense sampler | Same target, tapes, efficient bounded FP32 dots, rare CPU refinement |
| D2 | Fused tiled original-row Gumbel interval sampler | Same target/table/generic optimizations; every local contender retained |
| S0 | Sequential certified squeeze with row cache | Full proposal/height coupling; setup paid per hidden state |
| S1 | One-batch certified residual race | Same-clock full/pruned coupling and theoretical query controls |
| S2 | One-batch certified Gumbel shortlist | Same-tape D1/D2 coupling; primary selective starting point |
| S3 | Largest-upper-score-first certified adaptive Gumbel | Same-tape coupling; sequential synchronization counted |
| A4/A6/A8 | Native approximate head-only controls | Latency, memory, KL/TV and declared numerical reference precision |

D2 retains every row with `upper>=local max lower`, then applies the global threshold. Use counted worst-case `O(V)` storage or deterministic same-tape replay; never truncate a tile to one row or a fixed contender count. D1/D2/S2/S3 must agree on same Gumbel tapes. S0/S1 CPU references are always required; optimized GPU versions are optional when development costs justify them. A slow Python reference cannot support an algorithmic speed-superiority claim.

Select the fastest qualified strict primary comparator using development data only. Keep D0 visible and independently tuned, including separate certification/native processes if precision flags differ. Claiming superiority to both D1/D2 requires both assigned tests to pass. Whole-model quantization Qfull is outside the required scope unless a broader compression claim is explicitly pursued.

## 6. Experiment and analysis requirements

**R17 — Complete timing and resource accounting.** Materialize inputs outside timing. Time every state-dependent operation through host token/status consumption and synchronization of every used stream, including bounds, random generation, proposals, selection, original reads, refinement, transfers, fallback, and dispatch. Separate compilation/static preparation and warm-up, but report them. Detailed stage profiles are separate from minimally instrumented primary timings. Never amortize state-dependent setup across unrelated hidden states.

Measure hot repeated-state, primary varied-state replay, and body-interleaved decode separately. Use balanced randomized method order and log power, thermal/session conditions, memory pressure, and unrelated events. Retain slow correct fallbacks and method-induced throttling. Only locked external-failure criteria permit exclusions, with raw evidence retained and entire affected balanced blocks replayed.

Measure original row/distinct-row reads, initial/final contenders, reason-attributed arithmetic/noise/residual ambiguity, row blocks when available, modeled bytes, refinement rounds/precision/words, fallback incidence/time, peak active/cache/RSS/swap, disk bytes, preprocessing/compile seconds, and amortization. Unavailable hardware counters are null with reasons. Account for the original tied head once plus added sketch, FP32 scale/bias/rho (`12` bytes/group), 4 MiB table, scratch, KV, transfer and preprocessing buffers. Qwen KV head dimension is 128. Calibrate actual allocation and throughput instead of treating arithmetic estimates as measurements.

**R18 — Development pilot and lock.** Explore 4/6/8 bits and groups 32/64 where supported, verify each decoder/certificate, and retain the frontier. Tune row/kernel/layout parameters comparably for dense and SEC, diagnose locality and original-row masking, and select one valid primary SEC configuration even if all are slower. Optional grids/extensions follow an evidence question, without a prescribed attempt quota.

Estimate document/state/tape/timing variance, warm-up convergence, forced fallback cost, and natural fallback incidence. Repeated timings of a tape are not independent incidence trials. Zero events in `n` independent tapes imply one-sided 95% upper probability `1-0.05^(1/n)`, rather than zero risk; state pooling needs a declared model. Use plausible tail costs and attainable precision to choose the fixed schedule. Define useful absolute effect `delta_use` and target CI half-width from measured head/body costs and a stated use case; if usefulness cannot be justified, report multiple resolutions without inventing a percentage-win target.

Before freezing, finish and development-qualify all sampling, analysis, protected-runner, decode, and recovery source that the experiments execute. Record exact executable source paths/hashes and their committed source revision; a later result-only documentation commit does not change those bytes. New or changed executable code requires a new binding and affected requalification before any protected outcomes, or an amendment/fresh-confirmation decision afterward. Freeze source/dependency/kernel/asset/table/certificate hashes, baseline, policy, positions/tapes/order, warm-up, fixed primary sessions/equal weights, sample/repeat sizes, endpoints, exclusions, tail sensitivity, and analysis in `protocol/confirmatory.yaml` and `protocol/analysis.md`. Freeze a separate integrated/shift/replication protocol before its outcomes. Reject incomplete freezes and changed-hash resumes. No configuration may select a more favorable protected cache regime, temperature, baseline, or state.

**R19 — Protected statistical comparison.** Complete every frozen WP08 primary session before unblinding. The primary endpoint is the document-unweighted mean of paired `baseline_us - SEC_us`, averaged over each document's positions/tapes and equally weighted frozen sessions. Report absolute effect, ratio of aggregate means, percent change, and two-sided 95% paired intervals. Resample complete document vectors jointly across methods and crossed sessions; inference is conditional on those sessions. Session-general claims require a separately specified crossed-cluster/random-effects design and adequate independent sessions.

The sole primary contrast passes only when its 95% CI is wholly positive with valid correctness. Secondary formal superiority is gated on that primary and uses Holm family-level 0.05 over the frozen family; otherwise intervals are descriptive. Verify locked analysis on identical-method labels, synthetic nulls, injected effects, and heavy-tail fixtures. Choose bootstrap resample counts by endpoint Monte Carlo stability during pilot, then freeze them. Complete the predetermined schedule even after a loss. Do not run until significance; fresh extensions need new preregistration and independent confirmation. A limited independent document population may yield a completed inconclusive result.

Unresolved exact samples retain elapsed work and censoring status and must resume their original draws. They cannot disappear as ordinary exclusions or enter a completed expected-latency mean. A certificate violation invalidates affected claims; save a minimal counterexample, fix on development fixtures, requalify, and record whether fresh protected data are required.

**R20 — Integrated, shift, replication, attribution.** Complete frozen body-interleaved replay and natural-EOS autoregressive runs, with an explicit prompt/context/generated-work policy. Fixed-work replay is a separate timing workload. Match strict histories, per-step tapes, body, embeddings, and KV; preserve checkpoints to locate divergence. Include HumanEval/GSM8K shifts and a fresh-day/thermal-initialization session as separate secondary replication, never appended to WP08's primary CI.

Report TTFT, decode time/token, tokens/sec, total request time, context/output lengths, EOS behavior, memory and tails. Distinguish head savings/Amdahl projection from measured generation savings. Reserve D0 comparisons for their defined practical workload because native finite sampling may differ. Required attribution covers shared dense fusion/LUT, wide/zero-width certificates, S0–S3 query versus synchronization, bits/metadata, dyadic versus uniform-prefix lookup, equal-count contiguous/random/actual candidates, row permutations, pure/dispatched/always-dense, and all three cache regimes. These are focused development controls and frozen relevant secondary contrasts, not an exhaustive Cartesian product.

**R21 — Optional refinements.** Activate a blueprint Section 10 refinement only with a recorded bottleneck, cost hypothesis, matched simpler control, correctness proof, and falsifier. Extra norms compare against extra bits/groups; common shifts preserve the same shifted fine/coarse target; low rank includes factor/metadata/roundoff costs; block race compares to row race with coalesced block reads and cannot claim a block-touch advantage from aggregation alone. A changed method re-enters pilot/freeze and uses fresh confirmation. The finite-box theorem concerns distinct oracle queries, not hardware latency or general optimality. Priority claims require additional source scrutiny; neither this design nor internal review establishes novelty.

## 7. Interfaces and repository boundaries

**R22 — Shared contracts.** Put immutable schema/dataclass definitions in `sec/contracts.py`; keep command dispatch in `sec/__main__.py`. `Array` below means a validated NumPy/MLX array handle with dtype/shape/stride metadata; `JsonMap` means a JSON-serializable mapping. Preparation validates static layout outside timing, while data-dependent domain checks remain timed.

| Contract | Required fields or interface |
|---|---|
| `HeadAsset` | Blueprint Section 9.2 fields, including original row store, distinct affine/output biases, padded shape, source hashes, certificate ID; explicit `support_row_ids: tuple[int,...]` and `manifest_path: Path` |
| `LogitIntervals` | `row_ids: tuple[int,...]`, `lower: Array`, `upper: Array`, `contract_id: str`, `valid: bool` |
| `TapeKey` | `seed: int`, `sample_id: int`, `row_id: int`, `purpose: str`, `mapping_version: int` |
| `TapeCursor` | `key: TapeKey`, `consumed_bits: int`, `prefix: bytes`; immutable checkpoint representation |
| `SampleResult` | `token_id: int | None`, `status: str`, `guarantee: str`, `certificate_id: str | None`, `telemetry: JsonMap`, `resume_state: JsonMap | None` |
| `LogMassOracle` | `log_mass_interval(row_id: int, precision_bits: int) -> Interval`; returns a refinable enclosure of the real original log mass, with a recorded shared shift if used; never an allegedly exact rounded exponential |
| `HeadOracle` | `sketch_intervals(h: Array, asset: HeadAsset) -> LogitIntervals`; `original_intervals(h: Array, row_ids: tuple[int,...], asset: HeadAsset) -> LogitIntervals`; `exact_dyadic_rows(h: Array, row_ids: tuple[int,...], asset: HeadAsset) -> dict[int,Fraction]` |
| `PreparedMethod` | `method_id: str`, `guarantee: str`; `sample(h: Array, sample_id: int, rng_seed: int, temperature_f32_bits: int) -> SampleResult`; `synchronize() -> None` for all owned streams |
| Factory | `prepare_method(method_id: str, asset: HeadAsset, config: JsonMap, oracle: HeadOracle) -> PreparedMethod` |

The head method never receives evaluation-only dense logits, true winner, protected labels, or test-derived decisions. Row IDs always map back to original token IDs. `certified` status requires a token and qualified certificate; `unresolved`/`invalid` has no token and carries recovery/failure evidence. `native_finite` is explicitly separate. Preparation cannot hide per-hidden-state proposal setup or computed-logit caching.

**R23 — Schemas and records.** Version strict configs with explicit units, reject unknown keys, and save canonical JSON/hash beside YAML. Implement blueprint Sections 9.3–9.4 manifests and observations, including source/dependency/environment/model/tokenizer/document/state/sketch/table/kernel/qualification/protocol hashes, random mapping, temperature bits, sessions/stream boundary, resources, and failure lineage. Define JSON Schemas under `schemas/`; null fields require reasons and cannot replace a missing hash for a used artifact. `run_index.json` accepts partial evidence but distinguishes interim status from delivered requirements.

**R24 — Transactional recovery.** Downloads, certified row tiles, and document shards publish only after validation/hash and atomic rename. Use same-filesystem temporary files. Balanced timing blocks commit as units; an interrupted block retains partial evidence and reruns as a complete original-schedule block. A difficult sample preserves prefixes/cursors, candidates, intervals, precision, assets, temperature, and elapsed effort; restart from its original ID/seed if necessary, counting previously spent work. Resuming changed dependencies/layouts creates a separate lineage and requalification. Never discard failures or silently splice incomparable blocks.

Keep `PROGRESS.md` with open requirements, package status, artifact locations and exact restart commands; `DECISIONS.md` with measured rationale; append protocol amendments with old/new hashes, observed data and affected claims. Commit source, schemas, small manifests, protocols, locks, notes and report code. Ignore payload/artifact paths and virtual environments without ignoring `docs/math/**`.

**R25 — Result and reproduction.** Deliver `RESULTS.md`, machine-readable summary, raw-derived plots/tables, a requirement-to-artifact ledger, allowed notices, manifests, and a clean-environment restart/reproduction guide. Include complete primary/secondary results, strongest comparator, all negative configurations, uncertainty, censoring/failures, memory/preprocessing/tail tradeoffs, and restrictions on novelty/quality/hardware claims. Rebuild an artifact shard, replay numerical counterexamples and same-tape tokens, and repeat representative balanced/integrated work. Numerical hashes/tokens must reproduce; wall times need not be identical. Report generation must handle early progress without calling it final completion.

## 8. Acceptance and traceability

| Delivery evidence | Requirements | Blueprint packages |
|---|---|---|
| Environment/locks/source audit and strict contracts | R02–R07, R22–R24 | WP00 |
| Exact oracle, math controls, tapes and fully verified table | R05–R10 | WP01 |
| Decoders, emitted-graph audit, numerical stress and qualification IDs | R11–R12 | WP02 |
| Both original model adapters, verified assets and partitioned state shards | R07, R14–R15 | WP03 |
| Historical reproduction, every-group real certificates, development frontier | R07, R11, R18 | WP04 |
| Tuned D0/D1/D2, certified S0–S3 and approximate controls | R08, R16–R17 | WP05 |
| Complete pure/dispatched selective path and forced fallbacks | R09–R13 | WP06 |
| Pilot/fairness/tail controls and frozen component/integrated protocols | R17–R18, R20 | WP07 |
| Full protected head observations and locked analysis | R19 | WP08 |
| Integrated trajectories, code/math shifts and separate fresh-session evidence | R20 | WP09 |
| Trigger/proof/matched ablations and fresh confirmation when activated | R21 | WP10 conditional |
| Reproduction, audits, results and closed requirement ledger | R01–R04, R23–R25 | WP11 |

Production S0/S1 acceptance includes a two-row head with exact logits `0` and `1`: masses are `1` and `exp(1)`, and same-tape full/pruned residual/proposal decisions must refine to agreement without a rationalized exponential. Include extreme log-mass ranges that ordinary exponentiation underflows.

Numerical acceptance uses exact enclosure with no fitted tolerance and construction-appropriate same-random-input winners. Harness sensitivity must fail on intentionally broken certificates/selection. Device qualification must include the proof/operation audit. Operational acceptance exercises corruption, interruptions, changed-hash resume, and retained slow/unfinished samples. Statistical acceptance exercises equivalent methods and injected effects before protected data.

The implementation is delivered when the required ledger entries link to valid artifacts and completed experiments, all correctness defects are resolved, results are synthesized, and reproduction succeeds. A negative effect or a completed statistically inconclusive comparison can satisfy this rule. Genuine unresolved external blockers remain explicitly open; an interim report cannot turn them into completed requirements. This authoring task delivers the blueprint/spec/plan only and does not authorize claiming that the future study has already run.
