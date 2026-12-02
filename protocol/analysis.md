# Paired analysis contract (Task 12A source-ready)

This is the implemented analysis design, not a frozen experiment or authority to access protected states. The binding order is 12A, 13A, 14A, 16A, then the final current-source 12B pilot/protocols/separate source binding, then protected execution. `configs/pilot.yaml` remains the historical Task 11 configuration. `configs/pilot_development.yaml` runs the explicitly non-freezeable development rehearsal.

## Input and estimand

`analyze_paired(tuple[JsonMap, ...], protocol)` consumes normalized complete-boundary observations and an exact immutable schedule. Every cell contains contrast, original document, fixed session, position, actual tape-domain identity, repeat and method. Protocol/input hashes and original-record lineage accompany every cell. Identical ingestion duplicates are idempotent; conflicting duplicates, foreign lineages, unscheduled rows and appended replication are errors. Missing scheduled cells, partial effort or unresolved work cannot yield a completed primary mean/CI. Incorrect coupled outcomes close the superiority gate. The runner verifies durable block commits, exact raw hashes, hidden `.npy` payload bytes and hidden-state producer provenance before normalization; a caller-supplied normalized dictionary alone is not proof of provenance.

Positive effect is baseline latency minus SEC latency in microseconds. Average repeats within each tape; tapes within each position; positions within each document/session; then the fixed sessions equally; then documents equally. Methods are paired at every cell. The document vectors retain their full crossed-session values. No token, timing repeat, model label or state index creates another independent document. `aggregate_mean_ratio` is the ratio of equal-document aggregate baseline and SEC means, not the mean of document ratios. `change_pct = 100*(1/ratio - 1)`.

The primary inferential target is **model-based** expectation for a narrowly declared exchangeable WikiText-style document/task distribution, conditional on the measured fixed sessions. It assumes independent/exchangeable document vectors and a regular finite-variance mean. The pinned corpus is curated, not a probability sample of Wikipedia, Web text, code/math, future hardware or future sessions. Common drift can violate the conditional-independence approximation. The separate finite-schedule statistic and census coverage describe the realized benchmark. Bootstrap spread is not design-based article-sampling uncertainty at a census. No finite-population correction erases tape/measurement variation. Future-session replication stays in a separate lineage.

## Locked numerical convention

Whole document vectors are sampled with replacement, jointly across both methods and all sessions. No within-document or session resampling is added. NumPy PCG64, a frozen integer seed and resample count, lexically sorted identities and binary64 with `math.fsum` reductions specify reproducibility. The basic bootstrap-error interval is `[estimate - q(.975,error), estimate - q(.025,error)]`; quantiles use NumPy `inverted_cdf`. The ratio uses the same draws and the basic error interval on log ratio, then exponentiates. Nonpositive or nonfinite latencies are rejected.

Two-sided bootstrap tests use conservative ties and add-one tail probabilities: twice the smaller of `(1 + count(error <= estimate))/(B+1)` and `(1 + count(error >= estimate))/(B+1)`, capped at one. This is approximate model-based inference, not a finite-sample exact test. The empirical-quantile interval and add-one test can differ at one Monte Carlo rank at a boundary; the primary gate is explicitly the strictly positive **interval** lower endpoint, not a substituted p-value. Constant vectors produce a degenerate interval with an explicit warning; one document has no document-distribution CI and cannot open the gate. Unobserved tails cannot be discovered by resampling.

The primary gate requires completed primary schedule, correct paired outputs, at least two documents and lower CI endpoint strictly above zero. Optional low-level `contrast_methods` resolves each contrast's baseline/SEC IDs and comparison guarantee role; strict frozen protocols require a complete map consistent with their authoritative `contrasts` definitions. `descriptive_ids` are explicitly outside Holm. Practical native D0 comparisons are labeled `native_practical`: native finite-target tokens are not required to equal strict tokens. `strict_same_tape` comparisons require strict coupling. The entire frozen secondary family remains in Holm's denominator; an unavailable member has no rejection and effectively p=1. Secondary tests are two-sided; superiority additionally requires a positive effect and valid correctness. Ordinary marginal CIs remain descriptive, not simultaneous Holm intervals. Holm permits dependent contrasts, but its calibration is only as valid as the approximate component tests. Primary-closed secondary results remain descriptive regardless of raw p-values. Independent fresh-session replication never enters this primary fixed-session family; it needs a separate protocol/lineage.

## Calibration, slow paths and effort

`pilot(config, out)` only admits collection metadata marked development and immutable train/validation state provenance. It reuses the reviewed method factories, complete `measure_sample` boundary, qualification and balanced commit-last journal machinery. The measured constant-dispatch wrapper is available to later runners as `ConstantDispatch`. Its actual wrapper cost is fitted; no zero-cost branch or postscan threshold benefit is assumed. The SEC format and strongest strict baseline are selected by development complete means even if every SEC format loses. All admitted format/group pairs need their existing verified packed assets and current qualification. Final configurations must enumerate the intended candidate set; the one-format A rehearsal is not final format selection.

Fresh random addresses encode model/document/position/tape and deliberately exclude format, method, session and repeat. The Philox key/counter identity, not a label or timing row count, defines incidence trials. Model addresses are distinct; sessions/repeats replay their original draw. Natural incidence is scoped by model/SEC format/state, with no pooling across configurations, states or models. The same original draw can legitimately refine under Q4 but not Q6. `natural_incidence.scopes` uses `model/format/state` keys and retains explicit identities and sorted `tape_domains`; `domain_scopes` lists every scope sharing each original domain. Only contradictory outcomes within one configuration/state/domain reject. `independent_domain_count` is the union of actual domains, not a sum across format/model labels or repetitions. For zero events, `p_upper = -expm1(log(.05)/n)`; n=0 gives one. These are pointwise 95% bounds under the declared pseudorandom-independence approximation, not simultaneous workload bounds. Forced CPU, full dense, masked dense and source-domain fallbacks run separately on the original draw and must preserve its strict winner; qualification fixtures cover exceptional arithmetic/refinement paths. Observed forced maxima are sensitivity scenario costs, never proven global completion-cost bounds. A weighted extra SEC tail penalty leaves the original arithmetic mean intact and reports a separate sensitivity result.

Strict protocols require a nonempty `analysis.tail_scenarios` array. It is the
direct analyzer input: runners validate the complete protocol, then pass its
stored `analysis` object to `analyze_paired`, without post-freeze reconstruction.
Each uniquely named scenario contains `scope` (primary contrast ID, selected
model, selected `sec_config`, and temperature bits), `state_ids`,
`state_weights`, `probability_upper`, `additional_sec_cost_us`,
`incidence_artifact_sha256`, and explicit interpretation/transfer assumptions.
Each primary state ID is exactly `canonical_sha256([document_id, position])`
using the schedule's original strings. Every primary state occurs once. Its
weight is `sum_s I(position in document/session) / (D * S * P_document_session)`,
where D is the primary document count, S is the frozen session count, and each
P counts unique positions in that document/session. Contributions are summed
deterministically with `math.fsum`, matching equal document/session means of
within-session position means. Position sets may overlap without being identical
across sessions. The simpler `1 / (D * P_document)` applies when those sets are
identical; a union of positions cannot generally replace the nested weights.
Method rows, tapes and timing repeats do not add contributions. All arrays align
by the declared state-ID order, have equal
nonzero length and finite admissible values. Scenario order may change without
changing this mapping. Wrong weights, missing/extra states or a different
primary model/format/temperature are rejected.

Every scenario's incidence hash must equal `artifact_hashes[tail.incidence_artifact]`,
whose actual bytes are verified. The union of scenario cost entries must equal
the frozen `tail.sensitivity_costs_us` grid. Protocol/file hashes bind all
vectors and assumptions; the analyzer also returns `scenario_sha256` for each
sensitivity result. `probability_interpretation` is
`pointwise_statewise_conditional_not_joint`; `transfer_assumption` explicitly
states the conditional development-to-primary-state transfer, rather than
claiming observed protected probabilities. `cost_interpretation` is
`additional_sec_cost_baseline_fixed_scenario_not_bound`. The penalty is
`sum(weight * probability_upper * additional_sec_cost_us)` and is subtracted
only in a separate sensitivity result. This is neither a joint confidence bound
nor a proof of a global cost bound. Optional low-level synthetic analysis
fixtures can still omit scenarios or use the original four-field scenarios;
they are not strict frozen protocols.

The pilot records descriptive nested timing-repeat, tape-cell, position, document and fixed-session variation. These variances contain remaining measurement noise; they are not claimed to be independently identified random-effect components. Document-normal planning uses `(1.9599639845*s/h)^2` for each explicit absolute reporting resolution. If desired independent documents exceed the population, use the actual finite census and report attainable precision. Repeats cannot remove document heterogeneity. Repeat allocation bounds its SE contribution by one quarter of the reporting resolution under the stated nested approximation. The complete final schedule, incidence resolution, all-eligible-position policy and fixed sessions must be chosen and justified before protected outcomes; no elapsed-time cutoff or sign-dependent stop is allowed.

Compilation warmup is one completed call per graph/shape, retained separately. It is followed by durable successive execution windows beginning with two repeats each, doubling the window size without a ceiling. For each method, absolute window-mean change plus an estimated normal-error uncertainty allowance from identity-matched window differences must be at most one quarter of the declared planned resolution; two successive comparisons must pass for all methods. The pilot uses its largest declared absolute resolution as the planning resolution (finer listed resolutions remain precision sensitivities). Alpha spending is `.05/(look*(look+1)*methods)`; approximately independent paired residuals and normal mean errors conditional on the matched fixed order make this an approximate diagnostic. Serial dependence can invalidate it; it is not an exact confidence sequence or proof of stationarity. Matching uses original journal/member/order/hidden-payload identities and equal run-manifest hashes, never list position. The SE is always the sample SD of matched differences divided by sqrt(n), including when covariance is negative; the unpaired SE is diagnostic only. The point remains the difference of window means. Every window, decision and complete elapsed cost is retained. The rule and its precision are frozen from development; no favorable effect sign or elapsed-time cutoff determines stopping. All subsequent slow observations and drift remain data. Rehearsal sessions are separate prepared measurement blocks, not independent days. Short/long decode contexts and memory fit must be supplied by Task 14A before final freeze; small batches are not admitted by this implementation.

Bootstrap Monte Carlo calibration doubles B during development until two independent streams, B versus 2B, and conservative simultaneous Dvoretzky–Kiefer–Wolfowitz CDF brackets meet frozen absolute endpoint tolerances (effect and log ratio) and tail-probability tolerance. Initial B resolves the smallest two-sided Holm threshold; DKW additionally controls empirical-CDF Monte Carlo error. There is no iteration ceiling. This improves simulation precision, not experimental information. Protected analysis uses the frozen B/seed once; exposed heavy-tail or calibration limitations require reporting and, for a changed method, an amendment rather than seed/sign search.

Any unresolved algorithm work remains unfinished. Accumulated known elapsed work is reported as a lower bound, with no invented finite completion-cost upper bound. Historical partial attempts make the complete mean ineligible even if a subsequent replay finishes. Genuine external exclusions require the explicit protocol rule and retain their audit history; thermal drift and difficult exact draws are never external exclusions. Completed negative and imprecise results are valid findings.

## Freeze and downstream interfaces

`freeze_protocol(draft, pilot_manifest, out)` validates both strict protocol objects, concrete counts and exact schedule hashes, qualification/baseline/config/dispatch identities, exclusions, tails, calibration, context/memory evidence and artifact hashes. Every scheduled contrast has a concrete model, dataset, regime, temperature bits, batch/context policy, population, inference role, method pair, comparison guarantee role and rationale. Required family distinctions are validated without constructing an exhaustive Cartesian product; all secondary schedules are paired and crossed too. It requires reviewed source-ready evidence for 13A (`sec/confirm.py`), 14A (`sec/decode.py`) and 16A (`sec/report.py`, `sec/reproduce.py`), each with committed source ancestors and matching hashes. A development rehearsal cannot pass. Current-source qualification and all used source/dependency/artifact bytes must still match. It writes both YAML protocols plus a small manifest but does not authorize a protected run.

After committing those protocol bytes, `seal_run_binding(protocol_root, out)` writes a separate clean-source commit/hash binding. This avoids a self-referential commit hash inside the committed protocol. Binding is over exact executable/lock/schema/analysis bytes; result-only documentation commits do not change those bytes. Later runner/report source must not change after binding without applicable requalification, rebinding and amendment/fresh-data decisions.

For 13A/14A: the normalized row contract is `KEYS` in `sec.analysis`; `normalize_phase` supplies it from complete development journals. The frozen JSON analysis object contains baseline/SEC IDs, session IDs, primary/family IDs, population, exact schedule and its hash, B/seed, alpha and inference role. `fit_dispatch` returns a constant policy plus measured candidate costs and training identity. For 16A: analysis returns document effects, crossed-session means, fixed weights, aggregate ratio/CI, gate/Holm, finite-schedule coverage, censoring, tail scenarios and input identity. Report/reproduction must retain model-based scope and failed/unresolved histories. 14A may extend decode-specific protocol fields while source remains unfrozen; the final 12B validator must validate those concrete fields before sealing.

## Durable measurement bookkeeping

The balanced runner may use a private context for one block when all methods are
exact reviewed strict prepared types (including their constant wrappers), their
numerical targets are already owned immutable snapshots, and each used hidden
state is a static contiguous NumPy array. It independently freezes the hidden
values with the same dtype, shape and strides before the timer. The extra host
storage is one copy of each state used by that block; its allocation and journal
work remain outside the complete sampling timer. Unknown implementations, custom
oracles/conditioning hooks, CPU targets backed by mutable external mappings,
noncontiguous states and device states retain the original path.

Actual source/config/schema/dependency/layout/certificate bytes are verified at
block entry and again immediately before statistical publication. Every draw
still checks its original order, tape identity, method/config/owned-target
identity and actual saved hidden payload. Commit also verifies hidden payloads
and persisted rows. Mismatches retain provisional rows and failure effort and
prevent the block from committing; they are not favorable exclusions. This is
not protection against hostile transient filesystem writes restored between
checks. No mutable external numerical target is consumed within an eligible
block. The private context closes on every exit and cannot be serialized or
reused. Standalone checkpoints and fresh-process recovery always hash actual
used bytes. Canonical portable journal/checkpoint bytes are unchanged; only
immutable constant identity encoding is reused within a block. Changed
bookkeeping may change hardware conditioning, so final inference still requires
the final current-source development pilot and subsequent frozen execution.


## Seeded order and matched-window interfaces

`sec.method_order.randomized_orders(method_ids, seed, stratum, count)` uses a
domain-separated PCG64 seed, a random base permutation and randomly ordered Latin
rotations in each cycle. Every full method-count cycle has exact serial-position
balance; a partial cycle has at most one count of imbalance. This does not claim
carryover balance. Outcomes and requested count do not enter seed material, so
extending a schedule preserves its order prefix. Method IDs are canonicalized;
actual original tape/sample/seed mapping is unchanged. Raw schedules bind
`method_order` metadata (version, base seed, explicit stratum, method set, PRNG
and seed-material hash), `state_order`, `state_cadence` and actual ordered blocks.
Pilot strata are model/format/fixed-session/regime. Primary varied replay walks
the entire fixed state pool before its next tape/repeat pass; hot/warmup/forced
cadences retain their declared meanings.

Strict protocols require `calibration.method_order = {algorithm:
"sec-balanced-latin-order-v1", seed: <nonnegative integer>}`. Their existing
`analysis.schedule` array is the authoritative exact ordered schedule.
`ordered_protocol_schedule(schedule, contrast_methods, rule)` preserves the
caller-declared state/cell sequence and orders the two methods within each
complete contiguous logical block, separately for each `(contrast_id,session_id)`.
Each contrast uses its own authoritative pair. Freeze checks the actual stored
array against this generator and the development-bound seed/rule; rehashing a
changed order is insufficient. The caller must supply the intended frozen state
cadence before applying method order, and later runners must execute that array.

`normalize_warmup_window(directory)` verifies source inputs, original manifest,
randomized order, commits/coverage, every raw row hash, hidden NPY bytes and
development provenance, complete boundaries, strict coupled outcomes, and lack
of partial effort. It returns format `sec-warmup-window-v1`, the original
`run_manifest_sha256`, physical `directory`, and `methods` mapping IDs to records
with `pair_id`, `identity`, `elapsed_us`, and `raw_record_sha256`. Pair identity
contains the original member, block number, serial position, full ordered-block
hash, hidden payload hash and temperature bits. Physical paths, attempt IDs and
timestamps remain provenance and do not define the logical pair. `warmup_trend`
requires equal manifest/method identities, exact matching pair-key sets and valid
identity hashes. It records matched n, pair digest, both window variances,
covariance and difference variance. `warmup_rule.pairing` is exactly
`sec-warmup-pair-v1` and is required at freeze. Historical deterministic/unpaired
windows remain historical and cannot be relabelled as this calibration.

## Executable collection ownership (Task 13A / Task 14A handoff)

Strict executable protocols additionally carry `runner`. Legacy low-level
analysis/validator fixtures may omit it; `confirm` and real `freeze_protocol`
require it. Both component and decode protocols freeze the identical full
`analysis`, `contrasts`, `runner.study_id`, `runner.contrasts`, RNG seed and
`runner.collection_roots`; only their `runner.owner` differs (`component` or
`decode`). The shared schedule remains authoritative. Each contrast defines
`measurement_role` and a concrete `endpoint`; `analysis.measurement_roles`
must agree. The primary remains `complete_head`. Integrated cells use their
actual `complete_body_step` or `complete_request` endpoint, never a head label.
The estimator, primary gate and full Holm family are unchanged.

`runner.contrasts[contrast_id]` binds `collector=component_head|integrated_decode`,
`state_manifest`, `model_manifest`, `sketch_manifest`, `admission_manifest`,
`certificate_id`, `warmup_state_manifest` and exact `method_configs` keyed by the
authoritative pair's method IDs. Body-interleaved cells require the integrated
collector. `runner.used_inputs` contains path/SHA bindings for all actual
manifest and transitive model/shard/tile/table payloads, including method-config
table paths. Protected execution verifies the separate `runner.run_binding`
locator before any body reconstruction. The seal binds both protocol hashes,
all executable/schema/analysis/lock bytes and used input/dependency/interpreter
identities; the protocol does not attempt to hash a future seal.

`runner.mode=development_rehearsal` positively requires verified development
state provenance. `warmup_policy=development_functional` is allowed only in
that mode and records compilation/functional coverage as non-freezeable; it
makes no hardware convergence claim. Protected mode requires the frozen
precision-linked warmup rule, exercised on a separately bound development
state, with compilation/trend journals and costs separate from measured heads.
There are no time, bit, precision, round or attempt limits.

Protected state plans use `sec-frozen-token-states-v2`, validated by
`schemas/token-plan.schema.json` and `sec.token_plan.validate_token_plan`.
They bind the actual adapter `source_identity`, `partition_manifest`, the
project's `configs/pinned_sources.json` as `source_inventory`, a
`source_manifest_root`, and all three `source_manifests` (`wikitext`,
`human_eval`, `gsm8k`). Bindings contain absolute or project-cwd-relative
`path` and actual file `sha256`; no implicit rebasing occurs. Source manifests
must match the actual pinned inventory and every pinned payload. The complete
source document census regenerates the `sec-v1` deduplicated partition manifest;
self-labelled authorization or self-asserted text hashes cannot establish
protected membership. HumanEval's actual `source_split=all` is preserved in
both partitions; `partition=protected` is a separate verified field.

Each `documents` record contains `document_id`, prescribed dataset,
`source_split`, actual UTF-8 `text_sha256`, `token_count`, and
`token_ids_sha256` (SHA256 of the full adapter-encoded sequence as little-endian
int32, including the declared BOS policy). Each `states` record has
`document_id`, canonical decimal string `position`, `window_start`, original
full-vocabulary `input_ids`, and `selected_index`. The frozen
`window_policy=fresh_prefix_ending_at_position` requires the selected index to
be the last input, `window_start + selected_index == position`, and, for numeric
context, `selected_index + 1 == context_tokens`. Every document must be an
actual member of the protected partition and the contrast's dataset. All
scheduled metadata, actual full document token hashes and exact source
windows for every contrast pass before loading any body. Preflight loads only
the verified local tokenizer using the same shared encode/BOS implementation
as ModelAdapter, with remote code disabled; it prepares no model/head target.
The actual adapter rechecks its source identity and all token windows before
body evaluation. Reconstruction uses the original BF16 body
and a fresh cache. Hidden provenance carries these verified source, partition,
text, token, position and window identities; reconciliation checks that full
provenance against the frozen source-backed plan. All plan/transitive source
bytes are used inputs before sealing. Task14 owns trajectory/KV extensions;
Task16 must provide explicit fresh-consumer binding rather than rebase output
locators. No protected plan was reconstructed in the A phase.

Protected preflight and completed legacy baseline/method reconciliation share
`sec.runtime_admission.validate_admission`: actual current source, canonical
checks/qualification identity, numerical contract, environment, all seven
cached build artifacts and audit metadata, table payload, device and selected
row configuration are validated read-only. Missing cache entries reject;
these paths never compile or requalify. Device identification queries the
verified library without target buffers, pipelines or sampling. Qualification
mode remains the separate build/qualification path. Warmup compilation and
both trend windows use the frozen contrast temperature; consuming them checks
that stored temperature as well as raw committed children.

The original random sample ID is the first 64 bits of
`canonical_sha256(['confirmation-draw-v1', model, document_id, position, tape_id])`.
`rng_seed` is frozen; method, repeat, session and contrast labels do not create
fresh randomness. Address collisions reject before collection. The full
original ordered plan is published before calls, and the Task10/11 transaction
runner continues original unfinished draws and replays whole original blocks.
Raw unfinished effort and unknown killed suffixes remain retained. Numerical
or certificate failures invalidate; allocator/unknown unresolved effort cannot
silently become a completed mean. Only a prespecified genuine external-event
policy may admit a verified complete replay with its linked diagnostics kept.

`sec.confirm.confirm(protocol, out, resume_manifest=None)` produces component
head cells only. It publishes `collection.json` (`sec-confirmation-collection-v1`)
with owner/study, actual producer protocol/source/used-input identities,
`owned_schedule_sha256`, complete `phase_reports`, and a verified `normalized`
file binding. Its status is `awaiting_integrated` with
`collection_status=component_collection_complete` after all owned cells finish;
this is collection completion, not full-family inference or Task13 completion.
`sec.confirm.normalize_collection(collection_path, full_protocol)` verifies the
sealed producer, exact ownership, every raw child commit/hidden input/hash,
warmup children, effort policy and normalized output before returning rows.

Task14A must supply `sec.decode.normalize_collection(collection_path,
full_protocol) -> tuple[JsonMap, ...]` for the integrated producer, with the same
study/ownership/source/used-input/commit validation and actual frozen endpoint
roles. Its `collection_roots.decode/collection.json` is read only after
publication. Missing, foreign, replicated, unresolved or incomplete cells cannot
enter the full union. Once both complete verified collections cover the exact
full schedule, `confirm` calls `analyze_paired` once for that locked union. The
execution order is verified13B component collection →14B integrated collection
→ reconciliation/finalization of13B/14B full-family inference. Separate later
replication never enters this primary union.

Collection locators are resolved from the declared project working directory.
`confirm --out` must resolve to `runner.collection_roots.component`; implicit
rebasing is rejected. Relative locators support the same logical destination
in an explicitly prepared fresh project. Absolute used-input/output relocation
requires explicit fresh-consumer lineage/binding, owned by16A before12B; it may
share verified immutable downloads but must not overwrite or silently reuse the
original result destination.16B still performs actual fresh built/numeric/
balanced/integrated work; read-only reconciliation alone is insufficient.

Optional per-contrast `evaluation_rows` freezes original row IDs for exact
post-timing diagnostics. `evaluation-only.json` records their exact dyadic
values separately from all normalized inference/selection inputs; methods and
preparation never receive that record. Reconciliation checks its bytes without
performing additional oracle or measurement work.

Preparation recovery is durable before model/method work: each phase publishes
an immutable `preparing` invocation marker with unknown/null setup/resource
counters, then a completed setup/resource record immediately after preparation,
and an independent warmup record before measured entry. Failure retains the
initiating cause and known invocation/preparation wall effort; missing counters
are never filled from later invocations. Every resume archives the prior parent
report and links the previous phase record. Completed reconciliation verifies
all current and prior invocation-stage file bindings without preparation or new
measurement work. Preparation wall includes its durable markers and is separate
from sampler latency. Historical missing setup counters remain unknown.

Legacy `qualify-baselines` and `verify-method` partial journals also retain the
original operation producer commit when Git HEAD advances through result-only
documentation. Their real resume manifest must reverify the original complete
source/config/schema/lock/interpreter/dependency-content/model/state/table/
certificate inventory and original current-admission bytes/build identity.
Each new invocation has its own source commit and UUID. Existing partial
records without that original full byte proof reject precisely; current bytes
are never retroactively certified as the old producer's inputs. No public
`already_verified` bypass is provided.

## Integrated request producer (Task14A source interface)

`sec.decode.decode_compare(protocol: Path, out: Path,
resume_manifest: Path | None = None) -> JsonMap` and
`python -m sec confirm-decode --protocol ... --out ... [--resume-manifest ...]`
execute only `integrated_decode` cells. The shared private collection engine
preserves the component runner's preparing/setup/warmup/whole-block transaction
and source/input checks. Public entry points require their own explicit owner.
`out` must resolve exactly to `runner.collection_roots.decode`; every relative
input/output locator resolves from project cwd. An alternate resume manifest
selects the envelope only; it never changes any child/output destination.

Each integrated contrast freezes a closed `decode_workload` in the common
`runner.contrasts`: `kind=body_interleaved|natural_eos|fixed_work_replay`, positive
`max_new_tokens`, finite original-model-compatible `context_limit`, exact
`prefill_chunk_lengths`, actual original `eos_token_ids`,
`cache_policy=fresh_full_kv`, and `instrumentation=separate_correctness_pass`.
Both schema entry points enforce the same shape. `body_interleaved` makes one
completed prediction after exactly the declared fresh-cache body calls, with
role `complete_body_step` and endpoint
`complete_body_step:body_interleaved`. Multi-token workloads have role
`complete_request` and endpoint `complete_request:<kind>`. A complete body-step
includes its entire declared prompt body work and required final head; it is
not a pre-ready-hidden head endpoint. All methods project only required
prediction positions. Native D0 keeps `native_finite/empirical_only`, receives
the resident original BF16 hidden directly, and is a `native_practical`
comparison. Strict equality claims compare the full strict trajectories.

Token input is a source-backed v2 plan, with the same full adapter token/BOS,
source/partition/text/window validation as component reconstruction. V2 permits
`split=development` only when explicitly validated with
`partition='development'`; the default remains protected. Development loading
checks positive pinned partition entries, actual source text and project split
rules; it reads only WikiText train/validation, GSM8K train questions, or admitted
HumanEval task prompts from its single physical `all` split. It never invokes
the complete protected document census. The actual local tokenizer exposes its
EOS set/model context limit for all-plan preflight; shared admission and every
integrated source/token/workload/warmup plan pass before the first body.
Actual adapter source/tokens/EOS/context are checked again on preparation.
Warmup plans are separately bound development v2 plans with identical body-call
segmentation/shape. Functional compilation warmup is development-only and
nonfreezeable; protected collection requires the unchanged precision rule.

At prediction step k, KV contains prompt length + k positions; generated token
k enters KV only at step k+1. EOS samples remain in the accepted sequence.
Natural generation stops on a sampled EOS, otherwise reports declared length
or original-context censoring. Fixed work retains EOS occurrences and reports
`fixed_work_complete`, or context censoring. Those policies are checked between
completed draws, never as exact-draw precision/bit/time/attempt limits.
The head sample address is the first64 bits of
`canonical_sha256(['decode-step-v1', parent_sample_id, k])`, using the unchanged
component parent mapping and original row domains/seed. Preflight checks the
finite joint address map against direct component head keys, all requested
steps, and integrated warmup keys; actual keys are checked on consumption.
Method/repeat/fixed-session reuse and compilation/trend reuse are deliberate,
not fresh incidence trials. Warmup parent keys remain the shared
`pilot-draw-v1` mapping with tape0. Separate replication may deliberately replay
these keys; independence concerns its session/calendar evidence.

`DecodeMethod` adapts original heads to the existing balanced transaction
interface. The outer `SampleResult.token_id` is only the final accepted token.
`telemetry.trajectory` holds the complete accepted sequence, each logical tape
identity, prediction-phase offsets, EOS/censor reason, literal monotonic
prefill/TTFT/request spans and per-token body/head/decode spans. Strict
normalization checks the entire accepted sequence and separate raw correctness
replay; equality of final scalar tokens never establishes correctness. Request
parent/step records are immutable small JSON references binding actual original
head/body/protocol/prompt/chunk/seed/temperature identities. They omit repeated
dependency inventories. Primary complete wall latency includes their actual
storage/serialization/host and all owned-stream costs. Nested stage spans are
never added to fabricate request totals. Correctness replay hashes original
BF16 hidden bits and canonical valid KV prefixes (class/dtype/shape/offset),
with identical prefill segmentation and one-token calls; it is excluded from
primary latency. MLX GPU and preserving CPU streams and synchronous retained
queues are explicitly completed. Evaluation information never enters heads.

An unfinished request has no token and portable
`resume_state.phase=decode_request_v1`: original parent/step identity, exact
prompt/chunks/accepted history, immutable head binding, nested actual head
`SampleResult`/tape cursor, and pending hidden/live-KV fingerprints. The existing
sample checkpoint validator recursively validates the original step identity
and certificate/guarantee. Resume reconstructs the same calls from a fresh
original cache and verifies the pending fingerprints before continuing the
original head cursor. Replay cost/known prior work/unknown suffix stay explicit.
The outer transaction retains every partial attempt/diagnostic continuation
and replays the original whole block; continuation is never a latency substitute.
Correctness replay itself has its own balanced journal and pending checkpoint,
so an interrupted diagnostic draw follows that same recovery policy. Request
journal inventories bind all original warmup/measured/partial/correctness bytes.

`collection.json` has format `sec-decode-collection-v1`, owner `decode`, study,
lineage, actual producer protocol/source/executable/used-input identities,
exact owned schedule hash, full phase reports, and normalized binding.
`sec.decode.normalize_collection(collection_path, full_protocol)` independently
validates admission/seal/source/producer/locators, raw complete commits,
request/step/parent bytes, source-backed inputs, diagnostics, full trajectories,
roles and exact owned coverage. Unresolved effort cannot join a mean. The
producer returns `awaiting_finalization` / `integrated_collection_complete`,
analysis null, plus `integrated` literal endpoints, observed tails, separate
correctness/memory bindings and resource scopes. Setup resources enumerate all
unique runtimes before KV. Additional snapshots enumerate all retained caches
immediately after measurement and after correctness. Logical KV used size,
retained capacity and process-lifetime allocator/RSS peaks remain separate;
unmeasured physical residency/counters remain unknown.

Replication uses a distinct protocol/study/output lineage with
`runner.decode_lineage=replication` and closed `runner.replication` definitions:
parent study/protocol/analysis and template-session identities, expected parent
collection locators, fresh-day policy and thermal initialization policy. Actual
parent result hashes, dates, stable OS process identity and power/thermal values
(or explicit optional-counter reasons) are observed and bound at runtime.
The same balanced owned schedule executes regardless of effect sign.
`normalize_collection` structurally rejects replication from the primary union.
Only the component runner performs the existing sole gate/full-family analysis
after independently verifying both complete collections. Task14B must execute
all frozen integrated/shift/cache/context/temperature and actual fresh-session
replication work, then reconcile the full union and interpret measured transfer
against observed head fraction/Amdahl. Source-ready development evidence is not
protected collection, final physical calibration, final inference or Task14
completion.16A must explicitly prepare fresh producer inputs/protocol/output/
seal/admission lineage before12B, then execute actual new requests in16B;
original collection verification alone is insufficient. Original paths and
hashes remain unchanged; unknown future output hashes are never invented.

### Replication freeze and runtime session admission

The final `confirmation.locked_protocols` bundle requires `component`, `decode`,
`replication` and source-ready evidence. Freeze emits
`replication_confirmatory.yaml` as a third separately identified protocol, and
the separate seal includes its exact bytes and actual input closure. The
primary two views retain their identical complete analysis/family/schedule.
Replication has dedicated closed `phase=replication` schema, identical in
`schemas/replication.schema.json` and the config schema definition. It contains
only its explicitly selected integrated contrasts, paired/crossed fixed fresh
session schedule, descriptive roles and no phantom component cells, primary
gate or new formal-test family. Its frozen parent study/protocol/analysis hash,
parent collection locators, selected contrast IDs and template session tie its
exact original methods/source/workloads and balanced cell design to the parent.
Bootstrap/reduction conventions and same-domain tape reuse remain explicit.
The selected full template cells are copied into distinct fresh session IDs;
freeze rejects omitted cells, changed source/workload/methods and cross-parent
identity. Actual future dates/readings/result hashes are not policy inputs.

Frozen policy requires a fresh day after verified parent completion and a fresh
process before target preparation. Runtime first revalidates the actual
protected component and integrated parent collections through their independent
normalizers. Their immutable phase invocation records now include actual UTC
start/end and process identity, alongside their durable setup/resource evidence.
The required identity is the successful macOS `proc_pidinfo` `PROC_PIDTBSDINFO`
observation: PID plus integer epoch start seconds and microseconds. The installed
136-byte `proc_bsdinfo` layout, returned byte count, PID and microsecond range
are checked. UTC normalization uses integer arithmetic and preserves all six
microsecond digits; no locale-dependent process text or timestamp tolerance is
used. OS start must precede its observation, which must precede invocation start.
The replication process start must be strictly after the latest verified parent
invocation end, and session observation must fall on a later UTC calendar day.
Invocation start, session observation and invocation end must be ordered. The
same complete PID/start identity is bound through preparing/completed invocation
records and session records; cross-session and parent reuse compare that full
identity, permitting an OS-recycled PID with a genuinely later process start.
Missing parents or missing verified UTC completion/OS start evidence returns
`awaiting_parent`; a day/process that does not yet satisfy policy returns
`awaiting_session`, with no body/sample and no numerical-failure claim. There is
no fixed calendar deadline, wait ceiling or aborted draw. The controller may
resume when independent-session conditions hold. Before replication preparation,
the immutable phase marker binds actual verified parent collection hashes and
observed UTC/PID/OS process-start, thermal and power command results. An unavailable
reading keeps the actual command error/status; it never invents cold hardware.
The declared initialization policy concerns fresh target/process initialization,
not an unmeasured temperature claim. Reconciliation validates the saved observed
session against actual parent evidence rather than using current time or mtime.
Missing, failed or incoherent required process evidence cannot authorize a body;
historical parents without it are not synthetically upgraded. A pre-preparation
wait is its own durable `waiting` stage, retaining the prior invocation chain
and original envelope, without claiming new setup work. Every restart command
uses resolved shell-quoted protocol/output/envelope paths, including both wait
statuses and an explicitly selected envelope.

Both protected collector entries run the same complete non-model integrated
preflight before either owner can prepare any target. Every integrated main and
development warmup plan is checked against its actual original tokenizer,
source/partition bytes, EOS IDs, model context and exact prefill segmentation,
including workloads scheduled after the first component phase. This delegates
to the integrated validator rather than accepting a caller-provided admission
flag or a weaker workload-only check.

`sec.decode.normalize_replication_collection(collection_path, protocol)` verifies
this separate lineage and every owned raw cell/session/trajectory; the primary
normalizer continues to reject it structurally. `replication_analysis` uses the
existing nested document/session aggregation and paired document bootstrap,
reporting ordinary marginal descriptive effects/ratios/intervals conditional on
those recorded sessions. It emits no formal p-value, gate or Holm result and
never enters the parent primary union. A single document has no document-
distribution interval. These interfaces must be present before12B, and16A must
bind the third protocol/input closure and fresh runtime session/parent lineage.
