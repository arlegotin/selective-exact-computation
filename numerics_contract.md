# Numerical contract

Status: exact CPU controls and the Task 5 controlled Metal correctness graphs are implemented and qualified on the recorded M3 Max. Real-checkpoint assets, integrated methods and performance experiments remain open. This document describes arithmetic assumptions and proofs. Historical simulations and measured performance are separate evidence.

## Exact original-head target

Interpret each finite original BF16 checkpoint value, hidden-state scalar, and optional output bias as its exact real value. For row `i`, the CPU oracle computes `z_i = sum_j W_ij*h_j + output_bias_i` by `Fraction` multiplication and accumulation, adding output bias once. Affine sketch biases are distinct and are never added to this original-row target. Signed zero has the same real value as zero. Nonzero subnormals remain nonzero.

`exact_fraction` uses a scalar's exact `as_integer_ratio` interface, or exact integer/Fraction arithmetic. NumPy scalar precision is retained without a binary64 cast, including `longdouble` where that platform provides additional precision. Rational CPU inputs are also retained. This machine's NumPy `longdouble` has binary64 precision; rational fixtures exercise values that do not fit binary64 independently of that platform limitation. Dot products accept equal-length one-dimensional vectors and reject nonfinite or unsupported scalar domains.

Original rows are admitted as raw BF16 `uint16` bits, native BF16, or lossless FP32 expansions of checkpoint BF16. The raw decoder shifts the 16 bits into the high half of IEEE binary32 and reinterprets those bits; all finite BF16 values, including subnormals, are exact in FP32. Native MLX BF16 is viewed as uint16 on an explicitly selected CPU stream, transferred as integer bits, and decoded on the host using integer/Fraction arithmetic. This preserves subnormals independently of the ambient GPU/default stream and performs no BF16-to-FP32 floating conversion. Native BF16 output bias follows the same path. Integer-valued `uint16` arrays passed directly to the generic dot operation remain integers; only the original-row store has the BF16-bit interpretation. Asset provenance and source dtype are preparation responsibilities, and this reference does not independently rehash a whole model on each row query.

`CpuHeadOracle.original_intervals` returns point intervals in NumPy object arrays containing only exact `Fraction` values. The narrow object-array admission in `LogitIntervals` is restricted to CPU endpoint arrays and does not change general `validate_array` or GPU/native array admission. These endpoints have no binary64 range restriction. Callers must handle their CPU representation explicitly rather than implicitly coercing them to a GPU or native float dtype. Original row IDs must be unique and in the asset's declared support. The oracle reads requested original rows only; it does not precompute evaluation logits in preparation.

`CpuHeadOracle.sketch_intervals` raises `SketchDependencyUnavailable`. A packed decoder and certified residual/sketch evaluator belong to subsequent tasks. Silently scanning original rows to stand in for a sketch would hide data-dependent work and invalidate selective-query accounting.

## Real log masses and exact temperature

`RealHeadLogMassOracle` encloses `z_i / tau - shared_shift`, where `tau` is the exact positive finite IEEE binary32 value identified by the caller's integer `temperature_f32_bits`. Zero, negative, nonfinite and invalid bit encodings are rejected. Positive subnormal temperatures are preserved on CPU. `shared_shift` is stored as an exact rational and subtracted after exact rational division. Large common shifts therefore do not cause floating cancellation before refinement.

The hidden vector is captured exactly when this per-state oracle is constructed. Construction, transfers and row evaluation are state-dependent work to include in sampling cost. This API returns log-mass enclosures and never declares a rounded exponential to be an exact real mass. Higher caller-selected precision narrows the directed rational enclosure; exact dyadic values may already be point intervals. No retry, random-bit or refinement precision ceiling is imposed by this implementation.

## Directed MPFR endpoint composition

The versioned arithmetic contract is `cpu-mpfr-directed-rational-v1`, recorded in `MPFR_CONTRACT` and the real log-mass oracle's `numerical_contract`. Contexts explicitly set precision, rounding, MPFR exponent limits `emin=-1073741823, emax=1073741823`, no subnormal emulation, and traps for underflow, overflow, invalid operations and division by zero. Contexts are scoped and restored; ambient precision, rounding and exponent limits cannot alter these bounds. The MPFR exponent range is a backend range, not a sample precision ceiling. A range failure raises `NumericalRangeError`; it never returns an inward zero, infinity disguised as a rational, or a successful strict token.

For an exact rational `q`, construct MPFR from the exact `mpq(q.numerator,q.denominator)` in the endpoint's direction. Do not round numerator and denominator separately. A downward conversion is at most `q`; an upward conversion is at least `q`. `exp` is increasing on the real line, and `log` is increasing on the strictly positive domain. Thus directed input conversion followed by the same directed correctly rounded MPFR operation gives an outward enclosure. `log_interval` rejects a nonpositive lower endpoint explicitly. `rational_interval` uses the same directed conversions without a transcendental operation.

Each saved endpoint is converted using MPFR's exact integer ratio, then stored as a `Fraction`; no intermediate Python float is used. Lower endpoints record downward rounding and upper endpoints record upward rounding in the numerical contract, even if an endpoint happens to be exact. The trusted arithmetic base is Python arbitrary-size integer/Fraction arithmetic plus GMP/MPFR through the locked gmpy2 installation and MPFR's correctly rounded operation contract. Passing fixtures supplements this reasoning; it does not replace it or qualify an unrelated GPU kernel.

Interval intersection takes the maximum lower and minimum upper bounds. Equality is retained. An empty intersection raises `NumericalIntegrityError` and cannot produce a token.

## Independent validation and scope

`tests/fixtures/numeric_cases.json` stores exact rational reference brackets from 110-term Taylor and atanh series, generated without MPFR or binary floating arithmetic. For positive `x <= 1`, the exponential tail after order `N` is bounded above by the next term divided by `1-x/(N+2)`. Negative exponential brackets use reciprocal positive brackets. For logarithms use `t=(x-1)/(x+1)` and `log(x)=2*sum_k t^(2k+1)/(2k+1)`; the absolute remaining tail after `N` terms is at most `2*abs(t)^(2N+1)/((2N+1)*(1-t*t))`. Tests require the complete exact reference brackets to lie inside directed bounds, with zero added tolerance, and check refinement containment. Other cases cover cancellation, signed zero, finite subnormals, single output-bias addition, exact Fraction inputs, huge finite logits, non-dyadic temperatures, large shifts, domain/range failures, and contradictory intersections.

The supplied PDF's Theorem 3.1 assumes independent positive finite mass boxes and ideal randomness, with cost measured in distinct queried coordinates. Its residual race, squeeze and Gumbel source scripts use finite NumPy random values and finite arithmetic. The archived real-head diagnostic uses symmetric group-64 quantization, binary16 scales/residual metadata, FP64 dot products, and explicit empirical numerical padding. It reports analytic expected row counts and modeled traffic, not an optimized sparse GPU latency measurement. It is not the proposed emitted affine Q6/FP32-metadata implementation or a formal floating-point enclosure proof.

The controller's historical sampler reproduction remains `empirical_only`. Task 2 does not claim to implement random tapes, production samplers, packed sketches, residual certificates, Metal arithmetic, same-draw fallback, or the complete `certified_real_head` sampling chain. Original model acquisition and the historical head-diagnostic rerun remain separate required work. No strict token status is issued by these primitive APIs.

The native MLX preserving-boundary regression runs explicitly with hardware access using `PYTHONPATH=. .venv/bin/python tests/test_intervals_cpu.py`. It invokes the CPU reference from default-GPU and explicit GPU-stream contexts with signed BF16 subnormals and the normal/subnormal boundary, checking original dots, exact endpoint arrays, BF16 output bias, real log mass, and nonfinite rejection. It is separate from sandbox-compatible pytest execution; device failure raises rather than silently skipping the check.

## Lazy tapes and certified Gumbel lookup

`philox4x32-10-tape-v1` uses pinned Random123 with counter `(sample_low32,sample_high32,original_row_u32,block_u32)`. Derive the key from the first eight SHA-256 bytes of UTF-8 compact canonical JSON `["sec-philox-key-v1",seed,purpose]`, interpreted big-endian and split into low/high uint32 words. Words retain upstream order; bits are MSB first. Sample IDs must be unique manifest-assigned uint64 values. Matching methods intentionally replay identical keys. Different semantic variates need distinct purposes or row IDs.

For sequential proposal attempt `a`, use purpose equal to compact canonical JSON `["sec-draw-v1","proposal-label",a]` or `["sec-draw-v1","proposal-height",a]`, with a fixed row ID for those streams. The attempt index comes from the construction's proposal sequence, independent of row caching, branches and refinement counts. Height/label refinement resumes that attempt's cursor. Never consume the preceding attempt's bits to allocate the next variate. Per-row Gumbels retain purpose `gumbel` and the original row ID. Other constructions must declare corresponding stable domains before use.

At block overflow, address-v2 keeps sample and row counter words, resets only the block word, and derives a continuation key from `["sec-philox-continuation-v2",seed,purpose,epoch]`; epoch zero retains the original outputs. Prior epochs of the same draw are checked on direct/resumed access. Observed collisions between distinct logical domains fail closed with `AddressExhausted` and serializable unresolved state; `read_bits` adds the untouched consumed count/prefix. The process-local registry detects observed cross-purpose reuse; it does not prove collision-free hashing across all possible seeds/purposes/processes. Finite key derivation and Philox are practical pseudorandomness assumptions, not an infinite IID source. Finite exhaustion raises and never wraps or emits a token.

Side/exponent/mantissa/continuation prefixes define exact rational `v` and `U`; reflected bounds are `[1-v_hi,1-v_lo]`. `gumbel_bounds` composes directed `log(U)`, reverses/negates endpoints, takes the second directed log, then reverses/negates again. Working precision is at least the endpoint denominator bit length plus two, preserving deep reflected endpoints below one even when binary64 equals one. Requested precision is not a stopping ceiling. Completed prefixes refine by reading original-tape bits; there is no exponent rejection/cap.

The primary table contains `2*64*4096=524288` bins with lower/upper FP32 endpoints. Binary64 conversion only proposes a candidate; exact Fraction comparisons after FP32 storage correct outward, including double-rounding cases. CPU tail mass is exactly `2^-64`. Generation checkpoints hash-verified atomic chunks; interrupted verification checkpoints its verified prefix and unresolved failure. Explicit validation commands run a fresh exhaustive pass. Independent validation uses separate exact-input MPFR endpoint composition, `log1p` near one, and precision doubling for ambiguous cases. The uniform-prefix diagnostic retains infinite edge bounds explicitly.

All 524288 primary entries were independently certified at 256 bits. Payload SHA-256 is `e4ef537f6b4ef4572053022e02f81f50074d25adba0a474dde7dfae7c0035c4f`; size is 4194304 bytes. Offline construction/verification costs are excluded from inference timings. This CPU evidence does not qualify Metal words/arithmetic, a complete sampler or inference performance.

## Certified CPU control compositions (Task 4)

`sec/log_domain.py` implements exact rational endpoint addition/subtraction/multiplication, positive rational logarithms, nonpositive exponential enclosures, log sums and positive-gap log differences. Normalize a positive rational as `2^k*s`, `1<=s<2`, before MPFR conversion and enclose `k*log(2)+log(s)` with sign-aware multiplication. A nonpositive exponential endpoint `t<=-p` receives `[0,2^-p]`, justified by `e>2`; the positive upper bound is retained through every sum, never clipped to an exact zero. Increasing p makes that absolute tail uncertainty converge to zero. Ordinary endpoints use directed MPFR. A log sum evaluates monotone endpoint corners after subtracting their exact maximal endpoint, so at least one scaled term equals one. Empty sums alone use the internal `None` zero-mass tag.

For `x.lo>a.hi`, compute `log(exp(x)-exp(a)) = x+log(1-exp(-(x-a)))`. At `0<delta<=1`, factor `1-exp(-delta)=delta*h(delta)` and bound `h` by alternating partial sums of `(-delta)^n/(n+1)!`; adjacent alternating sums converge with a proved sign and decreasing magnitude. For larger delta use the directed exponential tail separated from one. Monotonicity in x and antitonicity in a determines the outer endpoint pair. Independent exact rational Taylor/atanh fixtures test both log-sum and log-difference compositions, including normalization of `2^-4096`; these supplement the directed arithmetic argument.

`sec/mass_controls.py` treats rational fixtures and real heads separately. The rational API requires positive exact `Fraction` bounds and exact queried masses. The production API freezes exact rational log endpoints `a_i=lower[i].lo`, `b_i=upper[i].hi` before drawing. Both full and pruned constructions share that box, and targets remain refinable real log masses. Supplied indices are canonical row IDs `0..n-1` for these full-support APIs; Gumbel APIs separately preserve arbitrary supported original row IDs through `HeadAsset` and per-row tapes. Generic oracle honesty, target identity, containment and convergent outward refinement are preconditions; declarations cannot prove them. `RealHeadLogMassOracle.new_draw` supplies the actual original exact-row cache for production CPU heads. It retains exact log values across interval refinements and serialized resume; fresh calls discard the previous draw cache. Telemetry distinguishes distinct original reads from interval-refinement calls.

S0 samples the original upper-envelope categorical label by canonical inverse CDF in log space. Its attempt-t height is `b_i+log(H_t)`. It resolves the lower-envelope comparison before charging a query; otherwise it accepts/rejects against the cached/refined true log mass. Label/height purposes are fixed by t, independent of numerical precision, cache hits or rejection history. The first accepted proposal has label law `f_i/sum(f)` because its per-attempt acceptance mass is `f_i/U`; positive total acceptance probability establishes almost-sure termination, without a finite attempt bound.

S1 samples the baseline label from the lower envelope and forms `t=log(-log(V_0))-logsumexp(a)`. For row i define `e_i=log(-log(V_i))` and threshold `logaddexp(a_i,e_i-t)`. Candidate inclusion compares `b_i` to this threshold. Actual residual eligibility compares `x_i` to the same threshold, which is strictly above `a_i`: a true zero residual is therefore rejected by a strict inequality, without an undecidable equality test or `log(0)`. Only positively certified residual contenders use `e_i-logdiffexp(x_i,a_i)`. The baseline event remains live, and the candidate-set-subset-of-baseline-label shortcut needs no original query. A known nonzero residual still competes. The combined baseline/residual label-i rate is `l_i+(f_i-l_i)=f_i`, and excluded clocks cannot precede the baseline.

`sec/mass_tapes.py` validates stable semantic domains and serializes actual cursor keys/consumed prefixes. It uses Task 3's side/exponent/mantissa geometry, including reflected exact rational endpoints, not a conventional reinterpretation of raw prefix bytes as binary uniforms. Arithmetic and random-prefix precision grow together on ambiguous comparisons. `sec/samplers_cpu.py` supplies dense, one-batch shortlist and upper-score-first adaptive Gumbel controls. Every score exclusion is strict (`upper<max_lower`); equality remains live. Unknown original logits are cached exactly within the draw. Every live Gumbel is fairly refined, and no unresolved comparison is replaced by a lowest-ID tie rule. Gumbel resource checkpoints preserve live rows, original values, noise bounds, frozen sketch bounds, temperature and target binding; mass checkpoints preserve the original indexed draws, target/box binding and cached rows. Address or allocation failure returns `unresolved` with no token. Generic zero-probability real equalities can remain unfinished.

`sec/diagnose_bounds.py` propagates scalar log-input uncertainty through stable prefix/suffix exclusions. It evaluates `Q`, `LB`, `Q_G` and `alpha` with exact interval endpoints. Keyword-only `zero_width_rows=()` carries external scalar equality provenance for nonpoint intervals; only exact point equality is inferred automatically. The identity list validates IDs, duplicates and enclosure overlap. Coincident rounded intervals do not imply a known scalar. This diagnostic interpretation is deliberately distinct from the production frozen outer box. Runtime interval fields are serialized as rational endpoint strings by the artifact writer.

`sec/math_checks.py` supplies independent rational full experiments using direct rational masses/ordinary clock times, real full controls with pruning disabled, exact corner-maximizer checks and exact-logit enclosure detectors. `sec/verify_math.py` publishes counts, assumptions, counterexamples, diagnostics and supplementary finite-Philox simulations in separate hashed artifacts. Provenance binds actual source bytes (including dirty/untracked executable files), dependency lock/installed RECORD hashes, Python/GMP/MPFR versions, RNG mapping and CPU contract. It rejects source changes during a run. Full/pruned real controls share arithmetic; they are not independent evidence for that arithmetic. Ideal independent random bits and the finite Philox implementation remain distinct assumptions, and no finite simulation proves the exact probability law or infinite independence. These mathematical controls do not qualify the deferred packed sketch, Metal arithmetic or inference performance.

## Resource interruption progress contract (Task 4 review repair)

`sec.progress.CompletedWork` is the common in-process producer/consumer contract for resource errors. Producers call `preserve_completed_work(error, cursor=..., exact_rows=...)` and re-raise the **same initiating exception**, preserving its type, identity and traceback. `completed_work(error)` exposes exact original-row results and completed `TapeCursor` objects keyed by full tape identity. Nested handlers merge monotonically: an older local cursor cannot replace a deeper handler's longer prefix, and an outer batch cannot discard or replace already published exact rows. Producers promise that evidence in one propagation chain concerns the same target/draw and that prefixes and row values are consistent. Consumers still validate row membership and envelope containment before using partial values.

A completed random unit is a successfully returned `read_bits` cursor. `gumbel_interval` preserves its latest such cursor if any later header read, uniform decoding or interval arithmetic raises `MemoryError` or `AddressExhausted`. Address errors can already contain a deeper cursor; merging preserves it. Both Gumbel and mass-draw consumers use the same carrier, rather than handling only address-specific JSON. A returned mass cursor is also retained if the subsequent serialization step fails. Exception identity is retained through producer/caller propagation; an unresolved sample records its initiating type and message.

A completed original-row query is an exact dot plus original output bias published by the CPU batch. `CpuHeadOracle.exact_dyadic_rows` retains earlier results if any later bias read, row fetch/decoding or exact dot fails. Gumbel sampling keeps its one-batch call, validates/caches the completed subset on interruption, and resumes by requesting only missing rows. `original_row_reads` and `distinct_original_rows` count completed logical exact queries, **not** physical partial loads or attempts that failed before producing an exact value. An incomplete row may need another attempt; it cannot be represented by an approximate value or charged as a successfully completed query.

To avoid silently discarding incomplete computational effort, `elapsed_seconds` accumulates sampler-engine wall-clock execution across interrupted calls and resume, including the failing call's effort. It excludes externally imposed waiting between calls and is reset for a fresh completed-draw repetition. This field is recovery accounting, not a qualified host-boundary benchmark or a physical row-traffic estimate. Error evidence and unfinished status accompany incomplete work. Later Task 10 can consume the same completed-work carrier and serialized draw caches; later timing work still owns the complete benchmark boundary.

These guarantees apply to caught in-process resource errors with sufficient recovery memory to retain/serialize evidence. They do not claim durability after process termination or an inability to allocate the checkpoint itself. No successful token or approximate replacement is generated by these failure paths. Tests inject failures after partial headers and continuation, inside uniform/Gumbel arithmetic, after a successful interval during cursor serialization, and during later row fetches/dots of the actual CPU batch; direct producer tests verify original exception identity and nested monotonic merging.

## Task 5: controlled Metal graph and original-logit enclosure

The admitted route is a **precompiled MSL 3.2 library actually executed on the local Apple M3 Max**, not MLX's macOS 26 runtime MSL 4.0 JIT. `sec/metal_backend.py` preserves a concatenation of all production `.metal` sources, compiles it to textual AIR using `-std=metal3.2 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off`, compiles that exact preserved textual AIR to binary AIR, and links that binary into the dispatched metallib. The synchronous Objective-C++ transport loads this library and waits for command completion before copying results. It neither invokes native QMM nor assumes an undocumented MLX reduction. Actual commands, linked artifacts, build hashes and audited IR live under ignored `.cache/metal/` and `artifacts/qualification/compiler/`. No compiler payload enters Git.

Apple's [MSL specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf), §§1.6.3, 8.1–8.5 and Table 8.1, supplies the normative correctly rounded FP32 add, subtract, multiply, FMA and precise sqrt contract. The retrieved document is MSL 4.1, dated 2026-06-04, SHA-256 `41538b30d2f1140a5b2a0c84ce0a9f7b67bf0c707e224cfea0bfe5a44aa26cf5`; this is a specification reference, **not** the selected compiler language version. The implementation explicitly uses `metal::fma`, `metal::precise::sqrt` and `FP_CONTRACT OFF`. Source/IR inspection checks retained FMA/sqrt intrinsics, integer normal/saturation tests, sticky status ORs, fixed lane loops, lack of unsafe FP instruction flags, fast-math-disable and denorm-disable metadata, and absence of FP64. Device tests supplement these guarantees; finite testing alone is not an arithmetic proof or a universal compiler conformance proof.

### Basic operation and endpoint lemma

Let `u=2^-23`, `eta=2^-126`, `F=(2-2^-23)*2^127`. For finite normal-or-zero operands, correctly rounded RNE or RTZ followed by explicit output FTZ has `fl(x)=x*(1+theta)+e`, `|theta|<=u`, `|e|<=eta`, provided the exact result does not overflow. The rounding mode may vary between operations. Nonzero input subnormals are excluded before conversion: input FTZ can amplify a lost operand through multiplication, which a result-only `eta` allowance cannot cover.

`outward` classifies the raw result's integer bits. A subnormal-or-zero result receives `[-eta,+eta]`. Otherwise integer predecessor/successor enclose the exact result for either rounding mode. An endpoint falling into the subnormal range is widened by sign and side: positive lower to zero, positive upper to eta, negative lower to -eta, negative upper to zero. Thus the boundary at ±eta is also sound. Positive upper-bound primitives use the upper endpoint after **each** add/multiply/FMA/sqrt. Exact algebraic zero branches apply only to nonnegative sums/products with established zero operands. No final epsilon or single final nextafter covers a compound expression.

Every center decode, dot FMA and reduction add sets sticky status bit 1 on `abs_bits>=0x7f7fffff`; every bound operation sets bit 2 on the same condition. This deliberately rejects even exact F, and detects RTZ saturation before later cancellation. NaN/infinity also set status. Later zero branches cannot clear it. The host discards every row with any status and raises `PreservingFallback` carrying row IDs/status words; it never interprets a saturated finite value as an upper bound or returns an approximate token.

### Packing, coefficients, graph and two independent bounds

`decode_codes` uses exact little-endian integer bit extraction for **separately tested Q4/Q6/Q8** native MLX affine layouts. Q6 crosses bytes and uint32 boundaries; negative strides and noncontiguous inputs are materialized preserving their logical order. Quantizer output is tested directly, independently of rounded dequantization. Exact affine coefficients are `c_j=s_g*q_j+b_g`; rounded coefficients are `w_j=fl(fma(s_g,float(q_j),b_g))`. Residuals refer to c, never w. Code-to-FP32 conversion is exact for all admitted widths. Negative scales and constant groups are admitted. Terms with `j>=d` execute audited zero FMAs, so arbitrary padded codes cannot alter the original target.

There are exactly 32 **logical** lane accumulators in one physical GPU thread per row. Lane t executes `j=t,t+32,...<d_padded`; then explicit pair additions have strides 16,8,4,2,1. Each padded term still executes a center FMA. The center graph therefore has `Ndot=d_padded+31` dot/add nodes and each coefficient traverses at most `K=ceil(d_padded/32)+5+1` rounding nodes including decode. For 576, these are 607 and 24. These counts concern center-error propagation, not total executed bound operations. Original losslessly expanded BF16 uses no rounded decode but conservatively retains the same K. Zero initial accumulators and integer indexing are exact. The host checks `K*u<1` and `Ndot<2^24`, making count conversion exact.

The operation-wise variant first encloses each exact affine coefficient with the two-sided FMA wrapper. A point multiplier h selects coefficient endpoints according to its sign; each lane applies outward endpoint FMAs and the tree outward endpoint additions. Inclusion follows inductively over exactly this graph. Original BF16 coefficients start as point intervals only after source-preserving validation. The parallel center evaluation has its own sticky guards even in this variant.

For an independently derived scalar radius, `M_g=up((2^bits-1)*abs(s_g)+abs(b_g))` bounds the absolute exact coefficient even for negative s or negative endpoints. Fine evaluation uses the maximum absolute original coefficient per group. Compute `H1_g>=sum|h_j|`, `H1>=sum_g H1_g` and `A>=sum_g M_g*H1_g` with upward operations throughout. Expand the center graph as a polynomial in contributions, relative factors and additive errors. Each contribution factor contains at most K terms `(1+theta)`, so its deviation from one is at most `(1+u)^K-1 <= K*u/(1-K*u)`; later additive-error amplification is at most `1/(1-K*u)`. Decode additive errors contribute at most `eta*H1`; dot/tree additive errors contribute at most `eta*Ndot`. Therefore

`|center-sum c_j*h_j| <= [K*u*A + eta*(H1+Ndot)]/(1-K*u)`.

The host derives stored FP32 `alpha>=K*u/(1-K*u)` and `beta>=1/(1-K*u)` by exact Fraction comparisons after conversion. The device evaluates `up(alpha*A + beta*up(eta*up(H1+Ndot)))`, widening every operation. The exact test emulator independently derives these constants using integer RTZ plus an upward correction. Cancellation cannot invalidate this bound because A uses absolute contributions before cancellation. This proof does not rely on measured error, a fitted epsilon, or an assumed RNE-only device.

For comparison, a per-operation radius recurrence would use `D_j=u*M_j+eta` and `E_new>=E+D_j*|h_j|+u*(|w_j|*|h_j|+|a|)+eta`, with tree error `Ea+Eb+u*(|a|+|b|)+eta`. The implemented scalar graph above is proved separately; it does not silently use that recurrence or claim its cost.

### Norm, residual, bias and score chain

For each group, upward `fma(abs(h),abs(h),squares)` gives `S>=sum h_j^2`. Explicit precise sqrt plus the upper wrapper yields `H>=sqrt(S)>=||h_g||2`; exact all-zero groups retain H=0. Underflowed nonzero squares are bounded by eta. Huge squares may overflow even when a scaled norm would fit; sticky status requests preserving CPU evaluation rather than silently substituting a different norm. A future scaled norm is a new qualified graph.

An asset must independently certify every stored `rho_g>=0` and `rho_g^2>=sum_j(W_j-c_j)^2`, binding original BF16 bytes, emitted pack, exact affine metadata and padding. Cauchy–Schwarz gives `|original_dot-sketch_dot|<=sum_g rho_g*H_g`. This sum, its products and its addition to the arithmetic interval are outward. The synthetic qualification fixtures establish every-group squared inequalities by exact Fractions after FP32 storage. Real-checkpoint asset certification remains Task 7; a nonempty certificate string alone is not a proof.

Both public `sketch_dot_intervals` and `original_dot_intervals` target the **original real logit**. Coarse intervals include the residual norm contribution. The original output bias is added outward exactly once, after unbiased arithmetic/radius construction. `_dot_intervals` is the unqualified internal evaluator; it is not an admitted public certificate without the frozen record. Score arithmetic then encloses `z+tau*G` with a sign-correct endpoint FMA, using positive normal FP32 tau and already certified G bounds. CPU Gumbel table certification and device Philox identity remain distinct obligations. Strict score comparison retains equality; these primitives do not themselves choose tokens.

### Source preservation, admission and operational limits

Native arrays are inspected in their source dtype before any floating conversion. Native BF16 uses the previously reviewed CPU uint16 transfer/exact Fraction decoding. Nonzero subnormal hidden values, original weights, scales, affine biases, residual bounds, output bias, noise endpoints or temperature request CPU evaluation. Float64/object and unsupported native sources are not silently rounded into the FP32 proof. Fine rows must be BF16 bits or a lossless FP32 expansion. Coarse evaluation does not access original storage: caller-owned same-tape fallback explicitly invokes the preserving CPU oracle and charges original reads. Tests protect this with an original-store read trap and a full CPU token replay from retained cursors.

Qualification records bind the actual build/artifact hashes, compiler/source IDs, OS/SDK/architecture, installed package RECORD identities, dependency lock, device identity, emulator/fixture hashes and admitted variant. Public admission checks current source, compiled artifacts, dependencies and device. Requalification invalidates current records before checking and publishes success only after all actual-device and exact-oracle checks; failure leaves explicit failed state. A missing/unavailable device cannot be a skipped success. Changed arithmetic/compiler/topology requires new evidence and ID.

`sec/pack.py` owns storage decoding; `sec/metal_backend.py` owns controlled building/dispatch; `sec/numerics_contract.py` owns mathematical constants, pre-conversion validation and public admission; `sec/qualification_cases.py` owns independently certified synthetic assets; `sec/backend_qualification.py` owns evidence publication; `tests/fp32_emulator.py` is test-only exact RNE/RTZ/FTZ arithmetic. The first runtime is intentionally a correctness transport: each call includes process creation, allocations, host/device copies and synchronization. It allocates/copies only requested original rows in fine evaluation, and no second original head in coarse evaluation. Host wall time and GPU command time are separate evidence. This is not a latency-competitive steady-state implementation, no speedup is claimed, and persistent/in-process method integration plus efficiently qualified variants remain required before protected performance experiments.

Frozen Task 5 IDs on macOS 26.7.1 / SDK 15.5 / Apple metal 32023.620 / M3 Max (30 GPU cores, 36 GiB): operation-wise `metal-217d7229938585a9539da5db6be2d7c083d88fe92a694da9561a11dad71ee485`; scalar-radius `metal-77f31c5007d25c74cff74dca4af598e3a1a499660d76421397ceb006faf4b4f7`. The backend config selects scalar-radius. This selection is a correctness admission, not a measured speed choice. The first CLI gate recorded 387072 exhaustive decoded code checks plus 3328 native emitted codes, 188 CPU/Metal words, 256 regular and 192 adversarial emulator enclosures, 64 exact device/graph matches, 64 coarse and 64 fine original-logit enclosures, 256 score enclosures, 11 preserving fallbacks and 2 actual center-overflow rejections. Fresh run costs and full test results are retained in the task report; no device test was skipped.


Task6 dependency-lock refresh: the added pinned PyArrow reader changes the full lock identity without changing numerical packages or source. Actual M3 requalification passed under clean implementation `e962a93`, with current operation-wise `metal-43be3c5a7951f8df4557094c6a843f73468dad423b00d0aef455212a28a2e8ac` and scalar-radius `metal-f578b5c46517ebf3c3675db397569a266a7a5611d67cf9f6b6b0a83b4b4e25cf`. The backend config now selects the refreshed scalar-radius ID; the Task5 IDs above remain historical. All previous check counts passed again; the numerical proof, graph and compiler controls are unchanged.

## Task 7: serialized every-group residual certificates

`sec.certificates` checks the exact affine interpretation of saved native MLX
Q4/Q6/Q8 words, for groups 32 and 64. Quantizer input is the exact FP32
expansion of original BF16 words; emitted FP32 scales and affine biases are
stored literally. Original zero padding participates in every residual group,
including terms masked by the online graph. The integer decoder requires the
exact tight row word count and zero unused high bits.

For each group, let `t=s*q`. Finite FP32 times q≤255 has at most 32 significand
bits, so t is exact in FP64. With separate IEEE binary64 operations and
correct nextafter, `dn(dn(W-t)-b)` and `up(up(W-t)-b)` enclose each real
residual. Upward square of the larger endpoint magnitude, followed by upward
pairwise tree additions at **every** level, bounds the real squared residual
sum by U. FP32 rho squared is exact in FP64 (at most 48 significant bits).
Thus `rho²≥U` proves the stored inequality. Nonzero exact residuals lie on the
2^-149 lattice, their squares exceed binary64 underflow, and the largest
sum for these formats is below 2^280. Artificial neighbors of exact zero may
be subnormal; their upward product is still an upper bound.

Knuth TwoSum on t+b supplies an exact-zero witness only when its correction
is zero and its rounded sum equals W. Rounded subtraction equality alone is
insufficient. Inconclusive comparisons and failed host arithmetic
qualification use exact integers: map FP32 x to Z(x)·2^-149 and test
`rho² >= sum(Z(W)-Z(s)*q-Z(b))² * 2^-298`. Public `certify_group` is the
general exact Fraction reference. FP64 sqrt is a proposal; saved FP32 values
are raised to cover the directed upper tree and independently checked again
after serialization. There is no empirical epsilon in new certificates.

If a finite FP32 norm cannot cover a group, the tile stores an explicit
`cpu_norm_f64` representation. Such FP64 norms have their squared values
rounded **downward** for sufficient interval tests and exact rational square
comparisons for fallback. Their denominators are not assumed to lie on the
FP32 lattice. Every Metal admission rejects this tag. No infinity, clipped
maximum, or false finite GPU placeholder represents a wider norm. Nonfinite
emitted affine metadata has no real interpretation and is rejected.

Tile publication fsyncs a hashed NPZ, reloads it, verifies all groups, then
atomically commits its immutable half-open row range. Orphan payloads do not
count as progress. Resume validates identities, hashes, layouts and every
committed inequality, rejects duplicate/overlapping ranges, and computes
missing tiles. Complete manifests cover precisely V·d_padded/G groups.
Independent verification re-reads saved words/metadata and original BF16
checkpoint tiles. The certificate ID binds source/quantizer/dependency/host
identity, vocabulary/support, tensor and checkpoint hashes, explicit absence
of original output bias, padding, config, representations, and tile hashes.
Payloads are immutable bytes-backed arrays at load; original BF16 storage is
a read-only checkpoint mapping. Serialized payloads remain outside Git.

`CpuHeadOracle.prepare_sketch` verifies once at the explicit preparation
boundary, then freezes packed snapshots. Sketch evaluation never scans
original rows. Its separate directed FP64 coefficient/product/tree operations
and residual Cauchy contribution enclose original logits; source values beyond
the fast domain retain rational coefficients and directed MPFR norm bounds.
Original output bias is added once. Certified zero-rho rows may still have
nonzero arithmetic width; packed-only exact refinement supplies their true
dyadic logits. Gumbel and real-log-mass caches tag packed evidence separately,
retain it across interrupted draws, and exclude it from original-row query
counts. Dense-original controls continue to charge original queries.

Development diagnostics are separate from certificates: empirical FP64
centers/Cauchy widths and stable log prefix/suffix exclusion sums estimate
ideal Q, LB, Q_G and alpha. Exceptional FP64 arithmetic uses directed MPFR;
unrepresentable MPFR ranges remain explicit failures, never clipped values.
Observed contenders use one documented finite NumPy Philox draw per selected
state, shared across formats; they are distinct from ideal expected queries
and strict sampler outcomes. Actual qualified production boxes characterize
the synchronous correctness transport on a preselected subset; their process,
copy and device times are not retained-runtime speed evidence.

The historical runner reuses archived official hidden states byte-for-byte,
recomputes the supplied symmetric binary16-metadata study, and compares its
empirical outputs with declared FP64 comparison tolerances. Those tolerances
never apply to new affine certificates. It does not rerun or independently
validate the body. New development consumers verify immutable payload and
model/tokenizer/body/precision/BOS/position provenance while preserving the
historical producer source ID. Producer-resume source binding remains strict.

Final Task7 actual qualification (executable source `2886856`) admits all six Q4/Q6/Q8 × G32/G64 layouts. Operation-wise ID: `metal-a19ca37bde140545b47a7a75d9adc81bf730250b53b15f65a68a9f54f36dbaae`; scalar-radius ID: `metal-806fe5eb8c7e7f7d08c95305f8673151e7d39c9924c9ac3c51a533237c541a38`. The source-bound gate passed 448 regular and 192 adversarial emulator enclosures, 112 device/graph matches, 112 coarse and 112 fine original-logit enclosures, 448 score enclosures, 387072 exhaustive decoded codes and 15616 native emitted codes. Prior Task5/6 and Task7-v1 IDs remain historical.

The actual real-asset grid passed all 25,860,096 saved groups across 4,716 tiles (1,103,364,096 coefficients per full pass); independent verification reads every original checkpoint tile again. All real groups used the directed proof; exact-fallback, zero-witness and wider-CPU cases are covered by separate fixtures. Required source-bound artifacts are `artifacts/sketches/task7-v1/summary.json`, `artifacts/source_reproduction/reproduction.json`, and `artifacts/diagnostics/task7-v2/summary.json`. Historical reproduction matched eight configurations on29 archived states within9.1e-13 absolute error. Development retains all12 assets,128 ideal states/model/format and4 preselected production states/model/format. This is an initial diagnostic, not a primary-format decision or complete performance study.

Factory handoff: call `CpuHeadOracle(asset, prepare_sketch=True)` or `prepare_sketch()` once at the state-independent preparation boundary. Default construction remains original-only. Task8 must reuse immutable prepared packed/certificate context across hidden states, with separate timed per-hidden/log-mass/draw caches; calling every-group preparation for each new hidden state would misaccount setup. The same explicit option on `RealHeadLogMassOracle` supports the reference path, not a retained factory by itself.

## Task 8: retained SIMD original-head runtime

The separate `sec/runtime_build.py` route preserves textual AIR, binary AIR,
metallib, Objective-C++ source and dylib. It uses the same offline MSL 3.2 safe,
precise, explicit-FMA flags. Its admission is independent of the historical
Task 5 transport. `sec/metal/dense_fused.metal` assigns one physical SIMD group
of 32 lanes to each original row. Each lane executes precisely the same
`j=t+32*k` FMAs and padded zero FMAs. Explicit shuffle-down communication and
adds at strides 16,8,4,2,1 reproduce the scalar reference's center tree. An
integer SIMD OR combines sticky status from every lane. Threadgroups hold
1,2,4 or8 rows; all four mappings require device qualification.

BF16 ushort storage expands by integer shift and bitcast, without floating
rounding or a second full FP32 head. Preparation validates original sources in
bounded tiles and computes exact group maxima M. A separate per-sample kernel
computes each upward H1 group norm once, in the previously proved sequential
order. Lane zero uses these shared values for the same A, H1, alpha, beta,
radius and outward bias chain. Relocating identical norm subexpressions and
precomputing an exact maximum changes no bound. Unused original-path squared
norm computations are omitted; they are not a premise of the scalar-radius
lemma. The existing exact emulator tests the remaining mathematical graph;
actual device endpoints are compared bit-for-bit with its normal-domain output.
K and Ndot retain their previous formulas. There is no empirical epsilon.

The device derives Philox block zero from the host-validated original mapping,
including the full uint64 sample ID and arbitrary-width seed-derived key.
MSB-first side, unary exponent and12 mantissa bits select the complete verified
4MiB dyadic table. Exponent64 requests preserving CPU continuation. Positive
normal FP32 temperature multiplies the noise interval through the existing
outward FMA wrapper. D1 materializes dots then scores; D2 fuses dots, noise and
local filtering. Both use the same normals, table and score graph. Every row
with upper>=local maximum lower is retained. A second exact max/filter pass
retains all rows with upper>=global maximum lower. V-capacity scratch gives
K=V a defined allocation and no truncation. A singleton is certified only after
all arithmetic status words are clear. Otherwise CPU refinement uses original
row/tape identities and persistent interval exclusions; equality never becomes
a finite tie rule.

The runtime owns one Metal queue and waits for completion before returning any
host output. Separate command encoders use tracked shared buffers in one
command buffer. The ordinary sample transfers h and a small key/parameter
record, then reads count/token/status; no MPFR operation evaluates ordinary
all-row dots. CPU continuation and source-domain fallback are timed. The
runtime replica is physically distinct from MLX's original tied embedding.
M, LUT, candidate scratch, CPU packed snapshots and actual Metal allocatedSize
are separate resource entries. No MLX zero-copy or integrated-decode speed
claim follows from this transport. Runtime admission binds explicit new source
files, build artifacts, environment, device, table and every admitted mapping;
old backend IDs do not admit it.

Task8 self-review refinement: dense preparation freezes original BF16 and
original bias in the runtime's existing Metal buffers. Its CPU oracle borrows
readonly views of those same bytes. Standard `CpuHeadOracle` explicitly binds
the prepared snapshot; custom refiners must provide an explicit snapshot
adapter rather than silently reading a different original store. CPU coarse/
fine controls require immutable original/bias storage (bytes-backed arrays or
read-only checkpoint mappings) so their prepared packed context and later
original queries cannot drift apart through caller mutation.

The production CPU controls now build directed normalized exponential prefixes
once per draw and precision. For fixed real log-envelope values l_i, choose an
exact common shift s>=max l_i and enclose y_i=exp(l_i-s). Directed exponential
intervals (including strictly positive upper tail bounds outside MPFR range)
are summed with exact rational endpoint additions to enclose each prefix and
the total S. The original uniform tape encloses U; interval multiplication
encloses U*S. A label is returned only if its previous-prefix upper bound is
strictly below the cut lower bound and the cut upper is strictly below its
prefix lower. This is the same inverse-CDF construction; the shift cancels,
equality stays unresolved, and no rounded exponential is treated as an exact
mass. Higher precision rebuilds all necessary directed intervals without a
ceiling. The same normalized total supplies log(sum exp(l_i)) for residual
race thresholds. Cache lifetime is one draw/continuation invocation, so fresh
states and draws always pay setup. This removes two inherited quadratic
recomputations without changing the underlying label/height/clock tapes.

Admission uses the canonical qualification identity as the authority, verifies
all duplicated manifest fields agree with it, and compares actual cached
artifact hashes with the identity's bound artifacts before native loading.
Cached builds must match the currently computed source/compiler identity,
complete mandatory artifact set and successful AIR audit fields. A self-
consistent altered cache manifest or stale top-level qualification header does
not silently admit a different metallib or driver. The saved checks digest and
actual environment/device/table/layout remain part of the same binding.

## Task 9: retained selective scan, masked refinement, and continuation

`selective.metal` extends the same retained runtime, original BF16 owner, queue,
LUT, Philox address mapping and SIMD reduction tree. This is a new build and
source-bound admission; Task 8's source IDs do not admit the new graph. The
admission includes packed device/emulator endpoint comparisons and sparse-mask
checks for every admitted 1/2/4/8-row threadgroup mapping, in addition to the
existing four-mode exact emulator, adversarial saturation and dense checks.
The formats admitted by these graph tests are Q4/Q6/Q8 and G32/G64, using the
existing native affine bitstream and separately verified residual manifests.
Q6G64 remains an initial development format, not a selected primary format.

For each hidden state a shared kernel evaluates the upward group H1 sum and
H2 bound once. Its sequential `upadd(abs(h))`, `upfma(abs(h),abs(h),squares)`
and precise square root followed by outward widening preserve the Task 5
operation schedule. Relocating these identical subexpressions from each row
into shared immutable-per-dispatch storage does not change the inequalities.
The packed row kernel evaluates the same affine FMA and `j=lane+32*k` dot FMAs,
including padded zero FMAs, then explicit shuffle/add strides16,8,4,2,1.
Lane zero evaluates M, A, H1, the same alpha/beta radius, upward residual
sum rho*H2, and original output bias exactly once. Thus its logit interval
contains the ORIGINAL real logit, not merely the decoded sketch logit.
Nonfinite, saturation, subnormal source and unsupported source precision
never acquire a point certificate through conversion or clipping.

Each packed score is original-logit interval plus exact positive canonical
FP32 temperature times the LUT enclosure of its original-row Gumbel. Local
and global max-lower filters use upper>=lower and retain equality. Singleton
selection therefore proves that its lower bound strictly exceeds every
other upper bound. Empty sets are integrity failures. A singleton after the
packed scan reads no original rows. No new seed, purpose, row permutation
or finite random draw is introduced by fallback.

Refinement dispatches a full-V grid and uses a V-sized live mask. A uniform
per-SIMD predicate precedes `dense_dot` and its first original BF16 load.
Inactive rows and padded rows contribute negative-infinity sentinels but
still participate in every threadgroup barrier. The predicate also excludes
certified zero-rho rows: any remaining arithmetic uncertainty in those rows
is refined from their packed coefficients on the CPU. The new original-logit
interval intersects the prior valid packed interval; the score likewise
intersects its prior interval. A reversed intersection fails closed. Local
and global filtering can only remove previously live rows. O(V) logits,
scores, masks, load counts and tile scratch are allocated at preparation;
no K*d original-row gather is allocated, including K=V.

When native arithmetic cannot finish, the CPU continues with the last valid
live set and logit bounds over the same owned original BF16 and bias buffers.
It recreates the same addressable mathematical Gumbel from the original key;
this is deterministic prefix replay, not a redraw. Subsequent CPU noise
bounds intersect prior CPU bounds and precision grows without a fixed cap.
Cached exact and packed rows live only within this draw and its existing JSON
checkpoint. Once a logit is known, further noise refinement does not reread
it. Global exclusions are never reinstated. A failed native refinement uses
the saved valid coarse state rather than failed intervals. Invalid inputs,
row identities, empty intersections or native execution errors produce no
token and carry a JSON-compatible failure bundle.

Physical original reads count every completed bounded GPU row and exact CPU
row, while distinct IDs are their union. CPU continuation adds its cumulative
exact-row count to the outer GPU count and preserves the runtime/target
binding. The outer elapsed clock includes checks, host transfer, norm/RNG
work, every dispatch and synchronization, CPU work and per-draw setup. Resume
adds only active continuation time and excludes time between invocations.
Table/sketch verification, immutable packed snapshots, native model load,
owned BF16 and packed replicas, metadata and scratch are preparation costs
and allocations reported separately. The original tied native head remains
resident during the development comparison; it is not called zero-copy.

The pure and dispatched factories are distinct method IDs. Learned/prescreen
dispatch remains disabled until Task 12 fit/freeze. Forced CPU, pre-scan dense
and post-scan dense crossover settings require explicit test mode and are
reported separately from ordinary selective observations. The verification
command consumes immutable historical development states with their original
producer identity, runs current-source admission and same-tape D1/D2 checks,
and records complete both-model measurements and a profiled valid draw.
Protected outcomes remain sealed. These checks do not establish a selective
speedup, select a primary format, or complete the later full study.

Actual Task 9 development verification completed on source `8cef06a` with
runtime admission
`retained-b41f4b96dac0976c8bde433c9eda7a928c2e28b6d033503e3e51bdddca0d722d`
and build
`9576c23c7413209fb8bdc47687f407465afd95d3e0768843521a75461768a6fb`.
The current manifest is
`artifacts/selective/task9-v1/runtime-qualification.json`; the checked-in
aggregate and full artifact hashes are in
`assets/manifests/selective_verification.json`. This admission covers the
new packed and masked graph. The old default baseline manifest remains
historical and correctly fails source matching for the new runtime.

The command completed 128 measured strict draws across both models and all
four strict method IDs, 48 exact post-timing logit enclosure checks, and
43 forced/adversarial tests, with zero token/enclosure failures. Eight fixed
immutable development states per model were replayed twice, retaining state
producer `2671359`; protected outcomes were not opened. Pure selective mean
complete cost was 2.634 ms for Smol and 6.191 ms for Qwen, versus D1
0.706 ms/2.539 ms and the resident-input native comparator 0.610 ms/1.570 ms.
Selective averaged 26.125/15 original rows, but was slower here. These are
fixed-order development observations, not a selected-format or speedup claim.

### Task 9 review repair: proof target and executed dense work

Reusable packed residual context now carries a canonical target fingerprint
captured before its every-group verification and checked again when the
context is sealed. It includes exact original BF16 values (raw BF16 and
lossless FP32 expansion normalize identically), original bias values, support,
dimensions, certificate and target hashes. Custom proof producers must
explicitly seal their verified context; an older `_packed_asset` without this
binding is rejected rather than assigned a new fingerprint after the fact.
The selective factory validates the current source at preparation, and both
the native and static CPU routes also validate the newly owned snapshot.
A closed-cache rebuild cannot attach an old proof to changed original bytes.
A failed post-copy validation closes the newly allocated native owner.
All fingerprinting and every-group verification are preparation work; neither
is repeated in packed scans, refinement or sampling of a new hidden state.
The bound CPU oracle retains the same proof target and owned buffers.

Forced dense execution derives GPU row identities from the completed dense
execution. An executed full scan supplies all V original row IDs; a domain
rejection before dispatch supplies none. The selective wrapper combines that
real GPU evidence with cumulative CPU exact-row IDs and retains it through
JSON continuation. Repeated interruptions therefore cannot invent distinct
GPU reads or produce negative repeated-read counts. This changes ownership
admission and exceptional accounting, not a Metal numerical graph or an
ordinary selective sampling operation. The source-8cef06a development records
remain unchanged evidence for their immutable saved targets; they do not
cover the rejected stale-proof case and are not retagged as fixed-source runs.

The fixed-source admission is
`retained-114eac98e958473b4c764f67f0c705d4862c354edde7e5e6509b20a3a01dbd0b`,
produced on tested commit `cf0945b`. Use
`artifacts/selective/task9-fix1/runtime-qualification.json` for the repaired
source; `assets/manifests/selective_verification_fix1.json` records its complete
source/artifact hashes. All build artifacts remain identical to build
`9576c23c7413209fb8bdc47687f407465afd95d3e0768843521a75461768a6fb`.
Fresh actual admission and 70 construction-matched fixture/forced-domain draws
passed; the full suite passed 333 tests with 2 existing opt-in skips. The v1
both-model study/admission/aggregate hashes are unchanged. Current admission
supersedes the v1 source gate without relabeling its historical observations.

Task 16A reproduction preserves deterministic tokens, certificate payloads and
state bits under identical recorded body/prefill calls. Ordinary wall-clock,
process and resource differences are retained with provenance and are not token
or enclosure failures. A changed call segmentation may alter BF16 body rounding;
that is a different recorded workload and cannot pass as historical bit equality.
Recovery-summary references do not change sampling or precision continuation.
They resolve original immutable state bytes before any exact-state use, including
nested head state, accepted history, tape cursor and unresolved effort.

Reporting does not change the numerical target or locked inference. Reproduction
v2 validates fixed numerical fixture tokens, exact rebuilt boundary contents,
actual representative call segmentation and original/consumer source identities.
Historical evidence remains under its recorded producer qualification. A fresh
report's original-prefix verification and fresh-side locked analysis are
separately attributed. Literal descriptive rates and Amdahl projections do not
replace complete-head/request formal endpoints or establish tail guarantees.
