# Selective exact computation

**Can you sample the next token from a language model’s original softmax without evaluating every original output row?** Yes, when a cheap approximation gives tight enough bounds to certify the winner. This prototype scans a packed sketch of the output head, discards tokens that cannot win the draw, and reads original weights only where the bounds leave the decision open.

- **1.545 original rows read out of 49,152 on average.** SmolLM2’s selected 8-bit sketch needed at most 10 original rows in any of 1,344 development calls.
- **96 of 96 same-draw token matches.** The selective sampler and both certified dense implementations returned the same token in every checked matched block across SmolLM2 and Qwen3.
- **2.07–2.62× the latency of certified dense sampling.** The matched development runs favored dense. Screening saved original-row reads, but the packed scan, bound arithmetic, and candidate handling still cost time.

## The mathematical idea

**Turn softmax into a race.** The original logit `z_i` comes from weight row `w_i`, hidden state `h`, and output bias `b_i`. At positive temperature `tau`, add independent standard Gumbel noise `G_i` and take the largest perturbed score.

```text
z_i     = dot(w_i, h) + b_i
score_i = z_i + tau * G_i

P(row i wins) = exp(z_i / tau) / sum_j exp(z_j / tau)
```

To see why, write `G_i = -log(E_i)` with independent unit-rate exponential clocks `E_i`. Maximizing the score picks the earliest clock `E_i * exp(-z_i / tau)`. Its rate is `exp(z_i / tau)`, so its chance of winning is its share of the total rate. [Gumbel-max background](https://arxiv.org/abs/1411.0030)

**Bound the scores without reading the originals.** For each group `g`, the sketch stores a bound `rho_ig` on the residual norm between original weights and decoded sketch weights. Cauchy–Schwarz bounds the error of the sketched dot product. Here `norm2` is the Euclidean norm.

```text
abs(dot(w_i, h) - dot(sketch_i, h)) <= sum_g rho_ig * norm2(h_g)
```

Include the original output bias and outward bounds for floating-point evaluation and noise to obtain a score interval `[L_i, U_i]`. Let `T = max_j L_j`, the largest lower endpoint. **Discard a row only when `U_i < T`.** The row supplying `T` must beat it. Refine the surviving rows on the same random draw until one lower endpoint exceeds every other surviving upper endpoint. Equality keeps a candidate live.

**Worked example.** Three score intervals are `[2.4, 2.7]`, `[0.1, 2.5]`, and `[-0.5, 2.3]`. The largest lower bound is `2.4`, so the third row cannot win and its original weights can stay unread. If refining the second row narrows it to `[2.2, 2.2]`, the first row is certified without evaluating its original weights either.

The probability identity assumes ideal independent randomness. The implementation uses reproducible Philox tapes and checks the same finite draws across methods. Exact rationals and directed MPFR bound the CPU path. The historical Metal qualification applies to its recorded source, assets, operation graph, and backend. [Full derivation and code paths](docs/method.md) · [Numerical contract](numerics_contract.md)

### How close can selective querying get to optimal?

A companion result studies a simpler model where a query reveals one exact mass `f_i` inside an independent interval `[ell_i, u_i]`, with every lower bound positive. Let `L = sum_i ell_i` be the total lower mass, `d_i = u_i - ell_i` the width, and `p_i = ell_i / L` the share of the lower mass. A baseline clock of rate `L` supplies the known mass. A residual clock for row `i` needs inspection only if it could beat that baseline at its maximum possible rate `d_i`. Its chance of doing so is `d_i / (L + d_i)`.

For a lower bound, compare the all-lower target to one with mass `i` raised to its upper endpoint. An exact algorithm can tell these targets apart only if it queries `i`, and their categorical distributions differ by `(1 - p_i) * d_i / (L + d_i)` in total variation. Summing yields the lower bound on worst-case expected queries.

```text
Expected queries (residual race) = sum_i         d_i / (L + d_i)
Worst-case lower bound           = sum_i (1-p_i) * d_i / (L + d_i)
Gap                              = sum_i     p_i * d_i / (L + d_i) < 1
```

**The unshortened race is within one expected query of that lower bound.** This result concerns distinct oracle queries in the independent-box model. The real-head Gumbel sampler has its own costs and guarantees. [Finite-box theorem and assumptions](docs/blueprint.md#42-the-supplied-residual-race-theorem-and-its-limits)

## Measured latency and row reads

| Model | Development run | Certified dense D1 | Selective SEC | SEC / D1 | Original rows read by SEC, mean |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M | Initial benchmark | 2.688 ms | 7.049 ms | 2.62× | 29.125 / 49,152 |
| Qwen3-0.6B-Base | Initial benchmark | 9.337 ms | 19.325 ms | 2.07× | 14.750 / 151,936 |
| SmolLM2-135M | Routing rehearsal | 2.579 ms | 5.672 ms | 2.20× | 63.313 / 49,152 |
| Qwen3-0.6B-Base | Routing rehearsal | 8.160 ms | 17.060 ms | 2.09× | 18.750 / 151,936 |

These are mean complete head-call times at batch size one and temperature one on an Apple M3 Max. Each model in each run used two development documents and one recorded session. Compare methods within each row. The separately tuned 8-bit row-read result at the top comes from a six-format Smol study. In that study a 4-bit variant read about 92% of the head on average in its first 224-call round, illustrating how wide bounds can erase selectivity. Every format scanned the packed vocabulary and kept the original weights in storage. [Full results](RESULTS.md) · [Evidence and producer hashes](docs/development-evidence.json)

The deliverable is a research prototype with a runnable CPU verifier and measured development comparisons. The original held-out speed test, generation comparisons, and fresh-session replication remain incomplete.

## Quick start

Clone the Git repository and run from its root with Python 3.12 and `uv`. The synthetic CPU verifier records the Git revision and uses no model weights, datasets, or GPU. The dependency install uses a package index or matching cached wheels. The checked platform was ARM64 macOS.

```sh
demo_dir=$(mktemp -d "${TMPDIR:-/tmp}/sec-closeout.XXXXXXXX")
uv --cache-dir .cache/uv venv --python 3.12 "$demo_dir/venv"
uv --cache-dir .cache/uv pip install --python "$demo_dir/venv/bin/python" \
  "numpy==2.5.4" "gmpy2==2.3.2" "PyYAML==6.0.3" "jsonschema==4.26.0"
cp configs/math.yaml "$demo_dir/math.yaml"
"$demo_dir/venv/bin/python" -m sec verify-math \
  --config "$demo_dir/math.yaml" --out "$demo_dir/report"
```

Look for JSON with `"status": "passed"`, 4,096 exact corner checks, 1,024 Gumbel comparisons, and three detected negative controls. The verifier writes the counts, assumptions, and hashes of its outputs to `$demo_dir/report/`. A closeout run with cached wheels took about nine seconds. [Complete check scope](RESULTS.md#closeout-verification-and-deferred-research)

## Code and evidence map

| What you want to inspect | Start here |
|---|---|
| Run or automate the supported CPU example | [CLI dispatch](sec/__main__.py), [fixture configuration](configs/math.yaml), [verifier and report fields](sec/verify_math.py) |
| Follow the certificate from weight bits to the winning token | [Method and proof](docs/method.md), [residual certificates](sec/certificates.py), [CPU decisions](sec/samplers_cpu.py), [Metal execution and fallback](sec/selective_runtime.py) |
| Check a number or use it in another analysis | [Results and interpretation](RESULTS.md), [machine-readable development evidence](docs/development-evidence.json) |
| Understand the timing boundary and interrupted runs | [Balanced collector](sec/benchmark.py), [tuning design](docs/development-tuning.md), [reporting and reproduction contracts](docs/reporting-contract.md) |
| Find the original rationale, math sources, and prior art | [Research blueprint](docs/blueprint.md), [study design](docs/superpowers/specs/2026-11-03-selective-exact-computation-design.md), [source provenance and notices](licenses/SOURCES.md) |

Use the quick start for executable verification from a public checkout. Historical model experiments and their integration tests depend on pinned model and dataset files, certificates, and original run journals. The source-audit command and its tests require the supplied PDF and archive from the original workspace. The public evidence record carries historical producer revisions and hashes so those observations remain attributable. Completing fair calibration, held-out timing, and generation measurements would be follow-on research. [Source provenance and notices](licenses/SOURCES.md)
