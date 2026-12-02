# Selective exact computation

**Sample from the original language model head while reading only the original weight rows needed to certify the draw.** The implementation scans a packed approximation of the output head, uses error bounds to rule out tokens that cannot win, and checks the remaining candidates against original weights.

The experiment shows how far **reducing original-row reads** can diverge from **reducing runtime**. In the SmolLM2 format study, the selected 8-bit sketch read **1.545 of 49,152 original rows on average** across 1,344 observations. In the separate matched development runs, exact dense sampling was faster on both tested models. This is a closed research prototype with a runnable CPU verifier and an empirical record from Apple Silicon. The held-out study remains incomplete.

[Quick start](#quick-start) · [Method and proof](docs/method.md) · [Results and limitations](RESULTS.md) · [Code and evidence map](#code-and-evidence-map)

## What the experiments found

| Model | Development run | Certified dense D1 | Selective SEC | SEC / D1 | Original rows read by SEC, mean |
|---|---|---:|---:|---:|---:|
| SmolLM2-135M | Initial benchmark | 2.688 ms | 7.049 ms | 2.62× | 29.125 / 49,152 |
| Qwen3-0.6B-Base | Initial benchmark | 9.337 ms | 19.325 ms | 2.07× | 14.750 / 151,936 |
| SmolLM2-135M | Routing rehearsal | 2.579 ms | 5.672 ms | 2.20× | 63.313 / 49,152 |
| Qwen3-0.6B-Base | Routing rehearsal | 8.160 ms | 17.060 ms | 2.09× | 18.750 / 151,936 |

These are mean complete head-call times at batch size one and temperature one on an Apple M3 Max. Each model in each run used two development documents and one recorded session. Compare methods within each row. The three strict samplers agreed on the token in all 96 checked blocks across both runs. [Results, second dense comparator, and provenance](RESULTS.md#matched-development-results)

Bit width affects how many tokens the bounds can rule out. In Smol's separate six-format study, the 8-bit/group32 configuration read at most 10 original rows in any of its 1,344 measured calls. A 4-bit/group64 configuration read about 92% of the head on average in its first 224-call round. Every configuration still scanned the packed vocabulary, so those original-row counts cover only one part of the cost. The original weights, auxiliary sketch, bound metadata, and working buffers all occupy memory. [Format results and scope](RESULTS.md#what-the-pilot-adds)

## The math in three steps

1. **Turn sampling into a race.** The target is full softmax of the original logits $z_i = w_i^\top h + b_i$ at positive temperature $\tau$. Under independent standard Gumbel noise $G_i$, the winner of $z_i + \tau G_i$ has probability proportional to $\exp(z_i/\tau)$.
2. **Bound each score.** For each group $g$, store an upper bound $\rho_{ig}$ on the residual norm between original weight row $w_i$ and its decoded sketch. The dot-product error is at most $\sum_g \rho_{ig}\lVert h_g\rVert_2$ by Cauchy–Schwarz. Add outward bounds for arithmetic and noise to obtain a score interval $[L_i,U_i]$.
3. **Rule out and refine.** A row cannot win if its upper bound is below the largest lower bound. Keep equality, read surviving original rows when needed, and refine until a winner is separated. Strict paths and fallback use the same per-row random realization.

For example, score intervals `[2.4, 2.7]`, `[0.1, 2.5]`, and `[-0.5, 2.3]` give a threshold of `2.4`. The third row is already ruled out. Tightening the second row to `[2.2, 2.2]` certifies the first. [Proof, executable score convention, and related samplers](docs/method.md)

The probability argument assumes ideal independent randomness. The implementation uses reproducible Philox tapes and tests finite same-tape decisions. Exact rational arithmetic and directed MPFR bound the CPU path. The historical Metal qualification applies to its recorded source, assets, arithmetic graph and backend. [Numerical contract](numerics_contract.md) · [Evidence and qualification scope](RESULTS.md#claim-to-evidence-map)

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
