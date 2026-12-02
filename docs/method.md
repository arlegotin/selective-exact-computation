# Method and proof

Selective exact computation (SEC) asks which original weights must be read to certify **one categorical draw** at a fixed hidden state. Let `V` be the vocabulary size, `w_i` the original weight row for token `i`, `h` the hidden vector, `b_i` the original output bias if present, and `tau` the positive temperature.

```text
z_i  = dot(w_i, h) + b_i
P(i) = exp(z_i / tau) / sum_j exp(z_j / tau)
```

The dot product denotes real arithmetic on the values represented by the stored weights and hidden state. Temperature denotes the exact value encoded by the declared FP32 bits. The studied target uses the full original vocabulary. The certificate answers which token wins this random draw. Tasks such as reporting all logits, normalizing probabilities, or constructing a top-p set have different requirements. [Original-head numerical contract](../numerics_contract.md)

## Why the randomized maximum samples softmax

For independent ideal uniforms `R_i` in `(0, 1)`, draw `E_i = -log(R_i)` and `G_i = -log(E_i)`. The `E_i` are independent rate-one exponential clocks. Put `a_i = z_i / tau`. Maximizing `a_i + G_i` is equivalent to minimizing `E_i * exp(-a_i)`, whose rate is `exp(a_i)`. A clock wins an independent exponential race with probability equal to its rate divided by the total rate. This gives the target `P(i)`. The code compares `z_i + tau * G_i`, which has the same maximizer since `tau > 0`. Gumbel-max is established prior work. [Maddison, Tarlow and Minka, A* Sampling](https://arxiv.org/abs/1411.0030)

## Building the intervals

Partition the head row and hidden vector into matching groups. Decode the stored affine sketch using its actual integer codes, scales, and offsets. For group `g`, the offline builder verifies a nonnegative residual bound `rho_ig`. Here `norm2` is the Euclidean norm and `sketch_ig` denotes the decoded group of the sketched weight row.

```text
rho_ig^2 >= norm2(w_ig - sketch_ig)^2
H_g      >= norm2(h_g)

abs(dot(w_i, h) - dot(sketch_i, h)) <= sum_g rho_ig * H_g
```

Cauchy–Schwarz bounds each group and the triangle inequality combines the groups. Enclose the numerical error of the sketched dot product as well. Add the original output bias and the interval for `tau * G_i` with outward rounding. This produces the score interval `[L_i, U_i]`. The original output bias and the affine sketch offsets serve different roles. Original-row refinement removes the sketch residual from a candidate's bound while still accounting for arithmetic and noise uncertainty. [Certificate builder](../sec/certificates.py) · [Metal bounds and enclosure graph](blueprint.md#49-numerical-error-radius-implementation-contract)

## Why screening preserves the token

Choose `T = max_j L_j`. For any row with `U_i < T`, a row supplying `T` has a larger true score. Thus the set of rows whose upper endpoints are at least `T` contains every true maximizer. A singleton certifies immediately. With several candidates, keep narrowing bounds until the winner's lower endpoint strictly exceeds all other surviving upper endpoints. Scores from earlier eliminations remain below some true surviving score. Equality preserves the candidate. A bound that ceases to be valid invalidates the certificate.

```text
bounds = outward_score_intervals(sketch, h, temperature, draw)
loop:
    threshold = max(lower for each live row)
    keep rows with upper >= threshold
    if there is exactly one live row:
        return its original token ID
    tighten bounds on live rows using original values or more precision
    continue the same draw
```

Worked example: a row enclosed by `[-0.5, 2.3]` cannot win if another row has lower bound `2.4`. A third row enclosed by `[0.1, 2.5]` remains live. Tightening that third row to `[2.2, 2.2]` certifies the first. An upper endpoint of exactly `2.4` would remain live. [Exact containment check](../sec/math_checks.py) · [CPU sampler](../sec/samplers_cpu.py)

Under ideal continuous noise a finite vocabulary has a unique winner almost surely. Convergent valid enclosures then separate the winning score. The implementation instantiates a deterministic, resumable Philox tape per original row and draw. GPU enclosures apply to the admitted operation graph. The CPU path uses exact rational dots and directed MPFR for refinable functions. Insufficient precision or recoverable interruption preserves the same draw. Synthetic corner checks and same-tape token tests exercise this behavior on finite examples. [Random tapes](../sec/random_tape.py) · [CPU numerical arithmetic](../sec/intervals_cpu.py) · [Metal execution and fallback](../sec/selective_runtime.py)

## Other exact controls in the repository

The CPU verifier also exercises two constructions for positive masses `f_i` with trusted bounds `ell_i <= f_i <= u_i`.

| Construction | Why it gives the target |
|---|---|
| Sequential squeeze | Propose index `i` with weight `u_i` and draw a uniform height below `u_i`. Accept under `f_i`. A proposal accepts index `i` with probability `f_i / sum_j u_j`, giving the target after rejection and retry. Bounds settle some decisions without an original query. |
| Residual race | Combine a baseline exponential clock of rate `L = sum_j ell_j`, labelled with probabilities `ell_i / L`, with residual clocks of rates `f_i - ell_i`. The total rate for label `i` is `f_i`. A residual needs inspection only if the clock with its maximum possible rate `u_i - ell_i` could beat the baseline clock. |

In the finite independent mass-box model, the unshortened residual race expects `sum_i (u_i - ell_i) / (L + u_i - ell_i)` candidate queries. The supplied analysis studies minimax distinct-coordinate cost under that model. These oracle-query statements describe an information cost. They do not measure packed scanning, memory movement, device synchronization, or elapsed time. The project implements the controls in the log domain for real masses and checks each against its own complete construction with shared randomness. [Detailed finite-box analysis](blueprint.md#42-the-supplied-residual-race-theorem-and-its-limits) · [Control implementations](../sec/mass_controls.py) · [CPU verification](../sec/verify_math.py)
