# Certified output-head experiment scope, version 1

The delivery specification in `docs/superpowers/specs/2026-11-03-selective-exact-computation-design.md` governs the complete WP00–WP09 and WP11 study. WP10 extensions require a written diagnostic trigger. Task 1 establishes infrastructure; it does not complete the study.

Primary execution uses the local Apple M3 Max with native ARM64 Python 3.12. Models are pinned SmolLM2-135M and Qwen3-0.6B-Base. Original BF16 head, body, embeddings and KV semantics remain shared by matched strict methods. No training, remote accelerator, paid model API or automatic OS upgrade is authorized. Supplied `docs/math/**` remains byte-for-byte unchanged.

The target is real-dot, untruncated full softmax over all original head rows at the positive finite FP32 temperature encoded by canonical bits. Primary temperature is `0x3f800000`, batch size is 1, replay uses varied states, and the consumer receives a host scalar token/status after all used streams finish. Positive subnormal temperatures use preserving CPU arithmetic. Decimal temperatures round once nearest-even directly to FP32. A strict token requires strict separation of its lower score from every other live upper score; equality retains contenders.

Initial sketch: emitted MLX affine Q6, group size 64, FP32 scale/affine-bias/residual-bound metadata. Development selects the final primary format and strict baseline before protected outcomes. Every admitted format needs a decoder, numerical qualification, and distinct manifest. Native finite, ideal theorem, real-head certification, finite-reference replay and empirical diagnostics retain explicit separate guarantees.

There is no project timeout, attempt limit, refinement-round limit, precision ceiling or random-bit ceiling. Dense fallback/refinement preserves method-independent random tapes. Protected experiments finish their frozen pilot-derived schedules even if slow or negative. Unknown pilot outputs remain null with `pilot_output` reasons only in exploratory configs; confirmation refuses them. Development grids and initial MPFR precision describe starting work, not termination caps.

Publication uses validated same-filesystem temporary files and atomic rename. Resume verifies every used artifact hash. Changed dependencies/layouts create new lineage and requalification. Interrupted balanced blocks retain partial evidence and rerun the entire original-schedule block. Unresolved samples preserve their tapes, intervals, candidates, precision, assets, temperature and spent effort, or restart from their original ID/seed while retaining previous cost.

Required completion includes source audit, exact CPU oracles, qualified Metal kernels, asset/body validation, all required baselines and controls, protected confirmation, integrated decode, code/math shifts, independent-session replication, uncertainty, failure accounting and clean-environment reproduction. `in_progress` records retain an explicit open-requirement ledger. `delivered` requires that ledger to be empty and all indexed stages complete.

Protocol amendments append old/new hashes, rationale, already observed data, affected claims and fresh-confirmation requirements to `protocol/amendments.jsonl`. Downloaded payloads, sketches, tables, state shards and raw benchmark data remain outside ordinary Git history.
