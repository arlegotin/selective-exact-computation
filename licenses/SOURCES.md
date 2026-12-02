# Supplied research sources

The original research workspace preserves the supplied files in `docs/math/`. This record identifies those files for readers of the public source snapshot.

| File | SHA-256 |
| --- | --- |
| `beyond_quantization_research.pdf` | `b9b848ccc0a1e5a24b53274a2b0f7f30abe251df0a268fea2a2fa71e47573730` |
| `beyond_quantization_reproducible.zip` | `0f56badf29ad418aff9eef27403a58b635ecd64bb030ada572a13ba5f79692f9` |

The ZIP's `MANIFEST.json` covers 38 other members. Its own bytes are bound by the pinned ZIP hash. With both original files present under `docs/math/`, `python -m sec audit-sources --out artifacts/math/source_audit.json` verifies the source hashes, each member's byte count and SHA-256, and the complete inventory. The source-audit tests have the same prerequisites. The audit extracts a separate byte-identical tree under `artifacts/math/source_extraction/` without running archive code. Repeated audits reject changed extracted members. Generated audit and extraction artifacts remain ignored.

The supplied archive has no explicit license file or license grant identified in its README, report, or inspected sampler/head sources. No new license is applied to those materials by this repository. Preserve their existing attribution and provenance; this notice does not grant redistribution or relicensing rights. The new `sec` oracle implementation was written separately from the mathematical specification and shared contracts; the audit does not copy the archived implementations into the package.

The separate top-level PDF and archived PDF have different hashes. The audit preserves and identifies both; it does not replace either one with the other. Model/dataset license and revision notices belong to the acquisition task. The model checkpoint is absent from this archive; its recorded hashes are provenance, not evidence of local acquisition.

The public snapshot carries the project source and third-party notices below. The project currently has no general source-code license grant.

## Random123

`sec/random_tape.py` adapts the integer Philox4x32-10 permutation from D. E. Shaw Research's Random123, copyright 2010-2012. Its complete redistribution notice is retained verbatim in `licenses/Random123.txt` (SHA-256 `5fd0885ab205878bd90c19144677286252eb9b988c1545a3a910edfe1e27b6df`).

Pinned revision: `9545ff6413f258be2f04c1d319d99aaef7521150`. Reference [philox.h](https://github.com/DEShawResearch/random123/blob/9545ff6413f258be2f04c1d319d99aaef7521150/include/Random123/philox.h) SHA-256: `6c2ef219a855885499a73b338d5f41dafe079618b2dae2f60ea86ee785d771e2`. Upstream [known-answer vectors](https://github.com/DEShawResearch/random123/blob/9545ff6413f258be2f04c1d319d99aaef7521150/tests/kat_vectors) SHA-256: `aab5ebabf40003f63d6d87b24cbd2c8a02652e00cf8bad64226fd50586929183`. All three Philox4x32-10 vectors are retained in `tests/fixtures/philox_vectors.json`, together with original raw URLs, byte counts and hashes. Cached pinned bytes were hash-checked before extracting the fixture; no unpinned revision was substituted.

## Pinned original models and prompt datasets

`configs/pinned_sources.json` retains every acquired filename, exact byte count,
SHA-256, immutable source revision and direct source URL. `sec acquire` validates
those original bytes before issuing `assets/manifests/*.json`; runtime payloads
remain ignored and are not redistributed in Git. No remote model code is loaded.

- SmolLM2-135M, HuggingFaceTB, revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`:
  Apache-2.0 declaration in the pinned model card, SHA-256
  `d1ba68cae64a89b6b434b11526e6e2271ee5ffd2c914ec35ed515f9d84c6085c`.
  This revision has no separate LICENSE file; the declaration is retained as such.
- Qwen3-0.6B-Base, Qwen, revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`:
  Apache-2.0; pinned LICENSE SHA-256
  `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e`.
- WikiText-2 raw v1, Salesforce/wikitext, revision
  `b08601e04326c79dfdd32d625aee71d232d685c3`: source card declares
  CC-BY-SA-3.0 and GFDL; pinned README SHA-256
  `d5aabf145d341366745ac703b5844c442c143943b6c77929481395c822b1c28c`.
  Text attribution remains with the underlying Wikipedia authors; derived prompt
  text/state payloads are kept locally with their source metadata.
- HumanEval, openai/human-eval, revision
  `b9453e8f1865df0a0057a1383767caa400acfbcf`: MIT; pinned LICENSE SHA-256
  `bcba3de214851cce46ed5af42d6698044616eeace887c3231bc7a20474ab639e`.
- GSM8K, openai/grade-school-math, revision
  `3101c7d5072418e28b9008a6636bde82a006892c`: MIT; pinned LICENSE SHA-256
  `86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b`.

HumanEval uses only prompt strings and GSM8K only question strings. Solutions and
answers are never emitted as model inputs and no dataset code is executed.
Dataset provenance and these partitions do not rule out model pretraining
contamination. Original license/card payloads remain beside the original files.

Task 16A reuses the pinned original model/data/tokenizer/table artifacts under
their existing licenses and hashes. Development HumanEval reproduction uses only
original prompts for admitted development task IDs; GSM8K uses original train
questions. Reference solutions are not model inputs. Shared immutable downloads
in a fresh project do not change source ownership, revision or license scope.
No additional dataset, model, plotting package or unpinned build dependency was
introduced for reporting/reproduction.
