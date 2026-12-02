"""Certified selective full-support Gumbel sampling with preserving fallbacks."""
from dataclasses import replace
from fractions import Fraction
from time import perf_counter
import numpy as np
from sec.contracts import LogitIntervals, SampleResult, TapeCursor, TapeKey
from sec.methods.adaptive_gumbel import GumbelMethod
from sec.samplers_cpu import shortlist_gumbel, resume_gumbel


def safe_contenders(scores: LogitIntervals) -> tuple[int, ...]:
    """Retain equality; reject invalid/empty intervals before any selection."""
    if not scores.valid or not scores.row_ids:
        raise ValueError('valid nonempty score intervals required')
    for lo, hi in zip(scores.lower, scores.upper):
        if not isinstance(lo, Fraction) and not np.isfinite(lo):
            raise ValueError('finite score endpoints required')
        if not isinstance(hi, Fraction) and not np.isfinite(hi):
            raise ValueError('finite score endpoints required')
        if lo > hi:
            raise ValueError('ordered score intervals required')
    maximum = max(scores.lower)
    return tuple(i for i, hi in zip(scores.row_ids, scores.upper) if hi >= maximum)


def strict_winner(scores: LogitIntervals) -> int | None:
    live = safe_contenders(scores)
    return live[0] if len(live) == 1 else None


def failure_result(method, asset, error, sample_id, seed, bits, elapsed):
    from sec.failures import describe_failure
    evidence = {'method_id': method, 'sample_id': sample_id, 'rng_seed': seed,
                'temperature_f32_bits': bits, 'certificate_id': asset.certificate_id,
                'weight_sha256': asset.weight_sha256, 'error': repr(error)}
    return SampleResult(None, 'invalid', 'certified_real_head', asset.certificate_id,
                        {'failure_reason': type(error).__name__, 'failure': describe_failure(error), 'failure_bundle': evidence,
                         'sample_seconds': elapsed}, None)


class SelectiveGumbel(GumbelMethod):
    def __init__(self, method_id, asset, config, oracle):
        super().__init__(method_id, asset, config, oracle)
        if any(key in config for key in ('forced_dense_threshold', 'force_path')) and not config.get('test_mode'):
            raise ValueError('forced dispatch settings are test-only')
        if config.get('dispatch_enabled'):
            raise ValueError('prescreen dispatch disabled until Task 12 fit/freeze')
        self.runtime = None
        self.static_fallback_reason = None
        if getattr(oracle, '_packed_asset', None) is None:
            oracle.prepare_sketch()
        proof_target = oracle.require_prepared_target(asset)
        if config.get('backend') == 'cpu_reference':
            oracle.require_immutable_target()
        else:
            from sec.selective_runtime import SelectiveRuntime
            from sec.artifacts import canonical_sha256
            from sec.numerics_contract import PreservingFallback
            key = canonical_sha256(config)
            cache = getattr(oracle, '_retained_selective_runtimes', {})
            if key in cache and cache[key].handle is None:
                del cache[key]
            if key not in cache:
                try:
                    cache[key] = SelectiveRuntime(asset, config, oracle)
                except PreservingFallback as error:
                    from sec.certificates import _immutable
                    snapshot = replace(asset, original_rows=_immutable(asset.original_rows),
                        output_bias=None if asset.output_bias is None else _immutable(asset.output_bias))
                    oracle.require_prepared_target(snapshot)
                    self.oracle = oracle.bind_prepared_snapshot(snapshot)
                    if self.oracle.asset is not snapshot:
                        raise ValueError('custom refinement must bind supplied snapshot')
                    self.asset = snapshot
                    self.oracle._packed_asset = replace(oracle._packed_asset,
                        original_rows=snapshot.original_rows, output_bias=snapshot.output_bias)
                    self.oracle._packed_target_fingerprint = proof_target
                    self.static_fallback_reason = str(error)
                    self._bind_cpu_target()
                    return
            oracle._retained_selective_runtimes = cache
            self.runtime = cache[key]
            # D1/D2 may use the same target, queue and dense kernels. They do
            # not execute the packed phases or use a fresh target snapshot.
            dense_cache = getattr(oracle, '_retained_dense_runtimes', {})
            dense_cache.setdefault(key, self.runtime)
            if dense_cache[key].handle is None:
                dense_cache[key] = self.runtime
            oracle._retained_dense_runtimes = dense_cache
            self.asset = self.runtime.asset
            self.oracle = self.runtime.cpu_oracle
        if self.runtime is None:
            self._bind_cpu_target()
        else:
            self.binding_id = self.runtime.method_binding_id

    def _bind_cpu_target(self):
        import hashlib
        from sec.artifacts import canonical_sha256
        asset = self.asset
        packed = self.oracle._packed_asset
        def digest(array):
            if array is None:
                return None
            values = np.ascontiguousarray(array)
            return {'shape': list(values.shape), 'dtype': str(values.dtype),
                    'sha256': hashlib.sha256(values).hexdigest()}
        identity = {'certificate_id': asset.certificate_id, 'weight_sha256': asset.weight_sha256,
                    'support': list(asset.support_row_ids), 'original': digest(asset.original_rows),
                    'output_bias': digest(asset.output_bias),
                    'packed': [digest(x) for x in (packed.packed_codes, packed.scales,
                                                  packed.affine_biases, packed.residual_norm_up)]}
        self.binding_id = 'selective-cpu-' + canonical_sha256(identity)

    def sample(self, h, sample_id, rng_seed, temperature_f32_bits):
        if self.runtime is not None:
            self.runtime.require_open()
        started = perf_counter()
        try:
            self.check(h, temperature_f32_bits)
            from sec.random_tape import address_for_block
            address_for_block(TapeKey(rng_seed, sample_id, 0, 'gumbel', 1), 0)
            if self.runtime is not None:
                result = self.runtime.selective_sample(self.method_id, h, sample_id, rng_seed, temperature_f32_bits)
            else:
                tapes = {i: TapeCursor(TapeKey(rng_seed, sample_id, i, 'gumbel', 1), 0, b'')
                         for i in self.asset.support_row_ids}
                result = shortlist_gumbel(self.oracle, h, self.asset, tapes, temperature_f32_bits)
            telemetry = {**result.telemetry, 'method_id': self.method_id, 'dispatch_enabled': False,
                         'sample_seconds': perf_counter() - started,
                         'static_fallback_reason': self.static_fallback_reason,
                         'method_binding_id': self.binding_id}
            if result.resume_state is not None:
                result.resume_state['selective_context'] = telemetry
            return replace(result, telemetry=telemetry)
        except (ValueError, TypeError, ArithmeticError, RuntimeError) as error:
            return failure_result(self.method_id, self.asset, error, sample_id, rng_seed,
                                  temperature_f32_bits, perf_counter() - started)

    def resume(self, result, h):
        if self.runtime is not None:
            self.runtime.require_open()
        started = perf_counter()
        prior = result.resume_state['selective_context']
        if prior['method_id'] != self.method_id:
            raise ValueError('selective continuation method mismatch')
        self.check(h, result.resume_state['temperature_f32_bits'])
        if prior.get('method_binding_id') != self.binding_id:
            raise ValueError('selective continuation target binding mismatch')
        resumed = resume_gumbel(result, self.oracle, h, self.asset)
        from sec.selective_runtime import merge_refinement_telemetry
        telemetry = merge_refinement_telemetry(prior, resumed.telemetry)
        telemetry['sample_seconds'] = prior['sample_seconds'] + perf_counter() - started
        if resumed.resume_state is not None:
            resumed.resume_state['selective_context'] = telemetry
        return replace(resumed, telemetry=telemetry)

    def synchronize(self):
        if self.runtime is not None:
            self.runtime.synchronize()
