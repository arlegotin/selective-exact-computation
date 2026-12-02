"""Retained packed scan and full-V masked refinement over one owned target."""
import ctypes as C
from dataclasses import replace
from fractions import Fraction as F
import hashlib
from time import perf_counter
import numpy as np
from sec.artifacts import canonical_sha256
from sec.recovery_control import safe_point, InterruptedSample
from sec.contracts import TapeKey, TapeCursor, SampleResult
from sec.numerics_contract import _preserved_fp32, PreservingFallback
from sec.random_tape import address_for_block
from sec.retained_runtime import RetainedRuntime


class SelectiveRuntime(RetainedRuntime):
    def __init__(self, asset, config, oracle):
        started = perf_counter()
        self.group_indexing = config.get('group_indexing', 'division')
        if self.group_indexing not in ('division', 'shift'):
            raise ValueError('group_indexing must be division or shift')
        packed = getattr(oracle, '_packed_asset', None)
        if packed is None:
            raise ValueError('selective runtime requires prepared packed certificate context')
        proof_target = oracle.require_prepared_target(asset)
        if asset.bits not in (4, 6, 8) or asset.group_size not in (32, 64):
            raise PreservingFallback('unsupported selective packed layout')
        if asset.residual_representation != 'fp32_norm':
            raise PreservingFallback('CPU residual metadata requires preserving CPU path')
        # The static verifier ran once on this target. Freeze its verified arrays
        # into retained buffers; later h values never repeat every-group proofs.
        from sec.pack import decode_codes
        decode_codes(packed.packed_codes[:1], asset.bits, asset.d_padded)
        if packed.packed_codes.shape != (asset.V, asset.d_padded * asset.bits // 32):
            raise ValueError('packed row shape mismatch')
        arrays = (packed.scales, packed.affine_biases, packed.residual_norm_up)
        for name, values in zip(('scales', 'affine', 'rho'), arrays):
            _preserved_fp32(values, name)
        if np.any(packed.residual_norm_up < 0):
            raise ValueError('negative residual certificate')
        super().__init__(asset, config, oracle)
        try:
            oracle.require_prepared_target(self.asset)
        except (ValueError, TypeError):
            self.close()
            raise
        if self.admission is not None:
            import json
            from pathlib import Path
            record = json.loads(Path(config['qualification_manifest']).read_text())
            checks = record.get('checks', {}).get('selective', {})
            required = ('packed_device_graph_matches', 'packed_score_enclosures', 'masked_device_graph_matches', 'masked_cases')
            if self.group_indexing=='shift' and checks.get('indexing_bitwise_cases',0)<=0:
                self.close()
                raise ValueError('shift indexing device equivalence admission required')
            if any(checks.get(key, 0) <= 0 for key in required):
                raise ValueError('selective graph and mask admission required')
        self.lib.sec_selective.argtypes = [C.c_void_p, C.c_uint32]
        self.lib.sec_selective.restype = C.c_int
        self.params[12:16] = [asset.bits, packed.packed_codes.shape[1],
                              {32:5,64:6}[asset.group_size] if self.group_indexing=='shift' else 0, 0]
        retained = []
        for slot, values in enumerate((packed.packed_codes, *arrays), 13):
            view = self.view(slot, values.dtype, values.shape)
            view[:] = values
            view.flags.writeable = False
            retained.append(view)
        zero = self.view(19, np.uint32, (asset.V,))
        zero[:] = np.all(packed.residual_norm_up == 0, axis=1)
        zero.flags.writeable = False
        self.zero_rho = zero
        self.asset = replace(self.asset, packed_codes=retained[0], scales=retained[1],
                             affine_biases=retained[2], residual_norm_up=retained[3])
        self.cpu_oracle = oracle.bind_prepared_snapshot(self.asset)
        if getattr(self.cpu_oracle, 'asset', None) is not self.asset:
            raise ValueError('custom refinement must bind supplied snapshot')
        self.cpu_oracle._prepared_runtime_owner = self
        self.cpu_oracle._packed_asset = self.asset
        self.cpu_oracle._packed_target_fingerprint = proof_target
        self.asset_binding['packed_proof_target_id'] = proof_target
        self.asset_binding.update(bits=asset.bits, group_size=asset.group_size, group_indexing=self.group_indexing,
            packed_sha256=[hashlib.sha256(a).hexdigest() for a in retained])
        self.method_binding_id = 'selective-runtime-' + canonical_sha256(self.asset_binding)
        self.memory.update(packed_replica_bytes=sum(self.sizes[13:17]),
                           selective_scratch_bytes=sum(self.sizes[17:19]),
                           zero_residual_metadata_bytes=self.sizes[19], gathered_original_bytes=0)
        self.memory['scratch_bytes'] += self.memory['selective_scratch_bytes']
        self.setup_seconds = perf_counter() - started

    def extra_buffer_sizes(self, asset):
        groups = asset.d_padded // asset.group_size
        return [asset.V * asset.d_padded * asset.bits // 8,
                *([asset.V * groups * 4] * 3), groups * 4, asset.V * 4, asset.V * 4]

    def _dispatch(self, phase, debug):
        started = perf_counter()
        if self.lib.sec_selective(self.handle, phase):
            raise RuntimeError('selective command failed; no token')
        summary = self.view(12, np.uint32, (4,)).copy()
        if summary[2] & 7:
            raise PreservingFallback('selective sticky arithmetic or LUT tail', status_words=(int(summary[2]),))
        if summary[2] & 8:
            raise ArithmeticError('empty interval intersection')
        result = {'count': int(summary[0]), 'token': int(summary[1]),
                  'gpu_seconds': self.lib.sec_gpu_seconds(self.handle),
                  'dispatch_seconds': perf_counter() - started}
        if debug or summary[0] != 1:
            result['contenders'] = np.flatnonzero(self.view(10, np.uint32, (self.asset.V,))).copy()
        if debug:
            result['logits'] = self.view(7, np.float32, (self.asset.V, 2)).copy()
            result['scores'] = self.view(8, np.float32, (self.asset.V, 2)).copy()
        return result

    def packed_scan(self, h, sample_id, rng_seed, bits, *, debug=False):
        self.require_open()
        started = perf_counter()
        self.last_host_state_setup_seconds = 0.0
        if h.shape != (self.asset.d,):
            raise ValueError('hidden shape mismatch')
        hidden = _preserved_fp32(h, 'hidden')
        if not 0x00800000 <= bits < 0x7f800000:
            raise PreservingFallback('temperature outside normal FP32 domain')
        _, counter, key = address_for_block(TapeKey(rng_seed, sample_id, 0, 'gumbel', 1), 0)
        self.params[7:12] = [bits, counter[0], counter[1], *key]
        self.params[15] = 0
        self.view(3, np.float32, (self.asset.d,))[:] = hidden
        self.last_host_state_setup_seconds = perf_counter() - started
        result = self._dispatch(0, debug)
        result.update(scan_seconds=perf_counter() - started, transfer_bytes=hidden.nbytes,
                      host_state_setup_seconds=self.last_host_state_setup_seconds)
        return result

    def masked_refine(self, *, debug=False, dense=False):
        self.require_open()
        self.params[15] = int(dense)
        return self._dispatch(1, debug)

    def _continuation(self, h, sample_id, seed, bits, live, bounds):
        from sec.intervals_cpu import exact_vector
        from sec.mass_tapes import dump_cursor
        ids = self.asset.support_row_ids
        tapes = {i: TapeCursor(TapeKey(seed, sample_id, i, 'gumbel', 1), 0, b'') for i in ids}
        state = {'elapsed_seconds': 0, 'method': 'shortlist_gumbel',
                 'tapes': {str(i): dump_cursor(cursor) for i, cursor in tapes.items()},
                 'exact_rows': {}, 'packed_rows': {}, 'temperature_f32_bits': bits,
                 'live_rows': list(map(int, live)), 'precision_bits': 128,
                 'bounds': {str(i): [str(F(float(bounds[i, 0]))), str(F(float(bounds[i, 1])))] for i in live},
                 'noise': {}, 'binding': [self.asset.weight_sha256, self.asset.certificate_id,
                                        list(map(str, exact_vector(h))), sorted(ids)]}
        return tapes, state

    def validate_live(self, scan):
        count = scan['count']
        rows = tuple(map(int, scan.get('contenders', (scan['token'],))))
        if count <= 0 or len(rows) != count or len(set(rows)) != count:
            raise ValueError('nonempty unique contender rows required')
        if any(row < 0 or row >= self.asset.V for row in rows):
            raise ValueError('contender outside original support')
        return rows

    def selective_sample(self, method, h, sample_id, seed, bits):
        self.require_open()
        if self.admission is None:
            raise ValueError('unqualified selective runtime cannot issue strict tokens')
        from sec.samplers_cpu import _gumbel, shortlist_gumbel
        started = perf_counter()
        telemetry = {'method_id': method, 'runtime_qualification_id': self.admission,
                     'method_binding_id': self.method_binding_id, 'packed_scan_rows': 0,
                     'bounded_original_rows': 0, 'exact_refinement_rows': 0, 'original_row_reads': 0,
                     'distinct_original_rows_count': 0, 'bounded_original_row_ids': [],
                     'gpu_seconds': 0.0, 'hidden_transfer_bytes': 0, 'state_setup_seconds': 0.0,
                     'norm_evaluations_per_group': 0,
                     'consumer_boundary': 'host token/status after all GPU and CPU work; one owned queue completed',
                     'candidate_read_causes': {}}
        force = self.config.get('force_path')
        if force not in (None, 'cpu', 'dense'):
            raise ValueError('unknown forced path')
        threshold = self.config.get('forced_dense_threshold')
        if threshold is not None and (not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1):
            raise ValueError('forced dense fraction outside [0,1]')
        if force == 'dense':
            result = super().sample('dense_fused', self.source_oracle, h, sample_id, seed, bits)
            bounded = result.telemetry['bounded_original_rows']
            if bounded not in (0, self.asset.V):
                raise ValueError('dense execution lacks complete GPU row identity evidence')
            telemetry = {**result.telemetry, 'method_id': method, 'packed_scan_rows': 0,
                         'forced_path': 'dense', 'dispatch_reason': 'forced dense before scan',
                         'fallback_reason': result.telemetry.get('fallback_reason', 'forced dense before scan'),
                         'bounded_original_row_ids': list(range(self.asset.V)) if bounded else []}
            telemetry = merge_refinement_telemetry(telemetry, result.telemetry.get('refinement'))
            return replace(result, telemetry=telemetry)
        tapes = None
        prior_bounds = None
        prior_live = None
        try:
            if force == 'cpu':
                telemetry['forced_path'] = 'cpu'
                raise PreservingFallback('forced CPU before scan')
            try:
                coarse = self.packed_scan(h, sample_id, seed, bits)
            finally:
                telemetry['state_setup_seconds'] = self.last_host_state_setup_seconds
            telemetry.update(packed_scan_rows=self.asset.V, gpu_seconds=coarse['gpu_seconds'],
                hidden_transfer_bytes=coarse['transfer_bytes'], bounded_scan_seconds=coarse['scan_seconds'],
                norm_evaluations_per_group=1, coarse_contender_count=coarse['count'])
            prior_live = self.validate_live(coarse)
            if coarse['count'] == 1 and threshold is None:
                return SampleResult(coarse['token'], 'certified', 'certified_real_head', self.asset.certificate_id,
                                    {**telemetry, 'sample_seconds': perf_counter() - started}, None)
            # Preserve the last valid coarse state if a later bound overflows.
            # Only O(V) interval scratch is copied; no K*d original row gather.
            prior_bounds = self.view(7, np.float32, (self.asset.V, 2)).copy()
            telemetry['completed_native_phase'] = 'packed_scan'
            safe_point()
            dense = threshold is not None and len(prior_live) / self.asset.V >= threshold
            if dense:
                telemetry['forced_path'] = 'masked_dense'
            telemetry['candidate_read_causes'] = {
                'coarse_live_rows': len(prior_live),
                'zero_rho_arithmetic_rows': sum(int(self.zero_rho[i]) for i in prior_live),
                'residual_uncertainty_rows': sum(not self.zero_rho[i] for i in prior_live),
                'dense_crossover': dense}
            try:
                fine = self.masked_refine(dense=dense)
            finally:
                counts = self.view(18, np.uint32, (self.asset.V,)).copy()
                telemetry['bounded_original_rows'] = int(counts.sum())
                telemetry['bounded_original_row_ids'] = list(map(int, np.flatnonzero(counts)))
                telemetry['gpu_seconds'] += self.lib.sec_gpu_seconds(self.handle)
            telemetry['refine_dispatch_seconds'] = fine['dispatch_seconds']
            telemetry['refined_contender_count'] = fine['count']
            refined_live = self.validate_live(fine)
            if fine['count'] == 1:
                telemetry = merge_refinement_telemetry(telemetry, None)
                return SampleResult(fine['token'], 'certified', 'certified_real_head', self.asset.certificate_id,
                                    {**telemetry, 'sample_seconds': perf_counter() - started}, None)
            telemetry['completed_native_phase'] = 'masked_refine'
            prior_live = refined_live
            prior_bounds = self.view(7, np.float32, (self.asset.V, 2))
            telemetry['fallback_reason'] = 'remaining logit arithmetic or noise uncertainty'
        except (PreservingFallback, InterruptedSample) as error:
            telemetry['fallback_reason'] = str(error)
            status_words = getattr(error, 'status_words', ())
            telemetry['failure_status_words'] = list(status_words)
            if status_words and prior_live is None:
                telemetry.update(packed_scan_rows=self.asset.V, hidden_transfer_bytes=self.asset.d * 4,
                                 norm_evaluations_per_group=1, gpu_seconds=self.lib.sec_gpu_seconds(self.handle))
        if prior_live is None:
            tapes = {i: TapeCursor(TapeKey(seed, sample_id, i, 'gumbel', 1), 0, b'') for i in self.asset.support_row_ids}
            result = shortlist_gumbel(self.cpu_oracle, h, self.asset, tapes, bits)
        else:
            tapes, state = self._continuation(h, sample_id, seed, bits, prior_live, prior_bounds)
            state['native_handoff'] = {'completed_phase': telemetry.get('completed_native_phase', 'packed_scan'),
                'cpu_tapes': 'same-key reconstruction; native consumed prefix not exported',
                'completed_gpu_seconds': telemetry['gpu_seconds']}
            result = _gumbel('shortlist_gumbel', self.cpu_oracle, h, self.asset, tapes, bits, state)
        telemetry = merge_refinement_telemetry(telemetry, result.telemetry)
        telemetry['sample_seconds'] = perf_counter() - started
        return replace(result, telemetry=telemetry)


def merge_refinement_telemetry(prior, refinement):
    """Physical GPU+CPU reads and distinct IDs are different quantities."""
    telemetry = dict(prior)
    exact = 0 if refinement is None else refinement['original_row_reads']
    bounded = telemetry.get('bounded_original_rows', 0)
    cpu_ids = [] if refinement is None else refinement['distinct_original_rows']
    gpu_ids = telemetry.get('bounded_original_row_ids', [])
    telemetry.update(exact_refinement_rows=exact, original_row_reads=bounded + exact,
                     distinct_original_rows_count=len(set(gpu_ids).union(cpu_ids)),
                     repeated_original_rows=bounded + exact - len(set(gpu_ids).union(cpu_ids)))
    if refinement is not None:
        telemetry['refinement'] = refinement
    return telemetry
