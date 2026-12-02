"""Original-body request boundaries over unchanged prepared sampling methods.

Request recovery reconstructs identical body calls, never substitutes a new
random draw for an unfinished head. Full hashes are diagnostic except when
needed to verify an actual portable pending draw. Durable step writes belong
to the measured request boundary; no stage sum substitutes for wall latency.
"""
from dataclasses import asdict, replace
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4
import numpy as np
from sec.artifacts import canonical_sha256, publish_json
from sec.contracts import SampleResult
from sec.resume import method_binding, validate_resume, validate_sample_identity, file_binding


def step_identity(sample_id, step):
    return int(canonical_sha256(['decode-step-v1', sample_id, step])[:16], 16)


def validate_workload(policy):
    if policy['kind'] not in ('natural_eos', 'fixed_work_replay', 'body_interleaved'):
        raise ValueError('explicit decode workload required')
    if any(type(policy[k]) is not int or policy[k] < 1 for k in ('max_new_tokens', 'context_limit')):
        raise ValueError('positive finite workload/context policy required')
    if policy['kind'] == 'body_interleaved' and policy['max_new_tokens'] != 1:
        raise ValueError('body-interleaved endpoint requires one completed draw')
    if policy.get('batch_size', 1) != 1:
        raise ValueError('only batch size 1 is implemented')
    if ('prefill_chunk_lengths' in policy) == ('prefill_chunk_size' in policy):
        raise ValueError('exactly one frozen prefill segmentation policy required')
    if 'prefill_chunk_size' in policy:
        if type(policy['prefill_chunk_size']) is not int or policy['prefill_chunk_size'] < 1:
            raise ValueError('positive prefill chunk size required')
    elif (not policy['prefill_chunk_lengths'] or any(type(n) is not int or n < 1 for n in policy['prefill_chunk_lengths'])
          or sum(policy['prefill_chunk_lengths']) > policy['context_limit']):
        raise ValueError('invalid exact prefill call segmentation/context')
    if policy['cache_policy'] != 'fresh_full_kv' or policy['instrumentation'] != 'separate_correctness_pass':
        raise ValueError('unsupported cache/instrumentation policy')
    if not policy['eos_token_ids'] or any(type(t) is not int or t < 0 for t in policy['eos_token_ids']):
        raise ValueError('actual EOS support required')


def prefill_chunks(policy, prompt_length):
    """Resolve the frozen segmentation without padding, truncation or guessing."""
    validate_workload(policy)
    if type(prompt_length) is not int or not 0 < prompt_length <= policy['context_limit']:
        raise ValueError('prompt exceeds frozen context')
    if 'prefill_chunk_lengths' in policy:
        if sum(policy['prefill_chunk_lengths']) != prompt_length:
            raise ValueError('prompt differs from frozen prefill call segmentation')
        return list(policy['prefill_chunk_lengths'])
    size = policy['prefill_chunk_size']
    return [min(size, prompt_length-start) for start in range(0, prompt_length, size)]


class MLXBody:
    """Own the explicit GPU stream and CPU preserving snapshot stream."""
    def __init__(self, adapter):
        import mlx.core as mx
        self.adapter = adapter
        self.source_identity = adapter.source_identity
        self.stream = mx.default_stream(mx.gpu)
        self.cpu_stream = mx.default_stream(mx.cpu)

    def new_cache(self):
        return self.adapter.new_cache()

    def forward(self, ids, cache):
        import mlx.core as mx
        with mx.stream(self.stream):
            hidden = self.adapter.final_hidden(mx.array([ids], dtype=mx.int32), cache)[0, -1]
        self.synchronize(hidden, cache)
        if hidden.dtype != mx.bfloat16:
            raise ValueError('original BF16 hidden required')
        return hidden

    def synchronize(self, hidden=None, cache=None):
        import mlx.core as mx
        if hidden is not None:
            arrays = [hidden]
            for layer in cache or []:
                arrays.extend(v for v in layer.state[:2] if v is not None)
            mx.eval(*arrays)
        mx.synchronize(self.stream)
        mx.synchronize(self.cpu_stream)

    def snapshot(self, hidden, cache):
        import mlx.core as mx
        def array(value):
            # BF16 bit patterns, including subnormals; no numerical cast.
            words = value.view(mx.uint16, stream=self.cpu_stream)
            mx.eval(words)
            result = {'dtype':str(value.dtype), 'shape':list(value.shape), 'words':words.tolist()}
            return canonical_sha256(result)
        self.synchronize(hidden, cache)
        kv = []
        offsets = []
        for layer in cache:
            keys, values = layer.keys_and_values()
            offsets.append(layer.offset)
            kv.append({'class':type(layer).__name__, 'offset':layer.offset,
                       'keys':array(keys), 'values':array(values)})
        if len(set(offsets)) != 1:
            raise ValueError('unequal KV layer offsets')
        result = {'body_hash':array(hidden), 'kv_hash':canonical_sha256(kv), 'offset':offsets[0]}
        self.synchronize()
        return result

    def resources(self, cache):
        import resource
        import mlx.core as mx
        from sec.controls import kv_ownership
        return {'kv':kv_ownership(cache),'mlx_active_bytes':mx.get_active_memory(),
            'mlx_cache_bytes':mx.get_cache_memory(),'mlx_peak_bytes':mx.get_peak_memory(),
            'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'scope':'separate correctness pass after body/head completion; allocator peaks are process cumulative'}


def validate_request_checkpoint(result, identity):
    state = result.resume_state
    validate_resume(state['identity'], identity)
    request = state['request']
    if request['step'] != len(request['accepted_token_ids']):
        raise ValueError('pending request step/history mismatch')
    step = {**identity, 'sample_id':step_identity(identity['sample_id'], request['step'])}
    if state['step_identity'] != step:
        raise ValueError('pending step tape identity mismatch')
    if state['head_result']['certificate_id']!=result.certificate_id or state['head_result']['guarantee']!=result.guarantee:
        raise ValueError('pending head certificate/target mismatch')
    validate_sample_identity(SampleResult(**state['head_result']), step)


class DecodeMethod:
    """A complete original-body request represented explicitly in telemetry.

    The outer scalar is only the final token for transaction compatibility;
    it never represents the multi-token outcome used for trajectory agreement.
    """
    record_kind = 'complete_integrated_request'
    timing_scope = 'complete original-body request including prefill, all required heads, scalar tokens, owned streams and durable step journals'

    def __init__(self, head, body, policy, *, journal=None, diagnostic=False):
        validate_workload(policy)
        self.head, self.body, self.policy = head, body, policy
        self.method_id, self.guarantee = head.method_id, head.guarantee
        self.asset = getattr(head, 'asset', None)
        self.config = {'head':getattr(head, 'config', {}), 'decode_workload':policy, 'diagnostic':diagnostic}
        self.head_binding=method_binding(head)
        self.binding_id = canonical_sha256({'head':self.head_binding, 'body':body.source_identity, 'policy':policy})
        self.journal = Path(journal) if journal is not None else None
        self.diagnostic = diagnostic
        self._hidden = self._cache = None

    def synchronize(self):
        self.body.synchronize(self._hidden, self._cache)
        self.head.synchronize()

    def _publish(self, invocation, event):
        if self.journal is None:
            return None
        path = self.journal / invocation / (str(event['step']) + '-' + event['phase'] + '.json')
        publish_json(path, event)
        return file_binding(path)

    def _reconstruct(self, prompt, accepted):
        cache = self.body.new_cache()
        offset = 0
        for length in prefill_chunks(self.policy, len(prompt)):
            hidden = self.body.forward(prompt[offset:offset+length], cache)
            offset += length
        for token in accepted:
            hidden = self.body.forward([token], cache)
        self._hidden, self._cache = hidden, cache
        return hidden, cache

    def sample(self, h, sample_id, rng_seed, temperature_f32_bits):
        return self._run(h, {'sample_id':sample_id, 'rng_seed':rng_seed,
                             'temperature_f32_bits':temperature_f32_bits})

    def resume(self, result, h):
        validate_request_checkpoint(result, result.resume_state['identity'])
        if result.resume_state['head_binding']!=method_binding(self.head):raise ValueError('pending head target binding changed')
        if self.asset is not None and result.certificate_id!=self.asset.certificate_id:raise ValueError('pending certificate changed')
        return self._run(h, result.resume_state['identity'], pending=result)

    def _run(self, h, identity, pending=None):
        prompt = [int(v) for v in h]
        chunks = prefill_chunks(self.policy, len(prompt))
        start = monotonic_ns()
        invocation = uuid4().hex
        accepted, times, body_hashes, kv_hashes, history_hashes, tape_ids, offsets = [], [], [], [], [], [], []
        recovery = None
        records = []
        parent = self._publish(invocation, {'phase':'request','step':-1,'identity':identity,'prompt_ids':prompt,
            'policy':self.policy,'prefill_chunk_lengths':chunks,'body_source':self.body.source_identity,'head_binding':self.head_binding,
            'producer_protocol':self.config.get('producer_protocol')})
        pending_head = None
        if pending is not None:
            state = pending.resume_state
            request = state['request']
            if request['prompt_ids'] != prompt or request['policy'] != self.policy:
                raise ValueError('request reconstruction input changed')
            if request.get('prefill_chunk_lengths', self.policy.get('prefill_chunk_lengths')) != chunks:
                raise ValueError('request reconstruction segmentation changed')
            accepted = list(request['accepted_token_ids'])
            trace = request['trajectory']
            records = list(trace['step_records'])
            for binding in records:
                if file_binding(Path(binding['path']))!=binding:raise ValueError('request step journal changed')
            times, body_hashes, kv_hashes = list(trace['step_times']), list(trace['body_hashes']), list(trace['kv_hashes'])
            history_hashes, tape_ids, offsets = list(trace['history_hashes']), list(trace['tape_ids']), list(trace['kv_offsets'])
            hidden, cache = self._reconstruct(prompt, accepted)
            snapshot = self.body.snapshot(hidden, cache)
            if snapshot != request['snapshot']:
                raise ValueError('pending body/KV reconstruction mismatch')
            recovery = {'replay_ns':monotonic_ns()-start, 'reconstructed_offset':snapshot['offset'],
                        'known_prior_request_seconds':pending.telemetry['elapsed_seconds'],
                        'unknown_suffix_seconds':None, 'scope':'diagnostic continuation; whole request/block replay still required'}
            pending_head = SampleResult(**state['head_result'])
            prefill_ns = trace['prefill_ns']
        else:
            hidden, cache = self._reconstruct(prompt, [])
            prefill_ns = monotonic_ns()-start
        ttft_ns = None
        while True:
            step = len(accepted)
            step_key = {**identity, 'sample_id':step_identity(identity['sample_id'], step)}
            body_start = monotonic_ns()
            if step and pending_head is None:
                hidden = self.body.forward([accepted[-1]], cache)
                self._hidden = hidden
            body_ns = monotonic_ns()-body_start if step else 0
            self.body.synchronize(hidden, cache)
            snapshot = self.body.snapshot(hidden, cache) if self.diagnostic else None
            record = self._publish(invocation, {'phase':'pending', 'step':step, 'identity':identity, 'step_identity':step_key,
                'prompt_ids':prompt, 'policy':self.policy, 'accepted_token_ids':accepted,
                'head_state':'not_entered; killed suffix unknown', 'snapshot':snapshot,'parent':parent})
            if record is not None:records.append(record)
            head_start = monotonic_ns()
            if pending_head is None:
                result = self.head.sample(hidden, step_key['sample_id'], identity['rng_seed'], identity['temperature_f32_bits'])
            else:
                result = self.head.resume(pending_head, hidden)
                pending_head = None
            self.head.synchronize()
            head_ns = monotonic_ns()-head_start
            if result.status not in ('certified', 'native_finite'):
                if result.status != 'unresolved':
                    return result
                snapshot = snapshot or self.body.snapshot(hidden, cache)
                trajectory = {'step_records':records,'step_times':times, 'prefill_ns':prefill_ns, 'body_hashes':body_hashes,
                    'kv_hashes':kv_hashes, 'history_hashes':history_hashes, 'tape_ids':tape_ids, 'kv_offsets':offsets}
                state = {'phase':'decode_request_v1', 'identity':identity, 'step_identity':step_key,'head_binding':self.head_binding,
                    'head_result':asdict(result), 'request':{'prompt_ids':prompt, 'policy':self.policy, 'prefill_chunk_lengths':chunks,
                    'accepted_token_ids':accepted, 'step':step, 'snapshot':snapshot, 'trajectory':trajectory}}
                self._publish(invocation, {'phase':'unfinished', 'step':step, 'resume_state':state})
                return SampleResult(None, 'unresolved', result.guarantee, result.certificate_id,
                    {**result.telemetry,'elapsed_seconds':(monotonic_ns()-start)/1e9, 'head':result.telemetry, 'recovery':recovery}, state)
            if result.guarantee!=self.guarantee:raise ValueError('per-step head guarantee changed')
            if self.asset is not None and result.guarantee=='certified_real_head' and result.certificate_id!=self.asset.certificate_id:raise ValueError('per-step certificate changed')
            token = int(result.token_id)
            if token < 0 or (self.asset is not None and token >= self.asset.V):
                raise ValueError('sample outside original support')
            tape_ids.append(step_key)
            offsets.append(len(prompt)+step)
            history_hashes.append(canonical_sha256(prompt+accepted) if self.diagnostic else None)
            body_hashes.append(snapshot['body_hash'] if snapshot else None)
            kv_hashes.append(snapshot['kv_hash'] if snapshot else None)
            accepted.append(token)
            times.append({'body_ns':body_ns, 'head_ns':head_ns, 'head_telemetry':result.telemetry})
            record = self._publish(invocation, {'phase':'accepted', 'step':step, 'identity':identity,
                'step_identity':step_key, 'token_id':token, 'status':result.status, 'certificate_id':result.certificate_id,'parent':parent})
            if record is not None:records.append(record)
            times[-1]['decode_ns']=monotonic_ns()-body_start
            if ttft_ns is None:
                ttft_ns = monotonic_ns()-start
            if self.policy['kind'] == 'natural_eos' and token in self.policy['eos_token_ids']:
                reason = 'natural_eos'; break
            if len(accepted) == self.policy['max_new_tokens']:
                reason = 'fixed_work_complete' if self.policy['kind'] != 'natural_eos' else 'length_censored'; break
            if len(prompt)+len(accepted) >= self.policy['context_limit']+1:
                reason = 'context_censored'; break
        self.synchronize()
        elapsed = monotonic_ns()-start
        resource_record=self.body.resources(cache) if self.diagnostic and hasattr(self.body,'resources') else None
        trajectory = {'step_records':records,'token_ids':accepted, 'body_hashes':body_hashes, 'kv_hashes':kv_hashes,
            'history_hashes':history_hashes, 'tape_ids':tape_ids, 'kv_offsets':offsets,
            'memory':resource_record,'memory_missing_reason':None if resource_record else 'memory profiling belongs to separate correctness pass; fixture bodies may expose no counters',
            'step_times':times, 'prefill_ns':prefill_ns, 'ttft_ns':ttft_ns, 'request_ns':elapsed,
            'decode_ns':elapsed-prefill_ns, 'sampled_eos_steps':[i for i,t in enumerate(accepted) if t in self.policy['eos_token_ids']],
            'termination':reason, 'generated_length':len(accepted), 'workload':self.policy, 'prefill_chunk_lengths':chunks,
            'hash_scope':'separate correctness pass' if self.diagnostic else 'not collected in primary timing',
            'timing_scope':'monotonic request span including original body, required head, scalar consumption, all owned streams and durable step writes',
            'stage_scope':'nested diagnostic spans; do not sum into request latency'}
        return replace(result, telemetry={'trajectory':trajectory, 'recovery':recovery})
