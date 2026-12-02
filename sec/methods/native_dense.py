"""D0 stock native head and untruncated finite categorical sampling."""
from __future__ import annotations
import struct
import hashlib
from sec.config import temperature_route
from sec.contracts import SampleResult


class NativeDense:
    method_id = 'D0'
    guarantee = 'empirical_only'

    def __init__(self, adapter, logits_dtype='bfloat16', compiled=True):
        if logits_dtype not in ('bfloat16', 'float32'):
            raise ValueError('unsupported native logits configuration')
        self.adapter = adapter
        self.logits_dtype = logits_dtype
        self.compiled = compiled
        self._graphs = {}

    def sample(self, h, sample_id, rng_seed, temperature_f32_bits):
        temperature_route(temperature_f32_bits)
        if type(sample_id) is not int or type(rng_seed) is not int or sample_id < 0 or rng_seed < 0:
            raise ValueError('nonnegative sample and seed required')
        import mlx.core as mx
        temperature = struct.unpack('>f', struct.pack('>I', temperature_f32_bits))[0]
        key_bytes = hashlib.sha256(f'sec-native-v1|{rng_seed}|{sample_id}'.encode()).digest()
        key = mx.array(struct.unpack('>II', key_bytes[:8]), dtype=mx.uint32)
        if temperature_f32_bits not in self._graphs:
            def categorical(state, random_key):
                logits = self.adapter.native_logits(state).reshape(-1)
                if self.logits_dtype == 'float32':
                    logits = logits.astype(mx.float32)
                if temperature_f32_bits != 0x3f800000:
                    logits = logits.astype(mx.float32) / mx.array(temperature, dtype=mx.float32)
                return mx.random.categorical(logits, key=random_key)
            self._graphs[temperature_f32_bits] = mx.compile(categorical) if self.compiled else categorical
        token = self._graphs[temperature_f32_bits](h, key)
        mx.eval(token)
        mx.synchronize()
        token_id = int(token.item())
        return SampleResult(token_id, 'native_finite', self.guarantee, None,
                            {'method_id': self.method_id, 'logits_dtype': self.logits_dtype, 'compiled': self.compiled,
                             'law': 'MLX native finite categorical; stock BF16 projection; full vocabulary; no truncation; no real-law certificate',
                             'consumer_boundary': 'host_scalar_token_and_status_all_streams_complete'}, None)

    def resume(self, result, h):
        state = result.resume_state
        if result.status != 'unresolved' or not state or state.get('phase') != 'not_entered':
            raise ValueError('native continuation requires original pre-call identity; no native cursor exists')
        identity = state['identity']
        return self.sample(h, identity['sample_id'], identity['rng_seed'], identity['temperature_f32_bits'])

    def synchronize(self):
        import mlx.core as mx
        mx.synchronize()
