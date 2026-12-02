"""R22 factory: static preparation is separate from every timed state/draw."""
from sec.config import temperature_route


def prepare_method(method_id, asset, config, oracle):
    names={'approx_q4','approx_q6','approx_q8','native_dense','dense_certified','dense_fused','squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel','selective_gumbel','dispatched_selective_gumbel'}
    if method_id not in names:
        raise ValueError('unknown method')
    if getattr(oracle,'asset',asset) is not asset:
        raise ValueError('oracle asset mismatch')
    if set(asset.support_row_ids)!=set(range(asset.V)):
        raise ValueError('baseline qualification requires full original support')
    if config.get('certificate_id',asset.certificate_id)!=asset.certificate_id:
        raise ValueError('certificate ID mismatch')
    if tuple(config.get('support_row_ids',asset.support_row_ids))!=asset.support_row_ids:
        raise ValueError('support mismatch')
    temperature_route(config.get('temperature_f32_bits',0x3f800000))
    if method_id.startswith('approx_q'):
        from sec.methods.approximate import ApproximateHead
        return ApproximateHead(method_id,asset,config,oracle)
    if method_id=='native_dense':
        from sec.methods.native_dense import NativeDense
        adapter=getattr(oracle,'adapter',None)
        if adapter is None:raise ValueError('native_dense requires the retained native adapter on oracle.adapter')
        if (adapter.manifest.get('weight_sha256')!=asset.weight_sha256 or
            tuple(adapter.support_row_ids)!=tuple(range(asset.V)) or
            adapter.source_identity['tokenizer_sha256']!=asset.vocabulary_sha256):
            raise ValueError('native original target mismatch')
        class BoundNativeDense(NativeDense):
            def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
                if temperature_f32_bits!=config.get('temperature_f32_bits',0x3f800000):
                    raise ValueError('native temperature target mismatch')
                return super().sample(h,sample_id,rng_seed,temperature_f32_bits)
        return BoundNativeDense(adapter,config.get('logits_dtype','bfloat16'),config.get('compiled',True))
    if method_id in ('selective_gumbel','dispatched_selective_gumbel'):
        from sec.methods.selective_gumbel import SelectiveGumbel
        return SelectiveGumbel(method_id,asset,config,oracle)
    if method_id in ('dense_certified','dense_fused'):
        from sec.methods.dense_certified import DenseCertified
        return DenseCertified(method_id,asset,config,oracle)
    if not hasattr(oracle,'require_immutable_target'):
        raise TypeError('CPU control oracle must expose require_immutable_target')
    oracle.require_immutable_target()
    if getattr(oracle,'_packed_asset',None) is None and hasattr(oracle,'prepare_sketch'):
        oracle.prepare_sketch()
    if method_id in ('squeeze','residual_race'):
        from sec.methods.squeeze import LogMassMethod
        return LogMassMethod(method_id,asset,config,oracle)
    from sec.methods.adaptive_gumbel import GumbelMethod
    return GumbelMethod(method_id,asset,config,oracle)
