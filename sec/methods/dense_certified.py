"""D1/D2 scan every original row, then refine only surviving intervals."""
from dataclasses import replace
from time import perf_counter
import numpy as np
from sec.methods.adaptive_gumbel import GumbelMethod
from sec.contracts import TapeKey,TapeCursor
from sec.samplers_cpu import dense_gumbel


def retain_contenders(scores,tile_rows):
    if type(tile_rows) is not int or tile_rows<=0:raise ValueError('positive tile size required')
    scores=np.asarray(scores)
    if scores.ndim!=2 or scores.shape[1]!=2 or not len(scores) or np.any(np.isnan(scores)) or np.any(scores[:,0]>scores[:,1]):
        raise ValueError('ordered score intervals required')
    local=[]
    for start in range(0,len(scores),tile_rows):
        tile=scores[start:start+tile_rows]
        local.extend(start+int(i) for i in np.flatnonzero(tile[:,1]>=max(tile[:,0])))
    maximum=max(scores[:,0])
    return tuple(local),tuple(i for i in local if scores[i,1]>=maximum)


def _retain_dense_context(result,telemetry):
    if result.resume_state is not None:
        result.resume_state['dense_context']={k:v for k,v in telemetry.items() if k!='refinement'}
    return replace(result,telemetry=telemetry)


class DenseCertified(GumbelMethod):
    def __init__(self,method_id,asset,config,oracle):
        super().__init__(method_id,asset,config,oracle)
        self.runtime=None;self.static_fallback_reason=None
        if config.get('backend')=='cpu_reference':
            oracle.require_immutable_target()
        else:
            from sec.retained_runtime import RetainedRuntime
            from sec.artifacts import canonical_sha256
            key=canonical_sha256(config)
            cache=getattr(oracle,'_retained_dense_runtimes',{})
            if key in cache and cache[key].handle is None:
                del cache[key]
            from sec.numerics_contract import PreservingFallback
            if key not in cache:
                try:cache[key]=RetainedRuntime(asset,config,oracle)
                except PreservingFallback as error:
                    from sec.certificates import _immutable
                    snapshot=replace(asset,original_rows=_immutable(asset.original_rows),
                        output_bias=None if asset.output_bias is None else _immutable(asset.output_bias))
                    if not hasattr(oracle,'bind_prepared_snapshot'):
                        raise TypeError('custom refinement oracle requires explicit snapshot adapter')
                    self.oracle=oracle.bind_prepared_snapshot(snapshot)
                    self.asset=snapshot
                    self.static_fallback_reason=str(error)
                    return
            oracle._retained_dense_runtimes=cache
            self.runtime=cache[key]
    def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
        if self.runtime is not None:self.runtime.require_open()
        start=perf_counter();self.check(h,temperature_f32_bits)
        if self.runtime is not None:
            result=self.runtime.sample(self.method_id,self.oracle,h,sample_id,rng_seed,temperature_f32_bits)
            return _retain_dense_context(result,{**result.telemetry,'sample_seconds':perf_counter()-start})
        tapes={i:TapeCursor(TapeKey(rng_seed,sample_id,i,'gumbel',1),0,b'') for i in self.asset.support_row_ids}
        setup=perf_counter()-start
        result=dense_gumbel(self.oracle,h,self.asset,tapes,temperature_f32_bits)
        return _retain_dense_context(result,{**result.telemetry,'method_id':self.method_id,'backend':'cpu_exact_reference',
            'bounded_original_rows':0,'exact_refinement_rows':result.telemetry['original_row_reads'],
            'distinct_original_rows_count':result.telemetry['original_row_reads'],
            'state_setup_seconds':setup,'sample_seconds':perf_counter()-start,'static_fallback_reason':self.static_fallback_reason})
    def resume(self,result,h):
        if self.runtime is not None:self.runtime.require_open()
        from sec.samplers_cpu import resume_gumbel
        if result.status!='unresolved' or not result.resume_state:raise ValueError('unfinished dense draw required')
        prior=result.resume_state.get('dense_context')
        if prior is None or prior['method_id']!=self.method_id:raise ValueError('dense continuation method binding mismatch')
        if self.runtime is not None and prior.get('method_binding_id')!=self.runtime.method_binding_id:
            raise ValueError('dense continuation runtime/target binding mismatch')
        started=perf_counter();self.check(h,result.resume_state['temperature_f32_bits'])
        oracle,asset=(self.oracle,self.asset) if self.runtime is None else (self.runtime.cpu_oracle,self.runtime.asset)
        resumed=resume_gumbel(result,oracle,h,asset)
        exact=resumed.telemetry['original_row_reads'];bounded=prior['bounded_original_rows']
        telemetry={**prior,'refinement':resumed.telemetry,'exact_refinement_rows':exact,'original_row_reads':bounded+exact,
            'distinct_original_rows_count':asset.V if bounded else exact,
            'sample_seconds':prior['sample_seconds']+perf_counter()-started}
        return _retain_dense_context(resumed,telemetry)
    def synchronize(self):
        if self.runtime is not None:self.runtime.synchronize()
