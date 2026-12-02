"""CPU S2/S3 controls over the original Task 3 random tapes."""
from dataclasses import replace
from time import perf_counter
from sec.contracts import TapeCursor,TapeKey
from sec.config import temperature_route
from sec import samplers_cpu


class GumbelMethod:
    guarantee='certified_real_head'
    def __init__(self,method_id,asset,config,oracle):
        self.method_id,self.asset,self.config,self.oracle=method_id,asset,dict(config),oracle
    def check(self,h,bits):
        temperature_route(bits)
        if bits!=self.config.get('temperature_f32_bits',0x3f800000):raise ValueError('temperature target mismatch')
        if h.shape!=(self.asset.d,):raise ValueError('hidden shape mismatch')
    def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
        start=perf_counter();self.check(h,temperature_f32_bits)
        tapes={i:TapeCursor(TapeKey(rng_seed,sample_id,i,'gumbel',1),0,b'') for i in self.asset.support_row_ids}
        setup=perf_counter()-start
        method=samplers_cpu.adaptive_gumbel if self.method_id=='adaptive_gumbel' else samplers_cpu.shortlist_gumbel
        result=method(self.oracle,h,self.asset,tapes,temperature_f32_bits)
        return replace(result,telemetry={**result.telemetry,'method_id':self.method_id,'state_setup_seconds':setup,'sample_seconds':perf_counter()-start})
    def resume(self,result,h):
        if result.status!='unresolved' or not result.resume_state:raise ValueError('unfinished draw required')
        self.check(h,result.resume_state['temperature_f32_bits'])
        start=perf_counter()
        resumed=samplers_cpu.resume_gumbel(result,self.oracle,h,self.asset)
        return replace(resumed,telemetry={**resumed.telemetry,'method_id':self.method_id,
            'sample_seconds':result.telemetry.get('sample_seconds',result.telemetry['elapsed_seconds'])+perf_counter()-start})
    def synchronize(self):pass
