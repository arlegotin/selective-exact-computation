"""S0 production real-log-mass envelope, rebuilt inside every sample timer."""
from dataclasses import replace
from fractions import Fraction
from time import perf_counter
from sec.exact_codec import encode_fraction, decode_fraction
from sec.contracts import Interval
from sec.intervals_cpu import exact_fraction
from sec.oracles import RealHeadLogMassOracle
from sec.mass_tapes import mass_tapes
from sec.mass_controls import run_real
from sec.methods.adaptive_gumbel import GumbelMethod


class LogMassMethod(GumbelMethod):
    def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
        start=perf_counter();self.check(h,temperature_f32_bits)
        source=RealHeadLogMassOracle(h,self.asset,temperature_f32_bits,head_oracle=self.oracle)
        box=self.oracle.sketch_intervals(h,self.asset)
        if not box.valid or set(box.row_ids)!=set(self.asset.support_row_ids):raise ValueError('invalid/incomplete log-mass envelope')
        by_id={i:(exact_fraction(lo)/source.temperature,exact_fraction(hi)/source.temperature) for i,lo,hi in zip(box.row_ids,box.lower,box.upper)}
        lower=tuple(Interval(by_id[i][0],by_id[i][0]) for i in range(self.asset.V))
        upper=tuple(Interval(by_id[i][1],by_id[i][1]) for i in range(self.asset.V))
        tapes=mass_tapes(rng_seed,sample_id)
        setup=perf_counter()-start
        result=run_real(self.method_id,lower,upper,source,tapes)
        if result.resume_state is not None:
            result.resume_state['baseline_context']={'temperature_f32_bits':temperature_f32_bits,
                'lower':[encode_fraction(x.lo) for x in lower],'upper':[encode_fraction(x.hi) for x in upper]}
        return replace(result,certificate_id=self.asset.certificate_id,telemetry={**result.telemetry,'method_id':self.method_id,
            'state_setup_seconds':setup,'sample_seconds':perf_counter()-start,'mass_semantics':'real_log_mass'})

    def resume(self,result,h):
        if result.status!='unresolved' or not result.resume_state:raise ValueError('unfinished real-log draw required')
        start=perf_counter();state=result.resume_state;context=state['baseline_context']
        bits=context['temperature_f32_bits'];self.check(h,bits)
        source=RealHeadLogMassOracle(h,self.asset,bits,head_oracle=self.oracle)
        lower=tuple(Interval(decode_fraction(x),decode_fraction(x)) for x in context['lower'])
        upper=tuple(Interval(decode_fraction(x),decode_fraction(x)) for x in context['upper'])
        setup=perf_counter()-start
        resumed=run_real(self.method_id,lower,upper,source,state)
        return replace(resumed,certificate_id=self.asset.certificate_id,telemetry={**resumed.telemetry,
            'method_id':self.method_id,'state_setup_seconds':setup,'resume_seconds':perf_counter()-start,
            'sample_seconds':result.telemetry.get('sample_seconds',result.telemetry['elapsed_seconds'])+perf_counter()-start,'mass_semantics':'real_log_mass'})
