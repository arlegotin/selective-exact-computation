"""Same logical draw survives domain and explicitly forced path changes."""
import numpy as np
import pytest
from sec.methods import prepare_method
from test_baselines import certified_tiny_asset
from test_selective_gumbel import FixtureOracle


@pytest.mark.parametrize('bits,dtype',[(1,np.float32),(0x3f800000,np.float64),(0x3f800000,np.float32)])
def test_cpu_fallback_couples_with_original_dense(certified_tiny_asset,bits,dtype):
    a,h,c=certified_tiny_asset
    config={**c,'temperature_f32_bits':bits}
    oracle=FixtureOracle(a)
    selective=prepare_method('selective_gumbel',a,config,oracle)
    dense=prepare_method('dense_certified',a,config,oracle)
    for sample in range(5):
        actual=selective.sample(h.astype(dtype),sample,3,bits)
        expected=dense.sample(h.astype(dtype),sample,3,bits)
        assert actual.status=='certified' and actual.token_id==expected.token_id


def test_nan_hidden_returns_failure_evidence_without_token(certified_tiny_asset):
    a,h,c=certified_tiny_asset
    method=prepare_method('selective_gumbel',a,c,FixtureOracle(a))
    h=h.copy();h[0]=np.nan
    result=method.sample(h,0,0,0x3f800000)
    assert result.status=='invalid' and result.token_id is None
    assert result.telemetry['failure_bundle']['sample_id']==0

from test_dense_fused import admitted_runtime_config


@pytest.mark.parametrize('path',['cpu','dense','masked_dense'])
def test_forced_device_transitions_keep_same_token(certified_tiny_asset,admitted_runtime_config,path):
    a,h,_=certified_tiny_asset
    cfg={**admitted_runtime_config,'test_mode':True}
    if path=='masked_dense':cfg['forced_dense_threshold']=0
    else:cfg['force_path']=path
    selective=prepare_method('dispatched_selective_gumbel',a,cfg,FixtureOracle(a))
    dense=prepare_method('dense_certified',a,admitted_runtime_config,FixtureOracle(a))
    try:
        for sample in range(6):
            result=selective.sample(h,sample,3,0x3f800000)
            expected=dense.sample(h,sample,3,0x3f800000)
            assert result.status=='certified' and result.token_id==expected.token_id
            assert result.telemetry['forced_path']==path
    finally:selective.runtime.close();dense.runtime.close()


@pytest.mark.parametrize('kind',['subnormal_temperature','extra_precision','overflow'])
def test_gpu_domain_fallback_preserves_original_value(certified_tiny_asset,admitted_runtime_config,kind):
    from dataclasses import replace
    from sec.certificates import _immutable
    a,h,_=certified_tiny_asset
    bits=1 if kind=='subnormal_temperature' else 0x3f800000
    if kind=='extra_precision':
        h=h.astype(np.float64);h[0]+=2**-40
    if kind=='overflow':
        original=np.full((a.V,a.d),2.0**126,np.float32)
        a=replace(a,original_rows=_immutable(original),affine_biases=np.full_like(a.affine_biases,2.0**126),
                  residual_norm_up=np.zeros_like(a.residual_norm_up))
        h=np.array([8,-8],np.float32)
    cfg={**admitted_runtime_config,'temperature_f32_bits':bits}
    method=prepare_method('selective_gumbel',a,cfg,FixtureOracle(a))
    dense=prepare_method('dense_certified',a,{'backend':'cpu_reference','temperature_f32_bits':bits},FixtureOracle(a))
    try:
        result=method.sample(h,9,3,bits)
        expected=dense.sample(h,9,3,bits)
        assert result.status=='certified' and result.token_id==expected.token_id
        assert result.telemetry['fallback_reason']
        assert result.telemetry['bounded_original_rows']==0
        assert result.telemetry['packed_scan_rows']==(a.V if kind=='overflow' else 0)
    finally:method.runtime.close()


def test_gpu_cpu_resume_retains_reads_binding_and_elapsed(certified_tiny_asset,admitted_runtime_config,monkeypatch):
    from dataclasses import replace
    import json
    from sec.progress import preserve_completed_work
    import sec.methods.selective_gumbel as module
    a,h,_=certified_tiny_asset
    # Nonzero residual means the cancellation genuinely needs original rows.
    original=np.tile(np.array([2.0**100,-2.0**100],np.float32),(a.V,1))
    a=replace(a,original_rows=original,affine_biases=np.full_like(a.affine_biases,2.0**100),
              residual_norm_up=np.full_like(a.residual_norm_up,2.0**102))
    h=np.ones(2,np.float32);reads=[];clock={'now':10**9}
    class Interrupted(FixtureOracle):
        def __init__(self,asset):super().__init__(asset,reads);self.once=True
        def bind_prepared_snapshot(self,snapshot):return Interrupted(snapshot)
        def exact_dyadic_rows(self,h,ids,asset):
            if self.once:
                self.once=False
                partial=super().exact_dyadic_rows(h,ids[:2],asset)
                error=MemoryError('partial exact rows')
                preserve_completed_work(error,exact_rows=partial)
                raise error
            clock['now']+=0.01
            return super().exact_dyadic_rows(h,ids,asset)
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,Interrupted(a))
    try:
        first=method.sample(h,9,3,0x3f800000)
        assert first.status=='unresolved' and first.telemetry['original_row_reads']==a.V+2
        first=replace(first,resume_state=json.loads(json.dumps(first.resume_state)))
        monkeypatch.setattr(module,'perf_counter',lambda:clock['now'])
        resumed=method.resume(first,h)
        assert resumed.status=='certified'
        assert resumed.telemetry['original_row_reads']==2*a.V
        assert resumed.telemetry['distinct_original_rows_count']==a.V
        assert resumed.telemetry['repeated_original_rows']==a.V
        assert resumed.telemetry['sample_seconds']==pytest.approx(first.telemetry['sample_seconds']+0.01,abs=1e-6)
        assert sorted(reads)==list(range(a.V))
        assert resumed.telemetry['method_binding_id']==first.telemetry['method_binding_id']
    finally:method.runtime.close()
    with pytest.raises(ValueError,match='closed'):method.resume(first,h)


@pytest.mark.parametrize('failure',['empty','intersection','nan','counter','rows'])
def test_runtime_failure_never_emits_token(certified_tiny_asset,admitted_runtime_config,monkeypatch,failure):
    a,h,_=certified_tiny_asset
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,FixtureOracle(a))
    scan=method.runtime.packed_scan
    def faulty(*args,**kwargs):
        result=scan(*args,**kwargs)
        if failure=='empty':result['count']=0
        if failure=='rows':
            result['count']=2;result['contenders']=np.array([a.V,a.V])
        if failure=='intersection':
            method.runtime.view(7,np.float32,(a.V,2))[:]=[1000,1001]
            method.runtime.view(10,np.uint32,(a.V,))[:]=1
            result['count']=a.V;result['contenders']=np.arange(a.V)
        return result
    monkeypatch.setattr(method.runtime,'packed_scan',faulty)
    if failure=='nan':h=np.array([np.nan,0],np.float32)
    try:
        result=method.sample(h,2**64 if failure=='counter' else 9,3,0x3f800000)
        assert result.status=='invalid' and result.token_id is None
        assert result.telemetry['failure_bundle']
    finally:method.runtime.close()


def test_static_subnormal_original_falls_back_on_frozen_target(certified_tiny_asset,admitted_runtime_config):
    from dataclasses import replace
    from sec.certificates import _immutable
    a,h,_=certified_tiny_asset
    original=a.original_rows.copy();original[0,0]=1
    a=replace(a,original_rows=original)
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,FixtureOracle(a))
    # Use the prepared selective snapshot directly as the independent dense target.
    from sec.contracts import TapeKey,TapeCursor
    from sec.samplers_cpu import dense_gumbel
    tapes={i:TapeCursor(TapeKey(3,9,i,'gumbel',1),0,b'') for i in a.support_row_ids}
    wanted=dense_gumbel(method.oracle,h,method.asset,tapes,0x3f800000)
    original[0,0]=0x7f7f
    result=method.sample(h,9,3,0x3f800000)
    assert result.status=='certified' and result.token_id==wanted.token_id
    assert method.runtime is None and result.telemetry['static_fallback_reason']


def test_selective_closed_cache_rebuilds_and_old_method_rejects(certified_tiny_asset,admitted_runtime_config):
    a,h,_=certified_tiny_asset;oracle=FixtureOracle(a)
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,oracle)
    other=prepare_method('dispatched_selective_gumbel',a,admitted_runtime_config,oracle)
    assert other.runtime is method.runtime
    dense=prepare_method('dense_fused',a,admitted_runtime_config,oracle)
    assert dense.runtime is method.runtime
    method.runtime.close()
    with pytest.raises(ValueError,match='closed'):method.sample(h,9,3,0x3f800000)
    fresh=prepare_method('selective_gumbel',a,admitted_runtime_config,oracle)
    try:
        assert fresh.runtime is not method.runtime
        assert fresh.sample(h,9,3,0x3f800000).status=='certified'
    finally:fresh.runtime.close()


def test_cpu_resume_rejects_different_frozen_bias_before_refinement(certified_tiny_asset):
    from dataclasses import replace
    from sec.certificates import _immutable
    a,h,c=certified_tiny_asset
    class Interrupted(FixtureOracle):
        def sketch_intervals(self,h,asset):
            from sec.contracts import LogitIntervals
            return LogitIntervals(asset.support_row_ids,np.full(asset.V,-10.),np.full(asset.V,10.),'loose-valid',True)
        def exact_dyadic_rows(self,h,ids,asset):raise MemoryError('before exact query')
    first=prepare_method('selective_gumbel',a,c,Interrupted(a)).sample(h,9,3,0x3f800000)
    assert first.status=='unresolved'
    changed=replace(a,output_bias=_immutable(np.full(a.V,-.125,np.float32)))
    oracle=FixtureOracle(changed)
    method=prepare_method('selective_gumbel',changed,c,oracle)
    with pytest.raises(ValueError,match='target.*binding|binding.*mismatch'):
        method.resume(first,h)
    assert oracle.reads==[]


@pytest.mark.parametrize('domain',['extra_precision','subnormal_temperature'])
def test_forced_dense_domain_fallback_repeated_resume_counts_only_executed_rows(certified_tiny_asset,admitted_runtime_config,monkeypatch,domain):
    from dataclasses import asdict
    import json
    from sec.contracts import SampleResult,TapeCursor,TapeKey
    from sec.progress import preserve_completed_work
    from sec.samplers_cpu import dense_gumbel
    from sec.oracles import CpuHeadOracle
    import sec.methods.selective_gumbel as module
    a,h,_=certified_tiny_asset
    bits=1 if domain=='subnormal_temperature' else 0x3f800000
    if domain=='extra_precision':
        h=h.astype(np.float64);h[0]+=2**-40
    clock={'now':0.0};remaining={'interruptions':2};reads=[]
    class Interrupted(FixtureOracle):
        def __init__(self,asset):super().__init__(asset,reads)
        def bind_prepared_snapshot(self,snapshot):return Interrupted(snapshot)
        def exact_dyadic_rows(self,h,ids,asset):
            clock['now']+=0.01
            if remaining['interruptions']:
                remaining['interruptions']-=1
                partial=super().exact_dyadic_rows(h,ids[:1],asset)
                error=MemoryError('completed one original row before interruption')
                preserve_completed_work(error,exact_rows=partial)
                raise error
            return super().exact_dyadic_rows(h,ids,asset)
    cfg={**admitted_runtime_config,'test_mode':True,'force_path':'dense','temperature_f32_bits':bits}
    method=prepare_method('dispatched_selective_gumbel',a,cfg,Interrupted(a))
    monkeypatch.setattr(module,'perf_counter',lambda:clock['now'])
    try:
        result=method.sample(h,9,3,bits)
        for count in (1,2,a.V):
            assert result.status==('certified' if count==a.V else 'unresolved')
            telemetry=result.telemetry
            assert telemetry['bounded_original_rows']==0
            assert telemetry['bounded_original_row_ids']==[]
            assert telemetry['original_row_reads']==count
            assert telemetry['distinct_original_rows_count']==count
            assert telemetry['repeated_original_rows']==0
            assert telemetry['sample_seconds']==pytest.approx(0.03 if count==a.V else count*.01)
            if count!=a.V:
                result=SampleResult(**json.loads(json.dumps(asdict(result))))
                clock['now']+=1000
                result=method.resume(result,h)
        tapes={i:TapeCursor(TapeKey(3,9,i,'gumbel',1),0,b'') for i in a.support_row_ids}
        expected=dense_gumbel(CpuHeadOracle(method.asset),h,method.asset,tapes,bits)
        assert result.token_id==expected.token_id
        assert sorted(reads)==list(range(a.V))
    finally:method.runtime.close()
