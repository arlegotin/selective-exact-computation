"""Losing a second local contender must change a visible certificate outcome."""
import numpy as np
import pytest
from sec.methods import prepare_method
from sec.methods.dense_certified import retain_contenders
from test_baselines import certified_tiny_asset,cpu_oracle


def test_all_local_contenders_including_equality_and_worst_case():
    scores=np.array([[5,6],[0,10],[5,5],[-4,-1],[2,8],[3,9],[4,8],[5,7]],np.float32)
    local,global_ids=retain_contenders(scores,4)
    assert local==(0,1,2,4,5,6,7)
    assert global_ids==(0,1,2,4,5,6,7)
    local,global_ids=retain_contenders(np.zeros((129,2),np.float32),4)
    assert local==global_ids==tuple(range(129))


def test_fused_retains_all_local_interval_contenders(certified_tiny_asset,cpu_oracle):
    asset,h,config=certified_tiny_asset
    dense=prepare_method('dense_certified',asset,config,cpu_oracle)
    fused=prepare_method('dense_fused',asset,config,cpu_oracle)
    a=dense.sample(h,sample_id=9,rng_seed=3,temperature_f32_bits=0x3f800000)
    b=fused.sample(h,sample_id=9,rng_seed=3,temperature_f32_bits=0x3f800000)
    assert a.status==b.status=='certified'
    assert a.token_id==b.token_id


def test_retained_simd_runtime_encloses_original_and_preserves_tapes(certified_tiny_asset,cpu_oracle):
    from sec.retained_runtime import RetainedRuntime
    from sec.contracts import TapeKey,TapeCursor
    from sec.random_tape import gumbel_interval
    from fractions import Fraction as F
    a,h,c=certified_tiny_asset
    runtime=RetainedRuntime(a,{'qualification_mode':True,'rows_per_group':4})
    try:
        for fused in (False,True):
            scan=runtime.scan(h,9,3,0x3f800000,fused=fused)
            exact=cpu_oracle.exact_dyadic_rows(h,tuple(range(a.V)),a)
            for i in range(a.V):
                assert F(float(scan['logits'][i,0]))<=exact[i]<=F(float(scan['logits'][i,1]))
                noise,_=gumbel_interval(TapeCursor(TapeKey(3,9,i,'gumbel',1),0,b''),128)
                assert F(float(scan['scores'][i,0]))<=exact[i]+noise.lo
                assert F(float(scan['scores'][i,1]))>=exact[i]+noise.hi
            assert tuple(scan['contenders'])==retain_contenders(scan['scores'],4)[1]
        assert runtime.memory['original_replica_bytes']==a.V*a.d*2
    finally:runtime.close()


def test_device_all_overlap_retains_every_row_and_domain_is_preserving(certified_tiny_asset):
    import pytest
    from sec.retained_runtime import RetainedRuntime
    from sec.numerics_contract import PreservingFallback
    a,h,c=certified_tiny_asset
    runtime=RetainedRuntime(a,{'qualification_mode':True,'rows_per_group':4})
    try:
        runtime.view(5,np.float32,(2*64*4096,2))[:]=[-100,100]
        for fused in (False,True):
            scan=runtime.scan(h,9,3,0x3f800000,fused=fused)
            assert scan['count']==a.V and scan['contenders'].tolist()==list(range(a.V))
        tiny=np.nextafter(np.float32(0),np.float32(1))
        with pytest.raises(PreservingFallback):runtime.scan(np.array([tiny,0],np.float32),9,3,0x3f800000,fused=True)
        with pytest.raises(PreservingFallback):runtime.scan(h,9,3,1,fused=True)
        with pytest.raises(ValueError):runtime.sample('dense_fused',None,h,9,3,0x3f800000)
    finally:runtime.close()


@pytest.fixture(scope='module')
def admitted_runtime_config(tmp_path_factory):
    from sec.qualify_baselines import qualify_runtime
    root=tmp_path_factory.mktemp('retained-admission')
    record=qualify_runtime(root)
    return {'qualification_manifest':str(root/'runtime-qualification.json'),'qualification_id':record['qualification_id']}


def test_prepared_snapshot_survives_caller_mutation_and_owns_cpu_refinement(certified_tiny_asset,admitted_runtime_config):
    from dataclasses import replace
    from sec.oracles import CpuHeadOracle
    from sec.contracts import TapeCursor,TapeKey
    from sec.samplers_cpu import dense_gumbel
    a,h,c=certified_tiny_asset
    rows=np.tile(np.array([2.0**100,-2.0**100],np.float32),(a.V,1))
    a=replace(a,original_rows=rows);h=np.ones(2,np.float32);oracle=CpuHeadOracle(a)
    tapes={i:TapeCursor(TapeKey(3,9,i,'gumbel',1),0,b'') for i in a.support_row_ids}
    expected=dense_gumbel(oracle,h,a,tapes,0x3f800000)
    method=prepare_method('dense_fused',a,admitted_runtime_config,oracle)
    rows[:]=0;rows[0,0]=np.float32(2.0**110)
    result=method.sample(h,9,3,0x3f800000)
    assert result.status=='certified' and result.token_id==expected.token_id
    assert result.telemetry['exact_refinement_rows']==a.V
    fallback=method.sample(h.astype(np.float64),9,3,0x3f800000)
    assert fallback.status=='certified' and fallback.token_id==expected.token_id
    assert np.shares_memory(method.runtime.original,method.runtime.cpu_oracle.asset.original_rows)
    assert not method.runtime.cpu_oracle.asset.original_rows.flags.writeable
    assert method.runtime.memory['original_replica_bytes']==a.V*a.d*2
    method.runtime.close()


def test_ordinary_retained_draw_uses_no_mpfr_or_exact_rows(certified_tiny_asset,admitted_runtime_config,monkeypatch):
    from dataclasses import replace
    from sec.oracles import CpuHeadOracle
    import sec.random_tape as random
    a,h,c=certified_tiny_asset
    rows=np.zeros((a.V,2),np.float32);rows[0,0]=1024
    a=replace(a,original_rows=rows)
    method=prepare_method('dense_certified',a,admitted_runtime_config,CpuHeadOracle(a))
    def forbidden(*args,**kwargs):raise AssertionError('ordinary dense draw entered CPU exact/MPFR path')
    monkeypatch.setattr(CpuHeadOracle,'exact_dyadic_rows',forbidden)
    monkeypatch.setattr(random,'gumbel_interval',forbidden)
    result=method.sample(h,9,3,0x3f800000)
    assert result.status=='certified' and result.token_id==0
    assert result.telemetry['bounded_original_rows']==a.V and result.telemetry['exact_refinement_rows']==0
    method.runtime.close()


def test_borrowed_snapshot_rejects_use_after_runtime_close(certified_tiny_asset):
    from sec.retained_runtime import RetainedRuntime
    a,h,c=certified_tiny_asset
    runtime=RetainedRuntime(a,{'qualification_mode':True})
    borrowed=runtime.cpu_oracle;runtime.close()
    with pytest.raises(ValueError,match='closed'):
        borrowed._validate(h,(),borrowed.asset)
    with pytest.raises(ValueError,match='closed'):
        borrowed.exact_dyadic_rows(h,(0,),borrowed.asset)


@pytest.mark.parametrize('operation',['scan','sample','view','synchronize'])
def test_closed_runtime_rejects_access_before_buffers(certified_tiny_asset,operation):
    from sec.retained_runtime import RetainedRuntime
    a,h,c=certified_tiny_asset
    class ForbiddenStorage:
        def __setitem__(self,key,value):raise AssertionError('closed params accessed')
        def __getattr__(self,name):raise AssertionError('closed native library accessed')
    # No freed storage is dereferenced, even when the regression is present.
    runtime=object.__new__(RetainedRuntime)
    runtime.handle=None;runtime.asset=a;runtime.admission='admitted'
    runtime.source_oracle=None;runtime.cpu_oracle=None
    runtime.params=ForbiddenStorage();runtime.lib=ForbiddenStorage()
    operations={
        'scan':lambda:runtime.scan(h,9,3,0x3f800000,fused=True),
        'sample':lambda:runtime.sample('dense_fused',None,h,9,3,0x3f800000),
        'view':lambda:runtime.view(0,np.uint32,(16,)),
        'synchronize':runtime.synchronize,
    }
    with pytest.raises(ValueError,match='closed'):operations[operation]()


@pytest.mark.parametrize('check_closed_sample',[False,True])
def test_close_is_idempotent_and_prepared_method_rebuilds_closed_cache(certified_tiny_asset,admitted_runtime_config,monkeypatch,check_closed_sample):
    from sec.oracles import CpuHeadOracle
    a,h,c=certified_tiny_asset;oracle=CpuHeadOracle(a)
    method=prepare_method('dense_fused',a,admitted_runtime_config,oracle)
    runtime=method.runtime
    expected=method.sample(h,9,3,0x3f800000)
    runtime.close()
    def forbidden(*args,**kwargs):raise AssertionError('access attempted after close')
    # Replace both saved params and native entry points before probing old code.
    class ForbiddenStorage:
        __setitem__=forbidden
        __getattr__=forbidden
    monkeypatch.setattr(runtime,'params',ForbiddenStorage())
    monkeypatch.setattr(runtime,'lib',ForbiddenStorage())
    runtime.close()
    if check_closed_sample:
        with pytest.raises(ValueError,match='closed'):
            method.sample(h,9,3,0x3f800000)
    rebuilt=prepare_method('dense_fused',a,admitted_runtime_config,oracle)
    try:
        assert rebuilt.runtime is not runtime and rebuilt.runtime.handle is not None
        result=rebuilt.sample(h,9,3,0x3f800000)
        assert result.status=='certified' and result.token_id==expected.token_id
        shared=prepare_method('dense_certified',a,admitted_runtime_config,oracle)
        assert shared.runtime is rebuilt.runtime
    finally:rebuilt.runtime.close()


def test_custom_refinement_must_explicitly_bind_snapshot(certified_tiny_asset,cpu_oracle,admitted_runtime_config):
    from sec.oracles import CpuHeadOracle
    from dataclasses import replace
    a,h,c=certified_tiny_asset
    with pytest.raises(TypeError,match='custom refinement'):
        prepare_method('dense_fused',a,admitted_runtime_config,cpu_oracle)
    class Tracing(CpuHeadOracle):
        def __init__(self,a,reads):super().__init__(a);self.reads=reads
        def bind_prepared_snapshot(self,snapshot):return Tracing(snapshot,self.reads)
        def exact_dyadic_rows(self,h,rows,a):
            self.reads.extend(rows);return super().exact_dyadic_rows(h,rows,a)
    weights=np.tile(np.array([2.0**100,-2.0**100],np.float32),(a.V,1))
    a=replace(a,original_rows=weights);reads=[]
    method=prepare_method('dense_fused',a,admitted_runtime_config,Tracing(a,reads))
    assert method.sample(np.ones(2,np.float32),9,3,0x3f800000).status=='certified'
    assert sorted(reads)==list(range(a.V))
    method.runtime.close()


def test_sticky_fallback_counts_gpu_scan_and_repeated_cpu_original_reads(certified_tiny_asset,admitted_runtime_config):
    from dataclasses import replace
    from sec.oracles import CpuHeadOracle
    a,h,c=certified_tiny_asset
    rows=np.zeros((a.V,a.d),np.float32);rows[:,0]=np.float32(2.0**127)
    a=replace(a,original_rows=rows)
    method=prepare_method('dense_fused',a,admitted_runtime_config,CpuHeadOracle(a))
    result=method.sample(np.array([4,0],np.float32),9,3,0x3f800000)
    assert result.status=='certified'
    assert result.telemetry['bounded_original_rows']==a.V
    assert result.telemetry['exact_refinement_rows']==a.V
    assert result.telemetry['original_row_reads']==2*a.V
    assert result.telemetry['distinct_original_rows_count']==a.V
    before_scan=method.sample(np.array([4,0],np.float64),9,3,0x3f800000)
    assert before_scan.telemetry['bounded_original_rows']==0
    assert before_scan.telemetry['original_row_reads']==a.V
    method.runtime.close()


def test_gpu_partial_cpu_resume_preserves_outer_counters_and_excludes_wait(certified_tiny_asset,admitted_runtime_config,monkeypatch):
    from dataclasses import replace
    import json
    from sec.oracles import CpuHeadOracle
    from sec.progress import preserve_completed_work
    import sec.methods.dense_certified as dense_module
    a,h,c=certified_tiny_asset
    rows=np.tile(np.array([2.0**100,-2.0**100],np.float32),(a.V,1));a=replace(a,original_rows=rows)
    clock={'now':10**9};reads=[]
    class Interrupted(CpuHeadOracle):
        def __init__(self,a):super().__init__(a);self.once=True
        def bind_prepared_snapshot(self,snapshot):return Interrupted(snapshot)
        def exact_dyadic_rows(self,h,ids,a):
            if self.once:
                self.once=False;partial=super().exact_dyadic_rows(h,ids[:2],a)
                reads.extend(ids[:2]);error=MemoryError('partial CPU refinement after completed GPU scan')
                preserve_completed_work(error,exact_rows=partial);raise error
            reads.extend(ids);clock['now']+=0.01
            return super().exact_dyadic_rows(h,ids,a)
    method=prepare_method('dense_fused',a,admitted_runtime_config,Interrupted(a))
    h=np.ones(2,np.float32);first=method.sample(h,9,3,0x3f800000)
    assert first.status=='unresolved' and first.telemetry['original_row_reads']==a.V+2
    first=replace(first,resume_state=json.loads(json.dumps(first.resume_state)))
    monkeypatch.setattr(dense_module,'perf_counter',lambda:clock['now'])
    resumed=method.resume(first,h)
    assert resumed.status=='certified'
    assert resumed.telemetry['original_row_reads']==2*a.V
    assert resumed.telemetry['distinct_original_rows_count']==a.V
    assert resumed.telemetry['runtime_qualification_id']==first.telemetry['runtime_qualification_id']
    assert resumed.telemetry['sample_seconds']==pytest.approx(first.telemetry['sample_seconds']+0.01,abs=1e-6)
    assert sorted(reads)==list(range(a.V))
    method.runtime.close()
    with pytest.raises(ValueError,match='closed'):
        method.resume(first,h)


@pytest.mark.parametrize('mismatch',['actual_build','manifest_header'])
def test_runtime_rejects_artifacts_outside_canonical_admission(certified_tiny_asset,admitted_runtime_config,tmp_path,monkeypatch,mismatch):
    import copy,json
    from pathlib import Path
    import sec.retained_runtime as runtime_module
    a,h,c=certified_tiny_asset
    config=dict(admitted_runtime_config)
    if mismatch=='actual_build':
        cache,build=runtime_module.build_runtime();changed=copy.deepcopy(build)
        changed['artifacts']['runtime.metallib']='0'*64
        monkeypatch.setattr('sec.runtime_admission.read_existing_runtime_build',lambda:(cache,changed))
    else:
        record=json.loads(Path(config['qualification_manifest']).read_text())
        record['build_artifacts']['runtime.metallib']='0'*64
        path=tmp_path/'grafted-qualification.json';path.write_text(json.dumps(record))
        config['qualification_manifest']=str(path)
    with pytest.raises(ValueError,match='artifact|identity'):
        runtime_module.RetainedRuntime(a,config)


@pytest.mark.parametrize('field',['identity','build_id','artifact_set','audit'])
def test_retained_build_cache_rejects_corrupt_metadata(tmp_path,monkeypatch,field):
    import json,shutil
    import sec.runtime_build as build_module
    cache,record=build_module.build_runtime()
    root=tmp_path/'repository';metal=root/'sec'/'metal';metal.mkdir(parents=True)
    for name in ('interval_ops.metal','dense_fused.metal','selective.metal','retained_runtime.mm'):
        shutil.copy2(build_module.ROOT/'sec'/'metal'/name,metal/name)
    copied=root/'.cache'/'retained-metal'/record['build_id'];copied.mkdir(parents=True)
    for name in record['artifacts']:shutil.copy2(cache/name,copied/name)
    if field=='identity':record['identity']['physical_threads_per_row']=1
    elif field=='build_id':record['build_id']='0'*64
    elif field=='artifact_set':record['artifacts'].pop('runtime.metallib')
    else:record['audit']={}
    (copied/'build.json').write_text(json.dumps(record))
    monkeypatch.setattr(build_module,'ROOT',root)
    with pytest.raises(ValueError,match='cache'):
        build_module.build_runtime()
