"""Selective certificates retain equality, original identity and read causes."""
from dataclasses import replace
from fractions import Fraction as F
import numpy as np
import pytest
from sec.contracts import LogitIntervals
from sec.methods import prepare_method
from sec.oracles import CpuHeadOracle
from test_baselines import certified_tiny_asset


def test_equality_is_retained_without_inventing_a_winner():
    from sec.methods.selective_gumbel import safe_contenders, strict_winner
    scores = LogitIntervals((0, 1), np.array([1., 0.]), np.array([2., 1.]), "fixture", True)
    assert safe_contenders(scores) == (0, 1)
    assert strict_winner(scores) is None
    separated = LogitIntervals((17, 3), np.array([2., 0.]), np.array([3., 1.]), "fixture", True)
    assert safe_contenders(separated) == (17,)
    assert strict_winner(separated) == 17


@pytest.mark.parametrize('lo,hi,valid', [([], [], True), ([float('nan')], [1], True), ([2], [1], True), ([0], [1], False)])
def test_invalid_scores_never_return_a_point(lo,hi,valid):
    from sec.methods.selective_gumbel import safe_contenders, strict_winner
    scores=LogitIntervals(tuple(range(len(lo))),np.array(lo),np.array(hi),'fixture',valid)
    for operation in (safe_contenders,strict_winner):
        with pytest.raises(ValueError):operation(scores)


class FixtureOracle(CpuHeadOracle):
    """Exact independently proved fixture; production assets use disk certificates."""
    def __init__(self, asset, reads=None):
        super().__init__(asset)
        self.reads=[] if reads is None else reads
    def prepare_sketch(self):
        from sec.certificates import _immutable
        from sec.pack import decode_codes
        from sec.oracles import prepared_target_fingerprint
        a=self.asset
        target=prepared_target_fingerprint(a)
        q=decode_codes(a.packed_codes,a.bits,a.d_padded)
        for i in range(a.V):
            w=self._row(i)
            for g in range(a.d_padded//a.group_size):
                squared=sum((F(float(w[j]))-(F(float(a.scales[i,g]))*int(q[i,j])+F(float(a.affine_biases[i,g]))))**2
                    for j in range(g*a.group_size,min((g+1)*a.group_size,a.d)))
                assert squared<=F(float(a.residual_norm_up[i,g]))**2
        packed=replace(a,packed_codes=_immutable(a.packed_codes),scales=_immutable(a.scales),affine_biases=_immutable(a.affine_biases),residual_norm_up=_immutable(a.residual_norm_up))
        self.seal_prepared_sketch(packed,target)
    def bind_prepared_snapshot(self,snapshot):
        return FixtureOracle(snapshot,self.reads)
    def exact_dyadic_rows(self,h,rows,asset):
        self.reads.extend(rows)
        return super().exact_dyadic_rows(h,rows,asset)


@pytest.mark.parametrize('name',['selective_gumbel','dispatched_selective_gumbel'])
def test_cpu_selective_matches_dense_and_preserves_bias_and_row_ids(certified_tiny_asset,name):
    from sec.certificates import _immutable
    a,h,c=certified_tiny_asset
    a=replace(a,output_bias=_immutable(np.array([0,0,0,0,0,0,0,64],np.float32)))
    oracle=FixtureOracle(a)
    method=prepare_method(name,a,c,oracle)
    dense=prepare_method('dense_certified',a,c,oracle)
    for state in (h,-h):
        for sample in range(4):
            result=method.sample(state,sample,31,0x3f800000)
            expected=dense.sample(state,sample,31,0x3f800000)
            assert result.status=='certified' and result.token_id==expected.token_id==7
            assert result.telemetry['original_row_reads']==0
            assert result.telemetry['dispatch_enabled'] is False


def test_prescreen_thresholds_are_rejected_without_explicit_test_mode(certified_tiny_asset):
    a,h,c=certified_tiny_asset
    with pytest.raises(ValueError,match='test'):
        prepare_method('dispatched_selective_gumbel',a,{**c,'forced_dense_threshold':0},FixtureOracle(a))


@pytest.mark.parametrize('rows_per_group',[1,2,4,8])
def test_device_packed_scan_and_mixed_mask_preserve_enclosures(certified_tiny_asset,rows_per_group):
    from sec.selective_runtime import SelectiveRuntime
    from sec.random_tape import gumbel_interval
    from sec.contracts import TapeKey,TapeCursor
    a,h,_=certified_tiny_asset
    # Seven rows ensures padded tail participation in 2/4/8-row groups.
    a=replace(a,V=7,original_rows=a.original_rows[:7],packed_codes=a.packed_codes[:7],
              scales=a.scales[:7],affine_biases=a.affine_biases[:7],residual_norm_up=a.residual_norm_up[:7],support_row_ids=tuple(range(7)))
    oracle=FixtureOracle(a);oracle.prepare_sketch()
    runtime=SelectiveRuntime(a,{'qualification_mode':True,'rows_per_group':rows_per_group},oracle)
    try:
        scan=runtime.packed_scan(h,9,3,0x3f800000,debug=True)
        exact=oracle.exact_dyadic_rows(h,a.support_row_ids,a)
        for i in range(a.V):
            assert F(float(scan['logits'][i,0]))<=exact[i]<=F(float(scan['logits'][i,1]))
            noise,_=gumbel_interval(TapeCursor(TapeKey(3,9,i,'gumbel',1),0,b''),128)
            assert F(float(scan['scores'][i,0]))<=exact[i]+noise.lo
            assert F(float(scan['scores'][i,1]))>=exact[i]+noise.hi
        for active in ((),(3,),(0,2,3,6),tuple(range(7))):
            runtime.packed_scan(h,9,3,0x3f800000,debug=True)
            runtime.view(10,np.uint32,(a.V,))[:]=0
            runtime.view(10,np.uint32,(a.V,))[list(active)]=1
            refined=runtime.masked_refine(debug=True)
            assert tuple(np.flatnonzero(runtime.view(18,np.uint32,(a.V,))))==active
            assert set(refined['contenders']).issubset(active)
            for i in active:
                assert F(float(refined['logits'][i,0]))<=exact[i]<=F(float(refined['logits'][i,1]))
        assert runtime.memory['gathered_original_bytes']==0
    finally:runtime.close()

from test_dense_fused import admitted_runtime_config


@pytest.mark.parametrize('group_indexing',['division','shift'])
def test_selective_actual_scan_matches_d1_d2_and_fresh_states(certified_tiny_asset,admitted_runtime_config,group_indexing):
    admitted_runtime_config={**admitted_runtime_config,'group_indexing':group_indexing}
    a,h,_=certified_tiny_asset
    oracle=FixtureOracle(a)
    selective=prepare_method('selective_gumbel',a,admitted_runtime_config,oracle)
    dense=prepare_method('dense_certified',a,admitted_runtime_config,oracle)
    fused=prepare_method('dense_fused',a,admitted_runtime_config,oracle)
    try:
        for state in (h,-h):
            for sample in range(10):
                results=[m.sample(state,sample,3,0x3f800000) for m in (selective,dense,fused)]
                assert all(r.status=='certified' for r in results)
                assert len({r.token_id for r in results})==1
                assert results[0].telemetry['packed_scan_rows']==a.V
                assert results[0].telemetry['original_row_reads']<=a.V
    finally:
        selective.runtime.close();dense.runtime.close()


def test_zero_residual_refines_packed_and_noise_without_originals(certified_tiny_asset,admitted_runtime_config):
    a,h,_=certified_tiny_asset
    original=np.full((a.V,a.d),2.0**100,np.float32)
    a=replace(a,original_rows=original,affine_biases=np.full_like(a.affine_biases,2.0**100),
              residual_norm_up=np.zeros_like(a.residual_norm_up))
    h=np.array([1,-1],np.float32)
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,FixtureOracle(a))
    try:
        # Conservatively widen a table to force an ambiguous first scan.
        method.runtime.view(5,np.float32,(524288,2))[:]=[-100,100]
        result=method.sample(h,9,3,0x3f800000)
        assert result.status=='certified'
        assert result.telemetry['original_row_reads']==0
        assert result.telemetry['refinement']['packed_refinement_rows']
        assert method.runtime.cpu_oracle.reads==[]
    finally:method.runtime.close()


def test_singleton_coarse_certifies_reserved_original_id_without_loads(certified_tiny_asset,admitted_runtime_config):
    a,h,_=certified_tiny_asset
    bias=np.zeros(a.V,np.float32);bias[7]=128
    a=replace(a,output_bias=bias)
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,FixtureOracle(a))
    try:
        # Changes to caller-owned bias must not change the prepared target.
        bias[7]=-1024
        result=method.sample(h,9,3,0x3f800000)
        assert result.status=='certified' and result.token_id==7
        assert result.telemetry['original_row_reads']==0
        assert result.telemetry['coarse_contender_count']==1
    finally:method.runtime.close()


@pytest.mark.parametrize('method,split',[('selective_gumbel','protected'),('unknown','development')])
def test_verifier_rejects_protected_or_unknown_work_before_loading(method,split):
    from sec.verify_method import verify_method
    with pytest.raises(ValueError):verify_method(method,{},split)


def test_development_configuration_keeps_dispatch_disabled():
    from sec.config import load_config
    settings=load_config(__import__('pathlib').Path('configs/sec.yaml'))['sec']['verification']
    assert settings['partition']=='development_only'
    assert settings['dispatch_enabled'] is False
    assert settings['documents']>=2 and settings['repeats']>=1


def test_support_permutation_keeps_underlying_philox_row_ids(certified_tiny_asset,admitted_runtime_config):
    a,h,_=certified_tiny_asset
    a=replace(a,support_row_ids=tuple(reversed(a.support_row_ids)))
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,FixtureOracle(a))
    dense=prepare_method('dense_certified',a,{'backend':'cpu_reference'},FixtureOracle(a))
    try:
        for sample in (0,9,2**64-1):
            actual=method.sample(h,sample,2**100+7,0x3f800000)
            expected=dense.sample(h,sample,2**100+7,0x3f800000)
            assert actual.status=='certified' and actual.token_id==expected.token_id
    finally:method.runtime.close()


@pytest.mark.parametrize('change',[{'certificate_id':'wrong'}, {'support_row_ids':[0]}, {'qualification_id':'wrong'}])
def test_mismatched_hash_or_support_cannot_prepare_a_token(certified_tiny_asset,admitted_runtime_config,change):
    a,h,_=certified_tiny_asset
    with pytest.raises(ValueError):
        prepare_method('selective_gumbel',a,{**admitted_runtime_config,**change},FixtureOracle(a))


def test_known_logits_refine_only_noise_without_original_rows(certified_tiny_asset):
    a,h,c=certified_tiny_asset
    class Known(FixtureOracle):
        def sketch_intervals(self,h,asset):
            assert np.all(h==0)
            return LogitIntervals(asset.support_row_ids,np.zeros(asset.V),np.zeros(asset.V),'exact-zero-hidden',True)
    oracle=Known(a)
    result=prepare_method('selective_gumbel',a,c,oracle).sample(np.zeros_like(h),9,3,0x3f800000)
    assert result.status=='certified' and result.telemetry['original_row_reads']==0
    assert oracle.reads==[]


def test_memory_separates_packed_static_buffers_from_v_scratch(certified_tiny_asset):
    from sec.selective_runtime import SelectiveRuntime
    a,h,_=certified_tiny_asset;oracle=FixtureOracle(a);oracle.prepare_sketch()
    runtime=SelectiveRuntime(a,{'qualification_mode':True,'rows_per_group':4},oracle)
    try:
        assert runtime.memory['packed_replica_bytes']==480
        assert runtime.memory['scratch_bytes']==260
        assert runtime.memory['zero_residual_metadata_bytes']==32
    finally:runtime.close()


@pytest.mark.parametrize('route',['native','static_cpu','closed_rebuild'])
def test_reused_residual_proof_rejects_changed_original_snapshot(certified_tiny_asset,route):
    a,h,_=certified_tiny_asset
    a=replace(a,original_rows=a.original_rows.copy())
    if route=='static_cpu':
        a=replace(a,residual_norm_up=a.residual_norm_up.astype(np.float64),residual_representation='cpu_norm_f64')
    oracle=FixtureOracle(a)
    oracle.prepare_sketch()
    config={} if route=='static_cpu' else {'qualification_mode':True}
    if route=='closed_rebuild':
        initial=prepare_method('selective_gumbel',a,config,oracle)
        initial.runtime.close()
    a.original_rows[7,0]=0x4780
    with pytest.raises(ValueError,match='proof|target|binding'):
        method=prepare_method('selective_gumbel',a,config,oracle)
        if method.runtime is not None:method.runtime.close()


def test_production_verified_context_rejects_changed_original(tmp_path,monkeypatch):
    from test_certificates import fixture_build
    a=fixture_build(tmp_path,monkeypatch)
    oracle=CpuHeadOracle(a,prepare_sketch=True)
    a.original_rows[-1,0]=0x4780
    with pytest.raises(ValueError,match='proof|target|binding'):
        method=prepare_method('selective_gumbel',a,{'qualification_mode':True},oracle)
        method.runtime.close()


@pytest.mark.parametrize('route',['native','static_cpu'])
def test_proof_binding_is_checked_against_newly_owned_snapshot(certified_tiny_asset,monkeypatch,route):
    a,h,_=certified_tiny_asset
    a=replace(a,original_rows=a.original_rows.copy())
    if route=='static_cpu':
        a=replace(a,residual_norm_up=a.residual_norm_up.astype(np.float64),residual_representation='cpu_norm_f64')
    oracle=FixtureOracle(a);oracle.prepare_sketch()
    allocated=[]
    if route=='native':
        from sec.selective_runtime import SelectiveRuntime
        allocation=SelectiveRuntime.extra_buffer_sizes
        def mutate_before_copy(runtime,asset):
            allocated.append(runtime)
            sizes=allocation(runtime,asset)
            a.original_rows[7,0]=0x4780
            return sizes
        monkeypatch.setattr(SelectiveRuntime,'extra_buffer_sizes',mutate_before_copy)
    else:
        import sec.certificates as certificates
        copy=certificates._immutable
        def mutate_before_copy(value):
            if value is a.original_rows:a.original_rows[7,0]=0x4780
            return copy(value)
        monkeypatch.setattr(certificates,'_immutable',mutate_before_copy)
    with pytest.raises(ValueError,match='proof.*binding|proof.*target'):
        prepare_method('selective_gumbel',a,{'qualification_mode':True},oracle)
    if allocated:
        assert allocated[0].handle is None


def test_unbound_cached_proof_is_not_retroactively_trusted(certified_tiny_asset):
    a,h,_=certified_tiny_asset;oracle=FixtureOracle(a);oracle.prepare_sketch()
    del oracle._packed_target_fingerprint
    with pytest.raises(ValueError,match='proof.*binding'):
        prepare_method('selective_gumbel',a,{'backend':'cpu_reference'},oracle)


@pytest.mark.parametrize('route',['native','static_cpu'])
def test_bound_context_never_hashes_originals_per_hidden_state(certified_tiny_asset,admitted_runtime_config,monkeypatch,route):
    import sec.oracles as oracles
    a,h,_=certified_tiny_asset
    if route=='static_cpu':
        a=replace(a,residual_norm_up=a.residual_norm_up.astype(np.float64),residual_representation='cpu_norm_f64')
    method=prepare_method('selective_gumbel',a,admitted_runtime_config,FixtureOracle(a))
    def forbidden(*args):raise AssertionError('per-hidden original hashing or full certificate proof')
    monkeypatch.setattr(oracles,'prepared_target_fingerprint',forbidden)
    import sec.certificates as certificates
    monkeypatch.setattr(certificates,'verify_certificates',forbidden)
    try:
        for hidden in (h,-h):
            result=method.sample(hidden,9,3,0x3f800000)
            assert result.status=='certified'
    finally:
        if method.runtime is not None:method.runtime.close()
