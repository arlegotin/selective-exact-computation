"""Unfloored divergence and owned storage accounting."""
from fractions import Fraction as F
import gmpy2
from sec.controls import divergence_intervals, resource_ledger
from sec.exact_codec import decode_fraction


def test_tiny_probabilities_have_high_precision_kl_tv_enclosures():
    result=divergence_intervals([F(0),F(-1000)],[F(0),F(-1001)],precision_bits=256)
    with gmpy2.context(precision=4096):
        p=gmpy2.exp(-1000)/(1+gmpy2.exp(-1000));q=gmpy2.exp(-1001)/(1+gmpy2.exp(-1001))
        # Stable KL identity avoids rounding log(1-p) to zero.
        kl=p+gmpy2.log1p(gmpy2.exp(-1001))-gmpy2.log1p(gmpy2.exp(-1000))
        tv=p-q
        for key,expected in [('kl',kl),('tv',tv)]:
            lo,hi=map(decode_fraction,result[key]['exact_bounds'])
            assert lo<=F(*expected.as_integer_ratio())<=hi
            assert hi>0
    assert result['probability_floor'] is None


def test_resource_alias_is_charged_once_with_all_other_owned_storage():
    rows=[{'name':name,'allocation_id':identity,'bytes':size} for name,identity,size in [
        ('original','original',100),('refiner','original',100),('sketch','packed',20),
        ('metadata','metadata',12),('table','table',40),('scratch','scratch',8),('kv','kv',16)]]
    ledger=resource_ledger(rows)
    assert ledger['unique_owned_bytes']==196
    assert ledger['hardware_counters'] is None and ledger['hardware_counters_reason']
    assert ledger['resident_bytes'] is None and ledger['resident_bytes_reason']


def test_projection_preserves_exact_affine_and_original_values():
    import numpy as np
    from dataclasses import replace
    from test_baselines import certified_tiny_asset
    from sec.methods.approximate import exact_projection
    a,h,_=certified_tiny_asset.__wrapped__()
    a=replace(a,affine_biases=np.full_like(a.affine_biases,0.25))
    original,approximate=exact_projection(a,h)
    assert original==[F(i%2) for i in range(8)]
    assert approximate==[F(1,4)]*8


def test_approx_factory_rejects_wrong_packed_width():
    import pytest
    from test_baselines import certified_tiny_asset, cpu_oracle
    from sec.methods import prepare_method
    a,h,c=certified_tiny_asset.__wrapped__()
    oracle=cpu_oracle.__wrapped__((a,h,c))
    with pytest.raises(ValueError,match='width'):
        prepare_method('approx_q4',a,c,oracle)


def test_uniform_decoder_uses_same_declared_uniform_and_preserves_tails(tmp_path):
    from sec.build_gumbel_table import build_uniform_prefix_table,verify_table
    from sec.control_mechanisms import UniformPrefixTable
    from sec.contracts import Interval
    build_uniform_prefix_table(tmp_path,prefix_bits=4);verify_table(tmp_path/'manifest.json')
    table=UniformPrefixTable(tmp_path/'manifest.json')
    assert table.enclose(Interval(F(0),F(1,100)))[0]==float('-inf')
    assert table.enclose(Interval(F(99,100),F(1)))[1]==float('inf')
    lo,hi=table.enclose(Interval(F(1,4),F(3,8)))
    from sec.random_tape import gumbel_bounds
    exact=gumbel_bounds(Interval(F(1,4),F(3,8)),256)
    assert F(lo)<=exact.lo<=exact.hi<=F(hi)


def test_common_box_oracle_keeps_original_ids_under_permutation():
    import numpy as np
    from test_baselines import certified_tiny_asset
    from sec.control_mechanisms import FrozenBoxOracle
    a,h,_=certified_tiny_asset.__wrapped__()
    exact=[F(i) for i in range(a.V)]
    oracle=FrozenBoxOracle(a,h,exact,[(x-1,x+1) for x in exact],tuple(reversed(range(a.V))))
    box=oracle.sketch_intervals(h,a)
    assert box.row_ids==tuple(reversed(range(a.V)))
    assert list(box.lower)==list(reversed([x-1 for x in exact]))
    assert oracle.exact_dyadic_rows(h,(1,5),a)=={1:F(1),5:F(5)}
    with __import__('pytest').raises(ValueError,match='hidden'):
        oracle.sketch_intervals(-h,a)


def test_offline_common_box_constructions_match_their_full_references():
    from test_baselines import certified_tiny_asset
    from sec.control_mechanisms import OfflineMethod
    a,h,_=certified_tiny_asset.__wrapped__();exact=[F(i%2) for i in range(a.V)];box=[(x-2,x+2) for x in exact]
    for name,reference in [('squeeze','squeeze'),('residual_race','residual_race'),('gumbel_shortlist_cpu','dense_gumbel'),('adaptive_gumbel','dense_gumbel')]:
        got=OfflineMethod(name,a,h,exact,box).sample(h,4,6,0x3f800000)
        expected=OfflineMethod(reference,a,h,exact,box,full=True).sample(h,4,6,0x3f800000)
        assert got.status=='certified' and got.token_id==expected.token_id
        assert got.telemetry['device_synchronizations']==0
        assert got.telemetry['distinct_original_queries']<=a.V


def test_approximate_factory_uses_normative_empirical_guarantee():
    from test_baselines import certified_tiny_asset,cpu_oracle
    from sec.methods import prepare_method
    a,h,c=certified_tiny_asset.__wrapped__();oracle=cpu_oracle.__wrapped__((a,h,c))
    method=prepare_method('approx_q6',a,c,oracle)
    result=method.sample(h,7,11,0x3f800000);method.synchronize()
    assert result.status=='native_finite' and result.guarantee=='empirical_only'
    assert result.telemetry['target_class']=='approximate_quantized_head'
    assert 0<=result.token_id<a.V


def test_physical_row_permutation_preserves_candidate_values(tmp_path):
    from test_baselines import certified_tiny_asset
    from sec.control_mechanisms import row_permutation_diagnostic
    a,h,_=certified_tiny_asset.__wrapped__()
    result=row_permutation_diagnostic(a,h,[1,3,6],7,tmp_path)
    assert all(row['checksum']==2.0 and row['K']==3 for row in result['records'])
    assert result['extra_mapping_bytes']==a.original_rows.nbytes


def test_table_diagnostic_keeps_enclosure_description_separate_from_guarantee(tmp_path):
    from sec.build_gumbel_table import build_table,build_uniform_prefix_table,verify_table
    from sec.control_mechanisms import table_diagnostic
    uniform=tmp_path/'uniform';dyadic=tmp_path/'dyadic'
    build_uniform_prefix_table(uniform,prefix_bits=4);verify_table(uniform/'manifest.json')
    build_table(dyadic,mantissa_bits=2,table_exponents=4);verify_table(dyadic/'manifest.json')
    result=table_diagnostic(uniform/'manifest.json',7,0,rows=4,dyadic_manifest=dyadic/'manifest.json')
    assert 'guarantee' not in result
    assert result['enclosure_contract']
    assert len(result['records'])==4
    assert result['tail_cases'][0]['bounds'][0]=='-inf'
    assert result['tail_cases'][1]['bounds'][1]=='inf'


def test_kv_ownership_counts_all_live_wrappers_and_shared_owners_once():
    import numpy as np
    from types import SimpleNamespace
    from sec.controls import kv_ownership
    keys=np.zeros((1,1,256,2),np.float32)
    first_values=np.zeros_like(keys);second_values=np.zeros_like(keys)
    first=SimpleNamespace(keys=keys,values=first_values,offset=4)
    second=SimpleNamespace(keys=keys.view(),values=second_values,offset=4)
    result=kv_ownership([first,second,first])
    assert result['cache_count']==2
    assert result['tensor_owner_count']==3
    assert sum(row['bytes'] for row in result['allocations'])==6144
    assert result['cache_geometry'][0]['logical_used_tensor_bytes']==64
    assert result['cache_geometry'][0]['retained_tensor_capacity_bytes']==4096
    assert result['allocated_bytes'] is None and result['allocated_bytes_reason']


def test_gpu_equal_k_access_is_diagnostic_only_and_preserves_strict_sampler(tmp_path):
    from sec.control_mechanisms import gpu_locality_diagnostic
    from sec.qualify_baselines import qualify_runtime
    from sec.selective_runtime import SelectiveRuntime
    from test_baselines import certified_tiny_asset
    from test_selective_gumbel import FixtureOracle
    a,h,_=certified_tiny_asset.__wrapped__()
    admission=qualify_runtime(tmp_path/'admission')
    oracle=FixtureOracle(a);oracle.prepare_sketch()
    config={'qualification_manifest':str(tmp_path/'admission/runtime-qualification.json'),'qualification_id':admission['qualification_id']}
    runtime=SelectiveRuntime(a,config,oracle)
    try:
        before=runtime.selective_sample('selective_gumbel',h,0,7,0x3f800000)
        result=gpu_locality_diagnostic(runtime,h,7,0,repeats=1)
        assert {row['layout'] for row in result['records']}=={'actual','contiguous','random'}
        assert result['K']>0
        assert all(row['original_row_reads']==result['K'] for row in result['records'])
        assert all(row['elapsed_ns']>=0 and row['gpu_seconds']>=0 for row in result['records'])
        assert all('token_id' not in row and 'certificate_id' not in row for row in result['records'])
        assert result['diagnostic_only'] is True
        after=runtime.selective_sample('selective_gumbel',h,0,7,0x3f800000)
        assert before.status==after.status=='certified' and before.token_id==after.token_id
    finally:runtime.close()
