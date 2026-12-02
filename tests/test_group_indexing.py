"""Closed integer control changes addresses neither at boundaries nor padding."""
import numpy as np
import pytest
from dataclasses import replace
from test_baselines import certified_tiny_asset
from test_selective_gumbel import FixtureOracle


def test_unknown_indexing_is_rejected_before_native_allocation(certified_tiny_asset, monkeypatch):
    from sec.retained_runtime import RetainedRuntime
    from sec.selective_runtime import SelectiveRuntime
    asset, _, _ = certified_tiny_asset
    oracle = FixtureOracle(asset); oracle.prepare_sketch()
    def allocation(*args):
        raise AssertionError('invalid indexing reached native allocation')
    monkeypatch.setattr(RetainedRuntime, '__init__', allocation)
    with pytest.raises(ValueError, match='group_indexing'):
        SelectiveRuntime(asset, {'group_indexing':'shift_everything'}, oracle)


@pytest.mark.parametrize('group', [32,64])
def test_shift_integer_identity_for_all_uint32_indices(group):
    # Euclidean quotient: j = q*2**s+r, 0<=r<2**s. Both operations
    # discard exactly these s low bits. Exhaust all remainders at boundary,
    # padding and largest uint32 quotients, plus every practical coordinate.
    shift = {32:5,64:6}[group]
    indices = np.unique(np.concatenate((np.arange(65537,dtype=np.uint64),
        np.arange(2**32-2*group,2**32,dtype=np.uint64))))
    assert np.array_equal(indices//group, indices>>shift)


@pytest.mark.parametrize('bits', [4,6,8])
@pytest.mark.parametrize('group', [32,64])
@pytest.mark.parametrize('rows', [1,2,4,8])
def test_device_indexing_matches_bitwise_intervals_status_masks_reads(bits, group, rows):
    from sec.qualification_cases import native_case
    from sec.selective_runtime import SelectiveRuntime
    asset, hidden = native_case(d=group+1,bits=bits,group_size=group)
    # Three rows additionally exercise inactive SIMD tail lanes for rows2/4/8.
    asset = replace(asset, V=3, original_rows=asset.original_rows[:3],
        packed_codes=asset.packed_codes[:3], scales=asset.scales[:3],
        affine_biases=asset.affine_biases[:3], residual_norm_up=asset.residual_norm_up[:3],
        output_bias=asset.output_bias[:3], support_row_ids=(0,1,2))
    oracle = FixtureOracle(asset); oracle.prepare_sketch()
    runtimes = []
    try:
        for choice in ('division','shift'):
            runtimes.append(SelectiveRuntime(asset, {'qualification_mode':True,
                'rows_per_group':rows,'group_indexing':choice},oracle))
        assert runtimes[0].method_binding_id != runtimes[1].method_binding_id
        for state in (hidden, -hidden, np.zeros_like(hidden)):
            snapshots=[]
            for runtime in runtimes:
                snapshots.append([])
                for phase in ('packed','refined'):
                    result = runtime.packed_scan(state,2**64-1,2**100+7,0x3f800000,debug=True) if phase=='packed' else runtime.masked_refine(debug=True)
                    snapshots[-1].append((result['logits'].tobytes(),result['scores'].tobytes(),
                        result['count'],result['token'],result['contenders'].tobytes(),
                        runtime.view(9,np.uint32,(asset.V+asset.d_padded//group,)).tobytes(),
                        runtime.view(18,np.uint32,(asset.V,)).tobytes()))
            assert snapshots[0] == snapshots[1]
        from sec.numerics_contract import PreservingFallback
        tiny=hidden.copy();tiny[0]=np.nextafter(np.float32(0),np.float32(1))
        for state,temperature in ((tiny,0x3f800000),(hidden.astype(np.float64),0x3f800000),
                                  (hidden,1),(np.full_like(hidden,np.finfo(np.float32).max),0x3f800000)):
            failures=[]
            for runtime in runtimes:
                with pytest.raises(PreservingFallback) as caught:
                    runtime.packed_scan(state,3,9,temperature)
                failures.append((str(caught.value),getattr(caught.value,'status_words',())))
            assert failures[0]==failures[1]
    finally:
        for runtime in runtimes:runtime.close()


def test_native_dispatch_rejects_mismatched_selector(certified_tiny_asset):
    from sec.selective_runtime import SelectiveRuntime
    asset,hidden,_=certified_tiny_asset
    oracle=FixtureOracle(asset);oracle.prepare_sketch()
    runtime=SelectiveRuntime(asset,{'qualification_mode':True,'group_indexing':'shift'},oracle)
    try:
        for selector in (1,7,5 if asset.group_size==64 else 6):
            runtime.params[14]=selector
            with pytest.raises(RuntimeError,match='command failed'):
                runtime.packed_scan(hidden,3,9,0x3f800000)
    finally:runtime.close()
