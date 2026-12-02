"""Exact-oracle checks; endpoint containment has no epsilon/tolerance."""
import importlib.util
from fractions import Fraction
import numpy as np
import pytest


def implementation():
    assert importlib.util.find_spec('sec.numerics_contract') is not None, 'numerical contract is missing'
    from sec import numerics_contract
    return numerics_contract


def test_graph_counts_are_actual_lane_graph():
    c = implementation().NumericsContract.for_dimension(576)
    assert (c.K, c.Ndot) == (24, 607)


def test_integer_neighbors_at_ftz_and_max_finite():
    n = implementation()
    for bits, want in [(0, (-2**-126, 2**-126)), (0x00800000, (0, float.fromhex('0x1.000002p-126'))),
                       (0x80800000, (-float.fromhex('0x1.000002p-126'), 0))]:
        lo, hi = n.outward_bits(bits)
        assert (lo, hi) == want
    assert n.outward_bits(0x7f7fffff)[1] == float('inf')


@pytest.mark.parametrize('mode', ['rne', 'rtz', 'rne_ftz', 'rtz_ftz'])
def test_emulated_operation_and_scalar_graphs_enclose_exact(mode):
    implementation()
    from fp32_emulator import check_graph_cases, check_adversarial_graphs
    assert check_graph_cases(mode) > 0
    assert check_adversarial_graphs(mode)=={"enclosures":48,"sticky":2}


def test_device_full_chain_and_preserving_fallback():
    n = implementation()
    from sec.qualification_cases import run_numerical_cases
    counts = run_numerical_cases()
    assert counts['original_enclosures'] > 0
    assert counts['sketch_enclosures'] > 0
    assert counts['score_enclosures'] > 0
    assert counts['preserving_fallbacks'] > 0
    assert counts['sticky_overflow'] > 0


def test_actual_device_matches_exact_emulated_graph():
    n = implementation()
    from sec.qualification_cases import native_case
    from fp32_emulator import emulate
    a,h=native_case(65,6,71)
    for variant in ['operation-wise','scalar-radius']:
        for fine in [False,True]:
            expected,_=emulate(a,h,'rne_ftz',variant,original=fine)
            actual=n._dot_intervals(h,a,a.support_row_ids,variant,original=fine)
            assert actual.tolist()==[[float(v) for v in row] for row in expected]


def test_max_finite_saturation_and_underflow_are_not_hidden():
    implementation()
    from fp32_emulator import Arithmetic, Saturation
    maximum=Fraction(2**24-1)*2**104
    for mode in ['rne','rtz','rne_ftz','rtz_ftz']:
        op=Arithmetic(mode)
        with pytest.raises(Saturation):
            op.point(maximum*2)
        with pytest.raises(Saturation):
            op.point(maximum)
        lo,hi=op.outward(Fraction(1,2**149))
        assert lo<=Fraction(1,2**149)<=hi


def test_qualification_cli_and_source_binding(tmp_path):
    import importlib.util
    assert importlib.util.find_spec('sec.backend_qualification') is not None, 'backend qualification publisher missing'
    from sec.numerics_contract import qualify_backend
    result=qualify_backend({'backend':{'device':'gpu'}},tmp_path)
    assert result['status']=='qualified'
    assert set(result['qualification_ids'])=={'operation-wise','scalar-radius'}
    assert result['checks']['emulator_enclosures']==448
    assert result['checks']['device_graph_matches']>0
    assert result['checks']['metal_random_words']>=128
    from sec.qualification_cases import native_case
    from sec.oracles import CpuHeadOracle
    from sec.numerics_contract import sketch_dot_intervals, original_dot_intervals, PreservingFallback
    a,h=native_case(65,6,37)
    exact=CpuHeadOracle(a).exact_dyadic_rows(h,(3,1),a)
    for qid in result['qualification_ids'].values():
        for evaluate in [sketch_dot_intervals,original_dot_intervals]:
            intervals=evaluate(h,a,(3,1),qid)
            assert intervals.valid and intervals.row_ids==(3,1)
            for index,row in enumerate((3,1)):
                assert Fraction(float(intervals.lower[index]))<=exact[row]<=Fraction(float(intervals.upper[index]))
    # Corrupt a bound source identity: the ID must cease to authorize execution.
    import json
    qid=result['qualification_ids']['scalar-radius']
    path=tmp_path/(qid+'.json')
    record=json.loads(path.read_text())
    record['identity']['python_sources']['pack.py']='0'*64
    path.write_text(json.dumps(record))
    with pytest.raises(PreservingFallback):
        sketch_dot_intervals(h,a,(0,),qid)


def test_sketch_never_reads_original_storage_and_zero_residual_keeps_arithmetic_error():
    from dataclasses import replace
    n=implementation()
    from sec.qualification_cases import native_case
    a,h=native_case(64,6,7)
    # Affine sketch exactly equals constant BF16 original; h causes nonexact dot.
    a=replace(a,scales=np.zeros_like(a.scales),affine_biases=np.full_like(a.affine_biases,1.25),
              residual_norm_up=np.zeros_like(a.residual_norm_up),original_rows=np.full_like(a.original_rows,1.25),
              output_bias=np.zeros(4,np.float32))
    class NoReads(np.ndarray):
        __module__ = "numpy"
        def __getitem__(self,key): raise AssertionError('coarse path read original rows')
    guarded=replace(a,original_rows=a.original_rows.view(NoReads))
    exact=sum(Fraction(float(x))*Fraction(5,4) for x in h)
    for variant in ['operation-wise','scalar-radius']:
        result=n._dot_intervals(h,guarded,(0,),variant)
        assert Fraction(float(result[0,0]))<=exact<=Fraction(float(result[0,1]))
        assert result[0,0]<result[0,1]


def test_min_normal_input_and_huge_norm_fallback_on_actual_device():
    n=implementation()
    from sec.qualification_cases import native_case
    from sec.oracles import CpuHeadOracle
    a,h=native_case(64,6,17)
    h.fill(np.float32(2**-126))
    for variant in ['operation-wise','scalar-radius']:
        exact=CpuHeadOracle(a).exact_dyadic_rows(h,(0,),a)[0]
        bounds=n._dot_intervals(h,a,(0,),variant)
        assert Fraction(float(bounds[0,0]))<=exact<=Fraction(float(bounds[0,1]))
    h.fill(np.float32(2**70))
    with pytest.raises(n.PreservingFallback):
        n._dot_intervals(h,a,(0,),'scalar-radius')
    assert isinstance(CpuHeadOracle(a).exact_dyadic_rows(h,(0,),a)[0],Fraction)


def test_fallback_preserves_same_random_tape_and_exact_token():
    n=implementation()
    from sec.qualification_cases import native_case
    from sec.oracles import CpuHeadOracle
    from sec.random_tape import read_bits
    from sec.contracts import TapeKey,TapeCursor
    from sec.samplers_cpu import dense_gumbel
    a,h=native_case(64,6,17)
    h[0]=np.float32(2**-149)
    cursors={i:read_bits(TapeCursor(TapeKey(4,17,i,'gumbel',1),0,b''),9)[1] for i in range(4)}
    before=dict(cursors)
    with pytest.raises(n.PreservingFallback): n._dot_intervals(h,a,(0,),'scalar-radius')
    assert cursors==before
    actual=dense_gumbel(CpuHeadOracle(a),h,a,cursors,0x3f800000)
    reference=dense_gumbel(CpuHeadOracle(a),h,a,before,0x3f800000)
    assert actual.status=='certified' and actual.token_id==reference.token_id


def test_device_sticky_status_distinguishes_center_overflow_from_bound_overflow():
    from dataclasses import replace
    n=implementation()
    from sec.qualification_cases import native_case
    a,h=native_case(128,6,101)
    weights=np.zeros_like(a.original_rows)
    large=np.float32(float.fromhex('0x1.fep127'))
    weights[:,[0,32,64,96]]=[large,large,-large,-large]
    a=replace(a,original_rows=weights,output_bias=np.zeros(4,np.float32))
    for variant in ['operation-wise','scalar-radius']:
        with pytest.raises(n.PreservingFallback) as failure:
            n._dot_intervals(np.ones_like(h),a,(0,),variant,original=True)
        assert failure.value.status_words[0]&1  # checked center, independent of radius overflow
    a=replace(a,original_rows=np.ones_like(weights))
    h.fill(0);h[0]=np.finfo(np.float32).max
    with pytest.raises(n.PreservingFallback) as failure:
        n._dot_intervals(h,a,(0,),'scalar-radius',original=True)
    assert failure.value.status_words[0]&1


def test_native_mlx_asset_and_strided_inputs_preserve_values():
    from dataclasses import replace
    import mlx.core as mx
    n=implementation()
    from sec.qualification_cases import native_case
    from sec.oracles import CpuHeadOracle
    a,h=native_case(65,6,17)
    names=['packed_codes','scales','affine_biases','residual_norm_up','original_rows','output_bias']
    native=replace(a,**{name:mx.array(getattr(a,name)) for name in names})
    for asset,hidden in [(a,h[::-1]),(native,mx.array(h))]:
        exact=CpuHeadOracle(asset).exact_dyadic_rows(hidden,(3,1),asset)
        for fine in [False,True]:
            result=n._dot_intervals(hidden,asset,(3,1),'operation-wise',original=fine)
            for index,row in enumerate((3,1)):
                assert Fraction(float(result[index,0]))<=exact[row]<=Fraction(float(result[index,1]))


def test_qualifier_cannot_disable_its_exact_checks_with_python_optimization(tmp_path):
    import subprocess,sys
    # Fail before touching output or initializing a device when assertions are off.
    code="from sec.backend_qualification import qualify_backend; qualify_backend({'backend': {'device':'gpu'}}, '/dev/null')"
    p=subprocess.run([sys.executable,'-O','-c',code],capture_output=True,text=True)
    assert p.returncode!=0 and 'assertions enabled' in p.stderr


def test_failed_requalification_invalidates_global_admission_before_loading_old_records(tmp_path):
    import json
    n=implementation()
    (tmp_path/'qualification.json').write_text(json.dumps({'status':'qualified','qualification_ids':{}}))
    (tmp_path/'metal-corrupt.json').write_text('{')
    with pytest.raises(Exception):
        n.qualify_backend({'backend':{'device':'gpu'}},tmp_path)
    assert json.loads((tmp_path/'qualification.json').read_text())['status']!='qualified'


def test_unsupported_object_inputs_request_explicit_preserving_fallback():
    n=implementation()
    from sec.qualification_cases import native_case
    a,h=native_case(64,6,17)
    exact=np.array([Fraction(float(x)) for x in h],dtype=object)
    with pytest.raises(n.PreservingFallback):
        n._dot_intervals(exact,a,(0,),'operation-wise')
