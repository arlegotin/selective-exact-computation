"""Small native-packed qualification fixtures and exact-oracle gate.

These synthetic assets have independently checked every-group squared residual
bounds. They are qualification evidence, not acquired checkpoint assets.
"""
from __future__ import annotations
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import json
import numpy as np
from sec.contracts import HeadAsset
from sec.intervals_cpu import exact_dot, exact_vector
from sec.numerics_contract import _dot_intervals, PreservingFallback, score_intervals
from sec.oracles import CpuHeadOracle
from sec.pack import decode_codes


def native_case(d=576,bits=6,seed=17,group_size=64):
    import mlx.core as mx
    rng=np.random.default_rng(seed)
    dp=(d+group_size-1)//group_size*group_size
    w=rng.uniform(-3,3,(4,dp)).astype(np.float32)
    w[1]=np.float32(-1.25)
    w.view(np.uint32)[:] &= np.uint32(0xffff0000) # Exact BF16 stored values.
    w[:,d:]=0
    packed,scales,biases=mx.quantize(mx.array(w),group_size=group_size,bits=bits)
    mx.eval(packed,scales,biases)
    packed,scales,biases=map(np.array,(packed,scales,biases))
    codes=decode_codes(packed,bits,dp)
    # Reverse one row's affine parameterization to exercise negative scales.
    scales[2]*=-1
    # A different exact affine sketch is legitimate; residual proof below binds it.
    residual=np.zeros_like(scales)
    for i in range(4):
        for g in range(dp//group_size):
            s,b=F(float(scales[i,g])),F(float(biases[i,g]))
            squared=sum((F(float(w[i,j]))-(s*int(codes[i,j])+b))**2
                        for j in range(g*group_size,(g+1)*group_size))
            candidate=np.float32(float(squared)**.5)
            while F(float(candidate))**2<squared:
                candidate=np.nextafter(candidate,np.float32(np.inf),dtype=np.float32)
            assert F(float(candidate))**2>=squared
            residual[i,g]=candidate
    asset=HeadAsset('synthetic-qualified-fixture','0'*64,'1'*64,4,d,dp,'bfloat16',
                   packed,scales,biases,residual,group_size,bits,w[:,:d].copy(),
                   np.array([.25,-.5,1.25,-2],np.float32),'fixture-exact-squared-residual-v1',
                   (0,1,2,3),Path('synthetic-no-checkpoint-manifest'))
    h=rng.uniform(-1,1,d).astype(np.float32)
    return asset,h


def fixture_cases():
    p=Path(__file__).resolve().parent.parent/'tests'/'fixtures'/'arithmetic_graph_cases.json'
    return [(c['name'],*native_case(c['d'],c['bits'],c['seed'],c.get('group_size',64))) for c in json.loads(p.read_text())['cases']]


def _contains(bounds,value):
    assert F(float(bounds[0]))<=value<=F(float(bounds[1])), (bounds,str(value))


def run_numerical_cases():
    from sec.metal_backend import LAST_DISPATCH
    counts={'original_enclosures':0,'sketch_enclosures':0,'score_enclosures':0,
            'preserving_fallbacks':0,'sticky_overflow':0,'native_assets':0,
            'dispatches':0,'gpu_seconds':0.0,'host_seconds':0.0}
    def measured():
        counts['dispatches']+=1
        counts['gpu_seconds']+=LAST_DISPATCH['gpu_seconds']
        counts['host_seconds']+=LAST_DISPATCH['host_seconds']
    cases=fixture_cases()
    for name,asset,h in cases:
        counts['native_assets']+=1
        oracle=CpuHeadOracle(asset)
        for hidden in [h,np.zeros_like(h)]:
            exact=oracle.exact_dyadic_rows(hidden,asset.support_row_ids,asset)
            for variant in ['operation-wise','scalar-radius']:
                for fine in [False,True]:
                    result=_dot_intervals(hidden,asset,asset.support_row_ids,variant,original=fine)
                    measured()
                    for i in range(asset.V):
                        _contains(result[i,:2],exact[i])
                        counts['original_enclosures' if fine else 'sketch_enclosures']+=1
                    noise=np.array([[-3,-2],[-.5,.25],[0,1],[3,4]],np.float32)
                    for tau in [np.array([1],np.float32),np.array([.125],np.float32)]:
                        scored=score_intervals(result[:,:2],noise,tau); measured()
                        for i in range(asset.V):
                            for endpoint in noise[i]:
                                _contains(scored[i],exact[i]+F(float(tau[0]))*F(float(endpoint)))
                            counts['score_enclosures']+=1
    asset,h=cases[0][1:]
    # Original source and tape retained by caller; request CPU explicitly after rejection.
    inputs=[h.astype(np.float64),h.copy()]
    inputs[1][0]=np.nextafter(np.float32(0),np.float32(1))
    for hidden in inputs:
        try: _dot_intervals(hidden,asset,(0,),'operation-wise')
        except PreservingFallback:
            exact=CpuHeadOracle(asset).exact_dyadic_rows(hidden,(0,),asset)[0]
            assert exact==exact_dot(asset.original_rows[0],exact_vector(hidden),F(float(asset.output_bias[0])))
            counts['preserving_fallbacks']+=1
        else: raise AssertionError('unsupported source silently converted')
    for field in ['scales','affine_biases','residual_norm_up','output_bias','original_rows']:
        a=getattr(asset,field).copy()
        a.flat[0]=np.float32(2**-133 if field=='original_rows' else 2**-149)
        bad=replace(asset,**{field:a})
        try: _dot_intervals(h,bad,(0,),'scalar-radius',original=field=='original_rows')
        except PreservingFallback:
            CpuHeadOracle(bad).exact_dyadic_rows(h,(0,),bad)
            counts['preserving_fallbacks']+=1
        else: raise AssertionError(f'subnormal {field} admitted')
    try: score_intervals(np.zeros((1,2),np.float32),np.ones((1,2),np.float32),np.array([2**-149],np.float32))
    except PreservingFallback: counts['preserving_fallbacks']+=1
    else: raise AssertionError('subnormal temperature admitted')
    # Overflow is followed by cancellation in logical lane zero, leaving finite exact dot.
    d=128; a,h=native_case(d,6,101)
    weights=np.zeros((4,d),np.float32)
    huge=np.float32(float.fromhex('0x1.fep127'))
    weights[:,[0,32,64,96]]=[huge,huge,-huge,-huge]
    a=replace(a,original_rows=weights,output_bias=np.zeros(4,np.float32))
    h=np.ones(d,np.float32)
    assert CpuHeadOracle(a).exact_dyadic_rows(h,(0,),a)[0]==0
    for variant in ['operation-wise','scalar-radius']:
        try: _dot_intervals(h,a,(0,),variant,original=True)
        except PreservingFallback as error:
            assert error.status_words[0]&1
            counts['sticky_overflow']+=1
            counts['preserving_fallbacks']+=1
        else: raise AssertionError('intermediate overflow was hidden by cancellation')
    # Native BF16 must be read on CPU before any default GPU conversion can FTZ.
    import mlx.core as mx
    raw=mx.array([1]+[0]*(asset.d-1),dtype=mx.uint16)
    with mx.stream(mx.cpu): hidden=raw.view(mx.bfloat16)
    try: _dot_intervals(hidden,asset,(0,),'scalar-radius')
    except PreservingFallback:
        assert exact_vector(hidden)[0]==F(1,2**133)
        counts['preserving_fallbacks']+=1
    else: raise AssertionError('native BF16 subnormal lost before validation')
    return counts
