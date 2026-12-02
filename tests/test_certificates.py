"""Saved-byte residual proofs, publication recovery, and packed-only queries."""
from fractions import Fraction as F
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

from test_packing import pack_reference


def api():
    assert importlib.util.find_spec('sec.certificates'), 'every-group certificate API missing'
    return importlib.import_module('sec.certificates')


def test_residual_bound_is_verified_exactly():
    certify = api().certify_group
    assert certify((F(3,4),F(1)), (F(0),F(0)), F(5,4))
    assert not certify((F(3,4),F(1)), (F(0),F(0)), F(1249,1000))
    assert not certify((F(0),), (F(0),), F(-1))
    with pytest.raises(ValueError):
        certify((F(0),), (), F(0))


def test_directed_tree_and_exact_fallback_cover_sign_zero_extremes():
    c = api()
    rng = np.random.default_rng(701)
    w = rng.standard_normal((4,64)).astype(np.float32)
    w = (w.view(np.uint32) & np.uint32(0xffff0000)).view(np.float32)
    codes = rng.integers(0,256,(4,64),dtype=np.uint8)
    s = np.array([[-2],[np.finfo(np.float32).max],[0],[1]],dtype=np.float32)
    b = np.array([[1],[0],[0],[np.nextafter(np.float32(0),np.float32(1))]],dtype=np.float32)
    w[2]=0
    w[3]=codes[3].astype(np.float32)  # t rounds to W but TwoSum retains tiny b.
    rho, tag, stats = c.propose_residual_bounds(w,codes,s,b)
    assert tag == 'cpu_norm_f64'  # No finite FP32 rho covers the second row.
    assert rho[2,0] == 0
    assert c.verify_residual_bounds(w,codes,s,b,rho)['groups'] == 4
    for i in range(4):
        decoded = tuple(F(float(s[i,0]))*int(q)+F(float(b[i,0])) for q in codes[i])
        assert c.certify_group(tuple(map(lambda x:F(float(x)),w[i])),decoded,F(float(rho[i,0])))
    # Rounded affine equality hides the tiny bias; never infer zero from it.
    assert rho[3,0] > 0


def test_exact_boundary_subnormal_and_false_saved_norm():
    c = api()
    w=np.zeros((2,32),dtype=np.float32); w[0,:2]=[.75,1]
    w[1,0]=np.nextafter(np.float32(0),np.float32(1))
    q=np.zeros_like(w,dtype=np.uint8); s=b=np.zeros((2,1),dtype=np.float32)
    rho=np.array([[1.25],[w[1,0]]],dtype=np.float32)
    stats=c.verify_residual_bounds(w,q,s,b,rho)
    assert stats['exact_fallbacks'] >= 1
    rho[0,0]=np.nextafter(rho[0,0],np.float32(0))
    with pytest.raises(ValueError,match='residual'):
        c.verify_residual_bounds(w,q,s,b,rho)


def fixture_quantize(w, bits, group):
    # Exact signed-scale fixture; d=33 pads to64 and includes every padding term.
    q=np.zeros(w.shape,dtype=np.uint8)
    s=np.full((len(w),w.shape[1]//group),-1,dtype=np.float32)
    b=np.zeros_like(s)
    q[:,:33]=np.rint(-w[:,:33]).astype(np.uint8)
    return pack_reference(q,bits),s,b,{'implementation':'fixture','input_dtype':'float32','emitted_metadata_dtype':'float32'}


def fixture_build(tmp_path, monkeypatch, *, rows=5):
    c=api()
    original=np.zeros((rows,33),dtype=np.float32); original[:,0]=-1; original[:,2]=-2
    original_bits=(original.view(np.uint32)>>16).astype(np.uint16)
    monkeypatch.setattr(c,'_read_original',lambda path:(original_bits,{'model_revision':'fixture','weight_sha256':'1'*64,'vocabulary_sha256':'2'*64,'source_dtype':'bfloat16','V':rows,'d':33,'tied_identity':True,'output_bias':None}))
    monkeypatch.setattr(c,'_native_quantize',fixture_quantize)
    return c.build_sketch(Path('fixture'),{'method':{'bits':4,'group_size':32},'build':{'tile_rows':2}},tmp_path)


def test_saved_tiles_padding_every_group_and_byte_accounting(tmp_path,monkeypatch):
    c=api(); a=fixture_build(tmp_path,monkeypatch)
    proof=c.verify_certificates(a)
    assert proof['groups']==10 and proof['rows']==5
    assert a.certificate_id == json.loads(a.manifest_path.read_text())['certificate_id']
    assert not a.packed_codes.flags.writeable
    with pytest.raises(ValueError):
        a.packed_codes.flags.writeable=True
    accounting=c.asset_bytes(a)
    assert accounting['original_tied_head_bytes']==330
    assert accounting['packed_bytes']==160 and accounting['metadata_bytes']==120
    assert accounting['head_plus_sketch_bytes']==610
    assert accounting['gumbel_table_bytes']==4194304


def test_interrupted_tile_publication_resumes_exact_coverage(tmp_path,monkeypatch):
    c=api(); real=c._publish_tile; calls=[]
    def interrupted(*args,**kwargs):
        value=real(*args,**kwargs); calls.append(1)
        if len(calls)==2:
            raise MemoryError('payload published before committed tile record')
        return value
    monkeypatch.setattr(c,'_publish_tile',interrupted)
    with pytest.raises(MemoryError): fixture_build(tmp_path,monkeypatch)
    monkeypatch.setattr(c,'_publish_tile',real)
    a=fixture_build(tmp_path,monkeypatch)
    proof=c.verify_certificates(a)
    assert proof['groups']==10 and proof['rows']==5
    records=json.loads(a.manifest_path.read_text())['tiles']
    assert [(x['start'],x['stop']) for x in records]==[(0,2),(2,4),(4,5)]


@pytest.mark.parametrize('corruption',['hash','bound','tile','overlap'])
def test_saved_corruption_rejected(tmp_path,monkeypatch,corruption):
    c=api();a=fixture_build(tmp_path,monkeypatch)
    manifest=json.loads(a.manifest_path.read_text())
    if corruption=='hash': manifest['tiles'][0]['sha256']='0'*64
    elif corruption=='overlap': manifest['tiles'].append(manifest['tiles'][0])
    elif corruption=='bound':
        from dataclasses import replace
        rho=a.residual_norm_up.copy();rho[0,0]=-1
        with pytest.raises(ValueError): c.verify_certificates(replace(a,residual_norm_up=rho))
        return
    else:
        p=tmp_path/manifest['tiles'][0]['path'];p.write_bytes(p.read_bytes()+b'corrupt')
    a.manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError): c.verify_certificates(a)


def test_decoder_rejects_extra_words_and_nonzero_unused_bits():
    from sec.pack import decode_codes
    with pytest.raises(ValueError): decode_codes(np.zeros((1,2),dtype=np.uint32),4,4)
    with pytest.raises(ValueError): decode_codes(np.array([[0xf0000000]],dtype=np.uint32),4,4)


def test_prepared_sketch_and_zero_residual_refine_without_original_reads(tmp_path,monkeypatch):
    from sec.oracles import CpuHeadOracle
    from sec.samplers_cpu import shortlist_gumbel
    from sec.contracts import TapeCursor,TapeKey
    a=fixture_build(tmp_path,monkeypatch,rows=2)
    o=CpuHeadOracle(a,prepare_sketch=True)
    def forbidden(*args):raise AssertionError('packed runtime accessed original rows')
    monkeypatch.setattr(o,'_row',forbidden)
    monkeypatch.setattr(o,'exact_dyadic_rows',forbidden)
    h=np.zeros(33,dtype=np.float32);h[0]=1;h[2]=np.float32(.25)
    bounds=o.sketch_intervals(h,a)
    assert np.all(bounds.lower<=-1.5) and np.all(bounds.upper>=-1.5)
    assert np.any(bounds.lower<bounds.upper)  # Zero rho does not eliminate dot rounding.
    assert o.packed_exact_rows(h,(0,1),a)=={0:F(-3,2),1:F(-3,2)}
    # Tiny tau makes rounded boxes overlap until packed arithmetic refinement.
    tapes={i:TapeCursor(TapeKey(1701,0,i,'gumbel',1),0,b'') for i in (0,1)}
    result=shortlist_gumbel(o,h,a,tapes,0x17800000)
    assert result.status=='certified' and result.telemetry['original_row_reads']==0
    assert result.telemetry['packed_refinement_rows']==[0,1]


def test_packed_only_interruption_resume_cache_provenance(tmp_path,monkeypatch):
    from sec.oracles import CpuHeadOracle
    from sec.samplers_cpu import shortlist_gumbel,resume_gumbel
    from sec.contracts import TapeCursor,TapeKey
    import sec.samplers_cpu as sampler
    a=fixture_build(tmp_path,monkeypatch,rows=2);o=CpuHeadOracle(a,prepare_sketch=True)
    h=np.ones(33,dtype=np.float32)
    calls=[];real=o.packed_exact_rows
    def packed(h,ids,a):
        calls.extend(ids)
        from sec.progress import preserve_completed_work
        values=real(h,ids,a)
        error=MemoryError('after completed packed refinement')
        preserve_completed_work(error,exact_rows=values)
        raise error
    monkeypatch.setattr(o,'packed_exact_rows',packed)
    real_noise=sampler.gumbel_interval
    def interrupt(cursor,p):
        if calls:raise MemoryError('after packed refinement')
        return real_noise(cursor,p)
    monkeypatch.setattr(sampler,'gumbel_interval',interrupt)
    tapes={i:TapeCursor(TapeKey(1701,0,i,'gumbel',1),0,b'') for i in (0,1)}
    result=shortlist_gumbel(o,h,a,tapes,0x17800000)
    assert result.status=='unresolved' and result.telemetry['original_row_reads']==0
    saved=json.loads(json.dumps(result.resume_state))
    assert set(saved['packed_rows'])=={'0','1'}
    monkeypatch.setattr(sampler,'gumbel_interval',real_noise)
    from dataclasses import replace
    final=resume_gumbel(replace(result,resume_state=saved),o,h,a)
    assert final.status=='certified' and final.telemetry['original_row_reads']==0
    assert calls==[0,1]


def test_prepared_sketch_encloses_independent_exact_original(tmp_path,monkeypatch):
    c=api();real=fixture_quantize
    def inexact(w,bits,group):
        packed,s,b,meta=real(w,bits,group)
        b[:]=np.float32(.125)
        return packed,s,b,meta
    monkeypatch.setattr(c,'_native_quantize',inexact)
    a=fixture_build(tmp_path,monkeypatch)
    # fixture_build supplies the exact quantizer; perturb saved metadata through
    # a separate destination with the same original reader and explicit quantizer.
    monkeypatch.setattr(c,'_native_quantize',inexact)
    a=c.build_sketch(Path('fixture'),{'method':{'bits':4,'group_size':32},'build':{'tile_rows':2}},tmp_path/'nonzero')
    from sec.oracles import CpuHeadOracle
    o=CpuHeadOracle(a,prepare_sketch=True)
    for h in (np.linspace(-2,2,33,dtype=np.float32),np.zeros(33,dtype=np.float32)):
        bounds=o.sketch_intervals(h,a); exact=o.exact_dyadic_rows(h,tuple(range(5)),a)
        for i in exact:assert F(float(bounds.lower[i]))<=exact[i]<=F(float(bounds.upper[i]))


def test_real_log_mass_packed_cache_and_telemetry(tmp_path,monkeypatch):
    from sec.oracles import RealHeadLogMassOracle
    from sec.contracts import Interval
    from sec.mass_controls import run_real
    from sec.mass_tapes import mass_tapes
    a=fixture_build(tmp_path,monkeypatch,rows=2)
    o=RealHeadLogMassOracle(np.ones(33,dtype=np.float32),a,0x3f800000,prepare_sketch=True)
    def forbidden(*args):raise AssertionError('zero rho original read')
    monkeypatch.setattr(o.head_oracle,'exact_dyadic_rows',forbidden)
    cache={};draw=o.new_draw(cache)
    assert draw.log_mass_interval(0,128)==Interval(F(-3),F(-3))
    assert cache['0']['source']=='packed'
    for method in ('squeeze','residual_race'):
        r=run_real(method,(Interval(F(-4),F(-4)),)*2,(Interval(F(-2),F(-2)),)*2,o,mass_tapes(1701,0),full=True)
        assert r.status=='certified' and r.telemetry['original_row_reads']==0
        assert r.telemetry['packed_refinement_rows']==[0,1]


def test_tagged_cpu_residual_never_enters_gpu(tmp_path,monkeypatch):
    from dataclasses import replace
    from sec.numerics_contract import _dot_intervals,PreservingFallback
    a=fixture_build(tmp_path,monkeypatch,rows=2)
    a=replace(a,residual_norm_up=a.residual_norm_up.astype(np.float64),residual_representation='cpu_norm_f64')
    with pytest.raises(PreservingFallback,match='CPU'):
        _dot_intervals(np.ones(33,dtype=np.float32),a,(0,),'scalar-radius')


def test_host_normal_fp32_admission_preserves_bits_without_fraction_scan(monkeypatch):
    import sec.numerics_contract as n
    value=np.array([0.,-0.,np.finfo(np.float32).tiny,np.finfo(np.float32).max],dtype=np.float32)
    def forbidden(*args):raise AssertionError('whole-array Fraction scan')
    monkeypatch.setattr(n,'exact_vector',forbidden)
    np.testing.assert_array_equal(n._preserved_fp32(value,'fixture').view(np.uint32),value.view(np.uint32))


def test_qualification_spec_covers_every_admitted_width_group_pair():
    cases=json.loads(Path('tests/fixtures/arithmetic_graph_cases.json').read_text())['cases']
    assert {(c['bits'],c.get('group_size',64)) for c in cases}>={(b,g) for b in (4,6,8) for g in (32,64)}


def test_packed_cpu_preserves_hidden_values_beyond_binary64_range(tmp_path,monkeypatch):
    from sec.oracles import CpuHeadOracle
    a=fixture_build(tmp_path,monkeypatch,rows=2)
    o=CpuHeadOracle(a,prepare_sketch=True)
    h=np.array([F(2**2000)]+[F(0)]*32,dtype=object)
    box=o.sketch_intervals(h,a)
    assert box.lower[0]<=-F(2**2000)<=box.upper[0]
    assert box.lower.dtype==object


@pytest.mark.parametrize('corruption', [
    'certificate_id', 'missing_certificate_id', 'status', 'missing_status',
    'building_with_certificate_id', 'incomplete_complete',
])
def test_completed_resume_rejects_corruption_without_publication(tmp_path,monkeypatch,corruption):
    c=api();a=fixture_build(tmp_path,monkeypatch)
    record=json.loads(a.manifest_path.read_text())
    if corruption=='certificate_id':record['certificate_id']='residual-'+'0'*64
    elif corruption=='missing_certificate_id':record.pop('certificate_id')
    elif corruption=='status':record['status']='invalid'
    elif corruption=='missing_status':record.pop('status')
    elif corruption=='building_with_certificate_id':record['status']='building'
    else:
        record['tiles'].pop()
        from sec.artifacts import canonical_sha256
        record['certificate_id']='residual-'+canonical_sha256({'identity':record['identity'],'tiles':record['tiles']})
    a.manifest_path.write_text(json.dumps(record,indent=2)+'\n')
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    def forbidden(*args,**kwargs):raise AssertionError('corrupt resume attempted publication or quantization')
    monkeypatch.setattr(c,'save_json',forbidden)
    monkeypatch.setattr(c,'_publish_tile',forbidden)
    monkeypatch.setattr(c,'_native_quantize',forbidden)
    with pytest.raises(ValueError):
        c.build_sketch(Path('fixture'),{'method':{'bits':4,'group_size':32},'build':{'tile_rows':2}},tmp_path)
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()}==before


def test_valid_completed_resume_preserves_manifest_bytes_without_publication(tmp_path,monkeypatch):
    c=api();a=fixture_build(tmp_path,monkeypatch)
    # Formatting is outside the canonical identity; valid immutable manifests
    # must not be rewritten merely to normalize their serialized JSON.
    record=json.loads(a.manifest_path.read_text())
    a.manifest_path.write_text(json.dumps(record,indent=2)+'\n\n')
    before={p.name:p.read_bytes() for p in tmp_path.iterdir()}
    def forbidden(*args,**kwargs):raise AssertionError('completed resume attempted publication')
    monkeypatch.setattr(c,'save_json',forbidden)
    monkeypatch.setattr(c,'_publish_tile',forbidden)
    monkeypatch.setattr(c,'_native_quantize',forbidden)
    resumed=c.build_sketch(Path('fixture'),{'method':{'bits':4,'group_size':32},'build':{'tile_rows':2}},tmp_path)
    assert resumed.certificate_id==a.certificate_id
    assert c.verify_certificates(resumed)['groups']==10
    assert {p.name:p.read_bytes() for p in tmp_path.iterdir()}==before
