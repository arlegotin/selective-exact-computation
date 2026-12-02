"""Same target/tapes, real log masses, and state setup boundaries."""
from dataclasses import replace
from fractions import Fraction as F
import copy
import numpy as np
import pytest
from sec.contracts import Interval
from sec.methods import prepare_method
from sec.oracles import CpuHeadOracle, RealHeadLogMassOracle
from test_intervals_cpu import asset


@pytest.fixture
def certified_tiny_asset():
    a=asset(np.array([[0,0],[0x3f80,0]],dtype=np.uint16))
    # Eight rows, two tiles: wide envelopes make every first-tile row a
    # contender, including a row other than the local lower-bound winner.
    a=replace(a,V=8,original_rows=np.tile(a.original_rows,(4,1)),
        packed_codes=np.zeros((8,12),np.uint32),scales=np.zeros((8,1),np.float32),
        affine_biases=np.zeros((8,1),np.float32),residual_norm_up=np.ones((8,1),np.float32),
        support_row_ids=tuple(range(8)))
    a=replace(a,original_rows=np.frombuffer(a.original_rows.tobytes(),dtype=np.uint16).reshape(a.V,a.d))
    return a,np.array([1,0],np.float32),{'backend':'cpu_reference','tile_rows':4}


@pytest.fixture
def cpu_oracle(certified_tiny_asset):
    class TinyOracle(CpuHeadOracle):
        def prepare_sketch(self):
            # Independently prove the zero sketch's exact squared residuals.
            for i in range(self.asset.V):
                values=self._row(i)
                assert sum(F(float(x))**2 for x in values)<=F(1)
            self._packed_asset=self.asset
    return TinyOracle(certified_tiny_asset[0],prepare_sketch=True)


def test_gumbel_controls_couple_and_do_not_reuse_state_logits(certified_tiny_asset,cpu_oracle):
    a,h,c=certified_tiny_asset
    methods=[prepare_method(n,a,c,cpu_oracle) for n in ('dense_certified','dense_fused','adaptive_gumbel','gumbel_shortlist_cpu')]
    for sample in range(20):
        for hidden in (h,-h):
            results=[m.sample(hidden,sample,3,0x3f800000) for m in methods]
            assert all(r.status=='certified' for r in results)
            assert len({r.token_id for r in results})==1
            assert all(r.telemetry['state_setup_seconds']>=0 for r in results)


@pytest.mark.parametrize('force_refinement',[False,True])
def test_real_controls_use_original_log_mass_and_frozen_box(certified_tiny_asset,cpu_oracle,monkeypatch,force_refinement):
    from sec.mass_tapes import mass_tapes
    from sec.math_checks import full_real_race,full_real_squeeze
    a,h,c=certified_tiny_asset
    refinements=[]
    if force_refinement:
        import sec.oracles as oracles
        directed=oracles.rational_interval
        def deliberately_coarse(value,precision):
            refinements.append(precision)
            interval=directed(value,precision)
            return Interval(interval.lo-8,interval.hi+8) if precision<=128 else interval
        monkeypatch.setattr(oracles,'rational_interval',deliberately_coarse)
    box=cpu_oracle.sketch_intervals(h,a)
    lo=tuple(Interval(F(float(x)),F(float(x))) for x in box.lower)
    hi=tuple(Interval(F(float(x)),F(float(x))) for x in box.upper)
    for name,full in [('squeeze',full_real_squeeze),('residual_race',full_real_race)]:
        method=prepare_method(name,a,c,cpu_oracle)
        for sample in range(12):
            result=method.sample(h,sample,3,0x3f800000)
            oracle=RealHeadLogMassOracle(h,a,0x3f800000,head_oracle=cpu_oracle)
            expected=full(lo,hi,oracle,copy.deepcopy(mass_tapes(3,sample)))
            assert result.status=='certified' and result.token_id==expected
            assert result.telemetry['mass_semantics']=='real_log_mass'
    if force_refinement:assert any(p>128 for p in refinements)


@pytest.mark.parametrize('change',[{'certificate_id':'wrong'},{'support_row_ids':[0]},{'temperature_f32_bits':0x40000000}])
def test_factory_rejects_mismatched_target(certified_tiny_asset,cpu_oracle,change):
    a,h,c=certified_tiny_asset
    with pytest.raises(ValueError):
        method=prepare_method('dense_certified',a,{**c,**change},cpu_oracle)
        method.sample(h,0,0,0x3f800000)


def test_prepared_logmass_reuses_static_oracle_without_cross_draw_cache(certified_tiny_asset,cpu_oracle):
    a,h,_=certified_tiny_asset
    source=RealHeadLogMassOracle(h,a,0x3f800000,head_oracle=cpu_oracle)
    assert source.head_oracle is cpu_oracle
    draw=source.new_draw(); assert draw.log_mass_interval(1,128).lo==1
    assert source.new_draw().cache=={}
    assert RealHeadLogMassOracle(-h,a,0x3f800000,head_oracle=cpu_oracle).log_mass_interval(1,128).hi==-1


def test_dense_refinement_checkpoint_keeps_completed_originals(certified_tiny_asset,cpu_oracle):
    from sec.progress import preserve_completed_work
    a,h,c=certified_tiny_asset
    class InterruptOnce(type(cpu_oracle)):
        def __init__(self,a):super().__init__(a);self.interrupt=True;self.reads=[]
        def exact_dyadic_rows(self,h,ids,a):
            if self.interrupt:
                self.interrupt=False
                partial=super().exact_dyadic_rows(h,ids[:2],a)
                self.reads.extend(ids[:2]);error=MemoryError('forced completion checkpoint')
                preserve_completed_work(error,exact_rows=partial);raise error
            self.reads.extend(ids);return super().exact_dyadic_rows(h,ids,a)
    oracle=InterruptOnce(a);method=prepare_method('dense_certified',a,c,oracle)
    interrupted=method.sample(h,9,3,0x3f800000)
    assert interrupted.status=='unresolved' and interrupted.token_id is None
    import json
    from dataclasses import replace
    interrupted=replace(interrupted,resume_state=json.loads(json.dumps(interrupted.resume_state)))
    resumed=method.resume(interrupted,h)
    expected=prepare_method('dense_certified',a,c,cpu_oracle).sample(h,9,3,0x3f800000)
    assert resumed.token_id==expected.token_id and resumed.status=='certified'
    assert len(oracle.reads)==len(set(oracle.reads))==a.V


def test_baseline_development_config_roundtrip(tmp_path):
    from sec.config import load_config
    config=load_config(__import__('pathlib').Path('configs/baselines.yaml'))
    assert config['baselines']['qualification']['partition']=='development_only'
    assert config['baselines']['qualification']['rows_per_group']==[1,2,4,8]


def test_real_control_resume_keeps_box_tapes_and_original_cache(certified_tiny_asset,cpu_oracle):
    a,h,c=certified_tiny_asset
    class InterruptOnce(type(cpu_oracle)):
        def __init__(self,a):super().__init__(a,prepare_sketch=True);self.once=True
        def exact_dyadic_rows(self,h,ids,a):
            if self.once:self.once=False;raise MemoryError('forced real query interruption')
            return super().exact_dyadic_rows(h,ids,a)
    for name in ('squeeze','residual_race'):
        method=prepare_method(name,a,c,InterruptOnce(a))
        # Find a draw requiring a true original query (the lower squeeze may
        # certify some draws without touching the original oracle at all).
        for sample in range(20):
            result=method.sample(h,sample,3,0x3f800000)
            if result.status=='unresolved':break
        assert result.status=='unresolved'
        resumed=method.resume(result,h)
        expected=prepare_method(name,a,c,cpu_oracle).sample(h,sample,3,0x3f800000)
        assert resumed.status=='certified' and resumed.token_id==expected.token_id


def test_tuning_continues_saved_draw_instead_of_restarting_seed(certified_tiny_asset,cpu_oracle):
    from sec.baseline_tuning import measure_draw
    from sec.progress import preserve_completed_work
    from dataclasses import asdict
    a,h,c=certified_tiny_asset
    class Interrupted(type(cpu_oracle)):
        def __init__(self,a):super().__init__(a);self.once=True;self.reads=[]
        def exact_dyadic_rows(self,h,ids,a):
            if self.once:
                self.once=False;self.reads.append(ids[0]);e=MemoryError('checkpoint')
                preserve_completed_work(e,exact_rows=super().exact_dyadic_rows(h,ids[:1],a));raise e
            self.reads.extend(ids);return super().exact_dyadic_rows(h,ids,a)
    oracle=Interrupted(a);method=prepare_method('dense_certified',a,c,oracle)
    first=measure_draw(method,h,9,3)
    assert first['result']['status']=='unresolved'
    next_record=measure_draw(method,h,9,3,first)
    assert next_record['result']['status']=='certified'
    assert next_record['seconds']>=first['seconds']
    assert len(oracle.reads)==len(set(oracle.reads))==a.V


def test_subnormal_original_routes_to_preserving_cpu(certified_tiny_asset):
    a,h,c=certified_tiny_asset
    rows=a.original_rows.copy();rows[0,0]=1
    a=replace(a,original_rows=rows)
    oracle=CpuHeadOracle(a)
    method=prepare_method('dense_certified',a,{'qualification_mode':True},oracle)
    assert method.runtime is None
    result=method.sample(h,9,3,0x3f800000)
    assert result.status=='certified' and 'subnormal' in result.telemetry['static_fallback_reason']
    method.synchronize()
    repeated=prepare_method('dense_fused',a,{'qualification_mode':True},oracle)
    assert repeated.runtime is None
    assert repeated.sample(h,9,3,0x3f800000).token_id==result.token_id


def test_native_factory_rejects_different_original_head(certified_tiny_asset,cpu_oracle):
    from types import SimpleNamespace
    a,h,c=certified_tiny_asset
    cpu_oracle.adapter=SimpleNamespace(manifest={'weight_sha256':'wrong'},support_row_ids=a.support_row_ids)
    with pytest.raises(ValueError,match='native.*target'):
        prepare_method('native_dense',a,{},cpu_oracle)


def test_classical_envelope_work_is_linear_and_cached_only_within_draw(monkeypatch):
    from sec.mass_controls import Engine,RealBox
    from sec.mass_tapes import mass_tapes
    from test_oracles import RealOracle,point
    import sec.log_domain as log_domain
    original=log_domain.exp_nonpositive;work=[]
    def counted(x,p):work.append(p);return original(x,p)
    monkeypatch.setattr(log_domain,'exp_nonpositive',counted)
    n=64;state=mass_tapes(3,9);box=RealBox((point(0),)*n,(point(0),)*n,RealOracle((0,)*n),state)
    engine=Engine(box,state);engine.tapes.uniform=lambda name,p:point(F(99,100))
    assert engine.categorical(box.b,'proposal-label:0')==63
    assert len(work)<=8*n
    before=len(work)
    assert engine.categorical(box.b,'proposal-label:1')==63
    assert len(work)==before
    for _ in range(n):engine.t(128)
    assert len(work)-before<=8*n
    other=Engine(box,mass_tapes(3,10));other.tapes.uniform=lambda name,p:point(F(99,100))
    before=len(work);assert other.categorical(box.b,'proposal-label:0')==63
    assert len(work)>before  # No cross-draw reuse of hidden-dependent envelopes.


def test_classical_cdf_refines_near_boundary_and_preserves_underflow_tail():
    from sec.mass_controls import Engine,RealBox
    from sec.mass_tapes import mass_tapes
    from test_oracles import RealOracle,point
    for values,uniform,expected in [((0,0),F(1,2)-F(1,2**160),0),((-10**20,0),F(1,2**200),1)]:
        state=mass_tapes(3,9);points=tuple(map(point,values));box=RealBox(points,points,RealOracle(values),state)
        engine=Engine(box,state);calls=[]
        def boundary(name,p):
            calls.append(p)
            return Interval(F(1,2**256),F(1)-F(1,2**256)) if p<=128 else point(uniform)
        engine.tapes.uniform=boundary
        assert engine.categorical(box.b,'proposal-label:0')==expected
        assert max(calls)>128


def test_cpu_controls_reject_mutable_original_target(certified_tiny_asset,cpu_oracle):
    a,h,c=certified_tiny_asset
    mutable=replace(a,original_rows=a.original_rows.copy())
    for name in ('squeeze','residual_race','adaptive_gumbel','gumbel_shortlist_cpu'):
        with pytest.raises(ValueError,match='immutable'):
            prepare_method(name,mutable,{},type(cpu_oracle)(mutable,prepare_sketch=True))


def test_classical_label_uses_original_uniform_and_true_exp_one():
    from sec.mass_controls import Engine,RealBox
    from sec.mass_tapes import mass_tapes,DrawTapes
    from sec.intervals_cpu import exp_interval
    from test_oracles import RealOracle,point
    exp_one=exp_interval(point(1),256)
    threshold=Interval(1/(1+exp_one.hi),1/(1+exp_one.lo))
    for sample in range(20):
        state=mass_tapes(711,sample)
        independently=DrawTapes(copy.deepcopy(state))
        u=independently.uniform('proposal-label:0',256)
        while not (u.hi<threshold.lo or u.lo>threshold.hi):u=independently.uniform('proposal-label:0',256)
        expected=0 if u.hi<threshold.lo else 1
        box=RealBox((point(0),point(1)),(point(0),point(1)),RealOracle((0,1)),state)
        assert Engine(box,state).categorical(box.b,'proposal-label:0')==expected
