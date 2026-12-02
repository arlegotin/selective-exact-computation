"""Recovery must preserve the original draw and admit only whole blocks."""
import copy
from dataclasses import asdict, replace
from fractions import Fraction as F
import json
import os
import signal
import numpy as np
import pytest


def test_changed_used_asset_cannot_silently_resume():
    from sec.resume import validate_resume
    with pytest.raises(ValueError):
        validate_resume({'sketch_sha256': '0'*64}, {'sketch_sha256': '1'*64})


@pytest.mark.parametrize('field', ['asset', 'source', 'dependency', 'temperature', 'protocol', 'table', 'qualification'])
def test_every_used_binding_is_checked(field):
    from sec.resume import validate_resume
    original = {'used_inputs': {name: {'sha256': '1'*64} for name in
        ['asset', 'source', 'dependency', 'temperature', 'protocol', 'table', 'qualification']},
        'producer_provenance': {'state_source': '2671359'}}
    changed = copy.deepcopy(original)
    changed['used_inputs'][field]['sha256'] = '2'*64
    with pytest.raises(ValueError): validate_resume(original, changed)
    changed = copy.deepcopy(original); changed['unrelated_consumer'] = 'new'
    validate_resume(original, changed)
    changed['used_inputs'][field]['sha256'] = None
    with pytest.raises(ValueError): validate_resume(changed, changed)


def test_atomic_checkpoint_survives_failed_replace(tmp_path, monkeypatch):
    from sec.artifacts import publish_json, read_verified_json
    path = tmp_path/'checkpoint.json'
    publish_json(path, {'generation': 1})
    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', lambda *a: (_ for _ in ()).throw(OSError('disk fault')))
        with pytest.raises(OSError): publish_json(path, {'generation': 2})
    assert read_verified_json(path) == {'generation': 1}
    path.write_bytes(path.read_bytes().replace(b'1', b'2', 1))
    with pytest.raises(ValueError): read_verified_json(path)


def schedule():
    return {'run_id': 'r', 'order_seed': 71, 'timing_policy': 'host_scalar_all_streams',
        'used_inputs': {'source': {'sha256': '1'*64}}, 'schedule': [
        {'method_id': 'a', 'sample_id': 0, 'rng_seed': 3, 'state_sha256': '2'*64},
        {'method_id': 'b', 'sample_id': 0, 'rng_seed': 3, 'state_sha256': '2'*64}]}


def test_partial_block_replays_whole_order_and_keeps_hard_effort(tmp_path):
    from sec.resume import begin_block, begin_block_attempt, record_observation, commit_block, statistical_input
    block = begin_block(schedule(), tmp_path)
    attempt, order = begin_block_attempt(block, tmp_path)
    partial = {**order[0], 'status': 'unresolved', 'active_seconds': 73., 'synchronized': True}
    record_observation(block, attempt, 0, partial, tmp_path)
    assert statistical_input(tmp_path)['observations'] == []
    with pytest.raises(ValueError): commit_block(block, (partial,), tmp_path)
    retry, replay = begin_block_attempt(block, tmp_path)
    assert retry != attempt and replay == order == schedule()['schedule']
    observations = tuple({**x, 'status': 'certified', 'active_seconds': 1., 'synchronized': True,
                          'attempt_id': retry} for x in replay)
    commit_block(block, observations, tmp_path)
    commit_block(block, observations, tmp_path)
    rows = statistical_input(tmp_path)
    assert len(rows['observations']) == 2
    assert rows['unfinished_work'][0]['active_seconds'] == 73.
    assert rows['complete_latency_mean_eligible'] is False
    with pytest.raises(ValueError): commit_block(block, tuple(reversed(observations)), tmp_path)


def test_commit_last_crash_does_not_publish_partial_statistics(tmp_path, monkeypatch):
    import sec.resume as recovery
    block = recovery.begin_block(schedule(), tmp_path)
    attempt, order = recovery.begin_block_attempt(block, tmp_path)
    observations = tuple({**x, 'status': 'certified', 'active_seconds': 1., 'synchronized': True,
                          'attempt_id': attempt} for x in order)
    original = recovery.publish_json
    def fail_commit(path, value):
        if path.name == 'commit.json': raise OSError('crash before commit rename')
        return original(path, value)
    with monkeypatch.context() as patch:
        patch.setattr(recovery, 'publish_json', fail_commit)
        with pytest.raises(OSError): recovery.commit_block(block, observations, tmp_path)
    assert recovery.statistical_input(tmp_path)['observations'] == []
    assert list(tmp_path.rglob('observations-*.json'))
    recovery.commit_block(block, observations, tmp_path)
    assert len(recovery.statistical_input(tmp_path)['observations']) == 2


def test_nonraising_sigint_defers_until_safe_point():
    from sec.recovery_control import cooperative_interrupts, safe_point, InterruptedSample
    completed = []
    with cooperative_interrupts():
        os.kill(os.getpid(), signal.SIGINT)
        completed.append('native packet assigned and validated')
        with pytest.raises(InterruptedSample): safe_point()
    assert completed == ['native packet assigned and validated']


def test_checkpoint_resolves_verified_hidden_state_and_original_draw(tmp_path):
    from sec.resume import save_sample_checkpoint, resume_sample, hidden_reference, method_binding
    from sec.recovery_control import cooperative_interrupts
    from sec.methods.adaptive_gumbel import GumbelMethod
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    a = asset(); h = np.ones(2, dtype=np.float32)
    oracle = BoxOracle((0, 1), (-10, -10), (10, 10))
    method = GumbelMethod('adaptive_gumbel', a, {}, oracle)
    with cooperative_interrupts() as control:
        control.request()
        unfinished = method.sample(h, 13, 42, 0x3f800000)
    assert unfinished.status == 'unresolved'
    manifest = {'method_binding': method_binding(method), 'identity': {'method_id': 'adaptive_gumbel',
        'sample_id': 13, 'rng_seed': 42, 'temperature_f32_bits': 0x3f800000},
        'hidden_state': hidden_reference(h, tmp_path, {'state_source': 'fixture'}),
        'used_inputs': {}, 'restart_command': 'fixture --resume-manifest original.json'}
    checkpoint = save_sample_checkpoint(unfinished, manifest, tmp_path)
    resumed = resume_sample(checkpoint, method)
    expected = method.sample(h, 13, 42, 0x3f800000)
    assert resumed.token_id == expected.token_id and resumed.status == 'certified'
    hidden_path = tmp_path / manifest['hidden_state']['path']
    hidden_path.write_bytes(b'corrupt')
    with pytest.raises(ValueError): resume_sample(checkpoint, method)


@pytest.mark.parametrize('method', ['squeeze', 'residual_race'])
def test_mass_phase_distribution_and_original_tapes_survive_repeated_stops(method, monkeypatch):
    from sec.mass_controls import run_rational
    from sec.mass_tapes import mass_tapes
    from sec.recovery_control import cooperative_interrupts
    import sec.mass_controls as engines
    lower, upper = (F(1, 100),)*2, (F(5),)*2
    values = (F(1), F(2)); reads = []
    def query(i): reads.append(i); return values[i]
    original = engines.Engine.log_uniform
    def stop_after_completed(self, name, p):
        result = original(self, name, p)
        control.request()
        return result
    state = mass_tapes(19, 0)
    with cooperative_interrupts() as control:
        with monkeypatch.context() as patch:
            patch.setattr(engines.Engine, 'log_uniform', stop_after_completed)
            result = run_rational(method, lower, upper, query, state)
    assert result.status == 'unresolved'
    saved = json.loads(json.dumps(result.resume_state))
    assert saved['control']['phase'] and saved['control']['precision_bits'] >= 128
    assert saved['distributions']  # expensive completed prefix work stays portable
    before = copy.deepcopy(saved['cursors'])
    resumed = run_rational(method, lower, upper, query, saved)
    expected_state = mass_tapes(19, 0)
    expected = run_rational(method, lower, upper, lambda i: values[i], expected_state)
    assert resumed.token_id == expected.token_id
    assert saved['cursors'] == expected_state['cursors']
    assert len(reads) == len(set(reads))
    assert resumed.telemetry['elapsed_seconds'] >= result.telemetry['elapsed_seconds']
    for name, cursor in before.items():
        old_bits = ''.join(f'{b:08b}' for b in bytes.fromhex(cursor['prefix_hex']))[:cursor['consumed_bits']]
        new = saved['cursors'][name]
        new_bits = ''.join(f'{b:08b}' for b in bytes.fromhex(new['prefix_hex']))[:new['consumed_bits']]
        assert new_bits.startswith(old_bits)


def test_deep_tail_checkpoint_keeps_completed_prefix_and_refinement(tmp_path, monkeypatch):
    from sec.recovery_control import cooperative_interrupts
    from sec.samplers_cpu import shortlist_gumbel, resume_gumbel
    from sec.random_tape import read_bits
    from sec.contracts import TapeCursor, TapeKey
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    import sec.samplers_cpu as samplers
    # Both rows share an extremely close reflected-tail prefix; their suffixes
    # remain independent original semantic tapes and force extra precision.
    bits = '1'+'0'*300+'1'+'0'*160
    prefix = int(bits.ljust((len(bits)+7)//8*8, '0'), 2).to_bytes((len(bits)+7)//8, 'big')
    tapes = {i: TapeCursor(TapeKey(71, 8, i, 'gumbel', 1), len(bits), prefix) for i in range(2)}
    a=asset(); h=np.ones(2); oracle=BoxOracle((0,0), (0,0), (0,0))
    original = samplers.gumbel_interval
    results=[]
    def interrupt_after_read(cursor,p):
        value=original(cursor,p); control.request(); return value
    with cooperative_interrupts() as control:
        with monkeypatch.context() as patch:
            patch.setattr(samplers, 'gumbel_interval', interrupt_after_read)
            result=shortlist_gumbel(oracle,h,a,copy.deepcopy(tapes),0x3f800000)
    assert result.status=='unresolved' and result.resume_state['noise_done']==[0]
    results.append(result)
    with cooperative_interrupts() as control:
        with monkeypatch.context() as patch:
            patch.setattr(samplers, 'gumbel_interval', interrupt_after_read)
            result=resume_gumbel(replace(result,resume_state=json.loads(json.dumps(result.resume_state))),oracle,h,a)
    assert result.status=='unresolved' and result.resume_state['noise_done']==[0,1]
    resumed=resume_gumbel(result,oracle,h,a)
    expected=shortlist_gumbel(oracle,h,a,copy.deepcopy(tapes),0x3f800000)
    assert resumed.token_id==expected.token_id
    assert resumed.telemetry['tapes']==expected.telemetry['tapes']
    assert resumed.telemetry['live_rows']==expected.telemetry['live_rows']
    assert resumed.telemetry['elapsed_seconds']>=result.telemetry['elapsed_seconds']>=results[0].telemetry['elapsed_seconds']


def test_cpu_batch_sigint_retains_row_before_poll(monkeypatch):
    from sec.recovery_control import cooperative_interrupts
    from sec.samplers_cpu import dense_gumbel, resume_gumbel
    from sec.oracles import CpuHeadOracle
    from test_intervals_cpu import asset
    from test_oracles import gumbel_tapes
    import sec.oracles as oracles
    a=asset(); h=np.ones(2); oracle=CpuHeadOracle(a)
    original=oracles.exact_dot; reads=[]
    def signal_after_dot(*args):
        value=original(*args); reads.append(1); control.request(); return value
    with cooperative_interrupts() as control:
        with monkeypatch.context() as patch:
            patch.setattr(oracles,'exact_dot',signal_after_dot)
            result=dense_gumbel(oracle,h,a,gumbel_tapes(3),0x3f800000)
    assert result.status=='unresolved'
    assert len(result.resume_state['exact_rows'])==1
    resumed=resume_gumbel(result,oracle,h,a)
    assert resumed.status=='certified'
    assert resumed.telemetry['original_row_reads']==2


def test_completed_distribution_resume_does_not_recompute_exp(monkeypatch):
    import sec.log_domain as log
    from sec.mass_controls import run_rational
    from sec.mass_tapes import mass_tapes
    from sec.recovery_control import cooperative_interrupts
    import sec.mass_controls as engines
    original=engines.Engine.log_uniform
    def stop_after(self,name,p):
        value=original(self,name,p); control.request(); return value
    state=mass_tapes(19,0)
    with cooperative_interrupts() as control:
        with monkeypatch.context() as patch:
            patch.setattr(engines.Engine,'log_uniform',stop_after)
            result=run_rational('squeeze',(F(1,100),)*2,(F(5),)*2,lambda i:F(i+1),state)
    evaluations=result.telemetry['envelope_exp_evaluations']
    resumed=run_rational('squeeze',(F(1,100),)*2,(F(5),)*2,lambda i:F(i+1),json.loads(json.dumps(result.resume_state)))
    assert resumed.telemetry['envelope_exp_evaluations']==evaluations==2


def test_checkpoint_identity_must_match_saved_tape_keys(tmp_path):
    from sec.resume import save_sample_checkpoint, hidden_reference
    from sec.contracts import SampleResult
    from sec.mass_tapes import mass_tapes
    result=SampleResult(None,'unresolved','ideal_theorem','fixture',{},mass_tapes(3,7))
    manifest={'identity':{'method_id':'squeeze','sample_id':8,'rng_seed':3,'temperature_f32_bits':0x3f800000},
        'method_binding':{'method_id':'squeeze'},'hidden_state':hidden_reference(np.ones(2),tmp_path,{}),
        'restart_command':'resume','used_inputs':{}}
    with pytest.raises(ValueError,match='identity'): save_sample_checkpoint(result,manifest,tmp_path)


def test_native_precall_replay_preserves_key_and_unknown_work(tmp_path):
    from sec.resume import initial_sample_result, resume_sample, save_sample_checkpoint, hidden_reference, method_binding
    from sec.methods.native_dense import NativeDense
    from sec.contracts import SampleResult
    class Adapter:
        source_identity={'original':'fixture'}
    class NativeFixture(NativeDense):
        def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
            assert (sample_id,rng_seed,temperature_f32_bits)==(17,31,0x3f800000)
            assert h.tolist()==[1.,2.]
            return SampleResult(4,'native_finite','empirical_only',None,{'sample_seconds':2.},None)
    method=NativeFixture(Adapter())
    identity={'method_id':'D0','sample_id':17,'rng_seed':31,'temperature_f32_bits':0x3f800000}
    result=initial_sample_result(method,identity)
    manifest={'identity':identity,'method_binding':method_binding(method),'hidden_state':hidden_reference(np.array([1.,2.]),tmp_path,{}),
        'restart_command':'resume','used_inputs':{}}
    path=save_sample_checkpoint(result,manifest,tmp_path)
    resumed=resume_sample(path,method)
    assert resumed.token_id==4
    assert resumed.telemetry['recovery']['unacknowledged_work_seconds'] is None
    assert resumed.telemetry['recovery']['policy']=='replay original pre-call identity; unknown killed-call suffix retained'


def test_completed_packed_packet_is_exported_before_stop(monkeypatch):
    from types import SimpleNamespace
    from sec.selective_runtime import SelectiveRuntime
    from sec.recovery_control import cooperative_interrupts
    from sec.oracles import CpuHeadOracle
    from test_intervals_cpu import asset
    runtime=SelectiveRuntime.__new__(SelectiveRuntime)
    runtime.handle=None
    runtime.asset=asset(); runtime.cpu_oracle=CpuHeadOracle(runtime.asset)
    runtime.admission='fixture-admission'; runtime.method_binding_id='owned-target'; runtime.config={}
    runtime.last_host_state_setup_seconds=0.; runtime.zero_rho=[False,False]
    monkeypatch.setattr(runtime,'require_open',lambda:None)
    boxes=np.array([[-10.,10.],[-10.,10.]],np.float32)
    monkeypatch.setattr(runtime,'view',lambda slot,dtype,shape:boxes)
    def completed_call(*args,**kwargs):
        control.request('SIGINT during completed native return')
        return {'count':2,'token':0,'contenders':np.array([0,1]),'gpu_seconds':.25,
                'transfer_bytes':8,'scan_seconds':.3,'host_state_setup_seconds':.01}
    monkeypatch.setattr(runtime,'packed_scan',completed_call)
    monkeypatch.setattr(runtime,'masked_refine',lambda **kw:pytest.fail('stop must precede next native dispatch'))
    with cooperative_interrupts() as control:
        result=runtime.selective_sample('selective_gumbel',np.ones(2,np.float32),7,19,0x3f800000)
    assert result.status=='unresolved'
    assert result.telemetry['packed_scan_rows']==2 and result.telemetry['gpu_seconds']==.25
    assert result.telemetry['bounded_original_rows']==0
    assert result.resume_state['bounds']=={'0':['-10','10'],'1':['-10','10']}
    assert result.resume_state['native_handoff']['completed_phase']=='packed_scan'
    assert result.resume_state['native_handoff']['cpu_tapes']=='same-key reconstruction; native consumed prefix not exported'
    boxes[:]=999  # the portable checkpoint must not alias the native slot
    assert result.resume_state['bounds']['0']==['-10','10']


def test_development_runner_uses_same_manifest_and_replays_complete_block(tmp_path, monkeypatch):
    import sec.recover_development as runner
    import sec.samplers_cpu as samplers
    from sec.methods.adaptive_gumbel import GumbelMethod
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    a=asset(); h=np.ones(2,np.float32)
    def prepare(settings):
        methods={name:GumbelMethod(name,a,{},BoxOracle((0,1),(-10,-10),(10,10))) for name in settings['methods']}
        return methods,h,{'producer':'fixture'},{}
    monkeypatch.setattr(runner,'prepare_development',prepare)
    config=tmp_path/'config.json'
    config.write_text(json.dumps({'partition':'development_only','methods':['adaptive_gumbel','gumbel_shortlist_cpu'],
        'sample_id':3,'rng_seed':11,'temperature_f32_bits':0x3f800000,'order_seed':9}))
    manifest=tmp_path/'run'/'resume.json'
    original=samplers.gumbel_interval
    def stop_after(*args):
        value=original(*args); os.kill(os.getpid(),signal.SIGINT); return value
    with monkeypatch.context() as patch:
        patch.setattr(samplers,'gumbel_interval',stop_after)
        first=runner.recover_development(config,manifest)
    assert first['status']=='interrupted'
    original_manifest=manifest.read_bytes()
    second=runner.recover_development(config,manifest)
    assert second['status']=='complete'
    assert second['setup_seconds'] >= 0
    assert all(row['checkpoint_io_seconds'] >= 0 and row['invocation_seconds'] >= 0 for row in second['statistical_input']['observations'])
    assert manifest.read_bytes()==original_manifest
    assert second['recovery_comparison']['token_matches'] and second['recovery_comparison']['prefixes_match']
    assert len(second['statistical_input']['observations'])==2
    assert second['statistical_input']['unfinished_work']
    assert second['statistical_input']['complete_latency_mean_eligible'] is False
    assert (tmp_path/'run'/'run-index.json').exists()


@pytest.mark.parametrize('method',['squeeze','residual_race'])
def test_resource_stop_between_mass_subexpressions_preserves_exact_prefixes(method):
    from sec.mass_controls import run_rational
    from sec.mass_tapes import mass_tapes
    lower=(F(1,100),)*3; upper=(F(5),)*3; values=(F(1),F(2),F(3))
    for sample in range(8):
        state=mass_tapes(19,sample); expected_state=mass_tapes(19,sample)
        expected=run_rational(method,lower,upper,lambda i:values[i],expected_state)
        stopped=[False]
        def query(i):
            if not stopped[0]: stopped[0]=True; raise MemoryError('exact query after completed comparison left')
            return values[i]
        result=run_rational(method,lower,upper,query,state)
        if result.status=='unresolved':
            result=run_rational(method,lower,upper,query,json.loads(json.dumps(result.resume_state)))
        assert result.token_id==expected.token_id
        assert result.telemetry['tapes']==expected.telemetry['tapes']
        assert result.telemetry['candidate_rows']==expected.telemetry['candidate_rows']


def test_unbounded_fraction_codec_and_high_precision_unfinished_state():
    from sec.exact_codec import encode_fraction, decode_fraction
    from sec.mass_controls import run_real
    from sec.mass_tapes import mass_tapes
    from sec.recovery_control import cooperative_interrupts
    from sec.contracts import Interval
    from test_oracles import RealOracle
    value=F(-(1<<24001)+1,1<<20000)
    assert decode_fraction(encode_fraction(value))==value
    assert decode_fraction('1/4')==F(1,4)
    tiny=F(1,1<<20000)
    lower=(Interval(tiny,tiny),)*2; upper=(Interval(F(1),F(1)),)*2
    with cooperative_interrupts() as control:
        control.request()
        result=run_real('squeeze',lower,upper,RealOracle((F(1,2),F(3,4))),mass_tapes(19,0))
    assert result.status=='unresolved'
    saved=json.loads(json.dumps(result.resume_state))
    assert decode_fraction(saved['binding'][2][0][0])==tiny
    resumed=run_real('squeeze',lower,upper,RealOracle((F(1,2),F(3,4))),saved)
    assert resumed.status=='certified'


def test_checkpoint_binding_covers_prepared_packed_bytes():
    from sec.resume import method_binding, validate_resume
    from sec.methods.adaptive_gumbel import GumbelMethod
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    a=asset(); oracle=BoxOracle((0,1),(-10,-10),(10,10)); oracle._packed_asset=a
    method=GumbelMethod('adaptive_gumbel',a,{},oracle)
    previous=method_binding(method)
    a.scales[0,0]=np.float32(1)
    with pytest.raises(ValueError): validate_resume(previous,method_binding(method))


def test_changed_input_requires_explicit_parent_lineage_amendment():
    from sec.resume import new_lineage, validate_resume
    parent={'run_id':'original','used_inputs':{'source':{'sha256':'1'*64}},'producer_provenance':{'state':'2671359'}}
    child=new_lineage(parent,{'source':{'sha256':'2'*64}},'source repair')
    assert child['parent_run_id']=='original'
    assert child['producer_provenance']==parent['producer_provenance']
    assert child['amendment']['requalification_required']==['source']
    assert child['run_id']!=parent['run_id']
    with pytest.raises(ValueError): validate_resume(parent,child)


def test_cooperative_deep_header_stop_keeps_actual_completed_bits(monkeypatch):
    import sec.random_tape as tape
    from sec.contracts import TapeCursor,TapeKey
    from sec.progress import completed_work
    from sec.recovery_control import cooperative_interrupts,InterruptedSample
    bits='1'+'0'*300
    prefix=int(bits.ljust((len(bits)+7)//8*8,'0'),2).to_bytes((len(bits)+7)//8,'big')
    cursor=TapeCursor(TapeKey(17,2,0,'gumbel',1),len(bits),prefix)
    original=tape.read_bits
    completed=[]
    def request_after_read(cursor,count):
        result=original(cursor,count); completed.append(result[1]); control.request(); return result
    with cooperative_interrupts() as control:
        with monkeypatch.context() as patch:
            patch.setattr(tape,'read_bits',request_after_read)
            with pytest.raises(InterruptedSample) as caught: tape.gumbel_interval(cursor,128)
    assert completed_work(caught.value).cursors[cursor.key]==completed[-1]
    expected=tape.gumbel_interval(cursor,128)
    resumed=tape.gumbel_interval(completed[-1],128)
    assert resumed==expected


from test_baselines import certified_tiny_asset


@pytest.mark.parametrize('name',['dense_certified','dense_fused','adaptive_gumbel','gumbel_shortlist_cpu',
                                 'squeeze','residual_race','selective_gumbel','dispatched_selective_gumbel'])
def test_all_prepared_strict_methods_portable_checkpoint(tmp_path,certified_tiny_asset,name):
    from sec.methods import prepare_method
    from sec.resume import hidden_reference,method_binding,save_sample_checkpoint,resume_sample
    from sec.recovery_control import cooperative_interrupts
    from test_selective_gumbel import FixtureOracle
    a,h,config=certified_tiny_asset
    method=prepare_method(name,a,config,FixtureOracle(a))
    with cooperative_interrupts() as control:
        control.request()
        first=method.sample(h,5,19,0x3f800000)
    assert first.status=='unresolved'
    state=json.loads(json.dumps(first.resume_state))
    manifest={'identity':{'method_id':name,'sample_id':5,'rng_seed':19,'temperature_f32_bits':0x3f800000},
        'method_binding':method_binding(method),'hidden_state':hidden_reference(h,tmp_path,{'producer':'fixture'}),
        'used_inputs':{},'restart_command':'original --resume-manifest original.json'}
    checkpoint=save_sample_checkpoint(replace(first,resume_state=state),manifest,tmp_path)
    resumed=resume_sample(checkpoint,method)
    expected=method.sample(h,5,19,0x3f800000)
    assert resumed.status=='certified' and resumed.token_id==expected.token_id
    assert resumed.telemetry['sample_seconds']>=first.telemetry['sample_seconds']


def test_process_death_before_rename_preserves_previous_generation(tmp_path):
    import subprocess
    import sys
    from sec.artifacts import publish_json,read_verified_json
    path=tmp_path/'checkpoint.json'; publish_json(path,{'generation':1})
    code='''import os,sys
from pathlib import Path
from sec.artifacts import publish_json
os.replace=lambda *args: os._exit(17)
publish_json(Path(sys.argv[1]), {'generation':2})
'''
    child=subprocess.run([sys.executable,'-c',code,str(path)],capture_output=True,text=True)
    assert child.returncode==17
    assert read_verified_json(path)=={'generation':1}
    assert list(tmp_path.glob('.checkpoint.json.*'))  # retained orphan cannot be a published generation


@pytest.mark.parametrize('completed_members',[0,1,2])
def test_crash_at_each_block_member_boundary_replays_original_order(tmp_path,completed_members):
    from sec.resume import begin_block,begin_block_attempt,record_observation,statistical_input
    block=begin_block(schedule(),tmp_path); attempt,order=begin_block_attempt(block,tmp_path)
    for i in range(completed_members):
        record_observation(block,attempt,i,{**order[i],'status':'certified','active_seconds':float(i+1),'synchronized':True},tmp_path)
    records=statistical_input(tmp_path)
    assert records['observations']==[]
    assert len(records['partial_attempts'][0]['retained_observations'])==completed_members
    replay_id,replay=begin_block_attempt(block,tmp_path)
    assert replay_id!=attempt and replay==order


@pytest.mark.parametrize('later_refinement',[False,True])
def test_bounds_failure_retries_original_read_without_consuming_new_bits(monkeypatch,later_refinement):
    import sec.random_tape as tape
    from sec.samplers_cpu import shortlist_gumbel,resume_gumbel
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle,gumbel_tapes
    from sec.contracts import TapeCursor
    tapes=gumbel_tapes(3)
    if later_refinement:
        # Identical near-tie prefix requires another true refinement round.
        bits='1'+'0'*300+'1'+'0'*160
        prefix=int(bits.ljust((len(bits)+7)//8*8,'0'),2).to_bytes((len(bits)+7)//8,'big')
        tapes={i:TapeCursor(c.key,len(bits),prefix) for i,c in tapes.items()}
    a=asset(); h=np.ones(2,np.float32)
    def oracle():return BoxOracle((0,0),(0,0),(0,0)) if later_refinement else BoxOracle((0,1),(-10,-10),(10,10))
    expected=shortlist_gumbel(oracle(),h,a,copy.deepcopy(tapes),0x3f800000)
    original=tape.gumbel_bounds; calls=[]
    def fail_bounds(uniform,p):
        calls.append(p)
        if len(calls)==1:raise MemoryError('bounds after returned bits')
        return original(uniform,p)
    with monkeypatch.context() as patch:
        patch.setattr(tape,'gumbel_bounds',fail_bounds)
        stopped=shortlist_gumbel(oracle(),h,a,copy.deepcopy(tapes),0x3f800000)
    assert stopped.status=='unresolved'
    saved=replace(stopped,resume_state=json.loads(json.dumps(stopped.resume_state)))
    resumed=resume_gumbel(saved,oracle(),h,a)
    assert resumed.telemetry['tapes']==expected.telemetry['tapes']
    assert resumed.token_id==expected.token_id
    assert resumed.telemetry['live_rows']==expected.telemetry['live_rows']
    assert resumed.telemetry['elapsed_seconds']>=stopped.telemetry['elapsed_seconds']


@pytest.fixture
def recovery_runner(tmp_path,monkeypatch):
    import sec.recover_development as runner
    from sec.methods.adaptive_gumbel import GumbelMethod
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    a=asset(); h=np.ones(2,np.float32)
    def prepare(settings):
        return ({n:GumbelMethod(n,a,{},BoxOracle((0,1),(-10,-10),(10,10))) for n in settings['methods']},h,{'producer':'fixture'},{})
    monkeypatch.setattr(runner,'prepare_development',prepare)
    config=tmp_path/'config.json';config.write_text(json.dumps({'partition':'development_only',
        'methods':['adaptive_gumbel','gumbel_shortlist_cpu'],'sample_id':3,'rng_seed':11,
        'temperature_f32_bits':0x3f800000,'order_seed':9}))
    return runner,config,tmp_path/'run'/'resume.json'


@pytest.mark.parametrize('boundary',['commit_after','result_before','result_after','progress_before','progress_after','index_before','index_after'])
def test_committed_run_reconciles_each_finalization_crash_without_resampling(recovery_runner,monkeypatch,boundary):
    from sec.artifacts import read_verified_json
    from sec.methods.adaptive_gumbel import GumbelMethod
    runner,config,manifest=recovery_runner
    publish=runner.publish_json; commit=runner.commit_block
    def crash_write(path,value):
        kind=('result' if path.name=='result.json' else
              'progress' if path.name=='progress.json' and value.get('status')=='complete' else
              'index' if path.name=='run-index.json' and value['stages']['recovery_development']['status']=='complete' else None)
        if boundary==f'{kind}_before':raise OSError('finalization crash before write')
        publish(path,value)
        if boundary==f'{kind}_after':raise OSError('finalization crash after write')
    def crash_commit(*args):
        commit(*args)
        if boundary=='commit_after':raise OSError('finalization crash after commit')
    with monkeypatch.context() as patch:
        patch.setattr(runner,'publish_json',crash_write);patch.setattr(runner,'commit_block',crash_commit)
        with pytest.raises(OSError):runner.recover_development(config,manifest)
    commit_path=next(manifest.parent.glob('blocks/*/commit.json')); original_commit=commit_path.read_bytes()
    monkeypatch.setattr(GumbelMethod,'sample',lambda *args:pytest.fail('committed block must not sample again'))
    result=runner.recover_development(config,manifest)
    assert result['status']=='complete' and commit_path.read_bytes()==original_commit
    assert read_verified_json(manifest.parent/'progress.json')['status']=='complete'
    assert read_verified_json(manifest.parent/'run-index.json')['stages']['recovery_development']['status']=='complete'
    assert len(list(manifest.parent.glob('blocks/*/attempts/*/begin.json')))==1


def test_dependency_binding_hashes_actual_same_version_installed_bytes(tmp_path,monkeypatch):
    import importlib.metadata
    from sec.resume import distribution_binding,verify_used_inputs
    package=tmp_path/'package';package.mkdir()
    (package/'module.py').write_text('answer = 1\n')
    (package/'extension.so').write_bytes(b'original installed native artifact')
    (package/'RECORD').write_text('unchanged distribution inventory')
    class Distribution:
        version='1.2.3'
        files=['module.py','extension.so','RECORD']
        def locate_file(self,path):return package/path
    monkeypatch.setattr(importlib.metadata,'distribution',lambda name:Distribution())
    binding=distribution_binding('test-dependency')
    manifest={'used_inputs':{'dependency:test-dependency':binding}}
    verify_used_inputs(manifest)
    (package/'extension.so').write_bytes(b'modified installed native artifact')
    assert distribution_binding('test-dependency')['version']==binding['version']
    assert distribution_binding('test-dependency')['sha256']!=binding['sha256']
    with pytest.raises(ValueError):verify_used_inputs(manifest)
    (package/'extension.so').write_bytes(b'original installed native artifact')
    verify_used_inputs(manifest)
    (package/'module.py').write_text('answer = 2\n')
    with pytest.raises(ValueError):verify_used_inputs(manifest)


def test_version_only_dependency_metadata_cannot_claim_used_content_verification(monkeypatch):
    from sec.resume import verify_used_inputs
    from sec.artifacts import canonical_sha256
    import importlib.metadata
    monkeypatch.setattr(importlib.metadata,'version',lambda name:'1.2.3')
    legacy={'distribution':'test-dependency','version':'1.2.3','sha256':canonical_sha256({'name':'test-dependency','version':'1.2.3'})}
    with pytest.raises(ValueError,match='content'):verify_used_inputs({'used_inputs':{'dependency':legacy}})


def test_dependency_inventory_includes_required_native_distribution(tmp_path,monkeypatch):
    import importlib.metadata
    from sec.resume import dependency_bindings,verify_used_inputs
    for name in ('wrapper','native'):(tmp_path/name).write_bytes(name.encode())
    class Distribution:
        version='1'
        def __init__(self,name):
            self.files=[name]
            self.requires=['native==1', 'unused; extra == "test"'] if name=='wrapper' else []
        def locate_file(self,path):return tmp_path/path
    monkeypatch.setattr(importlib.metadata,'distribution',Distribution)
    bindings=dependency_bindings(('wrapper',))
    assert set(bindings)=={'dependency:wrapper','dependency:native'}
    verify_used_inputs({'used_inputs':bindings})
    (tmp_path/'native').write_bytes(b'changed native implementation')
    with pytest.raises(ValueError):verify_used_inputs({'used_inputs':bindings})


@pytest.mark.parametrize('site',['comparison_right','completed_log','categorical_cut','race_threshold','race_event'])
def test_mass_expression_failure_reuses_completed_operands_and_uniforms(monkeypatch,site):
    import sec.mass_controls as mass
    import sec.log_domain as log
    from sec.mass_tapes import mass_tapes
    method='residual_race' if site.startswith('race') else 'squeeze'
    lower=(F(4),)*2 if site=='comparison_right' else (F(1,100),)*3
    upper=(F(5),)*len(lower)
    values=(F(4),)*2 if site=='comparison_right' else (F(1),F(2),F(3))
    for sample in range(8):
        expected=mass.run_rational(method,lower,upper,lambda i:values[i],mass_tapes(19,sample))
        failed=[]
        with monkeypatch.context() as patch:
            if site=='comparison_right':
                original=mass.RationalBox.a
                def fail_right(*args):
                    if not failed:failed.append(True);raise MemoryError('completed comparison left')
                    return original(*args)
                patch.setattr(mass.RationalBox,'a',fail_right)
            elif site in ('completed_log','race_threshold'):
                original=mass.Engine.log_uniform
                def fail_log(*args):
                    value=original(*args)
                    if not failed:failed.append(True);raise MemoryError('completed log uniform')
                    return value
                patch.setattr(mass.Engine,'log_uniform',fail_log)
            else:
                module,name=(log,'mul') if site=='categorical_cut' else (mass,'logdiffexp')
                original=getattr(module,name)
                def fail_expression(*args):
                    if not failed:failed.append(True);raise MemoryError('expression after uniform')
                    return original(*args)
                patch.setattr(module,name,fail_expression)
            stopped=mass.run_rational(method,lower,upper,lambda i:values[i],mass_tapes(19,sample))
        if not failed:continue
        assert stopped.status=='unresolved'
        resumed=mass.run_rational(method,lower,upper,lambda i:values[i],json.loads(json.dumps(stopped.resume_state)))
        assert resumed.telemetry['tapes']==expected.telemetry['tapes']
        assert resumed.token_id==expected.token_id
        assert resumed.telemetry['candidate_rows']==expected.telemetry['candidate_rows']
        assert resumed.telemetry['elapsed_seconds']>=stopped.telemetry['elapsed_seconds']
        break
    else:pytest.fail('fixture never reached injected expression boundary')


def test_mass_uniform_publication_allocation_retains_original_read(monkeypatch):
    import sec.mass_controls as mass
    import sec.exact_codec as codec
    from sec.mass_tapes import mass_tapes
    lower=(F(4),)*2;upper=(F(5),)*2
    expected=mass.run_rational('squeeze',lower,upper,lambda i:F(4),mass_tapes(19,0))
    original=codec.encode_fraction; failed=[]
    def fail_geometry(value):
        if not failed and 0<value<1 and 1<value.denominator<2**20:
            failed.append(True);raise MemoryError('publishing returned uniform geometry')
        return original(value)
    with monkeypatch.context() as patch:
        patch.setattr(mass,'encode_fraction',fail_geometry);patch.setattr(codec,'encode_fraction',fail_geometry)
        stopped=mass.run_rational('squeeze',lower,upper,lambda i:F(4),mass_tapes(19,0))
    assert failed and stopped.status=='unresolved'
    resumed=mass.run_rational('squeeze',lower,upper,lambda i:F(4),json.loads(json.dumps(stopped.resume_state)))
    assert resumed.telemetry['tapes']==expected.telemetry['tapes'] and resumed.token_id==expected.token_id
