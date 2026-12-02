"""Locked confirmation schedule, admission, and durable replay behavior."""
import copy
from pathlib import Path
import numpy as np
import pytest
import yaml
from test_preregister import concrete_protocol,freeze_case
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.contracts import SampleResult
from sec.resume import file_binding
from sec.confirm import confirm


@pytest.fixture
def negative_confirmation_case(concrete_protocol, tmp_path, monkeypatch):
    import sec.confirm as runner
    p=concrete_protocol
    inputs={}
    for name in ('source','lock','table','certificate','state'):
        path=tmp_path/name;path.write_text(name);inputs[name]=file_binding(path)
    import json
    state_manifest=tmp_path/'states.json';state_manifest.write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['a','b']},'models':{}}))
    model_manifest=tmp_path/'model.json';model_manifest.write_text(json.dumps({'status':'verified','directory':str(tmp_path),'files':{'state':{'sha256':inputs['state']['sha256'],'bytes':(tmp_path/'state').stat().st_size}}}))
    sketch_manifest=tmp_path/'sketch.json';sketch_manifest.write_text(json.dumps({'identity':{},'tiles':[],'model_manifest':str(model_manifest)}))
    for name,manifest in [('state_manifest',state_manifest),('model_manifest',model_manifest),('sketch_manifest',sketch_manifest)]:inputs[name]=file_binding(manifest)
    definitions={c:{'state_manifest':str(state_manifest),'model_manifest':str(model_manifest),
        'sketch_manifest':str(sketch_manifest),'admission_manifest':str(tmp_path/'certificate'),
        'collector':'integrated_decode' if c=='body' else 'component_head','certificate_id':'test-cert','method_configs':{'dense':{},'sec':{}},'warmup_state_manifest':str(state_manifest)}
        for c in p['contrasts']}
    definitions['body']['decode_workload']={'kind':'body_interleaved','max_new_tokens':1,'context_limit':8192,'prefill_chunk_lengths':[128],'eos_token_ids':[0],'cache_policy':'fresh_full_kv','instrumentation':'separate_correctness_pass'}
    p['runner']={'mode':'development_rehearsal','owner':'component','study_id':'negative-fixture','collection_roots':{'component':str(tmp_path/'run'),'decode':str(tmp_path/'decode')},'rng_seed':31,'used_inputs':inputs,'contrasts':definitions}
    p['analysis']['measurement_roles']={c:'complete_body_step' if c=='body' else 'complete_head' for c in p['contrasts']}
    for c,definition in p['contrasts'].items():definition.update(measurement_role=p['analysis']['measurement_roles'][c],endpoint='complete sample' if c!='body' else 'complete body step')
    p['contrasts']['body']['endpoint']='complete_body_step:body_interleaved'
    recorded=[]
    class Method:
        guarantee='certified_real_head';binding_id='fixed-target';config={}
        def __init__(self,name):self.method_id=name
        def sample(self,h,sample,seed,bits):
            recorded.append((self.method_id,int(h[0]),sample,seed,bits))
            return SampleResult(0,'certified',self.guarantee,'test-cert',{},None)
        def synchronize(self):pass
    def prepare(protocol,contrast,out):
        states={canonical_sha256([d,'0']):{'h':np.array([i],np.float32),
            'provenance':{'document_id':d,'position':'0','source_split':'validation'}} for i,d in enumerate(('a','b'))}
        return (tuple(Method(m) for m in ('dense','sec')),states,states,{'setup':'synthetic development'},lambda:None)
    monkeypatch.setattr(runner,'prepare_contrast',prepare)
    monkeypatch.setattr(runner,'run_warmup',lambda *args,**kwargs:{'status':'complete','cost_us':0.,'fixture_only':True})
    # Deterministic complete observation clock: SEC is slower, irrespective of order.
    import sec.benchmark as benchmark
    clock={'now':1000,'start':True}
    def tick():
        if clock['start']:clock['start']=False;return clock['now']
        clock['now']+=20000 if recorded[-1][0]=='sec' else 10000
        clock['start']=True;return clock['now']
    monkeypatch.setattr(benchmark,'monotonic_ns',tick)
    path=tmp_path/'protocol.yaml';path.write_text(yaml.safe_dump(p))
    scheduled=[(r['method_id'],('a','b').index(r['document_id']),runner.sample_identity(p,r),31,
                int(p['contrasts'][r['contrast_id']]['temperature_f32_bits'],16)) for r in p['analysis']['schedule'] if c_owner(p,r)=='component_head']
    return path,scheduled,recorded


def c_owner(p,r):return p['runner']['contrasts'][r['contrast_id']]['collector']


def test_confirmation_does_not_skip_a_negative_candidate(negative_confirmation_case,tmp_path):
    protocol_path,scheduled_calls,recorded_calls=negative_confirmation_case
    result=confirm(protocol_path,tmp_path/'run')
    assert recorded_calls==scheduled_calls
    assert result['status']=='awaiting_integrated'
    assert result['collection_status']=='component_collection_complete'
    rows=read_verified_json(tmp_path/'run'/'normalized.json')['observations']
    assert {r['elapsed_us'] for r in rows if r['method_id']=='sec'}=={20.}
    assert {r['elapsed_us'] for r in rows if r['method_id']=='dense'}=={10.}
    assert result['analysis'] is None
    assert result['authorizes_protected'] is False


@pytest.mark.parametrize('name',['source','lock','table','certificate','state'])
def test_changed_used_bytes_fail_before_collection(negative_confirmation_case,tmp_path,name):
    path,_,calls=negative_confirmation_case
    (tmp_path/name).write_text('tampered')
    with pytest.raises(ValueError,match='changed|mismatch'):confirm(path,tmp_path/'run')
    assert calls==[]


def test_protocol_change_rejected_on_resume(negative_confirmation_case,tmp_path):
    path,_,calls=negative_confirmation_case
    confirm(path,tmp_path/'run');calls.clear()
    p=yaml.safe_load(path.read_text());p['runner']['rng_seed']+=1;path.write_text(yaml.safe_dump(p))
    with pytest.raises(ValueError,match='changed|binding'):confirm(path,tmp_path/'run',tmp_path/'run'/'resume-manifest.json')
    assert calls==[]


def test_completed_reconciliation_checks_children_without_preparing(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,calls=negative_confirmation_case
    first=confirm(path,tmp_path/'run');calls.clear()
    import sec.confirm as runner
    monkeypatch.setattr(runner,'prepare_contrast',lambda *args:pytest.fail('completed reconciliation prepared methods'))
    assert confirm(path,tmp_path/'run',tmp_path/'run'/'resume-manifest.json')==first
    assert not calls
    row=next((tmp_path/'run').rglob('observations-*.json'));row.unlink()
    with pytest.raises((ValueError,FileNotFoundError)):confirm(path,tmp_path/'run')


def test_unfinished_primary_prevents_unblinding_and_later_work(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,calls=negative_confirmation_case
    import sec.confirm as runner
    from sec.benchmark import run_balanced_blocks
    def interrupt(*args,**kwargs):
        result=run_balanced_blocks(*args,**kwargs)
        return {**result,'status':'interrupted'}
    monkeypatch.setattr(runner,'run_balanced_blocks',interrupt)
    monkeypatch.setattr(runner,'analyze_paired',lambda *args:pytest.fail('premature unblind'))
    result=confirm(path,tmp_path/'run')
    assert result['status']=='interrupted' and result['analysis'] is None
    assert len(calls)<len(negative_confirmation_case[1])
    assert read_verified_json(tmp_path/'run'/'report.json')['status']=='interrupted'


def test_certificate_mismatch_is_invalid_never_distribution_override(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,calls=negative_confirmation_case
    import sec.confirm as runner
    original=runner.prepare_contrast
    def bad(*args):
        methods,states,warm,metadata,close=original(*args)
        original_sample=methods[1].sample
        def sample(*a):
            result=original_sample(*a)
            return SampleResult(result.token_id,result.status,result.guarantee,'wrong-certificate',result.telemetry,result.resume_state)
        methods[1].sample=sample
        return methods,states,warm,metadata,close
    monkeypatch.setattr(runner,'prepare_contrast',bad)
    result=confirm(path,tmp_path/'run')
    assert result['status']=='invalid' and result['analysis'] is None
    assert 'certificate' in result['failure']['message']
    assert list((tmp_path/'run'/'failures').glob('*.json'))


def test_development_mode_rejects_protected_provenance(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,_=negative_confirmation_case
    import sec.confirm as runner
    original=runner.prepare_contrast
    def protected(*args):
        methods,states,warm,meta,close=original(*args)
        for value in states.values():value['provenance']['source_split']='protected'
        return methods,states,warm,meta,close
    monkeypatch.setattr(runner,'prepare_contrast',protected)
    result=confirm(path,tmp_path/'run')
    assert result['status']=='invalid' and result['analysis'] is None


def test_frozen_measurement_roles_reject_head_label_for_integrated(concrete_protocol):
    from sec.analysis import analyze_paired
    p=concrete_protocol['analysis'];p['measurement_roles']={c:'complete_body_step' if c=='body' else 'complete_head' for c in concrete_protocol['contrasts']}
    cell=next(r for r in p['schedule'] if r['contrast_id']=='body')
    row={**cell,'protocol_id':p['protocol_id'],'input_sha256':p['input_sha256'],'workload_role':'complete_head',
         'lineage_sha256':'a'*64,'status':'complete','partial_effort':False,'elapsed_us':1.,'elapsed_lower_us':1.,'correct':True}
    with pytest.raises(ValueError,match='role'):analyze_paired([row],p)


def test_real_freeze_requires_executable_definitions(freeze_case,tmp_path):
    from sec.preregister import freeze_protocol
    config,_,pilot,_=freeze_case
    config['confirmation']['locked_protocols']['component'].pop('runner',None)
    path=tmp_path/'draft.yaml';path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='runner|collection'):freeze_protocol(path,pilot,tmp_path/'frozen')


def test_hard_sample_retains_effort_and_replays_original_block(negative_confirmation_case,tmp_path,monkeypatch):
    path,scheduled,calls=negative_confirmation_case
    import sec.confirm as runner
    original=runner.prepare_contrast;fault={'pending':True}
    def prepare(*args):
        methods,states,warm,meta,close=original(*args)
        for method in methods:
            real=method.sample
            def draw(h,sample,seed,bits,real=real,method=method):
                result=real(h,sample,seed,bits)
                if fault['pending'] and method.method_id=='sec':
                    fault['pending']=False
                    return SampleResult(None,'unresolved',method.guarantee,'test-cert',
                        {'elapsed_seconds':.125,'failure':{'reason':'allocator_failure','error_type':'MemoryError','message':'hard sample retained'}},
                        {'phase':'not_entered','identity':{'sample_id':sample,'rng_seed':seed,'temperature_f32_bits':bits},'unacknowledged_work_seconds':None})
                return result
            method.sample=draw
        return methods,states,warm,meta,close
    monkeypatch.setattr(runner,'prepare_contrast',prepare)
    first=confirm(path,tmp_path/'run')
    assert first['status']=='interrupted' and first['analysis'] is None
    second=confirm(path,tmp_path/'run',tmp_path/'run'/'resume-manifest.json')
    assert second['analysis'] is None
    assert second['effort_eligible'] is False
    from sec.resume import statistical_input
    evidence=statistical_input(tmp_path/'run'/'phases'/'0')
    assert evidence['unfinished_work'][0]['result']['telemetry']['elapsed_seconds']==.125
    assert evidence['partial_attempts'] and evidence['observations']
    # After the diagnostic continuation the original first complete ordered
    # pair is replayed intact, retaining the same original sample key.
    n=len(first['phases']['0']['result']['statistical_input']['observations']) if 'result' in first['phases']['0'] else 0
    assert calls[2:4]==scheduled[:2] or calls[3:5]==scheduled[:2]


def test_protected_mode_has_no_development_escape_without_seal(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,calls=negative_confirmation_case
    p=yaml.safe_load(path.read_text());p['runner']['mode']='protected';p['runner']['run_binding']=str(tmp_path/'absent-binding.json')
    p['runner']['contrasts']['body']['decode_workload']={'kind':'body_interleaved','max_new_tokens':1,'context_limit':8192,'prefill_chunk_lengths':[128],'eos_token_ids':[0],'cache_policy':'fresh_full_kv','instrumentation':'separate_correctness_pass'}
    p['contrasts']['body']['endpoint']='complete_body_step:body_interleaved'
    path.write_text(yaml.safe_dump(p))
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    with pytest.raises(FileNotFoundError):confirm(path,tmp_path/'run')
    assert not calls


def test_component_collection_normalizer_verifies_actual_children(negative_confirmation_case,tmp_path):
    path,scheduled,_=negative_confirmation_case
    confirm(path,tmp_path/'run')
    from sec.confirm import normalize_collection
    protocol=yaml.safe_load(path.read_text());collection=tmp_path/'run'/'collection.json'
    assert len(normalize_collection(collection,protocol))==len(scheduled)
    hidden=next((tmp_path/'run'/'phases').rglob('hidden-*.npy'));hidden.write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash'):normalize_collection(collection,protocol)


def test_different_output_needs_explicit_consumer_lineage(negative_confirmation_case,tmp_path):
    path,_,calls=negative_confirmation_case
    with pytest.raises(ValueError,match='collection root'):confirm(path,tmp_path/'other')
    assert not calls


def test_evaluation_diagnostics_are_a_separate_post_timing_sink(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,calls=negative_confirmation_case
    import sec.confirm as runner
    seen=[]
    def diagnostic(protocol,contrast,methods,states,directory):
        assert calls
        destination=Path(directory)/'evaluation-only.json'
        publish_json(destination,{'scope':'post_timing_evaluation_only','true_logits':['oracle-only']})
        seen.append(destination)
        return file_binding(destination)
    monkeypatch.setattr(runner,'evaluate_only',diagnostic)
    result=confirm(path,tmp_path/'run')
    assert seen and result['analysis'] is None
    rows=read_verified_json(tmp_path/'run'/'normalized.json')['observations']
    assert all('true_logits' not in row for row in rows)


def test_runner_accepts_actual_installed_content_dependencies(negative_confirmation_case,tmp_path):
    from sec.resume import dependency_bindings
    path,scheduled,calls=negative_confirmation_case
    protocol=yaml.safe_load(path.read_text())
    protocol['runner']['used_inputs'].update(dependency_bindings(('packaging',)))
    path.write_text(yaml.safe_dump(protocol))
    result=confirm(path,tmp_path/'run')
    assert result['status']=='awaiting_integrated' and calls==scheduled


@pytest.mark.parametrize('change',['format','files','entry_path','entry_sha256','version'])
def test_runner_rejects_malformed_installed_bindings(negative_confirmation_case,change):
    from sec.preregister import validate_protocol
    from sec.resume import dependency_bindings
    path,_,_=negative_confirmation_case;p=yaml.safe_load(path.read_text())
    bindings=dependency_bindings(('packaging',));item=bindings['dependency:packaging']
    if change=='format':item['format']='arbitrary-object'
    elif change=='files':item['files']={}
    elif change=='version':item.pop('version')
    elif change=='entry_path':item['files'][0].pop('path')
    else:item['files'][0]['sha256']='unbound'
    p['runner']['used_inputs'].update(bindings)
    with pytest.raises(ValueError,match='protocol'):validate_protocol(p)


def test_preparation_failure_has_durable_marker_and_unknown_counters(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,calls=negative_confirmation_case
    import sec.confirm as runner
    observed=[]
    def fail(*args):
        report=read_verified_json(tmp_path/'run'/'report.json')
        observed.append(report['phases']['0'])
        raise MemoryError('preparation allocation failed')
    monkeypatch.setattr(runner,'prepare_contrast',fail)
    result=confirm(path,tmp_path/'run')
    assert observed[0]['status']=='preparing'
    assert result['status']=='interrupted' and not calls
    phase=result['phases']['0']
    assert phase['setup'] is None and phase['setup_missing_reason']
    assert phase['invocation']['elapsed_ns']>0
    assert phase['failure']['reason']=='allocator_failure'
    assert list((tmp_path/'run'/'phases'/'0'/'invocations').glob('*/preparing.json'))


def test_setup_and_warmup_publish_before_preentry_failure_and_remain_linked(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,_=negative_confirmation_case
    import sec.confirm as runner
    import sec.benchmark as benchmark
    original_prepare=runner.prepare_contrast;original_measure=benchmark.measure_sample
    preparations=[];fault={'once':True}
    def prepare(*args):
        methods,states,warm,metadata,close=original_prepare(*args)
        metadata={'preparation_number':len(preparations)+1,'resources':{'ambient_counter':77+len(preparations)}}
        preparations.append(metadata)
        return methods,states,warm,metadata,close
    def measured(*args):
        if fault['once']:
            fault['once']=False
            phase=read_verified_json(tmp_path/'run'/'report.json')['phases']['0']
            assert phase['setup']==preparations[0]
            assert phase['warmup']['status']=='complete'
            raise KeyboardInterrupt('pre-entry boundary')
        return original_measure(*args)
    monkeypatch.setattr(runner,'prepare_contrast',prepare);monkeypatch.setattr(benchmark,'measure_sample',measured)
    first=confirm(path,tmp_path/'run');before=(tmp_path/'run'/'report.json').read_bytes()
    assert first['phases']['0']['setup']==preparations[0]
    second=confirm(path,tmp_path/'run',tmp_path/'run'/'resume-manifest.json')
    phase=second['phases']['0']
    assert phase['setup']==preparations[1]
    assert phase['invocation']['prior_record']['setup']==preparations[0]
    assert Path(second['previous_report']['path']).read_bytes()==before
    assert len(list((tmp_path/'run'/'phases'/'0'/'invocations').glob('*/setup.json')))==2


def test_preparation_publication_failure_keeps_initiating_cause(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,_=negative_confirmation_case
    import sec.confirm as runner
    original=MemoryError('original preparation failure');publish=runner.publish_phase
    def fail(*args):raise original
    def publish_failure(directory,stage,*args):
        if stage=='failure':raise OSError('secondary journal failure')
        return publish(directory,stage,*args)
    monkeypatch.setattr(runner,'prepare_contrast',fail);monkeypatch.setattr(runner,'publish_phase',publish_failure)
    with pytest.raises(MemoryError) as caught:confirm(path,tmp_path/'run')
    assert caught.value is original
    assert any('secondary journal failure' in note for note in original.__notes__)


def test_completed_reconciliation_checks_durable_setup_stage_bytes(negative_confirmation_case,tmp_path):
    path,_,_=negative_confirmation_case
    confirm(path,tmp_path/'run')
    marker=next((tmp_path/'run'/'phases').glob('*/invocations/*/setup.json'))
    marker.write_bytes(b'changed setup history')
    with pytest.raises(ValueError,match='changed'):
        confirm(path,tmp_path/'run',tmp_path/'run'/'resume-manifest.json')


def test_each_partial_resume_archives_its_immediate_prior_parent(negative_confirmation_case,tmp_path,monkeypatch):
    path,_,_=negative_confirmation_case
    import sec.benchmark as benchmark
    measure=benchmark.measure_sample;fault={'remaining':2}
    def interrupt(*args):
        if fault['remaining']:
            fault['remaining']-=1;raise KeyboardInterrupt('repeated external boundary')
        return measure(*args)
    monkeypatch.setattr(benchmark,'measure_sample',interrupt)
    confirm(path,tmp_path/'run');first=(tmp_path/'run'/'report.json').read_bytes()
    confirm(path,tmp_path/'run');second=(tmp_path/'run'/'report.json').read_bytes()
    final=confirm(path,tmp_path/'run')
    immediate=Path(final['previous_report']['path']);assert immediate.read_bytes()==second
    prior=read_verified_json(immediate)['previous_report'];assert Path(prior['path']).read_bytes()==first


def test_nonunit_real_warmup_guard_and_both_trend_windows(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from sec.confirm import run_warmup,verify_warmup
    from sec.methods.adaptive_gumbel import GumbelMethod
    from sec.pilot_calibration import warmup_rule
    import sec.benchmark as boundary
    bits=0x3f333333;seen=[];ticks=iter(range(0,10000000,1000))
    monkeypatch.setattr(boundary,'monotonic_ns',lambda:next(ticks))
    method=GumbelMethod('adaptive_gumbel',SimpleNamespace(d=2),{'temperature_f32_bits':bits},None)
    method.binding_id='temperature-guard-fixture'
    def sample(h,sample,seed,temperature):
        method.check(h,temperature);seen.append(temperature)
        return SampleResult(0,'certified',method.guarantee,'fixture',{},None)
    method.sample=sample
    state={'s':{'h':np.ones(2,np.float32),'provenance':{'document_id':'dev','position':0,'source_split':'validation'}}}
    protocol={'contrasts':{'temperature':{'model':'qwen','temperature_f32_bits':hex(bits)}},
        'runner':{'mode':'development_rehearsal','rng_seed':1,'used_inputs':{}},'sec_config':{'bits':6,'group_size':64},
        'calibration':{'warmup_rule':warmup_rule(1000.)}}
    record=run_warmup(protocol,'temperature',(method,),state,tmp_path,'restart')
    assert record['status']=='complete' and seen and set(seen)=={bits}
    for path in tmp_path.rglob('resume.json'):
        assert read_verified_json(path)['temperature_f32_bits']==bits
    verify_warmup(record,tmp_path,protocol,contrast='temperature')
    bad=copy.deepcopy(protocol);bad['contrasts']['temperature']['temperature_f32_bits']='0x3f800000'
    with pytest.raises(ValueError,match='temperature'):verify_warmup(record,tmp_path,bad,contrast='temperature')
