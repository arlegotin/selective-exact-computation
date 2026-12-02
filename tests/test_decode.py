"""Integrated boundary behavior, including histories and unfinished exact draws."""
import copy
import numpy as np
import pytest
from sec.contracts import SampleResult


def test_trajectory_checker_locates_a_divergence():
    from sec.decode import compare_trajectories
    dense = {"token_ids": [1, 2, 3], "body_hashes": ["a", "b", "c"], "kv_hashes": ["x", "y", "z"]}
    selective = {**dense, "token_ids": [1, 8, 3]}
    result = compare_trajectories(dense, selective)
    assert result["matches"] is False
    assert result["first_divergent_step"] == 1


@pytest.mark.parametrize('field',['history_hashes','body_hashes','kv_hashes','tape_ids'])
def test_checker_identifies_first_wrong_boundary(field):
    from sec.decode import compare_trajectories
    a={k:['a','b','c'] for k in ('history_hashes','body_hashes','kv_hashes','tape_ids')}
    a['token_ids']=[1,7,0];b=copy.deepcopy(a);b[field][1]='bad'
    result=compare_trajectories(a,b)
    assert result['first_divergent_step']==1 and result['field']==field


class Body:
    """Deterministic changing body with native-style mutable logical KV."""
    source_identity={'fixture':'body'}
    def new_cache(self):return []
    def forward(self,ids,cache):
        cache.extend(ids)
        return np.asarray([sum(cache),len(cache)],np.float32)
    def synchronize(self,h,cache):pass
    def snapshot(self,h,cache):
        from sec.artifacts import canonical_sha256
        return {'body_hash':canonical_sha256(h.tolist()),'kv_hash':canonical_sha256(cache),'offset':len(cache)}


class Head:
    method_id='dense';guarantee='certified_real_head';config={};binding_id='fixture-head'
    def __init__(self,tokens=(7,0,6),fail=False):self.tokens=tokens;self.seen=[];self.fail=fail
    def sample(self,h,sample,seed,bits):
        self.seen.append((h.tolist(),sample,seed,bits))
        if self.fail:
            self.fail=False
            return SampleResult(None,'unresolved',self.guarantee,'cert',{'elapsed_seconds':.25},
                {'phase':'not_entered','identity':{'sample_id':sample,'rng_seed':seed,'temperature_f32_bits':bits},'unacknowledged_work_seconds':None})
        return SampleResult(self.tokens[int(h[1])-3],'certified',self.guarantee,'cert',{},None)
    def resume(self,r,h):
        x=r.resume_state['identity'];return self.sample(h,x['sample_id'],x['rng_seed'],x['temperature_f32_bits'])
    def synchronize(self):pass


def policy(kind='natural_eos',length=3):
    return {'kind':kind,'max_new_tokens':length,'context_limit':16,'prefill_chunk_lengths':[2,1],
            'eos_token_ids':[0],'cache_policy':'fresh_full_kv','instrumentation':'separate_correctness_pass'}


def test_reserved_output_and_natural_eos_share_step_tapes():
    from sec.decode_runtime import DecodeMethod
    a,b=Head(),Head()
    x=DecodeMethod(a,Body(),policy(),diagnostic=True).sample(np.array([1,2,3]),41,9,0x3f800000)
    y=DecodeMethod(b,Body(),policy(),diagnostic=True).sample(np.array([1,2,3]),41,9,0x3f800000)
    assert x.telemetry['trajectory']['token_ids']==[7,0]
    assert x.telemetry['trajectory']['termination']=='natural_eos'
    assert x.telemetry['trajectory']['kv_offsets']==[3,4]
    assert [v[0] for v in a.seen]==[[6.,3.],[13.,4.]]
    assert a.seen==b.seen and a.seen[0][1]!=a.seen[1][1]
    assert y.telemetry['trajectory']['body_hashes']==x.telemetry['trajectory']['body_hashes']


def test_fixed_work_does_not_masquerade_as_natural_eos():
    from sec.decode_runtime import DecodeMethod
    result=DecodeMethod(Head(),Body(),policy('fixed_work_replay'),diagnostic=True).sample(np.array([1,2,3]),41,9,0x3f800000)
    trajectory=result.telemetry['trajectory']
    assert trajectory['token_ids']==[7,0,6]
    assert trajectory['termination']=='fixed_work_complete' and trajectory['sampled_eos_steps']==[1]


def test_context_censoring_is_between_completed_draws():
    from sec.decode_runtime import DecodeMethod
    p=policy();p['context_limit']=3
    result=DecodeMethod(Head(),Body(),p).sample(np.array([1,2,3]),41,9,0x3f800000)
    assert result.telemetry['trajectory']['token_ids']==[7]
    assert result.telemetry['trajectory']['termination']=='context_censored'


def test_portable_pending_request_reconstructs_same_calls_before_head_resume(tmp_path):
    from sec.decode_runtime import DecodeMethod
    from sec.resume import hidden_reference,method_binding,save_sample_checkpoint,resume_sample
    head=Head(fail=True);method=DecodeMethod(head,Body(),policy(),diagnostic=True)
    ids=np.array([1,2,3],np.int32);result=method.sample(ids,41,9,0x3f800000)
    assert result.status=='unresolved' and result.token_id is None
    state=result.resume_state
    assert state['request']['accepted_token_ids']==[]
    binding={'identity':{'sample_id':41,'rng_seed':9,'temperature_f32_bits':0x3f800000},
             'hidden_state':hidden_reference(ids,tmp_path,{'partition':'development'}),
             'method_binding':method_binding(method),'used_inputs':{},'restart_command':'test'}
    checkpoint=save_sample_checkpoint(result,binding,tmp_path)
    resumed=resume_sample(checkpoint,method)
    assert resumed.telemetry['trajectory']['token_ids']==[7,0]
    assert resumed.telemetry['recovery']['reconstructed_offset']==3
    assert resumed.telemetry['recovery']['replay_ns']>0
    bad=copy.deepcopy(result);bad.resume_state['request']['snapshot']['kv_hash']='wrong'
    with pytest.raises(ValueError,match='reconstruction'):method.resume(bad,ids)


def test_cli_has_actual_decode_command(monkeypatch,capsys):
    from sec.__main__ import main
    import sys
    monkeypatch.setattr(sys,'argv',['sec','--help'])
    with pytest.raises(SystemExit):main()
    assert 'confirm-decode' in capsys.readouterr().out


def test_step_journals_are_referenced_and_accepted_history_survives(tmp_path):
    from sec.decode_runtime import DecodeMethod
    from sec.resume import file_binding
    method=DecodeMethod(Head(),Body(),policy(),journal=tmp_path,diagnostic=True)
    result=method.sample(np.array([1,2,3]),41,9,0x3f800000)
    records=result.telemetry['trajectory']['step_records']
    assert len(records)==4
    assert all(file_binding(__import__('pathlib').Path(r['path']))==r for r in records)
    import json
    assert [e['token_id'] for r in records if (e:=__import__('sec.artifacts',fromlist=['read_verified_json']).read_verified_json(r['path']))['phase']=='accepted']==[7,0]


def test_pending_nested_head_certificate_mismatch_rejected():
    from sec.decode_runtime import DecodeMethod
    method=DecodeMethod(Head(fail=True),Body(),policy())
    result=method.sample(np.array([1,2,3]),41,9,0x3f800000)
    result.resume_state['head_result']['certificate_id']='foreign'
    with pytest.raises(ValueError,match='certificate|target'):method.resume(result,np.array([1,2,3]))


from test_preregister import concrete_protocol
from test_token_plan import token_case


@pytest.fixture
def integrated_case(concrete_protocol,token_case,tmp_path,monkeypatch):
    import hashlib,json,yaml
    from pathlib import Path
    from sec.artifacts import canonical_sha256
    from sec.resume import file_binding
    from sec.method_order import ordered_protocol_schedule
    import sec.decode as decode
    import sec.confirm as confirm
    plans,plan,definition,required,encode,parts,_=token_case
    doc=next(d for d in parts['development'] if d['dataset']=='human_eval');tokens=encode(doc['text'])
    plan=copy.deepcopy(plan);plan['split']='development'
    plan['documents']=[{'document_id':doc['id'],'dataset':'human_eval','source_split':'all',
        'text_sha256':hashlib.sha256(doc['text'].encode()).hexdigest(),
        'token_ids_sha256':hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest(),'token_count':len(tokens)}]
    plan['states']=[{'document_id':doc['id'],'position':'3','window_start':0,'input_ids':tokens[:4],'selected_index':3}]
    source=tmp_path/'fixture-body.py';source.write_text('synthetic body source')
    plan['source_identity']['model_class_source']=str(source);plan['source_identity']['model_class_sha256']=file_binding(source)['sha256']
    tokenizer=tmp_path/'tokenizer.json';tokenizer.write_text('{}')
    tokenizer_sha=file_binding(tokenizer)['sha256'];plan['source_identity']['tokenizer_sha256']=tokenizer_sha
    state=tmp_path/'plan.json';state.write_text(json.dumps(plan))
    model=tmp_path/'model.json';model.write_text(json.dumps({'V':256,'status':'verified','directory':str(tmp_path),'weight_sha256':'a'*64,'files':{'tokenizer.json':{'sha256':tokenizer_sha,'bytes':2}}}))
    dummy=tmp_path/'dummy.json';dummy.write_text(json.dumps({'identity':{},'tiles':[],'model_manifest':str(model)}))
    head_state=tmp_path/'head-state.json';head_state.write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['a','b']},'models':{}}))
    p=concrete_protocol;p['analysis']['schedule']=[r for r in p['analysis']['schedule'] if r['contrast_id']!='body']
    p['analysis']['schedule'] += [dict(contrast_id='body',document_id=doc['id'],position='3',session_id=s,tape_id='t',repeat=r,method_id=m) for s in ('s1','s2') for r in range(2) for m in ('dense','sec')]
    p['analysis']['schedule']=ordered_protocol_schedule(p['analysis']['schedule'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    p['contrasts']['body'].update(dataset='humaneval',population_documents=129,context_tokens=4)
    p['analysis']['measurement_roles']={c:'complete_body_step' if c=='body' else 'complete_head' for c in p['contrasts']}
    for c,d in p['contrasts'].items():d.update(measurement_role=p['analysis']['measurement_roles'][c],endpoint='complete_body_step:body_interleaved' if c=='body' else 'complete head')
    specs={c:{'state_manifest':str(state),'warmup_state_manifest':str(state),'model_manifest':str(model),
        'sketch_manifest':str(dummy),'admission_manifest':str(dummy),'certificate_id':'cert','method_configs':{'dense':{},'sec':{}},
        'collector':'integrated_decode' if c=='body' else 'component_head'} for c in p['contrasts']}
    for c in specs:
        if c!='body':specs[c]['state_manifest']=specs[c]['warmup_state_manifest']=str(head_state)
    specs['body']['decode_workload']={**policy('body_interleaved',1),'prefill_chunk_lengths':[2,2]}
    from sec.operation_recovery import transitive_inputs
    used=transitive_inputs([state,model,dummy,head_state])
    p['runner']={'mode':'development_rehearsal','owner':'decode','study_id':'integrated-fixture','rng_seed':31,
        'warmup_policy':'development_functional','collection_roots':{'component':str(tmp_path/'component'),'decode':str(tmp_path/'decode')},'used_inputs':used,'contrasts':specs}
    monkeypatch.setattr(confirm,'preflight_contrast',lambda *a:(None,None))
    encode.eos_token_ids=(0,);encode.model_context_limit=16
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load_encoder',lambda *a:encode)
    calls=[]
    def prepare(p,c,out):
        calls.append(c);states={}
        for item in decode.planned_states(p,c,encode=encode):
            states[canonical_sha256([item['document_id'],item['position']])]={'h':np.asarray(item['input_ids'],np.int32),
                'provenance':{**item['provenance'],'token_plan':file_binding(state)}}
        methods=[]
        for name in ('dense','sec'):
            head=Head();head.method_id=name
            body=Body();body.source_identity=plan['source_identity']
            methods.append(decode.DecodeMethod(head,body,specs[c]['decode_workload'],journal=Path(out)/'requests'/name))
        return tuple(methods),states,states,{'resources':{'scope':'synthetic'}},lambda:None
    monkeypatch.setattr(decode,'prepare_contrast',prepare)
    path=tmp_path/'decode.yaml';path.write_text(yaml.safe_dump(p))
    return decode,p,path,tmp_path/'decode',calls


def test_integrated_producer_owns_only_body_and_normalizes_full_trajectory(integrated_case):
    decode,p,path,out,calls=integrated_case
    result=decode.decode_compare(path,out)
    assert result['status']=='awaiting_finalization' and result['analysis'] is None
    assert calls==['body','body']
    rows=decode.normalize_collection(out/'collection.json',p)
    assert len(rows)==8 and all(r['workload_role']=='complete_body_step' for r in rows)
    assert {r['contrast_id'] for r in rows}=={'body'}
    # No new body/head work on completed reconciliation.
    before=list(calls);assert decode.decode_compare(path,out)==result;assert calls==before
    assert decode.normalize_collection(out/'collection.json',p)==rows


def test_normalizer_rejects_mutated_actual_step_journal(integrated_case):
    decode,p,path,out,_=integrated_case
    decode.decode_compare(path,out)
    step=next(out.rglob('*-accepted.json'));step.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed|bytes'):decode.normalize_collection(out/'collection.json',p)


def test_negative_component_observations_cannot_remove_integrated_schedule(integrated_case):
    decode,p,path,out,calls=integrated_case
    p['runner']['study_id']='negative-primary-still-integrated'
    import yaml
    path.write_text(yaml.safe_dump(p))
    result=decode.decode_compare(path,out)
    assert result['collection_status']=='integrated_collection_complete'
    assert len(decode.normalize_collection(out/'collection.json',p))==8


def test_later_invalid_plan_rejects_before_any_decode_preparation(integrated_case):
    decode,p,path,out,calls=integrated_case
    import yaml
    # All integrated-owned plans validate before the first prepared body.
    p['runner']['contrasts']['code']['collector']='integrated_decode'
    p['runner']['contrasts']['code']['decode_workload']=copy.deepcopy(p['runner']['contrasts']['body']['decode_workload'])
    p['contrasts']['code'].update(measurement_role='complete_body_step',endpoint='complete_body_step:body_interleaved')
    p['analysis']['measurement_roles']['code']='complete_body_step'
    path.write_text(yaml.safe_dump(p))
    with pytest.raises(ValueError):decode.decode_compare(path,out)
    assert calls==[]


def test_integrated_pending_head_continues_then_replays_whole_block(integrated_case,monkeypatch):
    decode,p,path,out,calls=integrated_case
    prepare=decode.prepare_contrast;fault={'once':True}
    def faulted(*a):
        methods,states,warm,metadata,close=prepare(*a)
        original=methods[1].head.sample
        def sample(*args):
            if fault['once']:
                fault['once']=False;methods[1].head.fail=True
            return original(*args)
        methods[1].head.sample=sample
        return methods,states,warm,metadata,close
    # Inject after real functional warmup, preserving a measured pending request.
    warm=__import__('sec.confirm',fromlist=['run_warmup']).run_warmup
    def warmed(*args,**kw):
        record=warm(*args,**kw)
        for method in args[2]:
            if method.method_id=='sec':method.head.fail=True
        return record
    monkeypatch.setattr('sec.confirm.run_warmup',warmed)
    first=decode.decode_compare(path,out)
    assert first['status']=='interrupted'
    monkeypatch.setattr('sec.confirm.run_warmup',warm)
    final=decode.decode_compare(path,out)
    assert final['status']=='awaiting_finalization' and final['effort_eligible'] is False
    from sec.resume import statistical_input
    phase=next(e['directory'] for e in final['phases'].values())
    raw=statistical_input(phase)
    assert raw['unfinished_work'] and raw['partial_attempts']
    assert raw['observations'] and raw['complete_latency_mean_eligible'] is False
    with pytest.raises(ValueError,match='effort'):decode.normalize_collection(out/'collection.json',p)


def test_actual_cpu_head_cursor_survives_request_reconstruction(tmp_path):
    from sec.decode_runtime import DecodeMethod
    from sec.methods.adaptive_gumbel import GumbelMethod
    from sec.recovery_control import cooperative_interrupts
    from sec.resume import hidden_reference,method_binding,save_sample_checkpoint,resume_sample
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    a=asset();oracle=BoxOracle((0,1),(-10,-10),(10,10))
    head=GumbelMethod('adaptive_gumbel',a,{},oracle)
    method=DecodeMethod(head,Body(),policy('fixed_work_replay',1),journal=tmp_path/'steps',diagnostic=True)
    ids=np.asarray([1,2,3],np.int32)
    with cooperative_interrupts() as control:
        control.request();pending=method.sample(ids,41,9,0x3f800000)
    assert pending.status=='unresolved'
    nested=pending.resume_state['head_result']['resume_state']
    assert nested.get('tapes') or nested.get('cursors')
    manifest={'identity':{'sample_id':41,'rng_seed':9,'temperature_f32_bits':0x3f800000},'method_binding':method_binding(method),
        'hidden_state':hidden_reference(ids,tmp_path,{'partition':'development'}),'used_inputs':{},'restart_command':'test'}
    checkpoint=save_sample_checkpoint(pending,manifest,tmp_path)
    resumed=resume_sample(checkpoint,method)
    expected=method.sample(ids,41,9,0x3f800000)
    assert resumed.status=='certified'
    assert resumed.telemetry['trajectory']['token_ids']==expected.telemetry['trajectory']['token_ids']
    assert resumed.telemetry['recovery']['reconstructed_offset']==3


def test_returned_endpoints_are_actual_request_spans_with_separate_diagnostics(integrated_case):
    decode,p,path,out,_=integrated_case
    result=decode.decode_compare(path,out)
    endpoints=result['integrated']['endpoints']
    assert len(endpoints)==8
    assert all(r['ttft_us']>0 and r['complete_request_us']>=r['ttft_us'] for r in endpoints)
    assert all(r['generated_length']==1 and len(r['per_token_decode_us'])==1 for r in endpoints)
    assert result['integrated']['analysis']['primary_union']=='component runner only'
    assert result['integrated']['analysis']['replication']=='separate lineage'


def test_resource_ledger_counts_distinct_runtimes_and_deduplicates_cache_aliases(monkeypatch):
    import sys,types
    from types import SimpleNamespace
    from test_intervals_cpu import asset
    from sec.benchmark_study import resources
    mx=types.ModuleType('mlx.core')
    mx.get_active_memory=lambda:123;mx.get_cache_memory=lambda:45;mx.get_peak_memory=lambda:234
    mlx=types.ModuleType('mlx');mlx.core=mx
    monkeypatch.setitem(sys.modules,'mlx',mlx);monkeypatch.setitem(sys.modules,'mlx.core',mx)
    monkeypatch.setattr('sec.environment._command',lambda *a:{'status':'unavailable'})
    runtimes=[SimpleNamespace(sizes=(10,20),memory={'mapped':30},setup_seconds=.1) for _ in range(2)]
    cache=SimpleNamespace(keys=np.zeros((1,2,256,4),np.float32),values=np.zeros((1,2,256,4),np.float32),offset=3)
    ledger=resources(asset(),SimpleNamespace(),runtimes=runtimes+[runtimes[0]],kv=[cache,cache])
    buffers=[a for a in ledger['allocations'] if a['name'].startswith('Metal buffer')]
    assert sorted(a['bytes'] for a in buffers)==[10,10,20,20]
    assert len({a['allocation_id'] for a in buffers})==4
    assert len(ledger['retained_runtimes'])==2
    kv=ledger['kv_ownership'];assert kv['cache_count']==1 and kv['tensor_owner_count']==2
    assert kv['cache_geometry'][0]['logical_used_tensor_bytes']==192
    assert kv['cache_geometry'][0]['retained_tensor_capacity_bytes']==16384
    assert ledger['resident_bytes'] is None


def test_all_eos_context_policies_admitted_before_first_body(integrated_case):
    decode,p,path,out,calls=integrated_case
    import yaml
    p['runner']['contrasts']['body']['decode_workload']['eos_token_ids']=[99]
    path.write_text(yaml.safe_dump(p))
    with pytest.raises(ValueError,match='EOS|context'):decode.decode_compare(path,out)
    assert calls==[]


def test_verified_component_integrated_union_keeps_single_primary_gate(integrated_case,monkeypatch):
    decode,p,path,out,_=integrated_case
    decode.decode_compare(path,out)
    from sec.confirm import confirm
    from sec.artifacts import canonical_sha256
    import yaml
    class ComponentHead:
        guarantee='certified_real_head';binding_id='fixture-component-target';config={}
        def __init__(self,name):self.method_id=name
        def sample(self,*a):return SampleResult(0,'certified',self.guarantee,'cert',{},None)
        def synchronize(self):pass
    def prepare(p,c,out):
        docs={r['document_id'] for r in p['analysis']['schedule'] if r['contrast_id']==c}
        states={canonical_sha256([d,'0']):{'h':np.array([1.],np.float32),'provenance':{'document_id':d,'position':'0','source_split':'validation'}} for d in docs}
        return tuple(ComponentHead(m) for m in ('dense','sec')),states,states,{'resources':{}},lambda:None
    monkeypatch.setattr('sec.confirm.prepare_contrast',prepare)
    p['runner']['owner']='component';component_path=path.parent/'component.yaml';component_path.write_text(yaml.safe_dump(p))
    result=confirm(component_path,path.parent/'component')
    assert result['analysis']['status']=='complete'
    assert result['integrated_collection']['path']==str(out/'collection.json')
    assert set(result['analysis']['secondary'])==set(p['analysis']['secondary_ids'])


def test_forced_step_address_collision_rejected_before_body(integrated_case,monkeypatch):
    decode,p,path,out,calls=integrated_case
    import yaml
    from sec.method_order import ordered_protocol_schedule
    from sec.artifacts import canonical_sha256
    p['analysis']['schedule'] += [{**r,'tape_id':'t2'} for r in list(p['analysis']['schedule']) if r['contrast_id']=='body']
    p['analysis']['schedule']=ordered_protocol_schedule(p['analysis']['schedule'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    path.write_text(yaml.safe_dump(p))
    monkeypatch.setattr(decode,'step_identity',lambda *a:0)
    with pytest.raises(ValueError,match='collision'):decode.decode_compare(path,out)
    assert calls==[]


def test_replication_producer_is_separate_and_still_executes_all_owned_cells(integrated_case):
    decode,p,path,out,calls=integrated_case
    import yaml
    from test_replication import replication_fixture
    p=replication_fixture(p,path.parent)
    p['runner']['collection_roots']['decode']=str(out)
    path.write_text(yaml.safe_dump(p))
    result=decode.decode_compare(path,out)
    assert result['collection_status']=='integrated_collection_complete' and len(result['integrated']['endpoints'])==4
    assert len(decode.normalize_replication_collection(out/'collection.json',p))==4
    assert result['replication_analysis']['role']=='separate_descriptive_replication'
    with pytest.raises(ValueError,match='replication'):decode.normalize_collection(out/'collection.json',p)


def test_null_body_fingerprints_cannot_prove_trajectory_identity():
    from sec.decode import compare_trajectories
    trace={'token_ids':[7],'body_hashes':[None],'kv_hashes':[None]}
    with pytest.raises(ValueError,match='fingerprint'):compare_trajectories(trace,trace)


def test_nonunit_request_guard_and_both_precision_warmup_windows(tmp_path,monkeypatch):
    from sec.decode_runtime import DecodeMethod
    from sec.methods.adaptive_gumbel import GumbelMethod
    from sec.confirm import run_warmup,verify_warmup
    from sec.pilot_calibration import warmup_rule
    from test_intervals_cpu import asset
    from test_oracles import BoxOracle
    bits=0x3f333333
    head=GumbelMethod('adaptive_gumbel',asset(),{'temperature_f32_bits':bits},BoxOracle((0,1),(-10,-10),(10,10)))
    method=DecodeMethod(head,Body(),policy('fixed_work_replay',1),journal=tmp_path/'requests')
    states={'request':{'h':np.asarray([1,2,3],np.int32),'provenance':{'document_id':'dev','position':'2','partition':'development','source_split':'validation'}}}
    ticks=iter(range(0,10000000,1000));monkeypatch.setattr('sec.benchmark.monotonic_ns',lambda:next(ticks))
    protocol={'contrasts':{'temperature':{'model':'qwen','temperature_f32_bits':hex(bits)}},
        'runner':{'mode':'development_rehearsal','rng_seed':1,'used_inputs':{}},'sec_config':{'bits':6,'group_size':64},
        'calibration':{'warmup_rule':warmup_rule(1000.)}}
    record=run_warmup(protocol,'temperature',(method,),states,tmp_path/'warmup','resume')
    assert record['status']=='complete' and len(record['trend']['looks'])>=2
    verify_warmup(record,tmp_path/'warmup',protocol,contrast='temperature')
    for look in record['trend']['looks']:
        for window in look['windows']:
            from sec.benchmark_reports import completed_phase
            for row in completed_phase(__import__('pathlib').Path(window['directory']))['statistical_input']['observations']:
                assert row['temperature_f32_bits']==bits
                assert row['result']['telemetry']['trajectory']['tape_ids'][0]['temperature_f32_bits']==bits


def test_decode_schema_rejects_unknown_workload_bytes_in_both_entry_points(integrated_case):
    from sec.config import _schema
    from jsonschema import Draft202012Validator
    decode,p,*_=integrated_case
    embedded=[]
    def visit(value):
        if isinstance(value,dict):
            if value.get('properties',{}).get('phase')=={'const':'confirmatory'} and 'runner' in value.get('properties',{}):embedded.append(value)
            for child in value.values():visit(child)
        elif isinstance(value,list):
            for child in value:visit(child)
    visit(_schema('config'))
    assert embedded and all(v==_schema('protocol') for v in embedded)
    p['runner']['contrasts']['body']['decode_workload']['unknown_stop_limit']=10
    for schema in [_schema('protocol'),*embedded]:
        assert list(Draft202012Validator(schema).iter_errors(p))


def test_collection_cannot_retag_original_producer_source(integrated_case):
    from sec.artifacts import read_verified_json,publish_json
    decode,p,path,out,_=integrated_case
    decode.decode_compare(path,out)
    collection=read_verified_json(out/'collection.json');collection['producer_source_commit']='0'*40
    publish_json(out/'collection.json',collection)
    with pytest.raises(ValueError,match='producer'):decode.normalize_collection(out/'collection.json',p)


def test_explicit_resume_manifest_locator_is_retained_by_collection(integrated_case):
    decode,p,path,out,_=integrated_case
    decode.decode_compare(path,out,path.parent/'explicit-envelope.json')
    assert len(decode.normalize_collection(out/'collection.json',p))==8


def test_cli_executes_actual_integrated_public_path(integrated_case,monkeypatch,capsys):
    decode,p,path,out,_=integrated_case
    import sys
    from sec.__main__ import main
    monkeypatch.setattr(sys,'argv',['sec','confirm-decode','--protocol',str(path),'--out',str(out)])
    main()
    assert 'awaiting_finalization' in capsys.readouterr().out
    assert len(decode.normalize_collection(out/'collection.json',p))==8


def test_component_public_entry_checks_joint_steps_before_any_body(integrated_case,monkeypatch):
    import sec.confirm as component
    import yaml
    decode,p,path,out,_=integrated_case;p['runner']['owner']='component'
    path.write_text(yaml.safe_dump(p));entered=[]
    def forbidden(*args):entered.append(True);raise AssertionError('component preparation entered before joint guard')
    monkeypatch.setattr(component,'prepare_contrast',forbidden)
    monkeypatch.setattr(decode,'step_identity',lambda *a:0)
    with pytest.raises(ValueError,match='collision'):component.confirm(path,path.parent/'component')
    assert entered==[]


@pytest.mark.parametrize('mutation',['eos','context','prefill','later_warmup'])
def test_component_protected_entry_admits_all_integrated_policies_before_body(integrated_case,token_case,monkeypatch,mutation):
    import json,sys,yaml
    from pathlib import Path
    from sec.artifacts import publish_json,canonical_sha256
    from sec.resume import file_binding
    from sec.operation_recovery import transitive_inputs
    from sec.method_order import ordered_protocol_schedule
    import sec.confirm as component
    decode,p,path,out,calls=integrated_case
    _,protected,_,_,_,_,_=token_case
    spec=p['runner']['contrasts']['body'];development=json.loads(Path(spec['state_manifest']).read_text())
    plan=copy.deepcopy(development);plan['split']='protected'
    plan['documents']=copy.deepcopy(protected['documents']);plan['states']=copy.deepcopy(protected['states'])
    Path(spec['state_manifest']).write_text(json.dumps(plan))
    warm=path.parent/'development-warm.json';warm.write_text(json.dumps(development));spec['warmup_state_manifest']=str(warm)
    doc=plan['documents'][0]['document_id']
    body_rows=[{**r,'document_id':doc} for r in p['analysis']['schedule'] if r['contrast_id']=='body']
    p['analysis']['schedule']=[r for r in p['analysis']['schedule'] if r['contrast_id'] not in ('body','code')]+body_rows+[{**r,'contrast_id':'code'} for r in body_rows]
    p['runner']['contrasts']['code']=copy.deepcopy(spec)
    p['contrasts']['code']={**copy.deepcopy(p['contrasts']['body']),'inference_role':'primary_gated_holm'}
    p['analysis']['measurement_roles']['code']='complete_body_step'
    p['analysis']['schedule']=ordered_protocol_schedule(p['analysis']['schedule'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    p['runner'].update(owner='component',mode='protected',warmup_policy='precision',run_binding=str(path.parent/'seal.json'))
    if mutation=='eos':spec['decode_workload']['eos_token_ids']=[99]
    elif mutation=='context':spec['decode_workload']['context_limit']=17
    elif mutation=='prefill':spec['decode_workload']['prefill_chunk_lengths']=[3]
    else:
        bad=copy.deepcopy(development);bad['states'][0]['input_ids'][0]^=1
        later=path.parent/'later-warm.json';later.write_text(json.dumps(bad));p['runner']['contrasts']['code']['warmup_state_manifest']=str(later)
    inputs=[Path(v[k]) for v in p['runner']['contrasts'].values() for k in ('state_manifest','warmup_state_manifest','model_manifest','sketch_manifest','admission_manifest')]
    p['runner']['used_inputs']=transitive_inputs(inputs)
    path.write_text(yaml.safe_dump(p))
    used={**p['runner']['used_inputs'],'python_executable':file_binding(Path(sys.executable)),
          'dependency_lock':file_binding(Path('requirements.lock')),'dependency:fixture':file_binding(warm)}
    publish_json(Path(p['runner']['run_binding']),{'status':'bound','executable_hashes':component.executable_hashes(),'protocols':{'component':file_binding(path)},'used_inputs':used})
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    entered=[]
    def forbidden(*a):entered.append(True);raise AssertionError('component body/preparation entered before complete integrated preflight')
    monkeypatch.setattr(component,'prepare_contrast',forbidden)
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load',forbidden)
    expected={'eos':'EOS','context':'context','prefill':'prefill','later_warmup':'window differs'}[mutation]
    with pytest.raises(ValueError,match=expected):component.confirm(path,path.parent/'component')
    assert entered==[]


@pytest.mark.parametrize('status',['awaiting_parent','awaiting_session'])
def test_waiting_restart_continues_existing_selected_envelope(integrated_case,monkeypatch,status):
    import shlex,sys,yaml
    from sec.artifacts import read_verified_json
    from sec.__main__ import main
    from test_replication import replication_fixture
    import sec.replication as replication
    decode,parent,path,out,_=integrated_case
    p=replication_fixture(parent,path.parent);p['runner']['collection_roots']['decode']=str(out)
    path=path.parent/'replica protocol.yaml';path.write_text(yaml.safe_dump(p))
    envelope=path.parent/'selected envelope.json'
    first=decode.decode_compare(path,out,envelope);original=envelope.read_bytes()
    real=replication.admit_session
    monkeypatch.setattr(replication,'admit_session',lambda *a,**kw:{'status':status})
    waiting=decode.decode_compare(path,out,envelope)
    command=shlex.split(waiting['restart_command'])
    assert command[command.index('--resume-manifest')+1]==str(envelope.resolve())
    assert command[command.index('--protocol')+1]==str(path.resolve())
    assert command[command.index('--out')+1]==str(out.resolve())
    monkeypatch.setattr(replication,'admit_session',real)
    monkeypatch.setattr(decode,'prepare_contrast',lambda *a:pytest.fail('completed custom-envelope continuation prepared again'))
    monkeypatch.setattr(sys,'argv',['sec',*command[3:]])
    main()
    assert envelope.read_bytes()==original
    assert not (out/'resume-manifest.json').exists()
    assert read_verified_json(out/'report.json')==first


@pytest.mark.parametrize('status',['awaiting_parent','awaiting_session'])
def test_waiting_custom_envelope_resumes_partially_collected_sessions(integrated_case,monkeypatch,status):
    import shlex,sys,yaml
    from sec.artifacts import canonical_sha256,read_verified_json
    from sec.method_order import ordered_protocol_schedule
    from sec.__main__ import main
    from test_replication import replication_fixture
    import sec.replication as replica
    decode,parent,path,out,calls=integrated_case;p=replication_fixture(parent,path.parent)
    p['runner']['collection_roots']['decode']=str(out)
    p['analysis']['session_ids']=['fresh1','fresh2'];p['session_weights']={'fresh1':.5,'fresh2':.5};p['calibration']['session_order']=['fresh1','fresh2']
    p['analysis']['schedule'] += [{**r,'session_id':'fresh2'} for r in list(p['analysis']['schedule'])]
    p['analysis']['schedule']=ordered_protocol_schedule(p['analysis']['schedule'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    path=path.parent/'partial replica.yaml';path.write_text(yaml.safe_dump(p));envelope=path.parent/'partial selected.json'
    real=replica.admit_session;count={'n':0}
    def stop_before_second(*a,**kw):
        count['n']+=1
        return {'status':'awaiting_session'} if count['n']==3 else real(*a,**kw)
    monkeypatch.setattr(replica,'admit_session',stop_before_second)
    first=decode.decode_compare(path,out,envelope)
    assert first['status']=='awaiting_session' and len(calls)==1
    retained=next(v for v in first['phases'].values() if v['status']=='awaiting_session')
    assert retained['phase']=='waiting' and set(retained['stage_records'])=={'waiting'}
    assert retained['preparation_complete'] is False and retained['setup'] is None
    assert 'no target preparation' in retained['setup_missing_reason']
    completed=next(v for v in first['phases'].values() if v['status']=='complete')
    raw=next(__import__('pathlib').Path(completed['directory']).glob('blocks/*/observations-*.json'));original=raw.read_bytes();bound=envelope.read_bytes()
    monkeypatch.setattr(replica,'admit_session',lambda *a,**kw:{'status':status})
    waiting=decode.decode_compare(path,out,envelope);command=shlex.split(waiting['restart_command'])
    monkeypatch.setattr(replica,'admit_session',real);monkeypatch.setattr(sys,'argv',['sec',*command[3:]])
    main()
    assert len(calls)==2 and raw.read_bytes()==original and envelope.read_bytes()==bound
    assert not (out/'resume-manifest.json').exists()
    assert len(decode.normalize_replication_collection(out/'collection.json',p))==8


def test_variable_prompt_chunks_are_frozen_recorded_and_reconstructed(tmp_path):
    from sec.decode_runtime import DecodeMethod, prefill_chunks
    p=policy('fixed_work_replay',1);p.pop('prefill_chunk_lengths');p['prefill_chunk_size']=2
    assert prefill_chunks(p,3)==[2,1] and prefill_chunks(p,5)==[2,2,1]
    head=Head(fail=True);method=DecodeMethod(head,Body(),p,journal=tmp_path,diagnostic=True)
    pending=method.sample(np.array([1,2,3]),41,9,0x3f800000)
    assert pending.resume_state['request']['prefill_chunk_lengths']==[2,1]
    resumed=method.resume(pending,np.array([1,2,3]))
    assert resumed.telemetry['trajectory']['prefill_chunk_lengths']==[2,1]
    assert resumed.telemetry['trajectory']['token_ids']==[7]
    broken=copy.deepcopy(pending);broken.resume_state['request']['prefill_chunk_lengths']=[1,2]
    with pytest.raises(ValueError,match='segmentation'):method.resume(broken,np.array([1,2,3]))


@pytest.mark.parametrize('mutation',['both','zero','overflow','batch'])
def test_variable_prompt_policy_rejects_ambiguous_or_unsupported_shapes(mutation):
    from sec.decode_runtime import validate_workload, prefill_chunks
    p=policy();p['prefill_chunk_size']=2
    if mutation!='both':p.pop('prefill_chunk_lengths')
    if mutation=='zero':p['prefill_chunk_size']=0
    if mutation=='batch':p['batch_size']=2
    with pytest.raises(ValueError):
        validate_workload(p)
        prefill_chunks(p,17 if mutation=='overflow' else 3)
