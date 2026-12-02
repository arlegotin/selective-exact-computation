import pytest



def test_replication_never_normalizes_into_primary_union(tmp_path):
    from sec.decode import normalize_collection
    from sec.artifacts import publish_json
    path=tmp_path/'collection.json'
    publish_json(path,{'format':'sec-decode-collection-v1','owner':'decode','lineage':'replication'})
    with pytest.raises(ValueError,match='replication'):normalize_collection(path,{})


from pathlib import Path
import copy
import yaml
from test_preregister import freeze_case,concrete_protocol
from sec.artifacts import canonical_sha256


def replication_fixture(parent,root):
    """Explicit selected integrated-only schedule, with a new fixed session."""
    p={k:copy.deepcopy(parent[k]) for k in ('schema_version','pilot_manifest_sha256','qualification_id','sec_config','calibration','artifact_hashes')}
    p.update(phase='replication',protocol_id='replication-fixture',session_weights={'fresh1':1.})
    p['calibration']['session_order']=['fresh1']
    selected=['body'];p['contrasts']={c:copy.deepcopy(parent['contrasts'][c]) for c in selected}
    for definition in p['contrasts'].values():definition['inference_role']='descriptive'
    analysis=parent['analysis'];p['analysis']={k:copy.deepcopy(analysis[k]) for k in ('input_sha256','bootstrap_resamples','bootstrap_seed','alpha','inference')}
    p['analysis'].update(protocol_id=p['protocol_id'],session_ids=['fresh1'],
        contrast_methods={c:analysis['contrast_methods'][c] for c in selected},measurement_roles={c:analysis['measurement_roles'][c] for c in selected})
    from sec.method_order import ordered_protocol_schedule
    p['analysis']['schedule']=ordered_protocol_schedule([{**r,'session_id':'fresh1'} for r in analysis['schedule'] if r['contrast_id'] in selected and r['session_id']=='s1'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    p['runner']=copy.deepcopy(parent['runner']);p['runner'].update(owner='decode',study_id='replication-fixture',decode_lineage='replication',
        collection_roots={'decode':str(root/'replication')},contrasts={c:copy.deepcopy(parent['runner']['contrasts'][c]) for c in selected},
        replication={'parent_study_id':parent['runner']['study_id'],'parent_protocol_id':parent['protocol_id'],
            'parent_analysis_sha256':canonical_sha256(parent['analysis']),'parent_collection_roots':parent['runner']['collection_roots'],
            'template_session_id':'s1','contrast_ids':selected,'calendar_policy':'fresh_day_after_parent_completion',
            'thermal_initialization':'fresh_process_before_target_preparation','tape_policy':'replay_parent_domains','analysis_role':'descriptive_paired'})
    return p


def test_freeze_emits_and_seals_explicit_replication_protocol(freeze_case,monkeypatch):
    from sec.preregister import freeze_protocol,seal_run_binding
    from sec.artifacts import read_verified_json
    import sec.preregister as prereg
    config,draft,pilot,out=freeze_case
    bundle=config['confirmation']['locked_protocols'];bundle['replication']=replication_fixture(bundle['component'],out.parent)
    draft.write_text(yaml.safe_dump(config));result=freeze_protocol(draft,pilot,out)
    assert set(result['protocols'])=={'component','decode','replication'}
    assert (out/'replication_confirmatory.yaml').is_file()
    # The test repository boundary only: temp frozen protocol bytes are not
    # tracked Git objects; real seal/source/input checks remain executed.
    real=prereg.subprocess.run
    def git_boundary(args,**kw):
        if args[:3] in (['git','ls-files','--error-unmatch'],['git','status','--porcelain']):
            import subprocess
            return subprocess.CompletedProcess(args,0,stdout='',stderr='')
        return real(args,**kw)
    monkeypatch.setattr(prereg.subprocess,'run',git_boundary)
    binding=seal_run_binding(out,out.parent/'seal.json')
    assert binding['protocols']['replication']==result['protocols']['replication']
    assert read_verified_json(out.parent/'seal.json')['status']=='bound'


@pytest.mark.parametrize('mutation',['missing','parent','schedule','workload','source','formal'])
def test_replication_freeze_rejects_incomplete_or_cross_parent_definitions(freeze_case,mutation):
    from sec.preregister import freeze_protocol
    config,draft,pilot,out=freeze_case;bundle=config['confirmation']['locked_protocols']
    replica=replication_fixture(bundle['component'],out.parent);bundle['replication']=replica
    if mutation=='missing':bundle.pop('replication')
    elif mutation=='parent':replica['runner']['replication']['parent_analysis_sha256']='0'*64
    elif mutation=='schedule':replica['analysis']['schedule'].pop();replica['analysis']['schedule_sha256']=canonical_sha256(replica['analysis']['schedule'])
    elif mutation=='workload':replica['runner']['contrasts']['body']['decode_workload']['max_new_tokens']=2
    elif mutation=='source':replica['runner']['contrasts']['body']['state_manifest']='different.json'
    else:replica['contrasts']['body']['inference_role']='primary_gated_holm'
    draft.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError):freeze_protocol(draft,pilot,out)
    assert not out.exists()


from test_token_plan import token_case
from test_runtime_admission import admission_case


@pytest.fixture
def sealed_replication_case(freeze_case,token_case,admission_case,tmp_path,monkeypatch):
    """Real freeze/seal/admit over synthetic pinned sources and external cache.

    Model/certificate verification and Git tracked-clean/device/compiler query
    boundaries are synthetic; actual schema, closure, seal, token-source and
    canonical physical admission run. No original protected model is opened.
    """
    import hashlib,json,sys,subprocess
    from types import SimpleNamespace
    import numpy as np
    import sec.preregister as prereg
    import sec.confirm as confirm
    from sec.artifacts import publish_json,read_verified_json
    from sec.resume import file_binding
    from sec.operation_recovery import transitive_inputs
    config,draft,pilot_path,out=freeze_case
    plans,plan,definition,required,encode,parts,_=token_case
    admission,admission_path,cache,table,record=admission_case
    monkeypatch.setattr('sec.runtime_build.source_hashes',lambda:{'source':'fixed'})
    parent=config['confirmation']['locked_protocols']['component']
    doc=plan['documents'][0]['document_id']
    parent['contrasts']['body'].update(dataset='humaneval',population_documents=129,context_tokens=4)
    rows=[]
    for row in parent['analysis']['schedule']:
        if row['contrast_id']=='body':
            if row['document_id']=='b':continue
            row={**row,'document_id':doc,'position':'3'}
        rows.append(row)
    from sec.method_order import ordered_protocol_schedule
    parent['analysis']['schedule']=ordered_protocol_schedule(rows,parent['analysis']['contrast_methods'],parent['calibration']['method_order'])
    parent['analysis']['schedule_sha256']=canonical_sha256(parent['analysis']['schedule'])
    body_source=tmp_path/'body-source.py';body_source.write_text('synthetic original body class')
    tokenizer=tmp_path/'tokenizer.json';tokenizer.write_text('{}');token_sha=file_binding(tokenizer)['sha256']
    model=tmp_path/'model.json';model.write_text(json.dumps({'status':'verified','directory':str(tmp_path),'weight_sha256':'a'*64,
        'd':2,'V':256,'revision':'fixture','files':{'tokenizer.json':{'sha256':token_sha,'bytes':2}}}))
    plan=copy.deepcopy(plan);plan['source_identity'].update(model_class_source=str(body_source),model_class_sha256=file_binding(body_source)['sha256'],tokenizer_sha256=token_sha)
    protected=tmp_path/'protected-tokens.json';protected.write_text(json.dumps(plan))
    warm=copy.deepcopy(plan);warm['split']='development';development=next(d for d in parts['development'] if d['dataset']=='human_eval');tokens=encode(development['text'])
    warm['documents']=[{'document_id':development['id'],'dataset':'human_eval','source_split':'all','text_sha256':hashlib.sha256(development['text'].encode()).hexdigest(),'token_ids_sha256':hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest(),'token_count':len(tokens)}]
    warm['states']=[{'document_id':development['id'],'position':'3','window_start':0,'input_ids':tokens[:4],'selected_index':3}]
    warm_path=tmp_path/'warm-tokens.json';warm_path.write_text(json.dumps(warm))
    sketch=tmp_path/'sketch.json';sketch.write_text(json.dumps({'identity':parent['sec_config'],'certificate_id':'cert','tiles':[],'model_manifest':str(model)}))
    spec=parent['runner']['contrasts']['body'];spec.update(state_manifest=str(protected),warmup_state_manifest=str(warm_path),
        model_manifest=str(model),sketch_manifest=str(sketch),admission_manifest=str(admission_path),certificate_id='cert')
    spec['decode_workload'].update(prefill_chunk_lengths=[2,2],eos_token_ids=[0],context_limit=16)
    for contrast in parent['runner']['contrasts'].values():
        for cfg in contrast['method_configs'].values():cfg['table_manifest']=str(table)
    parent['qualification_id']=record['qualification_id']
    pilot=read_verified_json(pilot_path);pilot['admission']=file_binding(admission_path)
    for selected in pilot['result']['selected'].values():
        for cfg in selected['method_configs'].values():cfg['table_manifest']=str(table)
    publish_json(pilot_path,pilot)
    parent['pilot_manifest_sha256']=file_binding(pilot_path)['sha256']
    used=parent['runner']['used_inputs'];used.update(transitive_inputs([protected,warm_path,model,sketch,admission_path,table]))
    used.update(python_executable=file_binding(Path(sys.executable)),dependency_lock=file_binding(Path('requirements.lock')))
    used['dependency:fixture']=file_binding(admission_path)
    bundle=config['confirmation']['locked_protocols'];bundle['decode']=copy.deepcopy(parent);bundle['decode']['runner']['owner']='decode'
    replica=replication_fixture(parent,tmp_path);bundle['replication']=replica
    draft.write_text(yaml.safe_dump(config));frozen=prereg.freeze_protocol(draft,pilot_path,out)
    real=prereg.subprocess.run
    def git_boundary(args,**kw):
        if args[:3] in (['git','ls-files','--error-unmatch'],['git','status','--porcelain']):return subprocess.CompletedProcess(args,0,stdout='',stderr='')
        return real(args,**kw)
    monkeypatch.setattr(prereg.subprocess,'run',git_boundary)
    binding=prereg.seal_run_binding(out,Path(replica['runner']['run_binding']))
    asset=SimpleNamespace(certificate_id='cert',bits=6,group_size=64,weight_sha256='a'*64,vocabulary_sha256=token_sha,d=2,V=256,model_revision='fixture')
    monkeypatch.setattr('sec.certificates.load_sketch',lambda *a:asset);monkeypatch.setattr('sec.certificates.verify_certificates',lambda *a:None)
    encode.eos_token_ids=(0,);encode.model_context_limit=16
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load_encoder',lambda *a:encode)
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load',lambda *a:pytest.fail('protected model/body entered'))
    path=Path(frozen['protocols']['replication']['path']);producer=yaml.safe_load(path.read_text())
    return confirm,producer,path,cache,Path(replica['runner']['run_binding']),binding


def test_actual_freeze_seal_and_protected_replica_admission(sealed_replication_case):
    confirm,producer,path,*_=sealed_replication_case
    confirm._admit(producer,path)
    from sec.decode import decode_compare
    result=decode_compare(path,Path(producer['runner']['collection_roots']['decode']))
    assert result['status']=='awaiting_parent' and result['analysis'] is None


@pytest.mark.parametrize('mutation',['missing_binding','protocol','physical_binary','input'])
def test_protected_replica_rejects_binding_input_or_physical_drift(sealed_replication_case,mutation):
    confirm,producer,path,cache,seal,binding=sealed_replication_case
    from sec.artifacts import publish_json
    if mutation=='missing_binding':binding['protocols'].pop('replication');publish_json(seal,binding)
    elif mutation=='protocol':path.write_text(path.read_text()+'\n# changed producer bytes\n')
    elif mutation=='physical_binary':(cache/'runtime.dylib').write_text('changed physical binary')
    else:Path(producer['runner']['contrasts']['body']['state_manifest']).write_text('{}')
    with pytest.raises(ValueError):confirm._admit(producer,path)


def test_session_admission_uses_verified_parent_end_and_original_bindings(freeze_case,tmp_path,monkeypatch):
    from sec.replication import admit_session,verify_session
    from sec.artifacts import publish_json
    from sec.resume import file_binding
    config,*_=freeze_case;parent=config['confirmation']['locked_protocols']['component']
    replica=replication_fixture(parent,tmp_path)
    parent_path=tmp_path/'parent.yaml';parent_path.write_text(yaml.safe_dump(parent))
    for kind,root in parent['runner']['collection_roots'].items():
        publish_json(Path(root)/'collection.json',{'protocol':file_binding(parent_path),'effort_eligible':True,
            'phase_reports':{'0':{'status':'complete','invocation':{'started_utc':'2026-11-04T23:58:00+00:00','ended_utc':'2026-11-04T23:59:00+00:00','process_id':12,'process_identity':process_record(pid=12,start='2026-11-04T23:00:00.123456+00:00',observed='2026-11-04T23:30:00+00:00')}}}})
    # Parent normalizer boundaries supply completed verified measurement evidence;
    # runtime policy still reads their actual producer/phase bytes and hashes.
    monkeypatch.setattr('sec.confirm.normalize_collection',lambda *a:())
    monkeypatch.setattr('sec.decode.normalize_collection',lambda *a:())
    observed={'observed_utc':'2026-11-05T00:01:00+00:00','process_id':13,'process_identity':process_record(),
        'initialization':'fresh_process_before_target_preparation','power':{'status':'unavailable'},'thermal':{'status':'unavailable'}}
    record=admit_session(replica,observed);assert record['status']=='ready'
    assert record['parent']['parent_completed_utc']=='2026-11-04T23:59:00+00:00'
    verify_session(record,replica)
    assert admit_session(replica,{**observed,'observed_utc':'2026-11-04T23:59:30+00:00'})['status']=='awaiting_session'
    assert admit_session(replica,{**observed,'process_id':12})['status']=='awaiting_session'
    old=record['parent']['collections']['decode']
    from sec.artifacts import read_verified_json
    original=read_verified_json(old['path']);legacy=copy.deepcopy(original)
    legacy['phase_reports']['0']['invocation'].pop('process_identity')
    publish_json(Path(old['path']),legacy)
    assert admit_session(replica,observed)['status']=='awaiting_parent'
    publish_json(Path(old['path']),original)
    publish_json(Path(old['path']),{'changed':'parent'})
    with pytest.raises((ValueError,KeyError)):verify_session(record,replica)


def test_descriptive_replication_has_no_primary_gate_or_formal_family(freeze_case,tmp_path):
    from sec.replication import analyze
    config,*_=freeze_case;p=replication_fixture(config['confirmation']['locked_protocols']['component'],tmp_path)
    rows=tuple({**r,'protocol_id':p['protocol_id'],'input_sha256':p['analysis']['input_sha256'],
        'workload_role':'complete_body_step','status':'complete','correct':True,'partial_effort':False,
        'elapsed_us':10. if r['method_id']=='dense' else 12.} for r in p['analysis']['schedule'])
    result=analyze(rows,p)
    assert result['contrasts']['body']['effect']==-2.
    assert result['contrasts']['body']['ratio']==pytest.approx(10/12)
    assert not {'gate','holm','p_two_sided'} & result.keys()
    assert 'p_two_sided' not in result['contrasts']['body']
    with pytest.raises(ValueError):analyze(rows[:-1],p)


def test_replication_requires_parent_bootstrap_and_distinct_fresh_session_ids(freeze_case):
    from sec.replication import validate_parent_link
    config,_,_,out=freeze_case;parent=config['confirmation']['locked_protocols']['component']
    p=replication_fixture(parent,out.parent)
    p['analysis']['bootstrap_seed']+=1
    with pytest.raises(ValueError,match='analysis|bootstrap'):validate_parent_link(p,parent)
    p=replication_fixture(parent,out.parent);p['analysis']['session_ids']=['s1']
    with pytest.raises(ValueError,match='session'):validate_parent_link(p,parent)


def test_replication_schema_is_identical_in_embedded_and_standalone_entry_points():
    from sec.config import _schema
    assert _schema('config')['$defs']['replication']==_schema('replication')


def test_freeze_joint_step_collision_rejects_before_protocol_publication(freeze_case,monkeypatch):
    from sec.preregister import freeze_protocol
    import sec.decode as decode
    _,draft,pilot,out=freeze_case
    monkeypatch.setattr(decode,'step_identity',lambda *a:0)
    with pytest.raises(ValueError,match='collision'):freeze_protocol(draft,pilot,out)
    assert not out.exists()


from test_process_identity import process_record


@pytest.mark.parametrize('mutation',['missing','failed','old','future','wrong_pid','inconsistent'])
def test_replication_cannot_ready_without_valid_fresh_os_start(monkeypatch,mutation):
    import sec.replication as replica
    parent={'status':'ready','parent_completed_utc':'2026-11-04T23:59:00+00:00',
        'parent_process_ids':[12],'parent_process_identities':[process_record(pid=12,start='2026-11-04T23:00:00.123456+00:00',observed='2026-11-04T23:30:00+00:00')]}
    monkeypatch.setattr(replica,'parent_evidence',lambda *a:parent)
    p={'runner':{'mode':'protected','replication':{'thermal_initialization':'fresh_process_before_target_preparation'}}}
    observed={'observed_utc':'2026-11-05T00:01:00+00:00','process_id':13,'process_identity':process_record(),
        'initialization':'fresh_process_before_target_preparation','power':{'status':'unavailable','reason':'fixture'},'thermal':{'status':'unavailable','reason':'fixture'}}
    if mutation=='missing':observed.pop('process_identity')
    elif mutation=='failed':observed['process_identity']['status']='unavailable'
    elif mutation=='old':observed['process_identity']=process_record(start='2026-11-04T23:58:59.123456+00:00')
    elif mutation=='future':observed['process_identity']=process_record(start='2026-11-05T00:02:00.123456+00:00')
    elif mutation=='wrong_pid':observed['process_identity']['process_id']=99
    else:observed['process_identity']['start_microseconds']+=1
    result=replica.admit_session(p,observed)
    assert result['status']!='ready'
    with pytest.raises(ValueError):replica.verify_session({'status':'ready','parent':parent,'observed':observed},p)


def test_replication_allows_os_pid_reuse_with_a_new_successful_start(monkeypatch):
    import sec.replication as replica
    parent={'status':'ready','parent_completed_utc':'2026-11-04T23:59:00+00:00',
        'parent_process_ids':[12],'parent_process_identities':[process_record(pid=12,start='2026-11-04T23:00:00.123456+00:00',observed='2026-11-04T23:30:00+00:00')]}
    monkeypatch.setattr(replica,'parent_evidence',lambda *a:parent)
    p={'runner':{'mode':'protected','replication':{'thermal_initialization':'fresh_process_before_target_preparation'}}}
    observed={'observed_utc':'2026-11-05T00:01:00+00:00','process_id':12,'process_identity':process_record(pid=12),
        'initialization':'fresh_process_before_target_preparation'}
    result=replica.admit_session(p,observed)
    assert result['status']=='ready'
    replica.verify_session(result,p)


@pytest.mark.parametrize('mutation',['pid','start','observation_before','observation_after'])
def test_normalized_session_cannot_change_measured_invocation_identity(mutation):
    from sec.replication import verify_invocation_session
    identity=process_record(observed='2026-11-05T00:00:59+00:00')
    record={'observed':{'process_id':13,'process_identity':identity,'observed_utc':'2026-11-05T00:01:01+00:00'}}
    invocation={'process_id':13,'process_identity':identity,'started_utc':'2026-11-05T00:01:00+00:00','ended_utc':'2026-11-05T00:02:00+00:00'}
    assert verify_invocation_session(record,invocation)==(13,identity['start_unix_seconds'],123456)
    if mutation=='pid':invocation['process_id']=14
    elif mutation=='start':invocation['process_identity']=process_record(start='2026-11-05T00:00:01.123456+00:00')
    elif mutation=='observation_before':record['observed']['observed_utc']='2026-11-05T00:00:59+00:00'
    else:record['observed']['observed_utc']='2026-11-05T00:02:01+00:00'
    with pytest.raises(ValueError):verify_invocation_session(record,invocation)


@pytest.fixture
def protected_replica_collection(sealed_replication_case,monkeypatch):
    """Actual protected public producer/consumer, synthetic model and OS boundary."""
    from datetime import datetime,timedelta,timezone
    import json,os
    import numpy as np
    from test_decode import Body,Head
    from sec.model_adapter import ModelAdapter
    from sec.token_plan import validate_token_plan
    from sec.resume import file_binding
    import sec.decode as decode
    import sec.replication as replica
    confirm,p,path,*_=sealed_replication_case
    now=datetime.now(timezone.utc);pid=os.getpid()
    identity=process_record(pid=pid,start=(now-timedelta(hours=1)).isoformat(),observed=(now-timedelta(seconds=1)).isoformat())
    parent={'status':'ready','parent_completed_utc':(now-timedelta(days=2)).isoformat(),
        'parent_process_identities':[process_record(pid=1,start=(now-timedelta(days=4)).isoformat(),observed=(now-timedelta(days=3)).isoformat())]}
    monkeypatch.setattr(replica,'parent_evidence',lambda *a:parent)
    monkeypatch.setattr('sec.process_identity.observe_process',lambda:identity)
    monkeypatch.setattr(replica,'session_observation',lambda:{'observed_utc':datetime.now(timezone.utc).isoformat(),
        'process_id':pid,'process_identity':identity,'initialization':'fresh_process_before_target_preparation',
        'power':{'status':'unavailable','reason':'synthetic OS boundary'},'thermal':{'status':'unavailable','reason':'synthetic OS boundary'}})
    # This fixture exercises protected process admission and reconciliation;
    # convergence of a real development warmup is a separate native fixture.
    monkeypatch.setattr(confirm,'run_warmup',lambda *a:{'status':'complete','scope':'synthetic warmup boundary'})
    monkeypatch.setattr(confirm,'verify_warmup',lambda *a,**k:None)
    ticks=iter(range(0,100000000,1000));monkeypatch.setattr('sec.benchmark.monotonic_ns',lambda:next(ticks))
    def prepare(protocol,contrast,directory):
        spec=protocol['runner']['contrasts'][contrast];plan=json.loads(__import__('pathlib').Path(spec['state_manifest']).read_text())
        encoder=ModelAdapter.load_encoder(__import__('pathlib').Path(spec['model_manifest']))
        planned=decode.planned_states(protocol,contrast,encode=encoder)
        states={canonical_sha256([i['document_id'],i['position']]):{'h':np.asarray(i['input_ids'],np.int32),
            'provenance':{**i['provenance'],'token_plan':file_binding(__import__('pathlib').Path(spec['state_manifest']))}} for i in planned}
        warm=json.loads(__import__('pathlib').Path(spec['warmup_state_manifest']).read_text())
        validated=validate_token_plan(warm,protocol['contrasts'][contrast],{(i['document_id'],i['position']) for i in warm['states']},
            encode=encoder,vocabulary_size=256,source_identity=plan['source_identity'],partition='development')
        warm_states={canonical_sha256([i['document_id'],i['position']]):{'h':np.asarray(i['input_ids'],np.int32),'provenance':i['provenance']} for i in validated}
        methods=[]
        for name in ('dense','sec'):
            head=Head();head.method_id=name;body=Body();body.source_identity=plan['source_identity']
            methods.append(decode.DecodeMethod(head,body,spec['decode_workload'],journal=__import__('pathlib').Path(directory)/'requests'/name))
        return tuple(methods),states,warm_states,{'resources':{'scope':'synthetic model boundary'}},lambda:None
    monkeypatch.setattr(decode,'prepare_contrast',prepare)
    out=__import__('pathlib').Path(p['runner']['collection_roots']['decode'])
    result=decode.decode_compare(path,out)
    assert result['status']=='awaiting_finalization'
    return decode,p,out


def test_protected_replica_normalizer_consumes_stable_invocation_start(protected_replica_collection):
    decode,p,out=protected_replica_collection
    assert len(decode.normalize_replication_collection(out/'collection.json',p))==4


@pytest.mark.parametrize('also_invocation',[False,True])
def test_protected_replica_normalizer_rejects_same_pid_different_start(protected_replica_collection,also_invocation):
    from datetime import datetime,timedelta
    from sec.artifacts import publish_json,read_verified_json
    decode,p,out=protected_replica_collection
    collection=read_verified_json(out/'collection.json');entry=next(iter(collection['phase_reports'].values()))
    observed=entry['session_admission']['observed'];identity=observed['process_identity']
    changed=(datetime.fromisoformat(identity['started_utc'])+timedelta(microseconds=1)).isoformat()
    observed['process_identity']=process_record(pid=observed['process_id'],start=changed,observed=identity['observed_utc'])
    if also_invocation:entry['invocation']['process_identity']=copy.deepcopy(observed['process_identity'])
    publish_json(out/'collection.json',collection)
    with pytest.raises(ValueError,match='identity|invocation'):decode.normalize_replication_collection(out/'collection.json',p)
