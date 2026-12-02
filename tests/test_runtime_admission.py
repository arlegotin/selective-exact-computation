"""Read-only physical admission rejects external cache drift before consumers."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import pytest
import yaml
from sec.artifacts import canonical_sha256
from sec.assets import file_sha256
from sec.numerics_contract import NumericsContract


@pytest.fixture
def admission_case(tmp_path, monkeypatch):
    import sec.runtime_build as builder
    import sec.runtime_admission as admission
    identity={'sources':{'fixture':'original'},'compiler':'fixture'}
    key=canonical_sha256(identity)
    monkeypatch.setattr(builder,'ROOT',tmp_path)
    monkeypatch.setattr(builder,'build_identity',lambda:identity)
    monkeypatch.setattr(admission,'source_hashes',lambda:{'source':'fixed'})
    monkeypatch.setattr(admission,'environment_identity',lambda:{'environment':'fixed'})
    monkeypatch.setattr(admission,'current_device',lambda cache:'fixture GPU')
    monkeypatch.setattr(builder,'build_runtime',lambda:pytest.fail('read-only admission attempted compilation'))
    cache=tmp_path/'.cache'/'retained-metal'/key;cache.mkdir(parents=True)
    for name in builder.ARTIFACTS:(cache/name).write_text('actual '+name)
    build={'build_id':key,'identity':identity,'artifacts':{n:file_sha256(cache/n) for n in builder.ARTIFACTS},
        'audit':{n:True for n in builder.AUDIT_KEYS}}
    (cache/'build.json').write_text(json.dumps(build))
    table=Path('assets/gumbel_tables/dyadic-v1/manifest.json').resolve()
    table_data=json.loads(table.read_text());checks={'fixture':{'passed':True}}
    bound={'source_hashes':{'source':'fixed'},'build_id':key,'build_artifacts':build['artifacts'],
        'environment':{'environment':'fixed'},'device':'fixture GPU','table_sha256':table_data['payload_sha256'],
        'rows_per_group':[1,2,4,8],'contract':asdict(NumericsContract.for_dimension(576)),
        'checks_sha256':canonical_sha256(checks)}
    record={'status':'qualified',**bound,'identity':bound,'qualification_id':'retained-'+canonical_sha256(bound),'checks':checks,'build':build}
    record=json.loads(json.dumps(record))
    path=tmp_path/'runtime-qualification.json';path.write_text(json.dumps(record))
    return admission,path,cache,table,record


def test_readonly_admission_verifies_real_cache_and_canonical_checks(admission_case):
    admission,path,cache,table,record=admission_case
    assert admission.validate_admission(path,table_manifest=table,qualification_id=record['qualification_id'])[2]==record
    before={p:p.read_bytes() for p in cache.iterdir()}
    assert admission.validate_admission(path,table_manifest=table)[2]==record
    assert all(p.read_bytes()==b for p,b in before.items())


@pytest.mark.parametrize('mutation',['binary','missing','environment','device','checks','canonical','build_metadata','contract'])
def test_admission_rejects_physical_and_identity_drift(admission_case,monkeypatch,mutation):
    admission,path,cache,table,record=admission_case
    if mutation=='binary':(cache/'runtime.dylib').write_text('changed actual binary')
    elif mutation=='missing':(cache/'runtime.metallib').unlink()
    elif mutation=='environment':monkeypatch.setattr(admission,'environment_identity',lambda:{'environment':'changed'})
    elif mutation=='device':monkeypatch.setattr(admission,'current_device',lambda cache:'different GPU')
    elif mutation=='checks':record['checks']['fixture']['passed']=False
    elif mutation=='canonical':record['qualification_id']='retained-forged'
    elif mutation=='build_metadata':record['build']['audit']={}
    else:
        record['contract']['d_padded']=32
        record['qualification_id']='retained-'+canonical_sha256(record['identity'])
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):admission.validate_admission(path,table_manifest=table)


@pytest.mark.parametrize('command',['qualify-baselines','verify-method'])
@pytest.mark.parametrize('mutation',['binary','environment'])
def test_actual_cli_completed_reconciliation_rechecks_external_build(admission_case,tmp_path,monkeypatch,command,mutation):
    from sec.operation_recovery import recover_cli
    admission,path,cache,table,record=admission_case
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    monkeypatch.setattr('sec.resume.dependency_bindings',lambda *args:{})
    out=tmp_path/'results';out.mkdir();(out/path.name).write_bytes(path.read_bytes())
    states=tmp_path/'states.json';states.write_text(json.dumps({'split':'development','identity':{},'models':{}}))
    sketch=tmp_path/'sketch';sketch.mkdir()
    models=tmp_path/'models';models.mkdir();weights=tmp_path/'weights';weights.write_text('model fixture')
    for model in ('smol','qwen'):(models/(model+'.json')).write_text(json.dumps({'status':'verified','directory':str(tmp_path),'files':{'weights':{'sha256':file_sha256(weights),'bytes':weights.stat().st_size}}}))
    config=yaml.safe_load(Path('configs/'+('baselines' if command=='qualify-baselines' else 'sec')+'.yaml').read_text())
    settings=config['baselines']['qualification'] if command=='qualify-baselines' else config['sec']['verification']
    settings.update(state_manifest=str(states),sketch_root=str(sketch),asset_manifest_root=str(models),table_manifest=str(table))
    if command=='verify-method':settings['out']=str(out)
    config_path=tmp_path/'config.yaml';config_path.write_text(yaml.safe_dump(config))
    options=dict(command=command,config=config_path,resume_manifest=out/'resume.json')
    if command=='qualify-baselines':options['out']=out
    else:options.update(method='selective_gumbel',split='development')
    args=argparse.Namespace(**options);calls=[]
    def execute(args):
        calls.append('producer')
        if command=='verify-method':
            child={'status':'complete','samples':{k:{} for k in ('dense_certified','dense_fused','selective_gumbel','dispatched_selective_gumbel')},'forced_paths':{k:{} for k in ('cpu','dense','masked_dense','source_domain')}}
        else:
            names={f'{m}/rows-{r}' for r in settings['rows_per_group'] for m in ('dense_certified','dense_fused')}|{f'native_dense/{d}/{c}' for d in ('bfloat16','float32') for c in ('compiled','eager')}
            child={'status':'complete','candidates':{k:{'status':'complete'} for k in names},'cpu_controls':{k:{'status':'complete'} for k in ('squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel')}}
        (out/'development.json').write_text(json.dumps({'status':'complete','models':{m:child for m in ('smol','qwen')}}))
        return {'status':'complete'}
    result=recover_cli(args,execute)
    before={p:p.read_bytes() for p in out.rglob('*') if p.is_file()}
    assert recover_cli(args,lambda args:pytest.fail('completed producer reentered'))==result
    assert all(p.read_bytes()==b for p,b in before.items())
    if mutation=='binary':(cache/'runtime.dylib').write_text('mutated binary outside OUT and ordinary CLI inputs')
    else:monkeypatch.setattr(admission,'environment_identity',lambda:{'environment':'changed'})
    with pytest.raises(ValueError,match='artifact|environment'):
        recover_cli(args,lambda args:pytest.fail('sampling/preparation/requalification entered'))
    assert calls==['producer'] and all(p.read_bytes()==b for p,b in before.items())


@pytest.mark.parametrize('mutation',['binary','environment'])
def test_protected_preflight_rejects_physical_drift_before_model_load(admission_case,negative_confirmation_case,tmp_path,monkeypatch,mutation):
    import sys
    from types import SimpleNamespace
    import sec.confirm as runner
    from sec.artifacts import publish_json
    from sec.resume import file_binding
    admission,path,cache,table,record=admission_case
    protocol_path,_,recorded=negative_confirmation_case
    protocol=yaml.safe_load(protocol_path.read_text())
    protocol['qualification_id']=record['qualification_id']
    protocol['runner'].update(mode='protected',run_binding=str(tmp_path/'seal.json'))
    tokenizer=tmp_path/'tokenizer.json';tokenizer.write_text('{}')
    tokenizer_sha=file_sha256(tokenizer)
    for spec in protocol['runner']['contrasts'].values():
        spec['admission_manifest']=str(path)
        for config in spec['method_configs'].values():config['table_manifest']=str(table)
        model=Path(spec['model_manifest']);value=json.loads(model.read_text());value.update(weight_sha256='a'*64,d=2,V=256,revision='fixture');value['files']['tokenizer.json']={'sha256':tokenizer_sha,'bytes':tokenizer.stat().st_size};model.write_text(json.dumps(value))
    # Rebind the actual current inputs and table payload. The external build is
    # deliberately absent: the production read-only physical admission finds it.
    from sec.operation_recovery import transitive_inputs
    inputs=list({spec[k] for spec in protocol['runner']['contrasts'].values() for k in ('state_manifest','model_manifest','sketch_manifest','admission_manifest','warmup_state_manifest')})+[table]
    protocol['runner']['used_inputs']=transitive_inputs([Path(p) for p in inputs])
    protocol_path.write_text(yaml.safe_dump(protocol))
    used={**protocol['runner']['used_inputs'],'python_executable':file_binding(Path(sys.executable)),'dependency_lock':file_binding(Path('requirements.lock')),'dependency:fixture':file_binding(path)}
    publish_json(tmp_path/'seal.json',{'status':'bound','executable_hashes':runner.executable_hashes(),'protocols':{'component':file_binding(protocol_path)},'used_inputs':used})
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    asset=SimpleNamespace(certificate_id='test-cert',bits=protocol['sec_config']['bits'],group_size=protocol['sec_config']['group_size'],weight_sha256='a'*64,vocabulary_sha256=tokenizer_sha,d=2,V=256,model_revision='fixture')
    monkeypatch.setattr('sec.certificates.load_sketch',lambda path:asset)
    monkeypatch.setattr('sec.certificates.verify_certificates',lambda asset:None)
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load',lambda *args:pytest.fail('model/body boundary entered'))
    monkeypatch.setattr(runner,'prepare_contrast',lambda *args:pytest.fail('target preparation entered'))
    if mutation=='binary':(cache/'runtime.dylib').write_text('changed native binary')
    else:monkeypatch.setattr(admission,'environment_identity',lambda:{'environment':'changed'})
    with pytest.raises(ValueError,match='artifact|environment'):runner.confirm(protocol_path,tmp_path/'run')
    assert recorded==[]


from test_confirmation import negative_confirmation_case
from test_preregister import concrete_protocol,freeze_case


def test_later_contrast_window_mismatch_blocks_all_earlier_body_entry(admission_case,token_case,tmp_path,monkeypatch):
    import sys
    from types import SimpleNamespace
    import sec.confirm as runner
    from sec.artifacts import publish_json
    from sec.operation_recovery import transitive_inputs
    from sec.resume import file_binding
    from sec.model_adapter import BOS_POLICY
    admission,admission_path,_,table,record=admission_case
    _,plan,definition,required,encode,*_=token_case
    source=tmp_path/'body-class.py';source.write_text('class Model: pass')
    plan=copy.deepcopy(plan);plan['source_identity'].update(model_class_source=str(source),model_class_sha256=file_sha256(source),bos_policy=BOS_POLICY)
    tokenizer=tmp_path/'tokenizer.json';tokenizer.write_text('{}')
    plan['source_identity']['tokenizer_sha256']=file_sha256(tokenizer)
    model=tmp_path/'model.json';model.write_text(json.dumps({'status':'verified','directory':str(tmp_path),
        'files':{'tokenizer.json':{'sha256':file_sha256(tokenizer),'bytes':tokenizer.stat().st_size}},
        'weight_sha256':'a'*64,'revision':'fixture','V':256,'d':2}))
    sketch=tmp_path/'sketch.json';sketch.write_text(json.dumps({'identity':{},'tiles':[],'model_manifest':str(model)}))
    warm=tmp_path/'warm.json';warm.write_text(json.dumps({'split':'development','identity':{},'models':{}}))
    definitions={};contrast_defs={};schedule=[]
    for contrast in ('earlier','later'):
        value=copy.deepcopy(plan)
        if contrast=='later':value['states'][0]['input_ids'][0]^=1
        path=tmp_path/(contrast+'.json');path.write_text(json.dumps(value))
        definitions[contrast]={'collector':'component_head','state_manifest':str(path),'model_manifest':str(model),'sketch_manifest':str(sketch),
            'admission_manifest':str(admission_path),'warmup_state_manifest':str(warm),'certificate_id':'fixture',
            'method_configs':{'dense':{'table_manifest':str(table)},'sec':{'table_manifest':str(table)}}}
        contrast_defs[contrast]={**definition,'temperature_f32_bits':'0x3f800000'}
        schedule.extend({'contrast_id':contrast,'document_id':doc,'position':position} for doc,position in required)
    inputs=[source,table,*[Path(v[k]) for v in definitions.values() for k in ('state_manifest','model_manifest','sketch_manifest','admission_manifest','warmup_state_manifest')]]
    used=transitive_inputs(inputs)
    protocol={'runner':{'mode':'protected','contrasts':definitions,'used_inputs':used,'run_binding':str(tmp_path/'seal.json')},
        'qualification_id':record['qualification_id'],'sec_config':{'bits':6,'group_size':64},'contrasts':contrast_defs,'analysis':{'schedule':schedule},'artifact_hashes':{}}
    protocol_path=tmp_path/'protocol.yaml';protocol_path.write_text(yaml.safe_dump(protocol,sort_keys=False))
    sealed={**used,'python_executable':file_binding(Path(sys.executable)),'dependency_lock':file_binding(Path('requirements.lock')),'dependency:fixture':file_binding(source)}
    publish_json(tmp_path/'seal.json',{'status':'bound','executable_hashes':runner.executable_hashes(),'protocols':{'component':file_binding(protocol_path)},'used_inputs':sealed})
    # Only unrelated full study-schema validation and immutable head metadata are
    # synthetic; both real preflight validators and the public CLI path execute.
    monkeypatch.setattr(runner,'validate_protocol',lambda protocol:None)
    monkeypatch.setattr(runner,'validate_runner',lambda protocol:None)
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    asset=SimpleNamespace(certificate_id='fixture',bits=6,group_size=64,V=256,d=2,model_revision='fixture',weight_sha256='a'*64,vocabulary_sha256=file_sha256(tokenizer))
    monkeypatch.setattr('sec.certificates.load_sketch',lambda path:asset)
    monkeypatch.setattr('sec.certificates.verify_certificates',lambda asset:None)
    calls=[]
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load_encoder',lambda path:(calls.append('tokenizer') or encode))
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load',lambda *args:pytest.fail('earlier model/body entered'))
    monkeypatch.setattr(runner,'prepare_contrast',lambda *args:pytest.fail('earlier preparation entered'))
    with pytest.raises(ValueError,match='window differs'):runner.confirm(protocol_path,tmp_path/'out')
    assert calls==['tokenizer','tokenizer']


from test_token_plan import token_case
