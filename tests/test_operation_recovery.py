"""Real long-command envelopes preserve and validate operation-specific work."""
from pathlib import Path
import pytest
from sec.artifacts import publish_json,read_verified_json
from sec.resume import file_binding
from sec.operation_recovery import recover_operation
from test_runtime_admission import admission_case


@pytest.fixture(autouse=True)
def synthetic_source(monkeypatch):
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)


def test_operation_reuses_validated_partial_tiles_and_completed_reconciles(tmp_path):
    source=tmp_path/'source';source.write_text('locked')
    out=tmp_path/'out';path=tmp_path/'resume.json';calls=[]
    def work():
        calls.append(1);out.mkdir(exist_ok=True)
        tile=out/'tile'
        if not tile.exists():tile.write_text('validated tile')
        if len(calls)==1:raise KeyboardInterrupt('external interruption')
        (out/'manifest').write_text('complete child coverage')
        return {'status':'complete','tiles':1}
    options=dict(command='build-sketch',identity={'config':'frozen'},used_inputs={'source':file_binding(source)},
                 outputs=[out],manifest=path,restart_command='python -m sec build-sketch --resume-manifest '+str(path))
    with pytest.raises(KeyboardInterrupt):recover_operation(work,**options)
    before=(out/'tile').stat().st_mtime_ns
    assert recover_operation(work,**options)['status']=='complete'
    assert (out/'tile').stat().st_mtime_ns==before
    saved=path.read_bytes();assert recover_operation(lambda:pytest.fail('reexecuted'),**options)['status']=='complete'
    assert path.read_bytes()==saved and len(calls)==2
    (out/'tile').write_text('corrupt')
    with pytest.raises(ValueError,match='changed'):recover_operation(work,**options)


def test_changed_input_prevents_partial_reentry(tmp_path):
    source=tmp_path/'source';source.write_text('original');path=tmp_path/'resume.json'
    options=dict(command='acquire',identity={},used_inputs={'input':file_binding(source)},outputs=[],manifest=path,restart_command='resume')
    with pytest.raises(KeyboardInterrupt):recover_operation(lambda:(_ for _ in ()).throw(KeyboardInterrupt()),**options)
    source.write_text('changed')
    with pytest.raises(ValueError,match='changed'):recover_operation(lambda:pytest.fail('entered after change'),**options)


def test_interrupted_child_never_becomes_complete_parent(tmp_path):
    result=recover_operation(lambda:{'status':'interrupted','pending':'sample'},command='pilot',identity={},used_inputs={},
        outputs=[],manifest=tmp_path/'resume.json',restart_command='resume')
    assert result['status']=='interrupted'
    assert read_verified_json(tmp_path/'resume.json')['status']=='interrupted'


@pytest.mark.parametrize('command,args',[
    ('qualify-baselines',['--config','c','--out','o']),('verify-method',['--method','selective_gumbel','--split','development','--config','c']),
    ('qualify-backend',['--config','c','--out','o']),('build-gumbel-table',['--out','o']),('verify-gumbel-table',['--manifest','m']),
    ('acquire',['--config','c']),('collect-states',['--config','c','--split','development']),('bench-native',['--config','c']),
    ('reproduce-historical',['--bundle','b','--assets','c','--out','o']),('build-sketch',['--config','c']),
    ('diagnose-bounds',['--config','c','--split','development']),('pilot',['--config','c','--out','o']),
    ('pilot-warmup',['--config','c','--out','o']),('confirm',['--protocol','p','--out','o'])])
def test_cli_resume_is_dispatched_not_ignored(command,args,monkeypatch):
    import sys
    import sec.__main__ as cli
    import sec.operation_recovery as recovery
    seen=[]
    monkeypatch.setattr(recovery,'recover_cli',lambda ns,execute:seen.append((ns.command,ns.resume_manifest)))
    monkeypatch.setattr(sys,'argv',['sec',command,*args,'--resume-manifest','restart.json'])
    cli.main()
    assert seen==[(command,Path('restart.json'))]


def test_table_verification_resume_reuses_only_verified_prefix(tmp_path,monkeypatch):
    import sec.build_gumbel_table as tables
    tables.build_uniform_prefix_table(tmp_path,prefix_bits=4)
    original=tables._independent_point;calls=[]
    def interrupted(*args):
        calls.append(args)
        if len(calls)==8:raise KeyboardInterrupt('prefix interrupted')
        return original(*args)
    monkeypatch.setattr(tables,'_independent_point',interrupted)
    with pytest.raises(KeyboardInterrupt):tables.verify_table(tmp_path/'manifest.json')
    import json
    prefix=json.loads((tmp_path/'verification-checkpoint.json').read_text())['verified_entries']
    assert prefix>0
    calls.clear();monkeypatch.setattr(tables,'_independent_point',lambda *args:(calls.append(args) or original(*args)))
    result=tables.verify_table(tmp_path/'manifest.json',resume=True)
    assert result['status']=='verified' and result['verified_entries']==16
    assert len(calls)<30
    assert result['retained_verified_prefix']==prefix


def test_completed_child_coverage_validator_runs_before_wrapper_success(tmp_path):
    called=[]
    def validate(result):
        called.append(result)
        raise ValueError('missing expected document shard')
    path=tmp_path/'resume.json'
    with pytest.raises(ValueError,match='document shard'):
        recover_operation(lambda:{'status':'complete'},command='collect-states',identity={},used_inputs={},outputs=[],
            manifest=path,restart_command='resume',validate_completed=validate)
    assert read_verified_json(path)['status']=='interrupted' and len(called)==1


def test_partial_reentry_archives_original_reports_and_records_new_invocation(tmp_path):
    path=tmp_path/'resume.json';root=tmp_path/'out';root.mkdir();report=root/'report.json';report.write_text('original producer setup and ambient')
    def execute():report.write_text('new invocation');return {'status':'complete'}
    recover_operation(execute,command='bench-native',identity={},used_inputs={},outputs=[root],manifest=path,restart_command='resume')
    begin=read_verified_json(next((tmp_path/'resume.json.attempts').glob('*-begin.json')))
    archive=begin['archived_prior_records'][str(report)]
    assert Path(archive['path']).read_text()=='original producer setup and ambient'
    assert begin['invocation_source_commit']==begin['producer_source_commit']=='a'*40


def test_partial_known_child_payload_mutation_rejected_before_reentry(tmp_path):
    root=tmp_path/'out';root.mkdir();child=root/'tile';child.write_text('validated tile')
    options=dict(command='build-sketch',identity={},used_inputs={},outputs=[root],manifest=tmp_path/'resume.json',restart_command='resume')
    with pytest.raises(KeyboardInterrupt):recover_operation(lambda:(_ for _ in ()).throw(KeyboardInterrupt()),**options)
    child.write_text('mutated')
    with pytest.raises(ValueError,match='changed'):recover_operation(lambda:pytest.fail('entered corrupt prior work'),**options)


def test_partial_verification_reuses_current_admission_without_qualification_work(admission_case,monkeypatch):
    import sec.qualify_baselines as baselines
    _,path,_,_,record=admission_case
    monkeypatch.setattr(baselines,'qualify_runtime',lambda *args:pytest.fail('requalified already verified source'))
    assert baselines.admission_or_qualify(path.parent)==record


def test_real_acquire_cli_resume_reuses_verified_file_and_reconciles(tmp_path,monkeypatch):
    import argparse,json,yaml
    import sec.assets as assets
    from sec.artifacts import canonical_sha256
    from sec.operation_recovery import recover_cli
    from sec.config import load_config
    import hashlib
    fixture=yaml.safe_load(Path('configs/assets.yaml').read_text())
    fixture['assets']['models']=fixture['assets']['models'][:1];fixture['assets']['datasets']=[]
    source=tmp_path/'source';source.mkdir();payload=tmp_path/'payload';manifests=tmp_path/'manifests'
    files={}
    for name in ('model.safetensors','tokenizer.json'):
        original=source/name;original.write_text(name)
        files[name]={'url':original.as_uri(),'bytes':original.stat().st_size,'sha256':hashlib.sha256(original.read_bytes()).hexdigest()}
    selected=fixture['assets']['models'][0];selected.update(weight_sha256=files['model.safetensors']['sha256'],weight_size_bytes=files['model.safetensors']['bytes'])
    inventory={'models':{'smol':{'repository':selected['repository'],'revision':selected['revision'],'directory':str(payload),'files':files}},'datasets':{}}
    inventory_path=tmp_path/'inventory.json';inventory_path.write_text(json.dumps(inventory))
    fixture['assets'].update(pinned_inventory=str(inventory_path),pinned_inventory_sha256=canonical_sha256(inventory),manifest_root=str(manifests),payload_root=str(payload))
    config=tmp_path/'assets.yaml';config.write_text(yaml.safe_dump(fixture))
    args=argparse.Namespace(command='acquire',config=config,resume_manifest=tmp_path/'resume.json')
    monkeypatch.setattr('sec.resume.dependency_bindings',lambda *args:{})
    original=assets.download_verified_file;fault={'once':True};transfers=[]
    def download(url,destination,*rest):
        if destination.name=='tokenizer.json' and fault['once']:
            fault['once']=False;raise KeyboardInterrupt('between files')
        if not destination.exists():transfers.append(destination.name)
        return original(url,destination,*rest)
    monkeypatch.setattr(assets,'download_verified_file',download)
    execute=lambda args:assets.acquire_assets(load_config(args.config))
    with pytest.raises(KeyboardInterrupt):recover_cli(args,execute)
    first=(payload/'model.safetensors').stat().st_mtime_ns
    assert recover_cli(args,execute)['status']=='verified'
    assert transfers==['model.safetensors','tokenizer.json']
    assert (payload/'model.safetensors').stat().st_mtime_ns==first
    assert recover_cli(args,lambda *args:pytest.fail('completed acquire reentered'))['status']=='verified'


def test_transitive_input_walker_keeps_vocabulary_keys_as_payload(tmp_path):
    import json,hashlib
    from sec.operation_recovery import transitive_inputs
    vocab=tmp_path/'vocab.json';vocab.write_text(json.dumps({'directory':1,'files':2,'models':3,'tiles':4,'model_manifest':5,'payload_file':6}))
    manifest=tmp_path/'model.json'
    manifest.write_text(json.dumps({'status':'verified','directory':str(tmp_path),'files':{'vocab.json':{'sha256':hashlib.sha256(vocab.read_bytes()).hexdigest(),'bytes':vocab.stat().st_size}}}))
    result=transitive_inputs([manifest])
    assert result[str(vocab.resolve())]==file_binding(vocab)


def test_declared_manifest_shape_and_real_child_corruption_reject(tmp_path):
    import json,hashlib
    from sec.operation_recovery import transitive_inputs
    manifest=tmp_path/'model.json';manifest.write_text(json.dumps({'directory':str(tmp_path),'files':7}))
    with pytest.raises(ValueError,match='malformed declared asset'):
        transitive_inputs([manifest],contexts={manifest:'asset'})
    payload=tmp_path/'vocab.json';payload.write_text('{"directory": 3, "files": 5}')
    manifest.write_text(json.dumps({'status':'verified','directory':str(tmp_path),'files':{'vocab.json':{'sha256':hashlib.sha256(payload.read_bytes()).hexdigest(),'bytes':payload.stat().st_size}}}))
    assert str(payload) in transitive_inputs([manifest])
    payload.write_text('{"directory": 3, "files": 6}')
    with pytest.raises(ValueError,match='mismatch'):
        transitive_inputs([manifest])


def test_native_recovery_binds_actual_model_payloads(tmp_path,monkeypatch):
    import argparse,json,hashlib
    import sec.operation_recovery as recovery
    payload=tmp_path/'weights';payload.write_text('original body/head bytes')
    manifest_root=tmp_path/'manifests';manifest_root.mkdir()
    metadata={'status':'verified','directory':str(tmp_path),'files':{'weights':{'sha256':hashlib.sha256(payload.read_bytes()).hexdigest(),'bytes':payload.stat().st_size}}}
    for model in ('smol','qwen'):(manifest_root/(model+'.json')).write_text(json.dumps(metadata))
    state=tmp_path/'states';state.mkdir();(state/'collection.json').write_text(json.dumps({'split':'development','identity':{},'models':{}}))
    pilot=tmp_path/'pilot.yaml';pilot.write_text('config');workload=tmp_path/'workload.yaml';workload.write_text('config');assets=tmp_path/'assets.yaml';assets.write_text('config')
    configs={str(pilot):{'pilot':{'workload_config':str(workload),'native_results_root':str(tmp_path/'out')}},
        str(workload):{'workload':{'state_root':str(state),'assets_config':str(assets)}},str(assets):{'assets':{'manifest_root':str(manifest_root)}}}
    monkeypatch.setattr('sec.config.load_config',lambda path:configs[str(path)])
    monkeypatch.setattr('sec.resume.dependency_bindings',lambda *args:{})
    captured={}
    monkeypatch.setattr(recovery,'recover_operation',lambda execute,**options:(captured.update(options) or {'status':'complete'}))
    recovery.recover_cli(argparse.Namespace(command='bench-native',config=pilot,resume_manifest=tmp_path/'resume.json'),lambda args:pytest.fail('unexpected execution'))
    assert str(payload.resolve()) in captured['used_inputs']
