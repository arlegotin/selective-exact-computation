"""Partial legacy studies keep producer IDs across verified docs-only commits."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import pytest
import yaml
from sec.artifacts import canonical_sha256
from sec.resume import file_binding
from sec.operation_recovery import recover_operation,operation_binding


@pytest.fixture
def legacy_case(tmp_path,monkeypatch):
    from sec.operation_recovery import operation_source_paths,transitive_inputs
    from sec.config import load_config
    heads={'current':'a'*40};monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:heads['current'])
    package=tmp_path/'installed.py';package.write_text('original installed implementation')
    import importlib.metadata
    from sec.resume import distribution_binding
    class InstalledDistribution:
        version='1.0';files=[Path('installed.py')];requires=[]
        def locate_file(self,entry):return tmp_path/entry
        def read_text(self,name):return 'unchanged same-version metadata'
    monkeypatch.setattr(importlib.metadata,'distribution',lambda name:InstalledDistribution())
    distribution=distribution_binding
    names=('numpy','gmpy2','safetensors','mlx','mlx-lm','jsonschema','pyyaml','packaging')
    paths={};configurations={}
    source_impl=tmp_path/'source-module.py';source_impl.write_text('ORIGINAL = True')
    weights=tmp_path/'weights';weights.write_text('original head/body bytes')
    models=tmp_path/'models';models.mkdir()
    for model in ('smol','qwen'):
        (models/(model+'.json')).write_text(json.dumps({'status':'verified','directory':str(tmp_path),
            'files':{'weights':{'sha256':file_binding(weights)['sha256'],'bytes':weights.stat().st_size}}}))
    states=tmp_path/'states.json';states.write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['doc']},'models':{}}))
    sketch=tmp_path/'sketch';sketch.mkdir();(sketch/'certificate').write_text('original certified target')
    table=tmp_path/'table.json';table.write_text(json.dumps({'format':'uniform-prefix-gumbel-f32le-v1','payload_file':'weights',
        'payload_sha256':file_binding(weights)['sha256'],'payload_bytes':weights.stat().st_size}))
    kernel=tmp_path/'kernel';kernel.write_text('original admitted kernel');kernel_sha=file_binding(kernel)['sha256']
    for command,filename in [('qualify-baselines','baselines'),('verify-method','sec')]:
        config=yaml.safe_load(Path('configs/'+filename+'.yaml').read_text())
        settings=config['baselines']['qualification'] if command=='qualify-baselines' else config['sec']['verification']
        out=tmp_path/command;out.mkdir();settings.update(state_manifest=str(states),sketch_root=str(sketch),asset_manifest_root=str(models),table_manifest=str(table),documents=2,repeats=1)
        if command=='verify-method':settings['out']=str(out)
        config_path=tmp_path/(filename+'.yaml');config_path.write_text(yaml.safe_dump(config));config=load_config(config_path)
        used=transitive_inputs([*operation_source_paths(),config_path,states,sketch,models/'smol.json',models/'qwen.json',table,kernel,source_impl]);used.update({'dependency:'+name:distribution(name) for name in names})
        identity={'command':command,'config':str(config_path)}
        if command=='qualify-baselines':identity['out']=str(out)
        else:identity.update(method='selective_gumbel',split='development')
        paths[command]={'out':out,'manifest':out/'resume.json','used_inputs':used,'identity':identity}
        configurations[command]=config
    def admission(out):
        if file_binding(kernel)['sha256']!=kernel_sha:raise ValueError('current admitted kernel bytes changed')
        value={'qualification_id':'retained-fixture','build_id':'fixture'}
        (Path(out)/'runtime-qualification.json').write_text(json.dumps(value));return value
    monkeypatch.setattr('sec.qualify_baselines.admission_or_qualify',admission)
    monkeypatch.setattr(subprocess,'run',lambda *args,**kwargs:subprocess.CompletedProcess(args[0],0,'coupling passed',''))
    calls={'qualify-baselines':0,'verify-method':0}
    def tune(config,out,qualification,source_commit,*,recovery_binding=None,invocation=None):
        calls['qualify-baselines']+=1;path=Path(out)/'development.json'
        report=json.loads(path.read_text()) if path.exists() else {'identity':{'source_commit':source_commit},'recovery_binding':recovery_binding,'invocations':[],'admission':file_binding(Path(out)/'runtime-qualification.json')}
        assert report['identity']['source_commit']==source_commit
        report['invocations'].append(invocation);report.update(status='running',models={model:{'selected':'dense_certified'} for model in ('smol','qwen')})
        path.write_text(json.dumps(report))
        if calls['qualify-baselines']==1:raise KeyboardInterrupt('after durable partial baseline work')
        report['status']='complete';path.write_text(json.dumps(report));return report
    monkeypatch.setattr('sec.baseline_tuning.tune_baselines',tune)
    def model(name,settings,cfg,design,report,path,out):
        calls['verify-method']+=1;report['models'][name]={'status':'running','mean_seconds':{'selective_gumbel':1.}}
        Path(path).write_text(json.dumps(report))
        if calls['verify-method']==1:raise KeyboardInterrupt('after durable partial method work')
        report['models'][name]['status']='complete';Path(path).write_text(json.dumps(report))
    monkeypatch.setattr('sec.verify_method._verify_model',model)
    return heads,paths,configurations,package,weights,kernel,calls,source_impl


def execute_case(case,command):
    heads,paths,configs,*_=case;options=paths[command]
    def execute():
        if command=='qualify-baselines':
            from sec.qualify_baselines import qualify_baselines
            return qualify_baselines(configs[command],options['out'],resume_manifest=options['manifest'])
        from sec.verify_method import verify_method
        return verify_method('selective_gumbel',configs[command],'development',resume_manifest=options['manifest'])
    return recover_operation(execute,command=command,identity=options['identity'],used_inputs=options['used_inputs'],outputs=[options['out']],
        manifest=options['manifest'],restart_command='exact original restart')


@pytest.mark.parametrize('command',['qualify-baselines','verify-method'])
def test_docs_only_head_resume_preserves_producer_and_new_invocation(legacy_case,command):
    with pytest.raises(KeyboardInterrupt):execute_case(legacy_case,command)
    legacy_case[0]['current']='b'*40
    result=execute_case(legacy_case,command)
    report=json.loads((legacy_case[1][command]['out']/'development.json').read_text())
    assert report['identity']['source_commit']=='a'*40
    assert [entry['source_commit'] for entry in report['invocations']]==['a'*40,'b'*40]
    assert len({entry['invocation_id'] for entry in report['invocations']})==2
    legacy_case[0]['current']='c'*40
    before={str(p):p.read_bytes() for p in legacy_case[1][command]['out'].glob('*.json')}
    assert execute_case(legacy_case,command)==result
    assert all(Path(p).read_bytes()==value for p,value in before.items())


@pytest.mark.parametrize('mutation',['config','source','dependency','asset','kernel'])
def test_changed_real_bytes_reject_before_legacy_resume(legacy_case,mutation):
    command='verify-method'
    with pytest.raises(KeyboardInterrupt):execute_case(legacy_case,command)
    before=legacy_case[6][command];legacy_case[0]['current']='b'*40
    path={'config':Path(legacy_case[1][command]['identity']['config']),'dependency':legacy_case[3],
        'asset':legacy_case[4],'kernel':legacy_case[5],'source':legacy_case[7]}[mutation]
    path.write_bytes(path.read_bytes()+b' changed actual bytes')
    with pytest.raises(ValueError,match='changed|binding'):execute_case(legacy_case,command)
    assert legacy_case[6][command]==before


@pytest.mark.parametrize('command',['qualify-baselines','verify-method'])
def test_legacy_partial_without_original_byte_proof_rejects_precisely(legacy_case,command):
    case=legacy_case;case[0]['current']='b'*40
    path=case[1][command]['out']/'development.json'
    report={'status':'running','identity':{'source_commit':'a'*40},'models':{}}
    path.write_text(json.dumps(report));before=path.read_bytes()
    with pytest.raises(ValueError,match='legacy partial.*original full used-byte evidence'):
        execute_case(case,command)
    assert path.read_bytes()==before and case[6][command]==0


@pytest.mark.parametrize('command',['qualify-baselines','verify-method'])
def test_underlying_resume_rechecks_original_admission_bytes(legacy_case,command):
    case=legacy_case
    with pytest.raises(KeyboardInterrupt):execute_case(case,command)
    case[0]['current']='b'*40;options=case[1][command]
    admission=options['out']/'runtime-qualification.json';admission.write_bytes(admission.read_bytes()+b' ')
    before=case[6][command]
    with pytest.raises(ValueError,match='original admission bytes changed'):
        if command=='qualify-baselines':
            from sec.qualify_baselines import qualify_baselines
            qualify_baselines(case[2][command],options['out'],resume_manifest=options['manifest'])
        else:
            from sec.verify_method import verify_method
            verify_method('selective_gumbel',case[2][command],'development',resume_manifest=options['manifest'])
    assert case[6][command]==before
