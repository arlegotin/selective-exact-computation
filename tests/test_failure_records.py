import errno
import pytest


@pytest.mark.parametrize('error,reason', [
    (MemoryError('allocator'), 'allocator_failure'), (OSError(errno.ENOSPC, 'disk full'), 'disk_failure'),
    (ArithmeticError('interval violated'), 'numerical_failure'), (ValueError('asset mismatch'), 'asset_or_input_failure'),
    (KeyboardInterrupt(), 'external_interrupt')])
def test_failures_keep_distinct_reasons_and_original_evidence(tmp_path, error, reason):
    from sec.resume import record_failure
    from sec.artifacts import read_verified_json
    path = record_failure(error, {'sample_id': 7, 'active_seconds': 5., 'unknown_suffix': True}, tmp_path)
    record = read_verified_json(path)
    assert record['reason'] == reason
    assert record['evidence']['unknown_suffix'] is True
    assert record['evidence']['active_seconds'] == 5.
    assert record['error_type'] == type(error).__name__


def test_publication_failure_never_replaces_initiating_error(tmp_path, monkeypatch):
    import sec.resume as recovery
    error = MemoryError('original allocation failed')
    monkeypatch.setattr(recovery, 'publish_json', lambda *a: (_ for _ in ()).throw(OSError('disk full')))
    assert recovery.record_failure(error, {'sample_id': 3}, tmp_path) is None
    assert error.args == ('original allocation failed',)
    assert any('disk full' in note for note in error.__notes__)


def test_recovery_schemas_distinguish_unknown_suffix_from_measured_zero():
    import json
    from pathlib import Path
    import jsonschema
    for kind in ('run','observation','run-index'):
        schema=json.loads((Path('schemas')/f'{kind}.schema.json').read_text())
        recovery=schema['properties']['recovery']
        record={'checkpoint_path':None,'block_id':None,'block_attempt_id':None,'commit_path':None,
            'unfinished_work_paths':['failed.json'],'restart_command':'sec --resume-manifest original.json',
            'known_active_seconds':5.,'unacknowledged_work_seconds':None,'unknown_suffix':True,
            'accounting_scope':'active sample only; waiting excluded'}
        jsonschema.validate(record,recovery)
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate({**record,'unacknowledged_work_seconds':0.},recovery)


from test_resume import recovery_runner


@pytest.mark.parametrize('kind',['allocator','counter','signal','numerical'])
def test_runner_preserves_actual_structured_failure_cause(recovery_runner,monkeypatch,kind):
    import sec.random_tape as tape
    from sec.contracts import TapeKey
    from sec.recovery_control import InterruptedSample
    from sec.artifacts import read_verified_json
    runner,config,manifest=recovery_runner
    error,reason={'allocator':(MemoryError('actual allocation'),'allocator_failure'),
        'counter':(tape.AddressExhausted(TapeKey(11,3,0,'gumbel',1),0),'counter_failure'),
        'signal':(InterruptedSample('SIGINT'),'controlled_interrupt'),
        'numerical':(ArithmeticError('actual numerical failure'),'numerical_failure')}[kind]
    error.__cause__=ValueError('original nested cause')
    def fail(*args):raise error
    monkeypatch.setattr(tape,'gumbel_bounds',fail)
    if kind=='numerical':
        with pytest.raises(ArithmeticError) as caught:runner.recover_development(config,manifest)
        assert caught.value is error
    else:
        assert runner.recover_development(config,manifest)['status']=='interrupted'
    failure=read_verified_json(next((manifest.parent/'failures').glob('*.json')))
    assert (failure['reason'],failure['error_type'],failure['message'])==(reason,type(error).__name__,str(error))
    assert failure['cause']['error_type']=='ValueError'
    assert 'original nested cause' in failure['traceback']


def test_secondary_index_failure_keeps_original_exception_identity(recovery_runner,monkeypatch):
    from sec.methods.adaptive_gumbel import GumbelMethod
    runner,config,manifest=recovery_runner
    initiating=MemoryError('initiating allocation');original=runner._index
    def fail_sample(*args):raise initiating
    def fail_index(out,manifest,status,restart):
        if status=='failure':raise OSError('secondary index disk failure')
        return original(out,manifest,status,restart)
    monkeypatch.setattr(GumbelMethod,'sample',fail_sample);monkeypatch.setattr(runner,'_index',fail_index)
    with pytest.raises(MemoryError) as caught:runner.recover_development(config,manifest)
    assert caught.value is initiating
    assert any('secondary index disk failure' in note for note in initiating.__notes__)


@pytest.mark.parametrize('secondary',['checkpoint','progress','index','failure_and_index'])
def test_unresolved_cause_survives_every_secondary_publication(recovery_runner,monkeypatch,secondary):
    import sec.random_tape as tape
    from sec.artifacts import read_verified_json
    runner,config,manifest=recovery_runner
    error=MemoryError('returned initiating allocation')
    def fail(*args):raise error
    monkeypatch.setattr(tape,'gumbel_bounds',fail)
    checkpoint=runner.save_sample_checkpoint;publish=runner.publish_json;index=runner._index
    def fail_checkpoint(result,*args):
        if result.resume_state.get('phase')!='not_entered' and secondary=='checkpoint':raise OSError('secondary checkpoint')
        return checkpoint(result,*args)
    def fail_publish(path,value):
        if path.name=='progress.json' and value.get('status')=='interrupted' and secondary=='progress':raise OSError('secondary progress')
        return publish(path,value)
    def fail_index(out,manifest,status,restart):
        if status=='interrupted' and secondary in ('index','failure_and_index'):raise OSError('secondary index')
        return index(out,manifest,status,restart)
    monkeypatch.setattr(runner,'save_sample_checkpoint',fail_checkpoint)
    monkeypatch.setattr(runner,'publish_json',fail_publish);monkeypatch.setattr(runner,'_index',fail_index)
    if secondary=='failure_and_index':
        import sec.resume as resume
        def fail_failure(path,value):
            if path.parent.name=='failures':raise OSError('secondary failure bundle')
            return publish(path,value)
        monkeypatch.setattr(resume,'publish_json',fail_failure)
    with pytest.raises(Exception) as caught:runner.recover_development(config,manifest)
    assert caught.value.failure['error_type']=='MemoryError'
    assert caught.value.failure['message']=='returned initiating allocation'
    assert any('secondary' in note for note in caught.value.__notes__)
    if secondary!='failure_and_index':
        failure=read_verified_json(next((manifest.parent/'failures').glob('*.json')))
        assert failure['error_type']=='MemoryError' and failure['reason']=='allocator_failure'


def test_secondary_notes_survive_returned_failure_boundary():
    from sec.failures import UnresolvedSampleFailure,describe_failure
    cause={'reason':'allocator_failure','error_type':'MemoryError','message':'original',
           'publication_notes':['earlier checkpoint disk failure']}
    error=UnresolvedSampleFailure(cause)
    error.add_note('later index disk failure')
    saved=describe_failure(error)
    assert saved['publication_notes']==['earlier checkpoint disk failure','later index disk failure']
    assert saved['error_type']=='MemoryError' and cause['publication_notes']==['earlier checkpoint disk failure']
