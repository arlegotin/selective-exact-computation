"""Behavioral complete-boundary and balanced transaction tests."""
import numpy as np
import pytest
from sec.contracts import SampleResult
from sec.benchmark import measure_sample, run_balanced_blocks, block_eligibility


@pytest.fixture
def lazy_multistream_case(monkeypatch):
    import sec.benchmark as benchmark
    events = []
    ticks = iter((100, 800))
    def clock():
        value = next(ticks); events.append('start' if value == 100 else 'end'); return value
    monkeypatch.setattr(benchmark, 'monotonic_ns', clock)
    class LazyResult:
        telemetry = {}; resume_state = None; certificate_id = None; guarantee = 'empirical_only'
        @property
        def token_id(self): events.append('host_token_status'); return 3
        status = 'native_finite'
    class Method:
        method_id = 'lazy'; guarantee = 'empirical_only'
        def sample(self, *args): events.extend(['sample', 'fallback']); return LazyResult()
        def synchronize(self): events.extend(['sync_a', 'sync_b'])
    return Method(), np.ones(2), {}, events


def test_complete_boundary_keeps_fallback_cost(lazy_multistream_case):
    method,h,context,events = lazy_multistream_case
    observation = measure_sample(method,h,4,5,0x3f800000,context)
    assert events == ['start','sample','fallback','host_token_status','sync_a','sync_b','end']
    assert observation['elapsed_ns'] == 700


def test_materialization_precedes_clock(monkeypatch):
    import sec.benchmark as benchmark
    events=[]
    monkeypatch.setattr(benchmark, '_materialize', lambda h: events.append('materialized'))
    monkeypatch.setattr(benchmark, 'monotonic_ns', lambda: (events.append('clock') or len(events)))
    class Method:
        method_id='alias'; guarantee='empirical_only'
        def sample(self,*args): return SampleResult(0,'native_finite',self.guarantee,None,{},None)
        def synchronize(self): pass
    a=measure_sample(Method(),np.zeros(1),0,0,0x3f800000,{})
    b=measure_sample(Method(),np.zeros(1),0,0,0x3f800000,{})
    assert events[0]=='materialized'
    assert a['elapsed_ns']-b['elapsed_ns']==0


def test_thermal_drift_is_not_an_exclusion():
    assert block_eligibility({'thermal_state':'serious'}, ['external_power_loss'])['eligible']
    assert not block_eligibility({'failure_cause':'external_power_loss'}, ['external_power_loss'])['eligible']
    with pytest.raises(ValueError,match='external'):
        block_eligibility({'failure_cause':'allocator_failure'}, ['allocator_failure'])


def test_boundary_request_during_pending_continuation_waits_for_whole_replay(tmp_path):
    import os,signal
    from sec.resume import initial_sample_result
    from sec.artifacts import read_verified_json
    control={'pending_created':False,'request_sent':False};calls=[]
    class Fast:
        guarantee='certified_real_head';binding_id='synthetic-pending-target';config={}
        def __init__(self,name):self.method_id=name
        def sample(self,h,sample_id,seed,bits):
            calls.append((self.method_id,sample_id))
            if sample_id==8 and not control['pending_created']:
                control['pending_created']=True
                return initial_sample_result(self,{'sample_id':sample_id,'rng_seed':seed,'temperature_f32_bits':bits})
            if sample_id==8 and not control['request_sent']:
                control['request_sent']=True;os.kill(os.getpid(),signal.SIGINT)
            return SampleResult(sample_id,'certified',self.guarantee,'synthetic-certificate',{},None)
        def synchronize(self):pass
    methods=(Fast('a'),Fast('b'))
    blocks=[[{'method_index':i,'method_id':method.method_id,'state_id':'s','sample_id':sample,
              'rng_seed':8,'repeat':0,'session_id':'pending-fixture'} for i,method in enumerate(methods)]
            for sample in (7,8,9)]
    schedule={'blocks':blocks,'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'original-resume'}
    states={'s':{'h':np.zeros(1),'provenance':{'producer':'synthetic-fixture'}}}
    handler=signal.getsignal(signal.SIGINT)
    first=run_balanced_blocks(methods,states,schedule,tmp_path)
    assert first['status']=='interrupted'
    assert read_verified_json(tmp_path/'progress.json')['pending'] is not None
    second=run_balanced_blocks(methods,states,schedule,tmp_path)
    assert second['status']=='interrupted'
    assert len(list(tmp_path.glob('blocks/*/commit.json')))==2
    assert calls==[('a',7),('b',7),('a',8),('a',8),('a',8),('b',8)]
    progress=read_verified_json(tmp_path/'progress.json')
    assert progress['pending'] is None and len(progress['continuations'])==1
    assert not second['statistical_input']['complete_latency_mean_eligible']
    assert signal.getsignal(signal.SIGINT)==handler
    final=run_balanced_blocks(methods,states,schedule,tmp_path)
    assert final['status']=='complete' and calls[-2:]==[('a',9),('b',9)]
    assert len(calls)==8 and len(list(tmp_path.glob('blocks/*/commit.json')))==3
    assert signal.getsignal(signal.SIGINT)==handler


def test_balanced_aliases_commit_and_reconcile_without_resampling(tmp_path,monkeypatch):
    import sec.benchmark as benchmark
    ticks=iter(range(0,1000,10));monkeypatch.setattr(benchmark,'monotonic_ns',lambda:next(ticks))
    class Method:
        method_id='alias';guarantee='empirical_only';binding_id='test-target';config={}
        calls=0
        def sample(self,*args):
            self.calls+=1;return SampleResult(0,'native_finite',self.guarantee,None,{},None)
        def synchronize(self):pass
    method=Method()
    members=[{'method_index':i,'method_id':'alias','state_id':'s','sample_id':7,'rng_seed':8,'repeat':0,'session_id':'test'} for i in (0,1)]
    schedule={'blocks':[members],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    states={'s':{'h':np.zeros(1),'provenance':{}}}
    result=run_balanced_blocks((method,method),states,schedule,tmp_path)
    rows=result['statistical_input']['observations']
    assert len(rows)==2 and rows[0]['elapsed_ns']==rows[1]['elapsed_ns']
    assert result['statistical_input']['complete_latency_mean_eligible']
    run_balanced_blocks((method,method),states,schedule,tmp_path)
    assert method.calls==2


def test_interrupted_block_keeps_effort_and_replays_whole_original_order(tmp_path):
    from test_baselines import certified_tiny_asset, cpu_oracle
    from sec.methods import prepare_method
    a,h,c=certified_tiny_asset.__wrapped__()
    base=cpu_oracle.__wrapped__((a,h,c))
    class InterruptOnce(type(base)):
        once=True
        def exact_dyadic_rows(self,*args):
            if self.once:self.once=False;raise MemoryError('boundary recovery allocation')
            return super().exact_dyadic_rows(*args)
    method=prepare_method('dense_certified',a,c,InterruptOnce(a))
    states={'0':{'h':h,'provenance':{}}}
    members=[{'method_index':0,'method_id':method.method_id,'state_id':'0','sample_id':3,'rng_seed':5}]
    schedule={'blocks':[members],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    first=run_balanced_blocks((method,),states,schedule,tmp_path)
    assert first['status']=='interrupted'
    second=run_balanced_blocks((method,),states,schedule,tmp_path)
    assert second['status']=='complete'
    evidence=second['statistical_input']
    assert len(evidence['unfinished_work'])==len(evidence['partial_attempts'])==1
    assert not evidence['complete_latency_mean_eligible']
    assert second['continuations'][0]['result']['token_id']==evidence['observations'][0]['token_id']


def test_complete_observation_schema_accepts_boundary_record(lazy_multistream_case):
    from sec.config import validate_record
    method,h,context,_=lazy_multistream_case
    validate_record('observation',measure_sample(method,h,4,5,0x3f800000,context))


def test_continuation_failure_retains_initiating_cause_and_elapsed(tmp_path,monkeypatch):
    from test_baselines import certified_tiny_asset,cpu_oracle
    from sec.methods import prepare_method
    from sec.artifacts import read_verified_json
    import sec.benchmark as benchmark
    a,h,c=certified_tiny_asset.__wrapped__();base=cpu_oracle.__wrapped__((a,h,c))
    class InterruptOnce(type(base)):
        once=True
        def exact_dyadic_rows(self,*args):
            if self.once:self.once=False;raise MemoryError('first allocation')
            return super().exact_dyadic_rows(*args)
    method=prepare_method('dense_certified',a,c,InterruptOnce(a))
    states={'0':{'h':h,'provenance':{}}}
    member={'method_index':0,'method_id':method.method_id,'state_id':'0','sample_id':3,'rng_seed':5}
    schedule={'blocks':[[member]],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    assert run_balanced_blocks((method,),states,schedule,tmp_path)['status']=='interrupted'
    def fail(*args):raise MemoryError('continuation allocation')
    monkeypatch.setattr(benchmark,'resume_sample',fail)
    with pytest.raises(MemoryError,match='continuation allocation'):
        run_balanced_blocks((method,),states,schedule,tmp_path)
    failures=[read_verified_json(path) for path in (tmp_path/'failures').glob('*.json')]
    continued=[row for row in failures if row['message']=='continuation allocation']
    assert len(continued)==1
    assert continued[0]['reason']=='allocator_failure'
    assert continued[0]['evidence']['invocation_elapsed_ns']>=0
    assert read_verified_json(tmp_path/'progress.json')['pending'] is not None


def test_continuation_diagnostic_write_preserves_returned_failure(tmp_path,monkeypatch):
    from test_baselines import certified_tiny_asset,cpu_oracle
    from sec.methods import prepare_method
    from sec.artifacts import read_verified_json
    from sec.failures import UnresolvedSampleFailure
    import sec.benchmark as benchmark
    a,h,c=certified_tiny_asset.__wrapped__();base=cpu_oracle.__wrapped__((a,h,c))
    class Failing(type(base)):
        def exact_dyadic_rows(self,*args):raise MemoryError('original returned cause')
    method=prepare_method('dense_certified',a,c,Failing(a))
    states={'0':{'h':h,'provenance':{}}}
    member={'method_index':0,'method_id':method.method_id,'state_id':'0','sample_id':3,'rng_seed':5}
    schedule={'blocks':[[member]],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    assert run_balanced_blocks((method,),states,schedule,tmp_path)['status']=='interrupted'
    saved=read_verified_json(tmp_path/read_verified_json(tmp_path/'progress.json')['pending']['checkpoint'])
    monkeypatch.setattr(benchmark,'resume_sample',lambda *a:SampleResult(**saved['result']))
    publish=benchmark.publish_json
    def fail_diagnostic(path,value):
        if path.name.startswith('continuation-'):raise OSError('diagnostic disk full')
        return publish(path,value)
    monkeypatch.setattr(benchmark,'publish_json',fail_diagnostic)
    with pytest.raises(UnresolvedSampleFailure,match='original returned cause') as caught:
        run_balanced_blocks((method,),states,schedule,tmp_path)
    assert caught.value.failure['reason']=='allocator_failure'
    assert any('diagnostic disk full' in note for note in caught.value.__notes__)


def test_study_resume_preserves_producer_across_documentation_commit_and_rejects_byte_changes(tmp_path,monkeypatch):
    import json
    import sec.benchmark_study as study
    import sec.collect_states as collection
    from sec.resume import file_binding
    source=tmp_path/'source.py';source.write_text('original source')
    states=tmp_path/'states.json';states.write_text(json.dumps({'identity':{'selected_document_ids':['doc']}}))
    config={'pilot':{'measurement':{'partition':'development_only','state_manifest':str(states),'documents':1,'seed':7,'session_id':'test'}}}
    monkeypatch.setattr(study,'used_inputs',lambda settings,config_path=None:{'source':file_binding(source)})
    monkeypatch.setattr(collection,'clean_source_commit',lambda:'a'*40)
    identity,manifest=study.study_manifest(config,tmp_path/'run','test')
    original=manifest.read_bytes()
    monkeypatch.setattr(collection,'clean_source_commit',lambda:'b'*40)
    resumed,_=study.study_manifest(config,tmp_path/'run','test',manifest)
    assert resumed['source_commit']=='a'*40
    assert resumed==identity and manifest.read_bytes()==original
    source.write_text('changed executable')
    with pytest.raises(ValueError,match='binding changed'):
        study.study_manifest(config,tmp_path/'run','test',manifest)


def test_study_used_inputs_bind_schema_and_configuration_bytes(tmp_path,monkeypatch):
    import sec.benchmark_study as study
    from sec.resume import validate_resume
    monkeypatch.chdir(tmp_path)
    (tmp_path/'sec').mkdir();(tmp_path/'sec/method.py').write_text('sample source')
    (tmp_path/'schemas').mkdir();schema=tmp_path/'schemas/observation.schema.json';schema.write_text('{}')
    (tmp_path/'requirements.lock').write_text('installed lock')
    config=tmp_path/'pilot.yaml';config.write_text('configuration')
    manifest=tmp_path/'asset.json';manifest.write_text('{}')
    settings={name:str(manifest) for name in ('state_manifest','table_manifest','uniform_table_manifest')}
    monkeypatch.setattr(study,'dependency_bindings',lambda names:{})
    initial=study.used_inputs(settings,config)
    assert initial['configuration']['path']==str(config)
    schema.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='binding changed'):
        validate_resume({'used_inputs':initial},{'used_inputs':study.used_inputs(settings,config)})
    schema.write_text('{}');config.write_text('changed configuration bytes')
    with pytest.raises(ValueError,match='binding changed'):
        validate_resume({'used_inputs':initial},{'used_inputs':study.used_inputs(settings,config)})


@pytest.fixture
def benchmark_orchestration(tmp_path,monkeypatch):
    """Real benchmark journals; only model/device/static environment boundaries stubbed."""
    import json,sys,types
    from types import SimpleNamespace
    import sec.benchmark_study as study
    import sec.collect_states as collection
    import sec.methods as factory
    from sec.resume import file_binding
    from sec.failures import describe_failure
    bound=tmp_path/'executable.py';bound.write_text('original used bytes')
    payload=tmp_path/'model.payload';payload.write_bytes(b'original model payload')
    states_file=tmp_path/'states.json';states_file.write_text(json.dumps({'identity':{'selected_document_ids':['doc']}}))
    admission=tmp_path/'admission.json';admission.write_text(json.dumps({'qualification_id':'test-admission'}))
    config={'pilot':{'measurement':{'partition':'development_only','state_manifest':str(states_file),'documents':1,'repeats':1,'seed':7,'session_id':'original-session','table_manifest':str(admission),'rows_per_group':4}}}
    control={'prepared':[],'samples':[],'resources':[],'fail_model':None,'fail_phase':None,'failed':False,'head':'a'*40}
    monkeypatch.setattr(collection,'clean_source_commit',lambda:control['head'])
    monkeypatch.setattr(study,'used_inputs',lambda *a,**k:{'source':file_binding(bound)})
    monkeypatch.setattr(study,'ensure_admission',lambda out:admission)
    monkeypatch.setattr(study,'HostNative',lambda method:method)
    mx=types.ModuleType('mlx.core');mx.clear_cache=lambda:None
    mlx=types.ModuleType('mlx');mlx.core=mx
    monkeypatch.setitem(sys.modules,'mlx',mlx);monkeypatch.setitem(sys.modules,'mlx.core',mx)
    class Runtime:
        method_binding_id='owned-test-head'
        def close(self):pass
    def prepare(model,*args,**kwargs):
        control['prepared'].append(model)
        path=tmp_path/f'{model}.json';path.write_text('{}')
        asset=SimpleNamespace(model=model,manifest_path=path,certificate_id='test-certificate')
        oracle=SimpleNamespace(runtime=Runtime())
        states={'0':{'h':np.zeros(2,np.float32),'provenance':{'document_id':'doc','position':3,'source_split':'validation'}}}
        return asset,oracle,states,{'setup_ns':len(control['prepared']),'state_provenance':{'invocation':len(control['prepared'])}}
    monkeypatch.setattr(study,'prepare_model',prepare)
    # Added by the fix; using a real payload binding makes shortcut integrity observable.
    monkeypatch.setattr(study,'benchmark_payloads',lambda *a,**k:{'model':{**file_binding(payload),'bytes':payload.stat().st_size}},raising=False)
    def resource(asset,*args,**kwargs):
        marker=f'{asset.model}-snapshot-{len(control["resources"])}';control['resources'].append(marker)
        return {'power':marker,'pid':len(control['resources'])}
    monkeypatch.setattr(study,'resources',resource)
    class Method:
        guarantee='certified_real_head';config={}
        def __init__(self,name,asset,oracle):
            self.method_id='D0' if name=='native_dense' else name
            self.guarantee='empirical_only' if name=='native_dense' else 'certified_real_head'
            self.asset=asset;self.runtime=oracle.runtime;self.calls=0
        def sample(self,h,sample_id,rng_seed,bits):
            self.calls+=1;control['samples'].append((self.asset.model,self.method_id,self.calls))
            wanted=1 if control['fail_phase']=='warmup' else 2
            if self.method_id=='D0' and self.asset.model==control['fail_model'] and self.calls==wanted and not control['failed']:
                control['failed']=True
                error=MemoryError('orchestration allocation failure')
                return SampleResult(None,'unresolved',self.guarantee,None,
                    {'failure':describe_failure(error),'elapsed_seconds':0.},
                    {'phase':'not_entered','identity':{'sample_id':sample_id,'rng_seed':rng_seed,'temperature_f32_bits':bits}})
            return SampleResult(3,'native_finite' if self.method_id=='D0' else 'certified',self.guarantee,None if self.method_id=='D0' else 'test-certificate',{},None)
        def synchronize(self):pass
    monkeypatch.setattr(factory,'prepare_method',lambda name,asset,config,oracle:Method(name,asset,oracle))
    return SimpleNamespace(study=study,config=config,out=tmp_path/'run',control=control,bound=bound,payload=payload)


@pytest.mark.parametrize('phase',['warmup','measured'])
def test_bench_interruption_persists_cause_effort_and_stops_before_next_model(benchmark_orchestration,phase):
    from sec.artifacts import read_verified_json
    case=benchmark_orchestration;case.control.update(fail_model='smol',fail_phase=phase)
    result=case.study.bench(case.config,case.out)
    assert result['status']=='interrupted'
    assert case.control['prepared']==['smol']
    saved=read_verified_json(case.out/'report.json')
    assert saved==result and saved['models']['smol']['status']=='interrupted'
    assert saved['models']['smol']['mean_elapsed_ns'] is None
    interrupted=saved['interruption']
    assert interrupted['phase']==phase
    assert interrupted['failure_records'][0]['reason']=='allocator_failure'
    assert interrupted['phase_result']['statistical_input']['unfinished_work'][0]['elapsed_ns']>=0
    assert interrupted['resume_manifest']==str(case.out/'resume-manifest.json')
    assert interrupted['pending']['checkpoint'].startswith('sample-')


def test_bench_cli_returns_130_for_measured_interruption(benchmark_orchestration,monkeypatch,capsys):
    import sys
    import sec.__main__ as cli
    case=benchmark_orchestration;case.control.update(fail_model='smol',fail_phase='measured')
    monkeypatch.setattr(cli,'load_config',lambda path:case.config)
    monkeypatch.setattr(sys,'argv',['sec','bench','--config','unused.yaml','--split','development','--out',str(case.out)])
    with pytest.raises(SystemExit) as exited:cli.main()
    assert exited.value.code==130
    assert '"status": "interrupted"' in capsys.readouterr().out
    assert case.control['prepared']==['smol']


def test_completed_bench_resume_preserves_all_historical_bytes_without_preparation(benchmark_orchestration):
    case=benchmark_orchestration
    original=case.study.bench(case.config,case.out)
    before={str(p):p.read_bytes() for p in case.out.rglob('*') if p.is_file()}
    counts={name:list(case.control[name]) for name in ('prepared','samples','resources')}
    case.control['head']='b'*40
    resumed=case.study.bench(case.config,case.out,resume_manifest=case.out/'resume-manifest.json')
    assert resumed==original
    assert {str(p):p.read_bytes() for p in case.out.rglob('*') if p.is_file()}==before
    assert all(case.control[name]==values for name,values in counts.items())


def test_partial_bench_resume_keeps_completed_model_metadata(benchmark_orchestration):
    from sec.artifacts import read_verified_json
    case=benchmark_orchestration;case.control.update(fail_model='qwen',fail_phase='measured')
    first=case.study.bench(case.config,case.out)
    original_smol=first['models']['smol']
    result=case.study.bench(case.config,case.out,resume_manifest=case.out/'resume-manifest.json')
    assert result['status']=='complete' and result['models']['smol']==original_smol
    assert case.control['prepared']==['smol','qwen','qwen']
    assert result['models']['qwen']['mean_elapsed_ns'] is None  # prior unfinished effort remains visible
    previous=result['models']['qwen']['previous_record']
    prior=read_verified_json(previous['path'])
    assert prior==first['models']['qwen'] and prior['status']=='interrupted'
    assert result['models']['qwen']['invocation']['invocation_id']!=prior['invocation']['invocation_id']


@pytest.mark.parametrize('mutation',['used_file','payload','missing_commit','corrupt_commit'])
def test_completed_bench_rejects_changed_inputs_or_broken_child_before_preparing(benchmark_orchestration,mutation):
    case=benchmark_orchestration;case.study.bench(case.config,case.out)
    if mutation=='used_file':case.bound.write_text('changed executable bytes')
    elif mutation=='payload':case.payload.write_bytes(b'changed model payload')
    else:
        commit=next((case.out/'smol/measured').glob('blocks/*/commit.json'))
        if mutation=='missing_commit':commit.unlink()
        else:commit.write_text('corrupt committed record')
    counts=list(case.control['prepared'])
    with pytest.raises((ValueError,OSError)):
        case.study.bench(case.config,case.out,resume_manifest=case.out/'resume-manifest.json')
    assert case.control['prepared']==counts


def test_benchmark_payload_bindings_validate_native_sketch_state_and_table_bytes(tmp_path,monkeypatch):
    import json,hashlib
    from types import SimpleNamespace
    from sec.benchmark_reports import benchmark_payloads,verify_payloads
    monkeypatch.chdir(tmp_path)
    def metadata(path,data):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        return {'sha256':hashlib.sha256(data).hexdigest(),'bytes':len(data)}
    def document(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    modeldir=tmp_path/'original';weight=modeldir/'weights.bin';vocabulary=modeldir/'tokenizer.json'
    files={'weights.bin':metadata(weight,b'original weights'),'tokenizer.json':metadata(vocabulary,b'vocabulary')}
    native=tmp_path/'manifests/smol.json';document(native,{'directory':str(modeldir),'files':files})
    tile=tmp_path/'sketch/tile.npz';tile_info=metadata(tile,b'packed bytes')
    sketch=tmp_path/'sketch/manifest.json';document(sketch,{'model_manifest':str(native),'tiles':[{'path':tile.name,**tile_info}]})
    state=tmp_path/'states/doc.npz';state_info=metadata(state,b'state bytes')
    collection=tmp_path/'states/collection.json';document(collection,{'models':{'smol':{'documents':{'doc':{'path':str(state),'shard':state_info}}}}})
    table_payload=tmp_path/'table/endpoints.bin';table_info=metadata(table_payload,b'noise table')
    table=tmp_path/'table/manifest.json';document(table,{'payload_file':table_payload.name,'payload_sha256':table_info['sha256'],'payload_bytes':table_info['bytes']})
    document(tmp_path/'configs/pinned_sources.json',{'pinned':'inventory'})
    settings={'asset_manifest_root':str(native.parent),'state_manifest':str(collection),'table_manifest':str(table)}
    bindings=benchmark_payloads('smol',settings,{'documents':['doc']},SimpleNamespace(manifest_path=sketch))
    verify_payloads(bindings)
    paths={v['path'] for v in bindings.values()}
    assert {str(p.resolve()) for p in (weight,vocabulary,tile,state,table_payload)}<=paths
    tile.write_bytes(b'corrupt bytes')
    with pytest.raises(ValueError,match='payload'):verify_payloads(bindings)
