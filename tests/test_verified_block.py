"""Real-byte integrity and lifetime of the private balanced-block fast path."""
import hashlib
import json
import os
import signal
import numpy as np
import pytest
from sec.artifacts import read_verified_json
from sec.benchmark import run_balanced_blocks
from sec.methods import prepare_method
from sec.oracles import CpuHeadOracle
from sec.pilot_measurement import ConstantDispatch
from sec.resume import file_binding, statistical_input
from test_baselines import certified_tiny_asset
from test_dense_fused import admitted_runtime_config


@pytest.fixture
def frozen_case(certified_tiny_asset,tmp_path):
    asset,h,config=certified_tiny_asset
    oracle=CpuHeadOracle(asset)
    a=prepare_method('dense_certified',asset,config,oracle)
    b=prepare_method('dense_fused',asset,config,oracle)
    methods=(a,b,ConstantDispatch(a),ConstantDispatch(b),a,b)
    source=tmp_path/'bound.bin';source.write_bytes(b'original')
    members=[{'method_index':i,'method_id':m.method_id,'state_id':'s',
        'sample_id':7,'rng_seed':8,'repeat':0,'session_id':'test'} for i,m in enumerate(methods)]
    schedule={'blocks':[members],'used_inputs':{'source':file_binding(source)},
        'temperature_f32_bits':0x3f800000,'restart_command':'original --resume'}
    return methods,{'s':{'h':h,'provenance':{'producer':'fixture'}}},schedule,tmp_path/'run',source


@pytest.mark.parametrize('verified', [False,True])
def test_explicit_sigint_commits_whole_block_and_resumes_without_duplicate_draws(frozen_case,monkeypatch,verified):
    import copy
    import sec.benchmark as benchmark
    from sec.contracts import SampleResult
    methods,states,schedule,out,_=frozen_case
    sent=False
    if not verified:
        class Fast:
            guarantee='certified_real_head';binding_id='synthetic-fast-certified';config={}
            def __init__(self,name):self.method_id=name
            def sample(self,h,sample_id,seed,bits):
                nonlocal sent
                if not sent:
                    sent=True;os.kill(os.getpid(),signal.SIGINT)
                # This path intentionally never calls safe_point.
                return SampleResult(sample_id,'certified',self.guarantee,'synthetic-fast-certificate',{},None)
            def synchronize(self):pass
        methods=(Fast('fast-a'),Fast('fast-b'))
        schedule['blocks']=[[{'method_index':i,'method_id':m.method_id,'state_id':'s',
            'sample_id':7,'rng_seed':8,'repeat':0,'session_id':'test'} for i,m in enumerate(methods)]]
    schedule=copy.deepcopy(schedule)
    schedule['blocks'].append([{**member,'sample_id':8} for member in schedule['blocks'][0]])
    calls=[];measure=benchmark.measure_sample
    def observed(method,h,sample_id,*args):
        nonlocal sent
        row=measure(method,h,sample_id,*args);calls.append((method.method_id,sample_id))
        # For the admitted real CPU method path, signal after its final returned
        # row and before publication, without altering any sampler/math method.
        if verified and not sent and len(calls)==len(methods):
            sent=True;os.kill(os.getpid(),signal.SIGINT)
        return row
    monkeypatch.setattr(benchmark,'measure_sample',observed)
    handler=signal.getsignal(signal.SIGINT)
    result=run_balanced_blocks(methods,states,schedule,out)
    assert result['status']=='interrupted','explicit SIGINT was ignored at committed boundary'
    assert len(calls)==len(methods) and all(sample==7 for _,sample in calls)
    assert len(list(out.glob('blocks/*/commit.json')))==1
    assert read_verified_json(out/'progress.json')['pending'] is None
    assert len(result['statistical_input']['observations'])==len(methods)
    assert not list(out.glob('failures/*.json'))
    assert signal.getsignal(signal.SIGINT)==handler

    # A request arriving while reconciling the existing commit must also stop
    # before any later block; it must not duplicate that committed draw.
    committed=benchmark.committed_block;requested=False
    def request_after_verified_commit(*args):
        nonlocal requested
        rows=committed(*args)
        if rows is not None and not requested:
            requested=True;os.kill(os.getpid(),signal.SIGINT)
        return rows
    monkeypatch.setattr(benchmark,'committed_block',request_after_verified_commit)
    assert run_balanced_blocks(methods,states,schedule,out)['status']=='interrupted'
    assert len(calls)==len(methods) and read_verified_json(out/'progress.json')['pending'] is None
    assert signal.getsignal(signal.SIGINT)==handler
    monkeypatch.setattr(benchmark,'committed_block',committed)
    resumed=run_balanced_blocks(methods,states,schedule,out)
    assert resumed['status']=='complete'
    assert calls==[(m.method_id,sample) for sample in (7,8) for m in methods]
    assert len(list(out.glob('blocks/*/commit.json')))==2
    assert read_verified_json(out/'progress.json')['pending'] is None
    assert not list(out.glob('failures/*.json'))
    assert signal.getsignal(signal.SIGINT)==handler


def test_balanced_frozen_block_checks_real_bytes_at_entry_and_publication(frozen_case,monkeypatch):
    # Losing the bounded check count recreates the diagnosed dependency walk defect;
    # the spy calls the real verifier, and the resulting journal must commit.
    import sec.resume as recovery
    import sec.benchmark as benchmark
    methods,states,schedule,out,_=frozen_case;calls=[];verify=recovery.verify_used_inputs
    def real_check(manifest):
        calls.append(manifest);return verify(manifest)
    monkeypatch.setattr(recovery,'verify_used_inputs',real_check)
    monkeypatch.setattr(benchmark,'verify_used_inputs',real_check)
    result=run_balanced_blocks(methods,states,schedule,out)
    assert len(result['statistical_input']['observations'])==6
    assert result['statistical_input']['complete_latency_mean_eligible']
    assert len(calls)==3  # invocation admission, block entry, block publication


def test_caller_hidden_mutation_cannot_change_an_admitted_block(frozen_case,monkeypatch):
    import sec.benchmark as benchmark
    methods,states,schedule,out,_=frozen_case;original=states['s']['h'];expected=original.copy();seen=[]
    measure=benchmark.measure_sample
    def observed(method,h,*args):
        seen.append((h.copy(),np.shares_memory(h,original),h.flags.writeable,h.dtype,h.strides))
        row=measure(method,h,*args)
        original[0]=99
        return row
    monkeypatch.setattr(benchmark,'measure_sample',observed)
    run_balanced_blocks(methods,states,schedule,out)
    assert len(seen)==6
    for values,aliases,writable,dtype,strides in seen:
        np.testing.assert_array_equal(values,expected)
        assert not aliases and not writable and dtype==original.dtype and strides==original.strides


@pytest.mark.parametrize('kind',['source','config','schema','layout','certificate','dependency'])
def test_real_mutation_before_publication_retains_all_work(frozen_case,monkeypatch,kind):
    import sec.benchmark as benchmark
    methods,states,schedule,out,path=frozen_case
    schedule['used_inputs']={kind:file_binding(path)}
    stat=path.stat();measure=benchmark.measure_sample;count=0
    def mutate_last(*args):
        nonlocal count
        row=measure(*args);count+=1
        if count==6:
            path.write_bytes(b'mutated!');os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        return row
    monkeypatch.setattr(benchmark,'measure_sample',mutate_last)
    with pytest.raises(ValueError):run_balanced_blocks(methods,states,schedule,out)
    assert not list(out.glob('blocks/*/commit.json'))
    retained=statistical_input(out)
    assert len(retained['partial_attempts'][0]['retained_observations'])==6
    assert not retained['complete_latency_mean_eligible']


def test_changed_method_configuration_cannot_publish_old_identity(frozen_case,monkeypatch):
    import sec.benchmark as benchmark
    methods,states,schedule,out,_=frozen_case;measure=benchmark.measure_sample;count=0
    def mutate_last(*args):
        nonlocal count
        row=measure(*args);count+=1
        if count==6:methods[0].config['tile_rows']=123
        return row
    monkeypatch.setattr(benchmark,'measure_sample',mutate_last)
    with pytest.raises(ValueError):run_balanced_blocks(methods,states,schedule,out)
    assert not list(out.glob('blocks/*/commit.json'))
    assert not statistical_input(out)['complete_latency_mean_eligible']


def test_hidden_payload_corruption_before_commit_is_rejected(frozen_case,monkeypatch):
    import sec.benchmark as benchmark
    methods,states,schedule,out,_=frozen_case;measure=benchmark.measure_sample;count=0
    def mutate_last(*args):
        nonlocal count
        row=measure(*args);count+=1
        if count==6:
            p=next(out.glob('hidden-*.npy'));payload=p.read_bytes();p.write_bytes(payload[:-1]+bytes([payload[-1]^1]))
        return row
    monkeypatch.setattr(benchmark,'measure_sample',mutate_last)
    with pytest.raises(ValueError,match='hidden'):run_balanced_blocks(methods,states,schedule,out)
    assert not list(out.glob('blocks/*/commit.json'))
    assert len(statistical_input(out)['partial_attempts'][0]['retained_observations'])==6


def test_cached_identity_preserves_exact_canonical_portable_bytes(frozen_case):
    methods,states,schedule,out,_=frozen_case
    run_balanced_blocks(methods,states,schedule,out)
    for path in list(out.glob('sample-*.json'))+list(out.glob('blocks/*/schedule.json')):
        raw=path.read_bytes();envelope=json.loads(raw)
        assert raw==json.dumps(envelope,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        payload=json.dumps(envelope['payload'],sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()
        assert envelope['sha256']==hashlib.sha256(payload).hexdigest()


def test_unknown_method_and_noncontiguous_hidden_stay_on_legacy_path(frozen_case,monkeypatch):
    import sec.benchmark as benchmark
    methods,states,schedule,out,_=frozen_case
    # A custom subclass may read arbitrary external state: inheritance is no proof.
    class Custom(type(methods[0])):pass
    methods=tuple(Custom(m.method_id,m.asset,m.config,m.oracle) if type(m) is not ConstantDispatch else m for m in methods)
    original=np.array([1,0,0,0],np.float32)[::2];states['s']['h']=original;seen=[];measure=benchmark.measure_sample
    def observed(method,h,*args):seen.append(h is original);return measure(method,h,*args)
    monkeypatch.setattr(benchmark,'measure_sample',observed)
    run_balanced_blocks(methods,states,schedule,out)
    assert all(seen)


@pytest.mark.parametrize('index',[0,2])
def test_conditioning_hook_uses_legacy_input_boundary(frozen_case,monkeypatch,index):
    import sec.benchmark as benchmark
    methods,states,schedule,out,_=frozen_case;original=states['s']['h'];seen=[]
    methods[index].condition_input=lambda:None
    measure=benchmark.measure_sample
    def observed(method,h,*args):seen.append(h is original);return measure(method,h,*args)
    monkeypatch.setattr(benchmark,'measure_sample',observed)
    run_balanced_blocks(methods,states,schedule,out)
    assert all(seen)


def test_context_wrong_draw_and_closed_lifetime_reject(frozen_case):
    from sec.verified_block import _VerifiedBlock
    from sec.resume import hidden_reference,method_binding,initial_sample_result
    methods,states,schedule,out,_=frozen_case
    hidden={k:hidden_reference(v['h'],out,v['provenance']) for k,v in states.items()}
    manifest={'schedule':schedule['blocks'][0],'timing_policy':'complete-serial-monotonic-ns-v1',
        'run_manifest_sha256':'1'*64,'used_inputs':schedule['used_inputs']}
    context=_VerifiedBlock.create(methods,states,manifest,[method_binding(m) for m in methods],hidden,
        schedule['restart_command'],schedule['temperature_f32_bits'],out)
    assert context is not None
    context.begin();_,order=context.begin_attempt();member=order[0]
    identity={'sample_id':7,'rng_seed':8,'temperature_f32_bits':0x3f800000}
    result=initial_sample_result(methods[0],identity)
    with pytest.raises(ValueError,match='draw/order'):context.checkpoint(1,member,result)
    with pytest.raises(ValueError,match='draw/order'):context.checkpoint(0,{**member,'sample_id':9},result)
    with pytest.raises(ValueError):context.hidden('s').flags.writeable=True
    context.close()
    with pytest.raises(ValueError,match='closed'):context.checkpoint(0,member,result)
    with pytest.raises(ValueError,match='closed'):context.begin()


def test_installed_same_version_same_stat_bytes_rechecked_before_commit(frozen_case,monkeypatch):
    import importlib.metadata
    import sec.benchmark as benchmark
    from sec.resume import distribution_binding
    methods,states,schedule,out,path=frozen_case
    class Distribution:
        files=['module.py'];version='1.0'
        def locate_file(self,entry):return path
    monkeypatch.setattr(importlib.metadata,'distribution',lambda name:Distribution())
    schedule['used_inputs']={'dependency:fixture':distribution_binding('fixture')}
    stat=path.stat();measure=benchmark.measure_sample;count=0
    def mutate(*args):
        nonlocal count
        row=measure(*args);count+=1
        if count==1:
            path.write_bytes(b'mutated!');os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))
        return row
    monkeypatch.setattr(benchmark,'measure_sample',mutate)
    with pytest.raises(ValueError):run_balanced_blocks(methods,states,schedule,out)
    assert count==6
    assert not list(out.glob('blocks/*/commit.json'))
    retained=statistical_input(out)
    assert len(retained['partial_attempts'][0]['retained_observations'])==6
    assert not retained['complete_latency_mean_eligible']


def test_fresh_process_public_resume_rechecks_real_bytes(frozen_case):
    import subprocess,sys
    from sec.resume import resume_sample,save_sample_checkpoint,initial_sample_result,hidden_reference,method_binding
    methods,states,schedule,out,path=frozen_case
    identity={'sample_id':7,'rng_seed':8,'temperature_f32_bits':0x3f800000}
    result=initial_sample_result(methods[0],identity)
    manifest={'identity':identity,'method_binding':method_binding(methods[0]),
        'hidden_state':hidden_reference(states['s']['h'],out,{}),'restart_command':'original',
        'used_inputs':schedule['used_inputs']}
    checkpoint=save_sample_checkpoint(result,manifest,out)
    stat=path.stat();path.write_bytes(b'mutated!');os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns))
    with pytest.raises(ValueError,match='used input bytes'):save_sample_checkpoint(result,manifest,out)
    with pytest.raises(ValueError,match='used input bytes'):resume_sample(checkpoint,methods[0])
    command=[sys.executable,'-c','from sec.resume import resume_sample; from pathlib import Path; import sys; resume_sample(Path(sys.argv[1]),None)',str(checkpoint)]
    process=subprocess.run(command,capture_output=True,text=True)
    assert process.returncode!=0 and 'used input bytes changed' in process.stderr


def test_actual_six_native_methods_and_wrappers_use_verified_block(certified_tiny_asset,admitted_runtime_config,tmp_path,monkeypatch):
    import sec.resume as recovery
    import sec.benchmark as benchmark
    from test_selective_gumbel import FixtureOracle
    asset,h,_=certified_tiny_asset
    proof=FixtureOracle(asset);proof.prepare_sketch()
    oracle=CpuHeadOracle(asset)
    oracle.seal_prepared_sketch(proof._packed_asset,proof._packed_target_fingerprint)
    methods=[prepare_method(name,asset,admitted_runtime_config,oracle)
        for name in ('selective_gumbel','dense_certified','dense_fused')]
    methods += [ConstantDispatch(m) for m in methods[:]]
    runtimes={id(m.runtime):m.runtime for m in methods}
    calls=[];verify=recovery.verify_used_inputs
    def real_check(manifest):calls.append(1);return verify(manifest)
    monkeypatch.setattr(recovery,'verify_used_inputs',real_check)
    monkeypatch.setattr(benchmark,'verify_used_inputs',real_check)
    members=[{'method_index':i,'method_id':m.method_id,'state_id':'s','sample_id':7,
        'rng_seed':8,'repeat':0,'session_id':'test'} for i,m in enumerate(methods)]
    schedule={'blocks':[members],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'original'}
    try:result=run_balanced_blocks(methods,{'s':{'h':h,'provenance':{}}},schedule,tmp_path/'run')
    finally:
        for runtime in runtimes.values():runtime.close()
    rows=result['statistical_input']['observations']
    assert len(rows)==6 and {r['status'] for r in rows}=={'certified'}
    assert len({r['token_id'] for r in rows})==1
    assert len(calls)==3


def test_verified_context_cannot_be_serialized_for_reuse(frozen_case):
    import pickle
    from sec.verified_block import _VerifiedBlock
    from sec.resume import hidden_reference,method_binding
    methods,states,schedule,out,_=frozen_case
    hidden={k:hidden_reference(v['h'],out,v['provenance']) for k,v in states.items()}
    manifest={'schedule':schedule['blocks'][0],'timing_policy':'complete-serial-monotonic-ns-v1',
        'run_manifest_sha256':'1'*64,'used_inputs':schedule['used_inputs']}
    context=_VerifiedBlock.create(methods,states,manifest,[method_binding(m) for m in methods],hidden,
        schedule['restart_command'],schedule['temperature_f32_bits'],out)
    try:
        with pytest.raises(TypeError,match='serializ'):pickle.dumps(context)
    finally:context.close()


def test_each_block_gets_fresh_byte_verification_and_completed_resume_no_sampling(frozen_case,monkeypatch):
    import sec.benchmark as benchmark
    import sec.resume as recovery
    methods,states,schedule,out,_=frozen_case
    schedule['blocks'].append([{**member,'repeat':1} for member in schedule['blocks'][0]])
    calls=[];verify=recovery.verify_used_inputs;measure=benchmark.measure_sample;draws=[]
    def real_check(manifest):calls.append(1);return verify(manifest)
    def actual_draw(*args):draws.append(1);return measure(*args)
    monkeypatch.setattr(recovery,'verify_used_inputs',real_check)
    monkeypatch.setattr(benchmark,'verify_used_inputs',real_check)
    monkeypatch.setattr(benchmark,'measure_sample',actual_draw)
    result=run_balanced_blocks(methods,states,schedule,out)
    assert len(calls)==5 and len(draws)==12
    before={str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    run_balanced_blocks(methods,states,schedule,out)
    after={str(p.relative_to(out)):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    assert len(draws)==12 and before==after
    assert result['statistical_input']['complete_latency_mean_eligible']
