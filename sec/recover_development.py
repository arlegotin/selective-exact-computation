"""Development-only real-state recovery exercise using the shared journal.

The original resume manifest never changes. A separate progress pointer names
immutable checkpoint generations. Interrupted sample continuation is diagnostic;
the balanced block always replays its whole original frozen order.
"""
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shlex
import sys
import uuid
from time import perf_counter
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.resume import (begin_block, begin_block_attempt, commit_block, record_observation,
    hidden_reference, method_binding, save_sample_checkpoint, resume_sample,
    initial_sample_result, record_failure, statistical_input, file_binding,
    verify_used_inputs, validate_resume, committed_block, dependency_bindings)
from sec.failures import describe_failure, result_failure, secondary_write
from sec.recovery_control import cooperative_interrupts


def prepare_development(settings):
    from sec.certificates import load_sketch
    from sec.diagnose_bounds import development_states
    from sec.oracles import CpuHeadOracle
    from sec.methods import prepare_method
    asset_path=Path(settings['asset_manifest'])
    collection_path=Path(settings['state_manifest'])
    asset=load_sketch(asset_path)
    collection=json.loads(collection_path.read_text())
    documents=sorted(collection['identity']['selected_document_ids'])[:1]
    target={'model_revision':asset.model_revision,'weight_sha256':asset.weight_sha256,
            'vocabulary_sha256':asset.vocabulary_sha256,'d':asset.d}
    states,provenance=development_states(collection_path,target,{'documents':documents})
    index=settings.get('state_index',0)
    if type(index) is not int or not 0<=index<len(states): raise ValueError('invalid development state index')
    provenance={**provenance,'selected_reference':provenance['references'][index]}
    oracle=CpuHeadOracle(asset,prepare_sketch=True)
    config=settings.get('method_config',{'backend':'cpu_reference'})
    methods={name:prepare_method(name,asset,config,oracle) for name in settings['methods']}
    used={'asset_manifest':file_binding(asset_path),'state_collection':file_binding(collection_path)}
    # Asset loaders verify original/sketch bytes; the prepared binding includes
    # actual owned target. File bindings additionally reject changed payloads.
    asset_manifest=json.loads(asset_path.read_text())
    used['asset_metadata']={'sha256':canonical_sha256(asset_manifest)}
    root=Path(__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        used['source:'+str(path.relative_to(root))]=file_binding(path)
    used['dependency_lock']=file_binding(root.parent/'requirements.lock')
    used['python_executable']=file_binding(Path(sys.executable))
    used.update(dependency_bindings(('numpy','gmpy2','safetensors','mlx','mlx-lm','jsonschema','pyyaml','packaging')))
    return methods,states[index],provenance,used


def _index(out,manifest_path,status,restart):
    # Experiment completion is not project delivery or protocol freeze.
    value={'schema_version':1,'project_status':'in_progress','stages':{
        'recovery_development':{'status':'complete' if status=='complete' else 'running',
            'run_manifest_paths':[str(manifest_path)],'protocol_sha256':None,
            'reason':None if status=='complete' else status,'restart_command':None if status=='complete' else restart}},
        'open_requirements':[] if status=='complete' else [{'id':'R24-recovery-development',
            'reason':status,'restart_command':restart}], 'run_manifests':[str(manifest_path)],'protocols':[]}
    publish_json(out/'run-index.json',value)


def recover_development(config_path: Path, resume_manifest: Path):
    config_path=Path(config_path).resolve(); resume_manifest=Path(resume_manifest).resolve()
    settings=json.loads(config_path.read_text())
    if settings.get('partition')!='development_only': raise ValueError('protected outcomes sealed')
    if not settings.get('methods') or len(set(settings['methods']))!=len(settings['methods']):
        raise ValueError('distinct development methods required')
    out=resume_manifest.parent; out.mkdir(parents=True,exist_ok=True)
    restart=shlex.join([sys.executable,'-m','sec','recover-development','--config',str(config_path),
                       '--resume-manifest',str(resume_manifest)])
    original=None
    if resume_manifest.exists():
        original=read_verified_json(resume_manifest)
        verify_used_inputs(original)
        validate_resume(original['settings'],settings)
    setup_started=perf_counter()
    methods,h,provenance,used=prepare_development(settings)
    used['config']=file_binding(config_path)
    bindings={name:method_binding(method) for name,method in methods.items()}
    hidden=hidden_reference(h,out,provenance)
    if original is None:
        # Outcome-independent order, fixed before any measured member call.
        order=sorted(methods,key=lambda name:canonical_sha256([settings['order_seed'],name]))
        schedule=[{'method_id':name,'sample_id':settings['sample_id'],'rng_seed':settings['rng_seed'],
            'temperature_f32_bits':settings['temperature_f32_bits'],'state_sha256':hidden['sha256']} for name in order]
        original={'format':'sec-development-recovery-v1','settings':settings,'used_inputs':used,
            'method_bindings':bindings,'hidden_state':hidden,'producer_provenance':provenance,
            'restart_command':restart,'schedule':schedule,'run_id':canonical_sha256([settings,used]),
            'order_seed':settings['order_seed'],'timing_policy':'host scalar status after all streams; preparation and journal I/O outside active sample',
            'protected_outcomes':'sealed','parent_run_id':settings.get('parent_run_id')}
        publish_json(resume_manifest,original)
    else:
        validate_resume(original['used_inputs'],used)
        validate_resume(original['method_bindings'],bindings)
        validate_resume(original['hidden_state'],hidden)
    setup_seconds=perf_counter()-setup_started
    publish_json(out/'invocations'/f'{uuid.uuid4().hex}.json',
        {'setup_seconds':setup_seconds,'scope':'asset/state verification and preparation, binding and manifest I/O; outside measured sample'})
    block=begin_block(original,out)
    progress_path=out/'progress.json'
    progress=read_verified_json(progress_path) if progress_path.exists() else {'status':'running','pending':None,'continuations':[]}
    committed=committed_block(block,out)
    if committed is not None:
        return _finish_committed(out,resume_manifest,block,progress,committed,setup_seconds,restart)
    if progress['status']=='complete':
        raise ValueError('complete progress without verified block commit')
    _index(out,resume_manifest,'running',restart)
    print(json.dumps({'event':'prepared','pid':os.getpid(),'resume_manifest':str(resume_manifest),
        'block_id':block,'original_schedule':original['schedule']}),flush=True)

    def sample_manifest(member):
        name=member['method_id']
        return {'identity':{k:member[k] for k in ('method_id','sample_id','rng_seed','temperature_f32_bits')},
            'method_binding':bindings[name],'hidden_state':hidden,'used_inputs':used,
            'restart_command':restart,'producer_provenance':provenance,'block_id':block}

    def invoke(member, checkpoint=None):
        method=methods[member['method_id']]
        # Published before entering the method; if killed the suffix is unknown.
        checkpoint_started=perf_counter()
        if checkpoint is None:
            checkpoint=save_sample_checkpoint(initial_sample_result(method,sample_manifest(member)['identity']),sample_manifest(member),out)
        progress['pending']={'member':member,'checkpoint':checkpoint.name,'entered':True,
                             'unknown_unacknowledged_suffix':True}
        publish_json(progress_path,progress)
        print(json.dumps({'event':'sample_entered','pid':os.getpid(),'identity':member,
            'checkpoint':str(checkpoint),'continuation':read_verified_json(checkpoint)['result']['resume_state']['phase'] if 'phase' in read_verified_json(checkpoint)['result']['resume_state'] else 'mass_control'}),flush=True)
        checkpoint_io_seconds=perf_counter()-checkpoint_started
        started=perf_counter()
        try:
            if read_verified_json(checkpoint)['result']['resume_state'].get('phase')=='not_entered':
                result=method.sample(h,member['sample_id'],member['rng_seed'],member['temperature_f32_bits'])
            else:
                result=resume_sample(checkpoint,method)
            method.synchronize()
        except BaseException as error:
            record_failure(error,{**progress['pending'],'observed_call_seconds':perf_counter()-started,
                'active_work_scope':'outer failed invocation; may overlap retained engine segment',
                'unknown_suffix':True},out)
            secondary_write(error,lambda:_index(out,resume_manifest,'failure',restart))
            raise
        invocation_seconds=perf_counter()-started
        active=result.telemetry.get('sample_seconds',result.telemetry.get('elapsed_seconds',perf_counter()-started))
        observation={**member,'status':result.status,'active_seconds':active,'synchronized':True,'result':asdict(result),
            'invocation_seconds':invocation_seconds,'checkpoint_io_seconds':checkpoint_io_seconds,
            'timing_scope':'active_seconds cumulative method work; invocation_seconds this outer call including recovery loading; checkpoint I/O separate'}
        if result.status=='unresolved':
            cause=result_failure(result)
            # Capture the initiating cause before any further checkpoint/index
            # writes; a secondary publication failure must not relabel it.
            record_failure(cause,{**observation,'unknown_suffix':False,
                'active_work_scope':'cumulative active sample; excludes recovery waiting'},out)
            result=replace(result,telemetry={**result.telemetry,'failure':describe_failure(cause)})
            observation['result']=asdict(result)
            try:
                checkpoint_started=perf_counter()
                checkpoint=save_sample_checkpoint(result,sample_manifest(member),out)
                observation['checkpoint']=checkpoint.name
                observation['checkpoint_io_seconds']+=perf_counter()-checkpoint_started
                progress.update(status='interrupted',pending={'member':member,'checkpoint':checkpoint.name,
                    'entered':False,'unknown_unacknowledged_suffix':False})
                publish_json(progress_path,progress)
                _index(out,resume_manifest,'interrupted',restart)
            except BaseException as secondary:
                cause.add_note(f'Secondary recovery publication failed: {secondary!r}')
                record_failure(cause,observation,out)
                raise cause from None
        elif result.status not in ('certified','native_finite'):
            cause=result_failure(result)
            record_failure(cause,observation,out)
            raise cause
        return observation

    with cooperative_interrupts():
        pending=progress['pending']
        if pending is not None:
            observation=invoke(pending['member'],out/pending['checkpoint'])
            if pending['unknown_unacknowledged_suffix']:
                observation['unknown_suffix']=True
                observation['unacknowledged_work_seconds']=None
            _publish_observation(lambda:publish_json(out/f'continuation-{canonical_sha256(observation)}.json',observation),observation,out)
            if observation['status']=='unresolved': return {'status':'interrupted','restart_command':restart}
            progress['continuations'].append(observation)
            progress['pending']=None
            publish_json(progress_path,progress)
        attempt,order=begin_block_attempt(block,out)
        observations=[]
        for index,member in enumerate(order):
            observation=invoke(member)
            observation['attempt_id']=attempt
            _publish_observation(lambda:record_observation(block,attempt,index,observation,out),observation,out)
            if observation['status']=='unresolved': return {'status':'interrupted','restart_command':restart}
            observations.append(observation)
            progress['pending']=None
            publish_json(progress_path,progress)
        commit_block(block,tuple(observations),out)
    return _finish_committed(out,resume_manifest,block,progress,observations,setup_seconds,restart)


def _publish_observation(operation, observation, out):
    try:
        operation()
    except BaseException as secondary:
        if observation['status'] not in ('unresolved','invalid'):
            raise
        from sec.contracts import SampleResult
        cause=result_failure(SampleResult(**observation['result']))
        cause.add_note(f'Secondary recovery publication failed: {secondary!r}')
        record_failure(cause,observation,out)
        raise cause from None


def _finish_committed(out,resume_manifest,block,progress,observations,setup_seconds,restart):
    """Repair every post-commit publication without executing another draw."""
    comparison={}
    if progress['continuations']:
        continued=progress['continuations'][-1]
        replay=next(row for row in observations if row['method_id']==continued['method_id'])
        comparison={'token_matches':continued['result']['token_id']==replay['result']['token_id'],
            'prefixes_match':continued['result']['telemetry'].get('tapes') is not None and continued['result']['telemetry']['tapes']==replay['result']['telemetry'].get('tapes'),
            'continued_active_seconds':continued['active_seconds'],'replay_active_seconds':replay['active_seconds']}
        if not comparison['token_matches'] or not comparison['prefixes_match']:
            raise AssertionError('recovery changed same-construction draw')
    result={'status':'complete','setup_seconds':setup_seconds,'resume_manifest':str(resume_manifest),'block_id':block,
        'recovery_comparison':comparison,'continuations':progress['continuations'],'statistical_input':statistical_input(out),
        'scope':'development recovery evidence; interrupted/censored efforts retained; no ordinary complete-latency mean'}
    if (out/'result.json').exists():
        existing=read_verified_json(out/'result.json')
        validate_resume({k:v for k,v in result.items() if k!='setup_seconds'},
                        {k:v for k,v in existing.items() if k!='setup_seconds'})
        result=existing
    else:
        publish_json(out/'result.json',result)
    progress.update(status='complete',pending=None); publish_json(out/'progress.json',progress)
    _index(out,resume_manifest,'complete',restart)
    return result
