"""Development-only loading, frozen designs, and complete-cost benchmark CLI."""
import gc
import json
import os
from pathlib import Path
import statistics
import sys
from time import monotonic_ns
import numpy as np
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.resume import file_binding, dependency_bindings, validate_resume, verify_used_inputs
from sec.benchmark import run_balanced_blocks
from sec.benchmark_reports import benchmark_payloads,completed_model


class HostNative:
    """Give native D0 the same host source-state boundary as retained methods."""
    def __init__(self, method): self.method=method
    def __getattr__(self,name): return getattr(self.method,name)
    def sample(self,h,*args):
        import mlx.core as mx
        return self.method.sample(mx.array(h).astype(mx.bfloat16).reshape(1,-1),*args)
    def synchronize(self): self.method.synchronize()


def settings_for(config):
    settings=config['pilot']['measurement']
    if settings['partition']!='development_only': raise ValueError('protected outcomes remain sealed')
    return settings


def used_inputs(settings,config_path=None):
    result={}
    for path in sorted(Path('sec').rglob('*')):
        if path.suffix in ('.py','.metal','.mm'):
            result['source:'+str(path)]=file_binding(path)
    for name in ('state_manifest','table_manifest','uniform_table_manifest'):
        result[name]=file_binding(Path(settings[name]))
    for path in sorted(Path('schemas').glob('*.json')):
        result['schema:'+str(path)]=file_binding(path)
    if config_path is not None:
        result['configuration']=file_binding(Path(config_path))
    result['dependency_lock']=file_binding(Path('requirements.lock'))
    result['python_executable']=file_binding(Path(sys.executable))
    result.update(dependency_bindings(('numpy','gmpy2','safetensors','mlx','mlx-lm','jsonschema','pyyaml','packaging')))
    return result


def study_manifest(config,out,kind,resume_manifest=None,config_path=None):
    from sec.collect_states import clean_source_commit
    settings=settings_for(config);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=Path(resume_manifest) if resume_manifest else out/'resume-manifest.json'
    collection=json.loads(Path(settings['state_manifest']).read_text())
    documents=sorted(collection['identity']['selected_document_ids'],key=lambda d:canonical_sha256([settings['seed'],d]))[:settings['documents']]
    identity={'kind':kind,'config':config,'source_commit':clean_source_commit(),'out':str(out.resolve()),
              'documents':documents,'used_inputs':used_inputs(settings,config_path),'tape_policy':'sample ID = frozen state index; repeats replay original logical draws',
              'thermal_policy':'retain thermal drift; no exclusions declared','session_id':settings['session_id']}
    if path.exists():
        original=read_verified_json(path)
        # HEAD is producer provenance. A result/documentation-only commit may
        # advance it while every used byte remains identical. Cleanliness was
        # checked above; the complete used-input identity remains strict.
        identity['source_commit']=original['source_commit']
        validate_resume(original,identity)
    else: publish_json(path,identity)
    verify_used_inputs(identity)
    return identity,path


def prepare_model(model,settings,identity,bits=6,group=64,load_native=True):
    from sec.certificates import load_sketch
    from sec.diagnose_bounds import development_states
    from sec.oracles import CpuHeadOracle
    from sec.model_adapter import ModelAdapter
    started=monotonic_ns()
    asset=load_sketch(Path(settings['sketch_root'])/f'{model}-q{bits}-g{group}'/'manifest.json')
    target={'model_revision':asset.model_revision,'weight_sha256':asset.weight_sha256,'vocabulary_sha256':asset.vocabulary_sha256,'d':asset.d}
    values,provenance=development_states(Path(settings['state_manifest']),target,{'documents':identity['documents']})
    states={str(i):{'h':h,'provenance':provenance['references'][i]} for i,h in enumerate(values)}
    oracle=CpuHeadOracle(asset,prepare_sketch=True)
    if load_native:
        adapter=ModelAdapter.load(Path(settings['asset_manifest_root'])/f'{model}.json')
        if adapter.source_identity!=provenance['source_identity']: raise ValueError('original body identity mismatch')
        oracle.adapter=adapter
    return asset,oracle,states,{'setup_ns':monotonic_ns()-started,'state_provenance':provenance}


def runtime_config(settings,admission_path):
    record=json.loads(Path(admission_path).read_text())
    return {'qualification_manifest':str(admission_path),'qualification_id':record['qualification_id'],
            'table_manifest':settings['table_manifest'],'rows_per_group':settings['rows_per_group']}


def ensure_admission(out):
    from sec.runtime_build import source_hashes
    from sec.qualify_baselines import qualify_runtime
    path=Path(out)/'admission'/'runtime-qualification.json'
    if path.exists():
        record=json.loads(path.read_text())
        if record.get('status')!='qualified' or record['source_hashes']!=source_hashes(): raise ValueError('admission changed; new output required')
    else: qualify_runtime(path.parent)
    return path


def resources(asset,oracle,runtime=None,kv=None,extra=(),*,runtimes=()):
    from sec.controls import resource_ledger,kv_ownership
    allocations=[{'name':'source original checkpoint mapping','allocation_id':'source-original','bytes':asset.original_rows.nbytes}]
    for name in ('packed_codes','scales','affine_biases','residual_norm_up'):
        allocations.append({'name':'source '+name,'allocation_id':'source-'+name,'bytes':getattr(asset,name).nbytes})
        packed=getattr(oracle,'_packed_asset',None)
        if packed is not None:
            same=np.shares_memory(getattr(asset,name),getattr(packed,name))
            allocations.append({'name':'frozen CPU '+name,'allocation_id':('source-' if same else 'frozen-')+name,'bytes':getattr(packed,name).nbytes})
    adapter=getattr(oracle,'adapter',None)
    if adapter is not None:
        from mlx.utils import tree_flatten
        tensors={id(value):value for _,value in tree_flatten(adapter.model.parameters())}
        allocations.append({'name':'native BF16 body and tied head (head counted once)','allocation_id':'native-model','bytes':sum(x.nbytes for x in tensors.values())})
    unique={id(r):r for r in ((runtime,) if runtime is not None else ())+tuple(runtimes)}
    retained=list(unique.values())
    for index,owned in enumerate(retained):
        prefix='' if len(retained)==1 else f'runtime-{index}-'
        for i,size in enumerate(owned.sizes):
            allocations.append({'name':f'Metal buffer {index}/{i}','allocation_id':prefix+f'metal-{i}','bytes':size})
        allocations.append({'name':f'CPU refiner original alias {index}','allocation_id':prefix+'metal-1','bytes':owned.sizes[1]})
    if kv is not None:
        kv_record=kv_ownership(kv)
        allocations.extend(kv_record['allocations'])
    ledger=resource_ledger(allocations+list(extra))
    if kv is not None:ledger['kv_ownership']=kv_record
    import resource
    import mlx.core as mx
    from sec.environment import _command
    ledger.update(mlx_active_bytes=mx.get_active_memory(),mlx_cache_bytes=mx.get_cache_memory(),mlx_peak_bytes=mx.get_peak_memory(),
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        power=_command(['/usr/bin/pmset','-g','batt']),thermal=_command(['/usr/bin/pmset','-g','therm']),
        swap=_command(['/usr/sbin/sysctl','vm.swapusage']),pid=os.getpid())
    ledger['peak_scope']='process-lifetime MLX allocator/process RSS peaks, including setup, warmup and prior work; not an isolated request peak'
    ledger['retained_runtimes']=[{'runtime_index':i,'memory':r.memory,'setup_seconds':r.setup_seconds} for i,r in enumerate(retained)]
    if len(retained)==1:
        ledger['retained_memory']=retained[0].memory
        ledger['retained_setup_seconds']=retained[0].setup_seconds
    return ledger


def balanced_schedule(methods,states,settings,used,restart,model,repeats=None,regime='varied'):
    blocks=[];n=len(methods)
    for repeat in range(settings['repeats'] if repeats is None else repeats):
        for state_id,item in states.items():
            rotation=(repeat+int(state_id))%n
            order=list(range(n));order=order[rotation:]+order[:rotation]
            if repeat%2:order.reverse()
            blocks.append([{'method_index':i,'method_id':methods[i].method_id,'state_id':state_id,
                'sample_id':int(state_id),'rng_seed':settings['seed'],'repeat':repeat,'session_id':settings['session_id'],
                'model_id':model,'document_id':item['provenance']['document_id'],'position':item['provenance']['position'],
                'regime':regime} for i in order])
    return {'blocks':blocks,'used_inputs':used,'temperature_f32_bits':0x3f800000,'restart_command':restart}


def bench(config,out,split='development',resume_manifest=None,config_path=None):
    if split!='development': raise ValueError('development only')
    from uuid import uuid4
    from sec.methods import prepare_method
    from sec.collect_states import clean_source_commit
    settings=settings_for(config);out=Path(out)
    identity,manifest_path=study_manifest(config,out,'complete-benchmark',resume_manifest,config_path)
    admission=ensure_admission(out);cfg=runtime_config(settings,admission)
    report_path=out/'report.json'
    report=read_verified_json(report_path) if report_path.exists() else {
        'status':'running','identity':identity,'admission':file_binding(admission),
        'models':{},'model_reports':{},'protected_outcomes':'sealed'}
    validate_resume(report['identity'],identity)
    if report['admission']!=file_binding(admission):raise ValueError('benchmark admission binding changed')
    if set(report['models'])-{'smol','qwen'}:raise ValueError('unknown benchmark model')
    complete=set()
    for model,entry in report['models'].items():
        if entry.get('status')=='complete':
            completed_model(model,entry,report['model_reports'][model],out);complete.add(model)
    if report['status']=='complete':
        if complete!={'smol','qwen'}:raise ValueError('complete benchmark lacks verified completed models')
        return report  # Read-only reconciliation: preserve historical report bytes.
    if report_path.exists():
        previous=out/f'report-{canonical_sha256(report)}.json';publish_json(previous,report)
        report['previous_report']=file_binding(previous)
    report['status']='running';report.pop('interruption',None)
    publish_json(report_path,report)
    invocation={'invocation_id':uuid4().hex,'source_commit':clean_source_commit(),
        'producer_source_commit':identity['source_commit'],'started_monotonic_ns':monotonic_ns()}
    for model in ('smol','qwen'):
        if model in complete:continue
        asset,oracle,states,metadata=prepare_model(model,settings,identity)
        preparation_start=monotonic_ns()
        methods=[prepare_method(name,asset,cfg,oracle) for name in ('selective_gumbel','dispatched_selective_gumbel','dense_certified','dense_fused')]
        methods.insert(0,HostNative(prepare_method('native_dense',asset,{'compiled':True},oracle)))
        metadata['method_preparation_ns']=monotonic_ns()-preparation_start
        metadata['setup_scope']='model/state load and verified packed context in setup_ns; all method/runtime construction and fixed-target fingerprints in method_preparation_ns; lazy compilation retained in durable warmup'
        runtime=methods[1].runtime
        try:
            validation_start=monotonic_ns();payloads=benchmark_payloads(model,settings,identity,asset)
            metadata['payload_validation_ns']=monotonic_ns()-validation_start
            used={**identity['used_inputs'],'asset':file_binding(asset.manifest_path),'admission':file_binding(admission)}
            config_source=identity['used_inputs'].get('configuration',{}).get('path','configs/pilot.yaml')
            restart=f'{sys.executable} -m sec bench --config {config_source} --split development --out {out} --resume-manifest {manifest_path}'
            warm_states={'0':states['0']}
            warm=run_balanced_blocks(tuple(methods),warm_states,balanced_schedule(methods,warm_states,settings,used,restart,model,repeats=1,regime='warmup'),out/model/'warmup')
            phase='warmup';result=None;means=None
            if warm['status']=='complete':
                phase='measured'
                result=run_balanced_blocks(tuple(methods),states,balanced_schedule(methods,states,settings,used,restart,model),out/model/'measured')
                rows=result['statistical_input']['observations']
                eligible=result['statistical_input']['complete_latency_mean_eligible']
                means={method.method_id:statistics.mean(r['elapsed_ns'] for r in rows if r['method_id']==method.method_id) for method in methods} if eligible and result['status']=='complete' else None
                groups={}
                for row in rows:
                    if row['guarantee']=='certified_real_head':groups.setdefault((row['sample_id'],row['repeat']),set()).add(row['token_id'])
                if any(len(tokens)!=1 for tokens in groups.values()):raise AssertionError('strict same-tape winner mismatch')
            phase_result=warm if phase=='warmup' else result
            status='complete' if phase=='measured' and result['status']=='complete' else 'interrupted'
            entry={**metadata,'status':status,'phase':phase,'warmup':warm,'result':result,
                'mean_elapsed_ns':means,'resources':resources(asset,oracle,runtime),
                'payload_bindings':payloads,'invocation':invocation,
                'cost_explanation':'Complete latency includes packed scan, RNG, synchronization and fallback; fewer queried rows alone do not imply a speedup. Logical bytes are not measured bandwidth.'}
            if model in report['model_reports']:entry['previous_record']=report['model_reports'][model]
            snapshot=out/model/f'model-report-{canonical_sha256(entry)}.json';publish_json(snapshot,entry)
            report['models'][model]=entry;report['model_reports'][model]=file_binding(snapshot)
            if status=='interrupted':
                directory=out/model/phase;progress=read_verified_json(directory/'progress.json')
                report['status']='interrupted'
                report['interruption']={'model':model,'phase':phase,'phase_result':phase_result,
                    'resume_manifest':str(manifest_path),'phase_resume_manifest':str(directory/'resume.json'),
                    'pending':progress['pending'],'failure_records':[read_verified_json(path) for path in sorted((directory/'failures').glob('*.json'))]}
            publish_json(report_path,report)
            print(json.dumps({'model':model,'mean_elapsed_ns':means,'status':status}),flush=True)
        finally:runtime.close()
        del methods,runtime,oracle,asset,states;gc.collect()
        import mlx.core as mx
        mx.clear_cache()
        if status=='interrupted':return report
    report['status']='complete';publish_json(report_path,report);return report
