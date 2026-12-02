"""Checkpointed, source-bound development tuning; no protected outcomes opened."""
from dataclasses import asdict
import gc
import json
from pathlib import Path
import resource
import statistics
from time import perf_counter
import numpy as np
from sec.artifacts import canonical_sha256
from sec.assets import file_sha256,save_json
from sec.certificates import load_sketch,asset_bytes
from sec.diagnose_bounds import development_states
from sec.methods import prepare_method
from sec.oracles import CpuHeadOracle


def measure_draw(method,h,sample_id,seed,pending=None):
    """One fresh draw or continuation, preserving the serialized result verbatim."""
    from sec.contracts import SampleResult
    if pending is not None and (pending['sample_id']!=sample_id or pending['seed']!=seed):
        raise ValueError('checkpoint sample/tape identity mismatch')
    start=perf_counter()
    result=(method.sample(h,sample_id,seed,0x3f800000) if pending is None else
            method.resume(SampleResult(**pending['result']),h))
    method.synchronize()
    return {'sample_id':sample_id,'seed':seed,'seconds':perf_counter()-start+(0 if pending is None else pending['seconds']),
            'result':asdict(result)}


def tune_baselines(config,out,qualification,source_commit,*,recovery_binding=None,invocation=None):
    from sec.model_adapter import ModelAdapter
    import mlx.core as mx
    settings=config['baselines']['qualification']
    if settings['partition']!='development_only':raise ValueError('protected outcomes remain sealed')
    root=Path(out);root.mkdir(parents=True,exist_ok=True);path=root/'development.json'
    collection_path=Path(settings['state_manifest']);collection=json.loads(collection_path.read_text())
    documents=sorted(collection['identity']['selected_document_ids'],key=lambda x:canonical_sha256([settings['seed'],x]))[:settings['documents']]
    design={'documents':documents,'collection_sha256':file_sha256(collection_path)}
    identity={'config_sha256':canonical_sha256(config),'source_commit':source_commit,'qualification_id':qualification['qualification_id'],
        'design':design,'collection_sha256':file_sha256(collection_path)}
    if path.exists():
        progress=json.loads(path.read_text())
        if progress['identity']!=identity:raise ValueError('baseline checkpoint source/config/target changed; choose a new destination')
        from sec.operation_recovery import check_operation_binding
        check_operation_binding(progress.get('recovery_binding'),recovery_binding)
    else:
        progress={'status':'running','identity':identity,'models':{},'protected_outcomes':'sealed',
            'policy':{'temperature_f32_bits':0x3f800000,'support':'full original vocabulary','batch_size':1,
                'states':'varied immutable development replay','warmup_passes':1,'repeats':settings['repeats'],
                'strict_boundary':'host input h through checks, timed copy, norms, RNG, all original dots, filtering, CPU refinement and host token/status; sole retained queue completed',
                'native_boundary':'device-resident BF16 h; original tied head, native projection/categorical and host token/status; owned default MLX stream completed',
                'native_input_advantage':'native h already resident; retained runtime h copy is included; no integrated decode gain inferred',
                'setup':'load, verify every static group, frozen sketch snapshot, M derivation, build/pipeline creation, all static uploads and bounded scratch reported separately',
                'selection':'minimum mean full sample elapsed time over all scheduled varied states/repeats per method/model; no format selection'},
            'native_historical_evidence':json.loads(Path('assets/manifests/native_decisions.json').read_text())}
    from sec.resume import file_binding
    progress.setdefault('recovery_binding',recovery_binding)
    progress.setdefault('admission',file_binding(root/'runtime-qualification.json'))
    if invocation is not None:progress.setdefault('invocations',[]).append(invocation)
    save_json(path,progress)
    for model in ('smol','qwen'):
        if progress['models'].get(model,{}).get('status')=='complete':continue
        begin=perf_counter();asset=load_sketch(Path(settings['sketch_root'])/f'{model}-q6-g64'/'manifest.json')
        target={'model_revision':asset.model_revision,'weight_sha256':asset.weight_sha256,'vocabulary_sha256':asset.vocabulary_sha256,'d':asset.d}
        states,provenance=development_states(collection_path,target,design)
        oracle=CpuHeadOracle(asset,prepare_sketch=True)
        static_seconds=perf_counter()-begin
        m=progress['models'].setdefault(model,{'status':'running','certificate_id':asset.certificate_id,
            'asset_manifest_sha256':file_sha256(asset.manifest_path),'state_provenance':provenance,
            'static_prepare_seconds':static_seconds,'asset_bytes':asset_bytes(asset),'candidates':{},'cpu_controls':{}})
        # Keep the unmodified native tied head resident during strict timings;
        # explicitly account the strict runtime replica alongside it.
        began=perf_counter();adapter=ModelAdapter.load(Path(settings['asset_manifest_root'])/f'{model}.json')
        m['native_model_load_seconds']=perf_counter()-began
        if adapter.source_identity!=provenance['source_identity']:raise ValueError('native body differs from state producer target')
        oracle.adapter=adapter
        restored=mx.array(states).astype(mx.bfloat16);mx.eval(restored);mx.synchronize()
        native_states=[restored[i:i+1] for i in range(len(states))]
        m['native_tied_identity']=adapter.head_weight is adapter.model.model.embed_tokens.weight
        m['native_original_head_bytes']=asset.V*asset.d*2
        for dtype in ('bfloat16','float32'):
            for compiled in (False,True):
                key=f'native_dense/{dtype}/'+('compiled' if compiled else 'eager')
                candidate=m['candidates'].setdefault(key,{'status':'running','samples':[],'config':{'logits_dtype':dtype,'compiled':compiled}})
                if candidate['status']=='complete':continue
                prepared=perf_counter();method=prepare_method('native_dense',asset,candidate['config'],oracle)
                candidate['method_prepare_seconds']=perf_counter()-prepared
                began=perf_counter()
                for i,h in enumerate(native_states):method.sample(h,i,settings['seed'],0x3f800000)
                candidate['compile_and_warmup_seconds']=perf_counter()-began
                for index in range(len(candidate['samples']),settings['repeats']*len(states)):
                    i=index%len(states);method.synchronize();start=perf_counter()
                    result=method.sample(native_states[i],index,settings['seed'],0x3f800000);method.synchronize()
                    elapsed=perf_counter()-start
                    if result.status!='native_finite':raise ValueError('native outcome incomplete')
                    candidate['samples'].append({'state_index':i,'sample_id':index,'seconds':elapsed,'status':result.status})
                candidate.update(status='complete',mean_seconds=statistics.mean(x['seconds'] for x in candidate['samples']))
                save_json(path,progress)
                print(json.dumps({'model':model,'candidate':key,'mean_seconds':candidate['mean_seconds']}),flush=True)
        for rows in settings['rows_per_group']:
            cfg={'rows_per_group':rows,'qualification_manifest':str(root/'runtime-qualification.json'),
                'qualification_id':qualification['qualification_id'],'table_manifest':settings['table_manifest']}
            prepared=perf_counter();dense=prepare_method('dense_certified',asset,cfg,oracle);fused=prepare_method('dense_fused',asset,cfg,oracle)
            shared_prepare_seconds=perf_counter()-prepared
            assert dense.runtime is fused.runtime
            runtime=dense.runtime
            try:
                for method in (dense,fused):
                    key=f'{method.method_id}/rows-{rows}'
                    candidate=m['candidates'].setdefault(key,{'status':'running','samples':[],'config':cfg,
                        'shared_method_prepare_seconds':shared_prepare_seconds,'runtime_prepare_seconds':runtime.setup_seconds,'cold_build_compile_seconds':runtime.build['compile_wall_seconds'],'memory':runtime.memory,'asset_binding':runtime.asset_binding,'method_binding_id':runtime.method_binding_id,'runtime_allocation_shared_by':['dense_certified','dense_fused']})
                    if candidate['status']=='complete':continue
                    began=perf_counter()
                    for i,h in enumerate(states):method.sample(h,i,settings['seed'],0x3f800000)
                    candidate['warmup_seconds']=perf_counter()-began
                    for index in range(len(candidate['samples']),settings['repeats']*len(states)):
                        i=index%len(states)
                        item=measure_draw(method,states[i],index,settings['seed'],candidate.get('unfinished'))
                        result=item['result']
                        if result['status']!='certified':
                            candidate['unfinished']={**item,'state_index':i}
                            save_json(path,progress);raise RuntimeError('unfinished strict draw saved; resume required')
                        candidate.pop('unfinished',None)
                        candidate['samples'].append({'state_index':i,'sample_id':index,'seconds':item['seconds'],'token_id':result['token_id'],'telemetry':result['telemetry']})
                    candidate.update(status='complete',mean_seconds=statistics.mean(x['seconds'] for x in candidate['samples']))
                    save_json(path,progress)
                    print(json.dumps({'model':model,'candidate':key,'mean_seconds':candidate['mean_seconds']}),flush=True)
                d=m['candidates'][f'dense_certified/rows-{rows}']['samples'];f=m['candidates'][f'dense_fused/rows-{rows}']['samples']
                if [x['token_id'] for x in d]!=[x['token_id'] for x in f]:raise AssertionError('D1/D2 same-tape coupling failed')
            finally:
                runtime.close();oracle._retained_dense_runtimes.clear()
        m['selected']={name:min((key for key in m['candidates'] if key.startswith(name+'/')),key=lambda key:m['candidates'][key]['mean_seconds'])
            for name in ('native_dense','dense_certified','dense_fused')}
        for name in ('squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel'):
            record=m['cpu_controls'].setdefault(name,{'status':'running','samples':[],'backend':'production CPU reference; no rationalized exponentials'})
            if record['status']=='complete':continue
            prepared=perf_counter();method=prepare_method(name,asset,{},oracle)
            record['method_prepare_seconds']=perf_counter()-prepared
            for index in range(len(record['samples']),min(settings['cpu_reference_states'],len(states))):
                item=measure_draw(method,states[index],index,settings['seed'],record.get('unfinished'))
                result=item['result']
                if result['status']!='certified':
                    record['unfinished']={**item,'state_index':index};save_json(path,progress)
                    raise RuntimeError('unfinished CPU reference checkpoint saved')
                record.pop('unfinished',None);record['samples'].append({**item,'state_index':index})
                save_json(path,progress)
                print(json.dumps({'model':model,'method':name,'seconds':item['seconds'],'original_rows':result['telemetry']['original_row_reads']}),flush=True)
            record['status']='complete';save_json(path,progress)
        for name in ('gumbel_shortlist_cpu','adaptive_gumbel'):
            selected=m['candidates'][m['selected']['dense_certified']]['samples']
            for item in m['cpu_controls'][name]['samples']:
                if item['result']['token_id']!=selected[item['sample_id']]['token_id']:raise AssertionError('CPU/GPU same-tape coupling failed')
        m['resources']={'mlx_active_bytes':mx.get_active_memory(),'mlx_cache_bytes':mx.get_cache_memory(),'mlx_peak_bytes':mx.get_peak_memory(),
            'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            'hardware_counters':None,'hardware_counters_reason':'No MTLCounterSampleBuffer instrumentation; not inferred from latency',
            'counter_limit':'Metal buffer allocatedSize + modeled owned bytes; driver heaps and resident mapping pages not individually available',
            'cpu_prepared_packed_snapshot_bytes':asset.packed_codes.nbytes+asset.scales.nbytes+asset.affine_biases.nbytes+asset.residual_norm_up.nbytes}
        m['status']='complete';save_json(path,progress)
        del oracle,adapter,method,dense,fused,runtime,restored,native_states,states,asset;gc.collect();mx.clear_cache()
    progress['status']='complete';save_json(path,progress);return progress
