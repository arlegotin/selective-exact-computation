"""Measured development D0 tuning, with source-equivalent BF16 body and head."""
from __future__ import annotations
import gc
import json
from pathlib import Path
import resource
import statistics
import time
from sec.artifacts import canonical_sha256
from sec.assets import save_json
from sec.collect_states import clean_source_commit, read_state_shard, source_binding
from sec.config import load_config
from sec.contracts import JsonMap


def bench_native(config: JsonMap) -> JsonMap:
    from sec.model_adapter import ModelAdapter
    from sec.methods.native_dense import NativeDense
    import mlx.core as mx
    settings = config['pilot']
    if settings['partition'] != 'development_only':
        raise ValueError('native tuning is development only')
    source_commit = clean_source_commit()
    workload_config = load_config(Path(settings['workload_config']))
    workloads = workload_config['workload']
    collection = json.loads((Path(workloads['state_root'])/'collection.json').read_text())
    binding = source_binding()
    if collection['status'] != 'complete' or collection['split'] != 'development':
        raise ValueError('native timing requires complete development state provenance')
    manifest_root = Path(load_config(Path(workloads['assets_config']))['assets']['manifest_root'])
    root = Path(settings['native_results_root']); root.mkdir(parents=True,exist_ok=True)
    output = root/'benchmark.json'
    identity = {'config_sha256':canonical_sha256(config),'workload_config_sha256':canonical_sha256(workload_config),
                'collection_identity_sha256':canonical_sha256(collection['identity']), 'source_binding':binding}
    if output.exists():
        progress=json.loads(output.read_text())
        if progress['identity']!=identity:
            raise ValueError('immutable benchmark configuration/source changed; choose a new destination')
    else:
        progress={'status':'running','identity':identity,'source_commit':source_commit,'models':{},
                  'boundary':'device-resident original BF16 state and head; explicit key; full native projection and categorical; host scalar token/status; all used MLX streams synchronized',
                  'allocation_and_transfer':'model load, state host read, lossless FP32-to-BF16 restoration, device residency, compile and warmup excluded; per-call output allocation and Python dispatch included',
                  'body_boundary':'source body prefill per selected <=2048-token chunk, fresh native KV, pre-resident integer inputs to evaluated normalized BF16 states; head excluded',
                  'cache_regime':'varied_state_replay; sequential real models; native head remains resident; no repeated-single-state primary metric',
                  'law':'native_finite empirical_only; MLX finite categorical over all native BF16-projected logits; no certified real-head law',
                  'warmup_passes':1,'timing_repeats':settings['timing_repeats']}
    save_json(output,progress)
    for name in ('smol','qwen'):
        if progress['models'].get(name,{}).get('status')=='complete':
            continue
        adapter=ModelAdapter.load(manifest_root/f'{name}.json')
        if adapter.source_identity!=collection['models'][name]['source_identity']:raise ValueError('native body/hidden producer target differs')
        equivalence=adapter.check_equivalence()
        documents=collection['models'][name]['documents']
        states=[]; labels=[]
        for identity_id,entry in sorted(documents.items()):
            host=read_state_shard(Path(entry['path']),entry['shard'])
            restored=mx.array(host).astype(mx.bfloat16)
            mx.eval(restored)
            # Canonical storage must recover the exact finite source values.
            if not bool(mx.array_equal(restored.astype(mx.float32),mx.array(host)).item()):
                raise ValueError('state storage does not preserve original BF16 values')
            for i,position in enumerate(entry['shard']['position']):
                states.append(restored[i:i+1]); labels.append({'document_id':identity_id,'position':position})
        mx.eval(states); mx.synchronize(); mx.reset_peak_memory()
        result=progress['models'].setdefault(name,{'status':'running','source_equivalence':equivalence,'configs':{}})
        for dtype in ('bfloat16','float32'):
            for compiled in (False,True):
                key=f'{dtype}/'+('compiled' if compiled else 'eager')
                measured=result['configs'].setdefault(key,{'status':'running','samples':[],'completed_repeats':0})
                if measured['status']=='complete':
                    continue
                method=NativeDense(adapter,dtype,compiled)
                for i,state in enumerate(states):
                    method.sample(state,i,workloads['selection_seed'],0x3f800000)
                for repeat in range(measured['completed_repeats'],settings['timing_repeats']):
                    for i,state in enumerate(states):
                        existing=[row for row in measured['samples'] if row['repeat']==repeat and row['state_index']==i]
                        if existing:
                            if len(existing)!=1:raise ValueError('duplicate native completed draw')
                            continue
                        pending=measured.get('pending')
                        if pending is not None:
                            if (pending['repeat'],pending['state_index'])!=(repeat,i):raise ValueError('native pending draw identity mismatch')
                            measured.setdefault('prior_unfinished_calls',[]).append(pending)
                        measured['pending']={'repeat':repeat,'state_index':i,'sample_id':repeat*len(states)+i,'unknown_killed_suffix':True}
                        save_json(output,progress)
                        mx.synchronize()
                        began=time.perf_counter_ns()
                        draw=method.sample(state,repeat*len(states)+i,workloads['selection_seed'],0x3f800000)
                        duration=time.perf_counter_ns()-began
                        if draw.status!='native_finite' or not 0<=draw.token_id<adapter.manifest['V']:
                            raise ValueError('native sampler returned invalid support/status')
                        measured['samples'].append({'state_index':i,'repeat':repeat,'elapsed_ns':duration,'status':draw.status})
                        measured.pop('pending',None);save_json(output,progress)
                    measured['completed_repeats']=repeat+1
                    save_json(output,progress)
                measured['mean_ns']=statistics.mean(s['elapsed_ns'] for s in measured['samples'])
                measured['median_ns']=statistics.median(s['elapsed_ns'] for s in measured['samples'])
                measured['status']='complete';save_json(output,progress)
        # Separate native projection timing uses the same resident varied states.
        head=[]
        for state in states:
            logits=adapter.native_logits(state);mx.eval(logits);mx.synchronize()
        for state in states:
            mx.synchronize();began=time.perf_counter_ns();logits=adapter.native_logits(state)
            mx.eval(logits);mx.synchronize();head.append(time.perf_counter_ns()-began)
        result['native_head_projection_ns']=head
        result['native_head_projection_mean_ns']=statistics.mean(head)
        result['state_labels']=labels
        result['selected_config']=min(result['configs'],key=lambda k:result['configs'][k]['mean_ns'])
        result['selection_rule']='lowest mean measured full draw latency among valid original BF16 projection variants on development replay; tuning only, no SEC speed inference'
        result['body_records']=sum(len(d['body_timing']) for d in documents.values())
        result['body_total_ns']=sum(t['body_ns'] for d in documents.values() for t in d['body_timing'])
        result['body_total_tokens']=sum(t['chunk_tokens'] for d in documents.values() for t in d['body_timing'])
        result['resources']={'mlx_peak_bytes':mx.get_peak_memory(),'mlx_active_bytes':mx.get_active_memory(),
                             'mlx_cache_bytes':mx.get_cache_memory(),'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        result['status']='complete';save_json(output,progress)
        del method,adapter,states,restored,logits;gc.collect();mx.clear_cache()
    if any(child.get('prior_unfinished_calls') for model in progress['models'].values() for child in model['configs'].values()):
        progress['status']='unresolved_effort';save_json(output,progress)
        return {'status':'unresolved_effort','path':str(output),'decisions':None,'reason':'unknown killed-call effort retained; no silently completed tuning mean'}
    progress['status']='complete';save_json(output,progress)
    decisions={'status':'development_native_tuning','benchmark_identity_sha256':canonical_sha256(identity),
               'source_commit':source_commit,'models':{name:{'selected_config':data['selected_config'],
                'mean_draw_ns':data['configs'][data['selected_config']]['mean_ns'],
                'native_head_projection_mean_ns':data['native_head_projection_mean_ns'],
                'states':len(data['state_labels']),'documents':len(collection['models'][name]['documents']),
                'source_equivalence':data['source_equivalence'],'resources':data['resources']} for name,data in progress['models'].items()},
               'guarantee':'native_finite empirical_only','protected_outcomes':'sealed',
               'limits':['development-only exploratory tuning; not an independent confirmation estimate','body timings are selected-chunk prefills, not autoregressive decode','pretraining contamination remains possible','no certified sketch, complete strict baseline or SEC performance is qualified']}
    save_json(root/'native-decisions.json',decisions)
    return {'status':'complete','path':str(output),'decisions':decisions}
