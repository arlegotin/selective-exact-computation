"""Explicit fresh-consumer development plans and representative execution.

Original protocols/collections are inputs only. New plans, qualification and
outputs have their own identities; absolute historical paths are never rebased.
"""
from pathlib import Path
import copy
import importlib
import inspect
import json
import sys
import yaml
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.resume import file_binding


def consumer_lineage(producer_protocol, out, qualification):
    from sec.report import verified_evidence
    from sec.reproduce import consumer_identity
    verified_evidence(producer_protocol)
    return {'format':'sec-reproduction-consumer-v1','original_protocol':producer_protocol,
            'consumer':consumer_identity(),'output_root':str(Path(out).resolve()),
            'qualification':qualification,'policy':'explicit_new_consumer_no_retagging'}


def make_development_protocol(item, out, admission):
    from sec.report import verified_evidence
    from sec.model_adapter import ModelAdapter, BOS_POLICY
    from sec.token_plan import load_development_documents, validate_token_plan
    from sec.operation_recovery import transitive_inputs
    from sec.benchmark_study import used_inputs
    from sec.method_order import ordered_protocol_schedule
    from sec.preregister import validate_protocol
    original=verified_evidence(item['template'])
    p=yaml.safe_load(original.read_text())
    if p['runner']['mode']!='development_rehearsal':
        raise ValueError('representative reproduction requires an explicitly development template')
    model=item['model'];selected=item['documents']
    if model not in ('smol','qwen') or set(selected) != {'code','math'}:
        raise ValueError('explicit development HumanEval and GSM8K representative plans required')
    # Import actual body/cache modules before capturing installed byte inventories.
    body_module=importlib.import_module('mlx_lm.models.'+('qwen3' if model=='qwen' else 'llama'))
    importlib.import_module('mlx_lm.models.cache')
    docs=load_development_documents(Path('assets/manifests'),Path('assets/manifests/partitions.json'),set(selected.values()))
    manifest=json.loads(Path(f'assets/manifests/{model}.json').read_text())
    encoder=ModelAdapter.load_encoder(Path(f'assets/manifests/{model}.json'))
    module=Path(inspect.getfile(body_module))
    source={'model_class_source':str(module),'model_class_sha256':file_binding(module)['sha256'],
        'checkpoint_sha256':manifest['weight_sha256'],'tokenizer_sha256':manifest['files']['tokenizer.json']['sha256'],
        'head':'model.model.embed_tokens.as_linear','tied_identity':True,'body_dtype':'bfloat16','hidden_dtype':'bfloat16',
        'kv_dtype':'bfloat16','bos_policy':BOS_POLICY}
    plans={}
    import hashlib
    import numpy as np
    for contrast,docid in selected.items():
        doc=docs[docid];tokens=list(encoder(doc['text']))
        plan={'format':'sec-frozen-token-states-v2','split':'development','source_identity':source,
            'partition_manifest':file_binding(Path('assets/manifests/partitions.json')),'source_inventory':file_binding(Path('configs/pinned_sources.json')),
            'source_manifest_root':'assets/manifests','source_manifests':{d:file_binding(Path(f'assets/manifests/{d}.json')) for d in ('wikitext','human_eval','gsm8k')},
            'window_policy':'fresh_prefix_ending_at_position',
            'documents':[{'document_id':docid,'dataset':doc['dataset'],'source_split':doc['source_split'],
                'text_sha256':hashlib.sha256(doc['text'].encode()).hexdigest(),'token_count':len(tokens),
                'token_ids_sha256':hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest()}],
            'states':[{'document_id':docid,'position':str(len(tokens)-1),'window_start':0,'input_ids':tokens,'selected_index':len(tokens)-1}]}
        definition=p['contrasts'][contrast]
        definition.update(model=model,context_tokens='all_eligible',measurement_role='complete_request',
            endpoint='complete_request:'+('fixed_work_replay' if contrast=='code' else 'natural_eos'))
        validate_token_plan(plan,definition,{(docid,str(len(tokens)-1))},encode=encoder,vocabulary_size=manifest['V'],partition='development')
        path=out/(contrast+'-tokens.json');path.write_text(json.dumps(plan,sort_keys=True));plans[contrast]=(path,plan)
    p['protocol_id']=p['analysis']['protocol_id']='reproduction-development-'+canonical_sha256(item)[:16]
    p['qualification_id']=json.loads(Path(admission['path']).read_text())['qualification_id']
    definitions=p['runner']['contrasts']
    used={}
    for contrast,spec in definitions.items():
        spec['admission_manifest']=admission['path']
        spec['collector']='component_head'
        spec.pop('decode_workload',None)
        if contrast in plans:
            path,plan=plans[contrast];spec['state_manifest']=spec['warmup_state_manifest']=str(path)
            spec['collector']='integrated_decode';spec['model_manifest']=f'assets/manifests/{model}.json'
            spec['sketch_manifest']=f'artifacts/sketches/task7-v1/{model}-q6-g64/manifest.json'
            spec['certificate_id']=json.loads(Path(spec['sketch_manifest']).read_text())['certificate_id']
            spec['decode_workload']={'kind':'fixed_work_replay' if contrast=='code' else 'natural_eos','max_new_tokens':item['max_new_tokens'],
                'context_limit':item['context_limit'],'prefill_chunk_size':item['prefill_chunk_size'],'eos_token_ids':list(encoder.eos_token_ids),
                'cache_policy':'fresh_full_kv','instrumentation':'separate_correctness_pass'}
        else:
            # Uncollected component declarations retain their original explicit
            # inputs; they are not labelled as new component measurements.
            if p['contrasts'][contrast]['regime']=='body_interleaved':
                # Keep the existing valid body workload as a separately owned
                # development cell, with its current consumer source plan.
                source_spec=yaml.safe_load(original.read_text())['runner']['contrasts'][contrast]
                spec.update(copy.deepcopy(source_spec));spec['admission_manifest']=admission['path']
                old_plan=json.loads(Path(spec['state_manifest']).read_text())
                old_plan['source_identity']=source
                old_plan['source_inventory']=file_binding(Path('configs/pinned_sources.json'))
                old_plan['partition_manifest']=file_binding(Path('assets/manifests/partitions.json'))
                old_plan['source_manifest_root']='assets/manifests'
                old_plan['source_manifests']={d:file_binding(Path(f'assets/manifests/{d}.json')) for d in ('wikitext','human_eval','gsm8k')}
                new_plan=out/(contrast+'-tokens.json');new_plan.write_text(json.dumps(old_plan,sort_keys=True))
                spec['state_manifest']=spec['warmup_state_manifest']=str(new_plan)
        for field in ('state_manifest','warmup_state_manifest','model_manifest','sketch_manifest','admission_manifest'):
            used.update(transitive_inputs([Path(spec[field])]))
    for row in p['analysis']['schedule']:
        if row['contrast_id'] in plans:
            state=plans[row['contrast_id']][1]['states'][0]
            row.update(document_id=state['document_id'],position=state['position'])
    p['analysis']['measurement_roles']={c:d['measurement_role'] for c,d in p['contrasts'].items()}
    p['analysis']['schedule']=ordered_protocol_schedule(p['analysis']['schedule'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    settings={'state_manifest':item['state_collection']['path'],'table_manifest':'assets/gumbel_tables/dyadic-v1/manifest.json',
              'uniform_table_manifest':'assets/gumbel_tables/uniform-prefix-v1/manifest.json'}
    used.update(used_inputs(settings));used.update(transitive_inputs([Path(settings['table_manifest']),Path(settings['uniform_table_manifest'])]))
    p['runner'].update(owner='decode',study_id=p['protocol_id'],warmup_policy='development_functional',used_inputs=used,
        collection_roots={'component':str(out/'uncollected-component'),'decode':str(out/'integrated')})
    # Explicit lineage is outside the closed scientific protocol schema.
    publish_json(out/'consumer-lineage.json',consumer_lineage(item['template'],out,{'admission':admission,'qualification_id':p['qualification_id']}))
    validate_protocol(p)
    path=out/'development-protocol.yaml';path.write_text(yaml.safe_dump(p,sort_keys=True))
    return path


def model_artifacts_and_balanced(item, out, admission):
    import numpy as np
    import mlx.core as mx
    from sec.model_adapter import ModelAdapter
    from sec.token_plan import load_development_documents
    from sec.certificates import load_sketch, _expand, _native_quantize, propose_residual_bounds, _publish_tile, _read_tile, verify_residual_bounds
    from sec.pack import decode_codes
    from sec.collect_states import read_state_shard, publish_state_shard
    from sec.benchmark import run_balanced_blocks
    from sec.benchmark_reports import completed_phase
    from sec.oracles import CpuHeadOracle
    from sec.methods import prepare_method
    from sec.benchmark_study import used_inputs
    from sec.report import verified_evidence
    model=item['model'];docid=item['documents']['code']
    original=verified_evidence(item['state_collection']);collection=json.loads(original.read_text())
    record=collection['models'][model]['documents'][docid]
    stored=read_state_shard(Path(record['path']),record['shard'])
    adapter=ModelAdapter.load(Path(f'assets/manifests/{model}.json'))
    document=load_development_documents(Path('assets/manifests'),Path('assets/manifests/partitions.json'),{docid})[docid]
    ids=adapter.encode(document['text']);chunk=record['shard']['chunk_tokens'];positions=record['shard']['position']
    values={}
    for start in sorted({p//chunk*chunk for p in positions}):
        hidden=adapter.final_hidden(mx.array([ids[start:start+chunk]],dtype=mx.int32),adapter.new_cache());mx.eval(hidden);mx.synchronize()
        for position in positions:
            if start<=position<start+chunk:values[position]=np.array(hidden[0,position-start].astype(mx.float32))
    rebuilt=np.stack([values[p] for p in positions])
    if not np.array_equal(rebuilt.view(np.uint32),stored.view(np.uint32)):raise ValueError('real model state shard differs')
    state=publish_state_shard(out/'original-model-states.npz',rebuilt,{'original_collection':file_binding(original),
        'original_shard':record['shard'],'consumer_source':adapter.source_identity,'scope':'new body execution; original producer retained'})
    if state['sha256']!=record['shard']['sha256']:raise ValueError('rebuilt original state payload hash differs')
    asset=load_sketch(Path(f'artifacts/sketches/task7-v1/{model}-q6-g64/manifest.json'))
    original_manifest=json.loads(asset.manifest_path.read_text());first=original_manifest['tiles'][0]
    w=np.pad(_expand(asset.original_rows[first['start']:first['stop']]),((0,0),(0,asset.d_padded-asset.d)))
    packed,scale,bias,quantizer=_native_quantize(w,asset.bits,asset.group_size)
    rho,tag,_=propose_residual_bounds(w,decode_codes(packed,asset.bits,asset.d_padded),scale,bias)
    tile=_publish_tile(out/'original-certificate-tile.npz',{'packed':packed,'scales':scale,'biases':bias,'rho':rho})
    saved=_read_tile(out,tile)
    verify_residual_bounds(w,decode_codes(saved['packed'],asset.bits,asset.d_padded),saved['scales'],saved['biases'],saved['rho'])
    if tile['sha256']!=first['sha256']:raise ValueError('rebuilt original certificate tile hash differs')
    oracle=CpuHeadOracle(asset,prepare_sketch=True)
    config={'qualification_manifest':admission['path'],'qualification_id':json.loads(Path(admission['path']).read_text())['qualification_id'],
            'table_manifest':'assets/gumbel_tables/dyadic-v1/manifest.json','rows_per_group':4}
    methods=tuple(prepare_method(name,asset,config,oracle) for name in ('dense_certified','selective_gumbel'))
    settings={'state_manifest':str(original),'table_manifest':config['table_manifest'],'uniform_table_manifest':'assets/gumbel_tables/uniform-prefix-v1/manifest.json'}
    used=used_inputs(settings)
    states={'state':{'h':rebuilt[0],'provenance':{'document_id':docid,'position':str(positions[0]),'partition':'development','original_collection':file_binding(original)}}}
    members=[{'method_index':i,'method_id':method.method_id,'state_id':'state','sample_id':73019016,'rng_seed':73019} for i,method in enumerate(methods)]
    schedule={'blocks':[members],'used_inputs':used,'temperature_f32_bits':0x3f800000,'restart_command':'resume original sec reproduce manifest/output'}
    try:
        result=run_balanced_blocks(methods,states,schedule,out/'balanced')
        if result['status']!='complete':raise KeyboardInterrupt('unfinished representative draw; restart original reproduction')
        rows=completed_phase(out/'balanced')['statistical_input']['observations']
        if len({row['token_id'] for row in rows})!=1:raise ValueError('balanced strict token mismatch')
    finally:
        for method in methods:
            if getattr(method,'runtime',None):method.runtime.close()
    return {'state_sha256':state['sha256'],'certificate_sha256':tile['sha256'],
            'balanced_tokens':[r['token_id'] for r in rows],'original_state':record['shard'],'original_tile':first,
            'balanced_result':file_binding(out/'balanced'/'result.json')}


def validate_representative(result):
    """Reconcile actual current-prefix journals; never prepare or sample."""
    from sec.report import verified_evidence
    from sec.decode import normalize_collection
    from sec.benchmark_reports import completed_phase
    from sec.operation_recovery import _inventory
    from sec.assets import file_sha256
    collection_path=verified_evidence(result['collection'])
    collection=read_verified_json(collection_path)
    protocol=yaml.safe_load(verified_evidence(collection['protocol']).read_text())
    rows=normalize_collection(collection_path,protocol)
    if not rows or len(rows)!=result['normalized_rows']:
        raise ValueError('representative raw normalized schedule differs')
    tokens=[]
    for entry in collection['phase_reports'].values():
        for row in completed_phase(entry['directory'])['statistical_input']['observations']:
            tokens.append(row['result']['telemetry']['trajectory']['token_ids'])
    if tokens!=result['tokens']:raise ValueError('representative raw request tokens differ')
    balanced=verified_evidence(result['balanced_result'])
    observations=completed_phase(balanced.parent)['statistical_input']['observations']
    if ([row['token_id'] for row in observations]!=result['balanced_tokens']
        or len(observations)!=2 or {row['method_id'] for row in observations}!={'dense_certified','selective_gumbel'}
        or len({row['token_id'] for row in observations})!=1
        or any(row['status']!='certified' for row in observations)):
        raise ValueError('representative raw balanced pair differs')
    root=collection_path.parent.parent
    for name,expected in [('original-model-states.npz',result['state_sha256']),('original-certificate-tile.npz',result['certificate_sha256'])]:
        if file_sha256(root/name)!=expected:raise ValueError('representative rebuilt child bytes differ')
    if (result['state_sha256']!=result['original_state']['sha256']
        or result['certificate_sha256']!=result['original_tile']['sha256']):
        raise ValueError('representative original/rebuilt artifact identity differs')
    lineage=read_verified_json(verified_evidence(result['consumer_lineage']))
    if lineage['output_root']!=str(root.resolve()) or lineage['consumer']['project_root']!=str(Path.cwd().resolve()):
        raise ValueError('representative consumer output lineage differs')
    progress=list(root.rglob('progress.json'))
    if not progress or any(read_verified_json(path)['pending'] is not None for path in progress):
        raise ValueError('representative raw logical draw remains pending')
    return {'normalized_rows':len(rows),'tokens':tokens,'balanced_rows':len(observations),'pending':None}


def representative(item, out, admission):
    from sec.operation_recovery import recover_operation
    from sec.decode import decode_compare, normalize_collection
    from sec.report import verified_evidence
    from sec.reproduce import consumer_identity
    for key in ('template','state_collection'):verified_evidence(item[key])
    inputs={key:item[key] for key in ('template','state_collection')};inputs['admission']=admission
    def execute():
        path=out/'development-protocol.yaml'
        if not path.exists():path=make_development_protocol(item,out,admission)
        result=decode_compare(path,out/'integrated',out/'integrated-resume.json')
        if result['status']!='awaiting_finalization':raise KeyboardInterrupt('unfinished representative request; restart original reproduction')
        rows=normalize_collection(out/'integrated'/'collection.json',yaml.safe_load(path.read_text()))
        artifacts=model_artifacts_and_balanced(item,out,admission)
        trajectories=result['integrated']['endpoints']
        tokens=[]
        from sec.benchmark_reports import completed_phase
        for entry in read_verified_json(out/'integrated'/'collection.json')['phase_reports'].values():
            for row in completed_phase(entry['directory'])['statistical_input']['observations']:
                tokens.append(row['result']['telemetry']['trajectory']['token_ids'])
        return {'status':'complete',**artifacts,'tokens':tokens,'normalized_rows':len(rows),'endpoints':trajectories,
                'collection':file_binding(out/'integrated'/'collection.json'),'consumer_lineage':file_binding(out/'consumer-lineage.json'),
                'scope':'finite development functional rehearsal; no protected inference or warmup convergence claim'}
    identity={'item':item,'consumer':consumer_identity()}
    restart=' '.join(__import__('shlex').quote(v) for v in [sys.executable,'-m','sec','reproduce','--manifest',item['_manifest'],'--out',str(out.parent)])
    return recover_operation(execute,command='reproduce-representative',identity=identity,used_inputs=inputs,
        outputs=[out],manifest=out/'operation-resume.json',restart_command=restart,validate_completed=validate_representative)
