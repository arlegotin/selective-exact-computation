"""Development-only, document-level state reservoirs with immutable atomic shards."""
from __future__ import annotations
import gc
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import resource
import subprocess
import time
import numpy as np
from sec.artifacts import canonical_sha256, publish_atomic
from sec.assets import file_sha256, save_json, verify_file
from sec.contracts import JsonMap
from sec.data import load_documents, partition_documents, reservoir_positions


def source_binding() -> JsonMap:
    paths = sorted(Path('sec').rglob('*.py')) + [Path('requirements.lock'), Path('configs/pinned_sources.json')]
    packages = {}
    for name in ('mlx', 'mlx-lm', 'numpy', 'pyarrow', 'transformers', 'tokenizers'):
        distribution = importlib.metadata.distribution(name)
        packages[name] = {'version': distribution.version, 'RECORD_sha256': hashlib.sha256(distribution.read_text('RECORD').encode()).hexdigest()}
    return {'source_hashes': {str(p): file_sha256(p) for p in paths}, 'packages': packages}


def clean_source_commit() -> str:
    paths = ['sec', 'tests', 'configs', 'schemas', 'pyproject.toml', 'requirements.lock']
    status = subprocess.run(['git', 'status', '--porcelain', '--', *paths], text=True, capture_output=True, check=True).stdout
    if status.strip():
        raise ValueError('commit tested source/config/dependencies before real state/timing execution')
    return subprocess.run(['git', 'rev-parse', 'HEAD'], text=True, capture_output=True, check=True).stdout.strip()


def publish_state_shard(path: Path, states: np.ndarray, metadata: JsonMap) -> JsonMap:
    if states.dtype != np.float32 or states.ndim != 2 or not np.isfinite(states).all():
        raise ValueError('states must be finite canonical FP32 rows')
    buffer = io.BytesIO(); np.savez(buffer, states=states)
    payload = buffer.getvalue()
    record = {**metadata, 'sha256': hashlib.sha256(payload).hexdigest(), 'bytes': len(payload),
              'shape': list(states.shape), 'storage_dtype': 'float32', 'native_dtype': 'bfloat16'}
    sidecar = path.with_suffix('.json')
    if sidecar.exists() and json.loads(sidecar.read_text()) != record:
        raise ValueError('immutable state metadata/payload conflict')
    if path.exists():
        try:
            verify_file(path, record['sha256'], record['bytes'])
        except ValueError as error:
            raise ValueError('immutable state payload conflict') from error
    else:
        publish_atomic(path, payload, record['sha256'])
    save_json(sidecar, record)
    return record


def read_state_shard(path: Path, record: JsonMap) -> np.ndarray:
    verify_file(path, record['sha256'], record['bytes'])
    with np.load(path, allow_pickle=False) as shard:
        states = shard['states']
    if states.dtype != np.float32 or list(states.shape) != record['shape'] or not np.isfinite(states).all():
        raise ValueError('invalid state shard')
    return states


def select_development_documents(documents: list[JsonMap], settings: JsonMap) -> list[JsonMap]:
    selected = []
    for dataset, source_split, count in (('wikitext','train',settings['document_allocation']['wikitext_train']),
                                         ('wikitext','validation',None), ('human_eval','all',None),
                                         ('gsm8k','train',settings['document_allocation']['gsm8k_train'])):
        candidates = sorted((d for d in documents if d['dataset']==dataset and d['source_split']==source_split), key=lambda d:d['id'])
        if settings.get('collection_profile') == 'adapter_smoke':
            count = 2
        positions = range(len(candidates)) if count is None else reservoir_positions(len(candidates),count,settings['selection_seed'],f'{dataset}/{source_split}')
        selected.extend(candidates[index] for index in positions)
    return selected


def _partition_manifest(partitions, raw_documents):
    return {'policy_version':'sec-v1', 'raw_counts':{dataset:sum(d['dataset']==dataset for d in raw_documents) for dataset in ('wikitext','human_eval','gsm8k')},
            'partitions':{split:[{'id':d['id'],'dataset':d['dataset'],'source_split':d['source_split'],
                                      'text_sha256':hashlib.sha256(d['text'].encode()).hexdigest()} for d in partitions[split]] for split in ('development','protected')},
            'exclusions':partitions['exclusions'], 'protected_outcomes':'sealed; membership/text hashes only; no model or head evaluation'}


def collect_states(config: JsonMap, split: str) -> JsonMap:
    if split != 'development':
        raise ValueError('only development state collection is permitted before protocol freeze; protected outcomes sealed')
    settings = config['workload']
    capacity = settings.get('allocator_cache_limit_bytes')
    if capacity is not None and (type(capacity) is not int or capacity < 0):
        raise ValueError('preprocessing cache capacity must be a nonnegative integer byte count')
    import mlx.core as mx
    previous = mx.set_cache_limit(capacity) if capacity is not None else None
    started = time.perf_counter_ns()
    before = system_resource_snapshot()
    try:
        result = _collect_states(config, split)
        progress_path = Path(result['path'])
        progress = json.loads(progress_path.read_text())
        runtime = {'wall_elapsed_ns': time.perf_counter_ns()-started,
                   'allocator_cache_limit_bytes': capacity if capacity is not None else 'backend_default',
                   'previous_allocator_cache_limit_bytes': previous if previous is not None else 'unchanged',
                   'system_before': before, 'system_after': system_resource_snapshot(),
                   'scope': 'collection call including source validation, loading, body/state work and model release; CLI startup excluded',
                   'ambient_limit': 'system-wide pressure/paging/swap include unrelated activity'}
        progress.setdefault('runtime_history', []).append(runtime)
        save_json(progress_path, progress)
        result['wall_elapsed_ns'] = runtime['wall_elapsed_ns']
        return result
    finally:
        if previous is not None:
            mx.set_cache_limit(previous)


def system_resource_snapshot() -> JsonMap:
    result = {}
    for name, command in (('memory_pressure', ['memory_pressure', '-Q']),
                          ('vm_stat', ['vm_stat']), ('swap', ['sysctl', 'vm.swapusage'])):
        observed = subprocess.run(command, text=True, capture_output=True)
        result[name] = {'returncode': observed.returncode, 'stdout': observed.stdout, 'stderr': observed.stderr}
    return result


def _collect_states(config: JsonMap, split: str) -> JsonMap:
    from sec.config import load_config
    from sec.model_adapter import ModelAdapter
    import mlx.core as mx
    settings = config['workload']
    source_commit = clean_source_commit()
    binding = source_binding()
    assets = load_config(Path(settings['assets_config']))['assets']
    manifest_root = Path(assets['manifest_root'])
    raw_documents = load_documents(manifest_root)
    partitions = partition_documents(raw_documents, {'deduplicate':True})
    partition_manifest = _partition_manifest(partitions,raw_documents)
    save_json(manifest_root/'partitions.json', partition_manifest)
    selected = select_development_documents(partitions['development'], settings)
    root = Path(settings['state_root']); root.mkdir(parents=True,exist_ok=True)
    identity = {'config_sha256':canonical_sha256(config),'source_binding':binding,'partition_sha256':canonical_sha256(partition_manifest),
                'selected_document_ids':[d['id'] for d in selected]}
    progress_path = root/'collection.json'
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress['identity'] != identity:
            raise ValueError('immutable collection source/config identity changed; choose a new collection destination')
    else:
        progress = {'status':'running','identity':identity,'source_commit':source_commit,'models':{},
                    'profile':settings['collection_profile'],'split':'development','chunk_tokens':settings['initial_context_tokens'],
                    'kv_policy':'fresh native BF16 cache per <=2048-token chunk; no cross-chunk KV; same document ID',
                    'selection_policy':'seeded Algorithm R; document and positions independent of logits',
                    'positions_per_document':settings['positions_per_document'],
                    'allocator_cache_limit_bytes':settings.get('allocator_cache_limit_bytes','backend_default')}
    progress['status']='running'; save_json(progress_path,progress)
    for model_name in ('smol','qwen'):
        model_started = time.perf_counter_ns()
        model_progress = progress['models'].setdefault(model_name,{'documents':{},'status':'running'})
        adapter = ModelAdapter.load(manifest_root/f'{model_name}.json')
        model_progress['source_identity'] = adapter.source_identity
        model_progress['source_equivalence'] = adapter.check_equivalence()
        mx.reset_peak_memory()
        for document in selected:
            identity_id = document['id']
            shard_name = hashlib.sha256(identity_id.encode()).hexdigest()
            path = root/model_name/f'{shard_name}.npz'
            existing = model_progress['documents'].get(identity_id)
            if existing is not None:
                read_state_shard(path,existing['shard'])
                continue
            tokens = adapter.encode(document['text'])
            positions = reservoir_positions(len(tokens),settings['positions_per_document'],settings['selection_seed'],identity_id)
            chosen = {}
            body_records = []
            for start in range(0,len(tokens),settings['initial_context_tokens']):
                chunk = tokens[start:start+settings['initial_context_tokens']]
                local_positions = [p-start for p in positions if start<=p<start+len(chunk)]
                # The reservoir is fixed before body evaluation. Chunks without selected
                # states need no inference because the initial profile resets every KV.
                if not local_positions:
                    continue
                ids = mx.array([chunk],dtype=mx.int32); mx.eval(ids); mx.synchronize()
                cache = adapter.new_cache()
                began = time.perf_counter_ns()
                hidden = adapter.final_hidden(ids,cache)
                mx.eval(hidden); mx.synchronize()
                elapsed = time.perf_counter_ns()-began
                if hidden.dtype != mx.bfloat16:
                    raise ValueError('native body changed hidden dtype')
                rows = hidden[0,mx.array(local_positions)].astype(mx.float32)
                mx.eval(rows)
                host = np.array(rows)
                for index,position in enumerate(local_positions):
                    chosen[start+position]=host[index]
                body_records.append({'chunk_start':start,'chunk_tokens':len(chunk),'body_ns':elapsed,'kv_reset':True})
                del hidden,rows,host,cache
            states = np.stack([chosen[p] for p in positions])
            metadata = {'document_id':identity_id,'dataset':document['dataset'],'source_split':document['source_split'],
                        'model_revision':adapter.manifest['revision'],'checkpoint_sha256':adapter.manifest['weight_sha256'],
                        'tokenizer_sha256':adapter.manifest['files']['tokenizer.json']['sha256'],
                        'body_source_sha256':adapter.source_identity['model_class_sha256'],
                        'source_binding_sha256':canonical_sha256(binding),'text_sha256':hashlib.sha256(document['text'].encode()).hexdigest(),
                        'token_ids_sha256':hashlib.sha256(np.array(tokens,dtype='<i4').tobytes()).hexdigest(),
                        'position':list(positions),'token_count':len(tokens),'bos_policy':adapter.source_identity['bos_policy'],
                        'chunk_tokens':settings['initial_context_tokens'],'kv_reset_per_chunk':True}
            shard = publish_state_shard(path,states,metadata)
            model_progress['documents'][identity_id]={'path':str(path),'shard':shard,'body_timing':body_records}
            maximum_cached = max(model_progress.get('resource',{}).get('mlx_cache_observed_max_bytes',0),mx.get_cache_memory())
            model_progress['resource']={'mlx_peak_bytes':mx.get_peak_memory(),'mlx_active_bytes':mx.get_active_memory(),
                                       'mlx_cache_observed_max_bytes':maximum_cached,
                                       'mlx_cache_bytes':mx.get_cache_memory(),'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
            save_json(progress_path,progress)
        model_progress['wall_elapsed_ns']=time.perf_counter_ns()-model_started
        model_progress['status']='complete'; save_json(progress_path,progress)
        del adapter; gc.collect(); mx.clear_cache()
        model_progress['post_release_resources']={'mlx_active_bytes':mx.get_active_memory(),'mlx_cache_bytes':mx.get_cache_memory()}
        save_json(progress_path,progress)
    if source_binding() != binding:
        raise RuntimeError('source/dependencies changed during state collection')
    progress['status']='complete';save_json(progress_path,progress)
    return {'status':'complete','path':str(progress_path),'documents_per_model':len(selected),
            'states_per_model':{m:sum(len(d['shard']['position']) for d in p['documents'].values()) for m,p in progress['models'].items()},
            'partition_sha256':identity['partition_sha256']}


def compare_state_collections(reference_path: Path, candidate_path: Path) -> JsonMap:
    """Establish that a capacity-policy change preserved every selected target."""
    reference, candidate = (json.loads(Path(p).read_text()) for p in (reference_path, candidate_path))
    for profile in (reference, candidate):
        if profile['status'] != 'complete' or profile['split'] != 'development':
            raise ValueError('comparison requires complete development collections')
    if reference['identity']['partition_sha256'] != candidate['identity']['partition_sha256'] or reference['models'].keys() != candidate['models'].keys():
        raise ValueError('collection partition/model target changed')
    target_fields = ('document_id','checkpoint_sha256','tokenizer_sha256','body_source_sha256','text_sha256',
                     'token_ids_sha256','position','token_count','bos_policy','chunk_tokens','kv_reset_per_chunk')
    models = {}
    for model, original in reference['models'].items():
        left, right = original['documents'], candidate['models'][model]['documents']
        if left.keys() != right.keys():
            raise ValueError('selected document target changed')
        states = 0
        payload_hashes_equal = True
        for identity_id, source in left.items():
            proposed = right[identity_id]
            if any(source['shard'][field] != proposed['shard'][field] for field in target_fields):
                raise ValueError(f'token/position/body target changed: {model}/{identity_id}')
            source_states = read_state_shard(Path(source['path']),source['shard'])
            proposed_states = read_state_shard(Path(proposed['path']),proposed['shard'])
            if source_states.shape != proposed_states.shape or not np.array_equal(source_states.view(np.uint32),proposed_states.view(np.uint32)):
                raise ValueError(f'bitwise hidden state target changed: {model}/{identity_id}')
            states += source_states.shape[0]
            payload_hashes_equal &= source['shard']['sha256'] == proposed['shard']['sha256']
        models[model] = {'documents':len(left),'states':states,'token_position_body_metadata_equal':True,
                         'npz_payload_sha256_equal':payload_hashes_equal}
    return {'status':'verified','reference':str(reference_path),'candidate':str(candidate_path),
            'bitwise_state_payloads_equal':True,'models':models,
            'reference_identity_sha256':canonical_sha256(reference['identity']),
            'candidate_identity_sha256':canonical_sha256(candidate['identity'])}
