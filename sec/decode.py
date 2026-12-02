"""Integrated-owned collection and strict trajectory verification.

Component confirmation owns the sole complete-family inference. This producer
publishes verified owned cells only; replication has its own protocol/lineage.
All relative locators resolve from project cwd, never the manifest directory.
"""
from itertools import groupby
import gc
import json
from pathlib import Path
import sys
import numpy as np
import yaml
from sec.analysis import KEYS
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.assets import file_sha256
from sec.contracts import JsonMap, SampleResult
from sec.resume import file_binding, resolve_hidden, verify_used_inputs
from sec.decode_runtime import DecodeMethod, MLXBody, validate_workload, step_identity, prefill_chunks


def compare_trajectories(dense: JsonMap, selective: JsonMap) -> JsonMap:
    """Locate earliest token/history/body/live-KV/tape difference, zero based.

    The minimal public fixture needs only tokens/body/KV; richer consumers must
    supply identical evidence fields on both sides. Missing/misaligned fields
    cannot establish verified identity.
    """
    fields = ['token_ids', 'body_hashes', 'kv_hashes']
    fields += [k for k in ('history_hashes', 'tape_ids', 'kv_offsets') if k in dense or k in selective]
    if any(value is None for trace in (dense,selective) for field in ('body_hashes','kv_hashes') for value in trace.get(field,[])):
        raise ValueError('missing body/KV fingerprint cannot prove identity')
    length = max(len(dense.get('token_ids', [])), len(selective.get('token_ids', [])))
    for step in range(length):
        for field in fields:
            a, b = dense.get(field, []), selective.get(field, [])
            if step >= len(a) or step >= len(b) or a[step] != b[step]:
                return {'matches':False, 'first_divergent_step':step, 'field':field,
                        'dense':a[step] if step < len(a) else None,
                        'selective':b[step] if step < len(b) else None}
    for field in ('termination', 'workload'):
        if dense.get(field) != selective.get(field):
            return {'matches':False, 'first_divergent_step':length, 'field':field}
    if not length or any(len(dense.get(f, [])) != length or len(selective.get(f, [])) != length for f in fields):
        raise ValueError('complete trajectory evidence required')
    return {'matches':True, 'first_divergent_step':None, 'field':None}



def validate_decode_definitions(protocol):
    """Shared validator used by both protocol/freeze entry points."""
    runner = protocol['runner']
    for contrast, spec in runner['contrasts'].items():
        if spec['collector'] != 'integrated_decode':
            if 'decode_workload' in spec:raise ValueError('head collector cannot define decode workload')
            continue
        # Historical low-level synthetic component fixtures remain readable.
        if 'decode_workload' not in spec:
            if runner['mode']=='protected':raise ValueError('integrated decode workload required before freeze')
            continue
        policy = spec['decode_workload']; validate_workload(policy)
        definition = protocol['contrasts'][contrast]
        role = 'complete_body_step' if policy['kind']=='body_interleaved' else 'complete_request'
        if definition['measurement_role'] != role:
            raise ValueError('actual integrated endpoint measurement role mismatch')
        if definition['endpoint'] != role+':'+policy['kind']:
            raise ValueError('concrete integrated endpoint differs from executable boundary')
    if protocol['phase']=='replication':
        from sec.replication import validate_protocol
        validate_protocol(protocol)
    elif runner.get('decode_lineage','primary')!='primary':raise ValueError('replication requires its separate protocol phase')
    validate_draw_addresses(protocol)


def validate_draw_addresses(protocol):
    """Reserve the declared finite direct-head/request/step/warmup tape map.

    Shared runner/freeze validation calls this before either owner can evaluate
    a body. Source/token numerical validation remains the separate preflight.
    """
    addresses={}
    def reserve(address,logical):
        if address in addresses and addresses[address]!=logical:raise ValueError('joint request/step tape address collision')
        addresses[address]=logical
    from sec.confirm import sample_identity
    for row in protocol['analysis']['schedule']:
        model=protocol['contrasts'][row['contrast_id']]['model']
        logical=(model,row['document_id'],str(row['position']),row['tape_id'])
        spec=protocol['runner']['contrasts'][row['contrast_id']]
        parent=sample_identity(protocol,row)
        if spec['collector']=='component_head':reserve(parent,('component',*logical))
        elif 'decode_workload' in spec:
            for step in range(spec['decode_workload']['max_new_tokens']):reserve(step_identity(parent,step),('confirmation',*logical,step))
    for contrast,spec in protocol['runner']['contrasts'].items():
        if spec['collector']!='integrated_decode' or 'decode_workload' not in spec:continue
        # Historical low-level development fixtures may use opaque state metadata.
        # Actual integrated preparation independently requires closed v2 plans.
        try:warm=json.loads(Path(spec['warmup_state_manifest']).read_text())
        except json.JSONDecodeError:continue
        if warm.get('format')!='sec-frozen-token-states-v2':continue
        for item in warm['states']:
            model=protocol['contrasts'][contrast]['model']
            parent=int(canonical_sha256(['pilot-draw-v1',model,item['document_id'],item['position'],0])[:16],16)
            for step in range(spec['decode_workload']['max_new_tokens']):
                reserve(step_identity(parent,step),('warmup',model,item['document_id'],item['position'],0,step))


def planned_states(protocol, contrast, *, encode=None, source_identity=None):
    from sec.token_plan import validate_token_plan
    spec = protocol['runner']['contrasts'][contrast]
    plan = json.loads(Path(spec['state_manifest']).read_text())
    required = {(r['document_id'], str(r['position'])) for r in protocol['analysis']['schedule'] if r['contrast_id']==contrast}
    model = json.loads(Path(spec['model_manifest']).read_text())
    return validate_token_plan(plan, protocol['contrasts'][contrast], required,
        encode=encode, vocabulary_size=model['V'], source_identity=source_identity,
        partition='development' if protocol['runner']['mode']=='development_rehearsal' else 'protected')


def validate_decode(protocol):
    """Every integrated plan/admission is checked before the first model/body."""
    from sec.confirm import preflight_contrast
    from sec.model_adapter import ModelAdapter
    validate_decode_definitions(protocol)
    if any(spec['collector']=='integrated_decode' and 'decode_workload' not in spec for spec in protocol['runner']['contrasts'].values()):raise ValueError('executable decode workload required')
    for contrast, spec in protocol['runner']['contrasts'].items():
        if spec['collector'] != 'integrated_decode':continue
        if 'decode_workload' not in spec:raise ValueError('executable decode workload required')
        preflight_contrast(protocol, contrast)
        model = json.loads(Path(spec['model_manifest']).read_text())
        plan = json.loads(Path(spec['state_manifest']).read_text())
        from sec.token_plan import validate_plan_shape
        validate_plan_shape(plan)
        source = plan['source_identity']
        if (source['checkpoint_sha256'] != model['weight_sha256']
            or source['tokenizer_sha256'] != model['files']['tokenizer.json']['sha256']
            or source['model_class_sha256'] != file_sha256(Path(source['model_class_source']))):
            raise ValueError('decode plan original model/source target changed')
        encoder=ModelAdapter.load_encoder(Path(spec['model_manifest']))
        policy=spec['decode_workload']
        if set(policy['eos_token_ids'])!=set(encoder.eos_token_ids) or policy['context_limit']>encoder.model_context_limit:
            raise ValueError('frozen EOS/context differs from actual original tokenizer/model')
        planned = planned_states(protocol, contrast, encode=encoder)
        for item in planned:
            prefill_chunks(policy, len(item['input_ids']))
        from sec.token_plan import validate_token_plan
        warm=json.loads(Path(spec['warmup_state_manifest']).read_text())
        required={(p['document_id'],p['position']) for p in warm['states']}
        validated=validate_token_plan(warm,protocol['contrasts'][contrast],required,encode=encoder,vocabulary_size=model['V'],source_identity=source,partition='development')
        for item in validated:
            prefill_chunks(policy, len(item['input_ids']))



def prepare_contrast(protocol, contrast, out):
    """Prepare original targets after shared admission; no protected body preflight."""
    from sec.confirm import preflight_contrast
    from sec.model_adapter import ModelAdapter
    from sec.methods import prepare_method
    from sec.oracles import CpuHeadOracle
    from sec.pilot_measurement import ConstantDispatch
    from sec.benchmark_study import resources
    from sec.collect_states import clean_source_commit
    clean_source_commit()
    spec = protocol['runner']['contrasts'][contrast]
    asset, admission = preflight_contrast(protocol, contrast)
    adapter = ModelAdapter.load(Path(spec['model_manifest']))
    planned = planned_states(protocol, contrast, encode=adapter.encode, source_identity=adapter.source_identity)
    policy = spec['decode_workload']
    config = json.loads((Path(adapter.manifest['directory'])/'config.json').read_text())
    if policy['context_limit'] > config['max_position_embeddings'] or set(policy['eos_token_ids']) != adapter.tokenizer.eos_token_ids:
        raise ValueError('frozen context/EOS differs from original model/tokenizer')
    states = {canonical_sha256([p['document_id'],p['position']]):{'h':np.asarray(p['input_ids'],dtype=np.int32),
        'provenance':{**p['provenance'],'token_plan':file_binding(Path(spec['state_manifest']))}} for p in planned}
    oracle = CpuHeadOracle(asset, prepare_sketch=True); oracle.adapter = adapter
    body = MLXBody(adapter); methods = []; runtimes = {}
    for name, configuration in spec['method_configs'].items():
        underlying = name.removeprefix('constant_dispatch/')
        if underlying=='D0':underlying='native_dense'
        cfg = {**configuration,'temperature_f32_bits':int(protocol['contrasts'][contrast]['temperature_f32_bits'],16),
            'qualification_manifest':spec['admission_manifest'],'qualification_id':admission['qualification_id']}
        head = prepare_method(underlying, asset, cfg, oracle)
        if name.startswith('constant_dispatch/'):head = ConstantDispatch(head)
        if head.method_id != name:raise ValueError('prepared head ID differs from frozen method')
        runtime = getattr(head, 'runtime', None)
        if runtime is not None:runtimes[id(runtime)] = runtime
        method=DecodeMethod(head,body,policy,journal=Path(out)/'requests'/name)
        method.config['producer_protocol']={'protocol_id':protocol['protocol_id'],'analysis_sha256':canonical_sha256(protocol['analysis'])}
        methods.append(method)
    # Warmup is an actual complete request on a separately bound DEVELOPMENT plan.
    from sec.token_plan import validate_token_plan
    warm_plan = json.loads(Path(spec['warmup_state_manifest']).read_text())
    required = {(p['document_id'],p['position']) for p in warm_plan['states']}
    warm = validate_token_plan(warm_plan,protocol['contrasts'][contrast],required,encode=adapter.encode,
        vocabulary_size=asset.V,source_identity=adapter.source_identity,partition='development')
    warm_states = {canonical_sha256([p['document_id'],p['position']]):{'h':np.asarray(p['input_ids'],dtype=np.int32),
        'provenance':p['provenance']} for p in warm}
    for value in warm_states.values():
        prefill_chunks(policy, len(value['h']))
    def close():
        for method in methods:method.synchronize();method._hidden=method._cache=None
        for runtime in runtimes.values():runtime.close()
        import mlx.core as mx
        gc.collect();mx.clear_cache()
    def resource_snapshot():
        caches=[layer for method in methods for layer in (method._cache or [])]
        return resources(asset,oracle,runtimes=tuple(runtimes.values()),kv=caches)
    for method in methods:method.resource_snapshot=resource_snapshot
    metadata = {'resource_scope':'setup before any request KV; peaks are process cumulative',
        'resources':resources(asset,oracle,runtimes=tuple(runtimes.values())),
        'asset':file_binding(asset.manifest_path),'admission':file_binding(Path(spec['admission_manifest'])),
        'body_source':adapter.source_identity,'streams':['explicit default GPU','explicit default CPU preserving bridge','synchronous retained Metal queue'],
        'boundary':'same body calls/required final projection positions; no unused prefix vocabulary projections'}
    return tuple(methods),states,warm_states,metadata,close


def evaluate_only(protocol,contrast,methods,states,directory):
    """Separate durable same-tape correctness blocks, with original-draw recovery."""
    from sec.confirm import sample_identity
    from sec.benchmark import run_balanced_blocks
    definition=protocol['contrasts'][contrast]
    selected={}
    for row in protocol['analysis']['schedule']:
        if row['contrast_id']==contrast:
            key=(row['document_id'],row['position'],row['tape_id'],row['method_id'])
            selected.setdefault(key,row)
    indices={m.method_id:i for i,m in enumerate(methods)}
    blocks=[]
    for _,group in groupby(selected.values(),key=lambda r:(r['document_id'],r['position'],r['tape_id'])):
        blocks.append([{**r,'method_index':indices[r['method_id']],
            'state_id':canonical_sha256([r['document_id'],r['position']]),'sample_id':sample_identity(protocol,r),
            'rng_seed':protocol['runner']['rng_seed'],'regime':definition['regime']} for r in group])
    schedule={'blocks':blocks,'used_inputs':protocol['runner']['used_inputs'],
        'temperature_f32_bits':int(definition['temperature_f32_bits'],16),
        'restart_command':'resume confirm-decode with original protocol/output envelope',
        'scope':'separate full body/KV/history correctness replay; excluded from primary latency'}
    before_resources=methods[0].resource_snapshot() if hasattr(methods[0],'resource_snapshot') else None
    original=[(m.diagnostic,m.config) for m in methods]
    for method in methods:
        method.diagnostic=True;method.config={**method.config,'diagnostic':True}
    try:
        result=run_balanced_blocks(methods,states,schedule,Path(directory)/'correctness')
        if result['status']!='complete':raise KeyboardInterrupt('diagnostic draw retained in correctness/progress.json; resume original request')
        records={}
        for row in result['statistical_input']['observations']:
            key=canonical_sha256([row['document_id'],row['position'],row['tape_id'],row['method_id']])
            records[key]=row['result']['telemetry']['trajectory']
    finally:
        for method,(diagnostic,config) in zip(methods,original):method.diagnostic=diagnostic;method.config=config
    path=Path(directory)/'evaluation-only.json'
    after_resources=methods[0].resource_snapshot() if hasattr(methods[0],'resource_snapshot') else None
    from sec.operation_recovery import _inventory
    request_journals=_inventory([Path(directory)/'requests'])
    publish_json(path,{'scope':schedule['scope'],'selection_or_tuning_access':False,
        'request_journals':request_journals,
        'resources_after_measured_before_correctness':before_resources,'resources_after_correctness':after_resources,
        'resource_scope':'retained live caches at these boundaries; allocator/process peaks are cumulative, not isolated request maxima',
        'result':file_binding(Path(directory)/'correctness'/'result.json'),'trajectories':records})
    return file_binding(path)


def verify_trajectory(trace, row, protocol, diagnostic=False, *, binding=None, planned=None):
    from sec.confirm import sample_identity
    spec = protocol['runner']['contrasts'][row['contrast_id']];policy = spec['decode_workload']
    tokens = trace['token_ids'];n = len(tokens)
    chunks = trace.get('prefill_chunk_lengths', policy.get('prefill_chunk_lengths'))
    if not chunks:raise ValueError('missing resolved prefill segmentation')
    prompt_len = sum(chunks)
    if chunks != prefill_chunks(policy, prompt_len):raise ValueError('trajectory segmentation differs')
    if planned is not None and prompt_len != len(planned['input_ids']):raise ValueError('trajectory prompt length differs')
    model=json.loads(Path(spec['model_manifest']).read_text())
    if any(type(t) is not int or not 0<=t<model['V'] for t in tokens):raise ValueError('trajectory token outside original support')
    if trace['workload'] != policy or n < 1 or n > policy['max_new_tokens']:
        raise ValueError('trajectory workload/length mismatch')
    for field in ('body_hashes','kv_hashes','history_hashes','tape_ids','kv_offsets','step_times'):
        if len(trace[field]) != n:raise ValueError('incomplete per-step evidence')
    sample = sample_identity(protocol,row)
    for step in range(n):
        if trace['tape_ids'][step] != {'sample_id':step_identity(sample,step),'rng_seed':protocol['runner']['rng_seed'],
            'temperature_f32_bits':int(protocol['contrasts'][row['contrast_id']]['temperature_f32_bits'],16)}:
            raise ValueError('per-step original tape mismatch')
        if trace['kv_offsets'][step] != prompt_len+step:raise ValueError('KV prediction phase mismatch')
        if diagnostic and any(not trace[f][step] for f in ('body_hashes','kv_hashes','history_hashes')):
            raise ValueError('missing diagnostic body/KV/history evidence')
    accepted=[]
    for record_binding in trace['step_records']:
        if file_binding(Path(record_binding['path']))!=record_binding:raise ValueError('request step bytes changed')
        event=read_verified_json(record_binding['path'])
        parent=event['parent']
        if file_binding(Path(parent['path']))!=parent:raise ValueError('request parent bytes changed')
        request=read_verified_json(parent['path'])
        if request['policy']!=policy or request['identity']!={'sample_id':sample,'rng_seed':protocol['runner']['rng_seed'],'temperature_f32_bits':int(protocol['contrasts'][row['contrast_id']]['temperature_f32_bits'],16)}:raise ValueError('request parent identity changed')
        if binding is not None:
            target=canonical_sha256({'head':request['head_binding'],'body':request['body_source'],'policy':request['policy']})
            if target!=binding['owned_target'] or request['producer_protocol']!=binding['config'].get('producer_protocol'):raise ValueError('request original head/body/protocol binding changed')
        if request.get('prefill_chunk_lengths', policy.get('prefill_chunk_lengths')) != chunks:raise ValueError('request parent segmentation changed')
        if planned is not None and (request['prompt_ids']!=planned['input_ids'] or request['body_source']!=planned['provenance']['model_source_identity']):raise ValueError('request source/prompt binding changed')
        if event['phase']=='accepted':
            if event['step']!=len(accepted) or event['step_identity']!=trace['tape_ids'][len(accepted)]:raise ValueError('accepted step history changed')
            accepted.append(event['token_id'])
    if accepted!=tokens:raise ValueError('durable accepted sequence differs from trajectory')
    eos = [i for i,t in enumerate(tokens) if t in policy['eos_token_ids']]
    expected = ('natural_eos' if eos and policy['kind']=='natural_eos' else
        ('fixed_work_complete' if policy['kind']!='natural_eos' else 'length_censored') if n==policy['max_new_tokens'] else 'context_censored')
    if trace['termination'] != expected or trace['sampled_eos_steps'] != eos:
        raise ValueError('EOS/censor workload policy mismatch')
    if policy['kind']=='natural_eos' and eos and eos[0]!=n-1:raise ValueError('generation continued after natural EOS')
    if expected=='context_censored' and prompt_len+n!=policy['context_limit']+1:raise ValueError('premature context censoring')
    if prompt_len+n-1>policy['context_limit']:raise ValueError('body exceeded frozen context')


def phase_rows(directory,protocol,contrast,expected):
    from sec.benchmark_reports import completed_phase
    from sec.confirm import history_eligibility,sample_identity
    result = completed_phase(directory);manifest = read_verified_json(Path(directory)/'resume.json')
    definition = protocol['contrasts'][contrast];spec = protocol['runner']['contrasts'][contrast]
    planned = {(p['document_id'],p['position']):p for p in planned_states(protocol,contrast)}
    diagnostic_record = read_verified_json(Path(directory)/'evaluation-only.json')
    from sec.operation_recovery import _inventory
    if _inventory([Path(directory)/'requests'])!=diagnostic_record['request_journals']:raise ValueError('request journal bytes/coverage changed')
    if file_binding(Path(diagnostic_record['result']['path']))!=diagnostic_record['result']:raise ValueError('correctness result bytes changed')
    diagnostic_result=completed_phase(Path(directory)/'correctness')
    diagnostics={}
    for diagnostic_row in diagnostic_result['statistical_input']['observations']:
        dkey=canonical_sha256([diagnostic_row['document_id'],diagnostic_row['position'],diagnostic_row['tape_id'],diagnostic_row['method_id']])
        if dkey in diagnostics:raise ValueError('duplicate diagnostic trajectory')
        diagnostics[dkey]=diagnostic_row['result']['telemetry']['trajectory']
    if diagnostics!=diagnostic_record['trajectories']:raise ValueError('correctness summary differs from raw journal')
    bykey = {};paired = {};normalized = []
    for row in result['statistical_input']['observations']:
        raw = dict(row);digest = raw.pop('raw_record_sha256')
        if canonical_sha256(raw)!=digest:raise ValueError('raw decode hash mismatch')
        key = tuple(row[k] for k in KEYS)
        if key in bykey:raise ValueError('duplicate integrated cell')
        reference = manifest['hidden_states'][row['state_id']];ids = resolve_hidden(reference,directory)
        item = planned[(row['document_id'],str(row['position']))]
        if ids.tolist()!=item['input_ids'] or reference['producer_provenance']!={**item['provenance'],'token_plan':file_binding(Path(spec['state_manifest']))}:
            raise ValueError('decode source/prompt provenance mismatch')
        native = definition['comparison_role']=='native_practical' and row['method_id']==definition['baseline_id']
        if (row['status'],row['guarantee']) != (('native_finite','empirical_only') if native else ('certified','certified_real_head')):
            raise ValueError('decode head guarantee mismatch')
        if not native and row['result']['certificate_id']!=spec['certificate_id']:raise ValueError('decode head certificate mismatch')
        if row['sample_id']!=sample_identity(protocol,row) or row['rng_seed']!=protocol['runner']['rng_seed'] or row['temperature_f32_bits']!=int(definition['temperature_f32_bits'],16):
            raise ValueError('decode original identity mismatch')
        if row['record_kind']!='complete_integrated_request' or row['regime']!=definition['regime']:
            raise ValueError('integrated boundary/regime mismatch')
        trace = row['result']['telemetry']['trajectory']
        binding=manifest['method_bindings'][row['method_index']]
        verify_trajectory(trace,row,protocol,binding=binding,planned=item)
        dkey = canonical_sha256([row['document_id'],row['position'],row['tape_id'],row['method_id']])
        diagnostic = diagnostics[dkey];verify_trajectory(diagnostic,row,protocol,diagnostic=True,binding=binding,planned=item)
        if trace['token_ids']!=diagnostic['token_ids'] or trace['tape_ids']!=diagnostic['tape_ids']:
            raise ValueError('timed and diagnostic trajectories differ')
        paired.setdefault(key[:-1],[]).append(diagnostic);bykey[key]=row
    expected_keys = [tuple(row[k] for k in KEYS) for row in expected]
    if set(bykey)!=set(expected_keys):raise ValueError('integrated exact owned schedule mismatch')
    if definition['comparison_role']=='strict_same_tape':
        for traces in paired.values():
            if len(traces)!=2 or not compare_trajectories(*traces)['matches']:raise ValueError('strict full trajectory/body/KV mismatch')
    for key in expected_keys:
        row = bykey[key]
        normalized.append({**{k:row[k] for k in KEYS},'protocol_id':protocol['protocol_id'],
            'input_sha256':protocol['analysis']['input_sha256'],'workload_role':definition['measurement_role'],
            'comparison_role':definition['comparison_role'],'status':'complete','correct':True,
            'elapsed_us':row['elapsed_ns']/1000,'elapsed_lower_us':row['elapsed_ns']/1000,
            'partial_effort':False,'lineage_sha256':row['raw_record_sha256']})
    return normalized,history_eligibility(directory,protocol)


def decode_compare(protocol: Path, out: Path, resume_manifest: Path | None = None) -> JsonMap:
    from sec.confirm import _collect,_admit,collection_restart_command
    protocol=Path(protocol).resolve();out=Path(out).resolve()
    if resume_manifest is not None:resume_manifest=Path(resume_manifest).resolve()
    document=yaml.safe_load(Path(protocol).read_text())
    if document.get('phase')=='replication':
        _admit(document,Path(protocol))
        from sec.replication import admit_session
        admission=admit_session(document)
        if admission['status'] not in ('ready','development_only'):
            restart=collection_restart_command(protocol,out,resume_manifest,owner='decode')
            return {'status':admission['status'],'session_admission':admission,'analysis':None,'restart_command':restart}
    return _collect(protocol,out,resume_manifest,backend=sys.modules[__name__])


def normalize_collection(collection_path, full_protocol):
    """Verify integrated primary-owned cells; replication cannot enter union."""
    return _normalize_collection(collection_path,full_protocol,'primary')


def normalize_replication_collection(collection_path,full_protocol):
    """Verify only the separate selected integrated replication lineage."""
    return _normalize_collection(collection_path,full_protocol,'replication')


def _normalize_collection(collection_path, full_protocol,lineage):
    from sec.confirm import _admit,executable_hashes,verify_phase_records,verify_warmup
    collection_path = Path(collection_path);collection = read_verified_json(collection_path)
    if collection.get('lineage','primary')!=lineage:raise ValueError('replication cannot enter primary union or another lineage')
    if collection['format']!='sec-decode-collection-v1' or collection['owner']!='decode':raise ValueError('not an integrated collection')
    binding = collection['protocol'];producer_path = Path(binding['path'])
    if file_binding(producer_path)!=binding:raise ValueError('decode producer protocol changed')
    producer = yaml.safe_load(producer_path.read_text());_admit(producer,producer_path)
    if producer['runner']['mode']!='protected':validate_decode(producer)
    if file_binding(Path(collection['resume_manifest']['path']))!=collection['resume_manifest']:raise ValueError('decode original producer envelope bytes changed')
    envelope=read_verified_json(collection['resume_manifest']['path'])
    for key in ('producer_source_commit','executable_hashes','used_inputs','protocol'):
        if envelope[key]!=collection[key]:raise ValueError('decode original producer envelope changed: '+key)
    if Path(envelope['out']).resolve()!=collection_path.parent.resolve():raise ValueError('decode original producer destination changed')
    if producer['runner'].get('decode_lineage','primary')!=lineage:raise ValueError('producer replication lineage changed')
    if producer['analysis']!=full_protocol['analysis'] or producer['contrasts']!=full_protocol['contrasts']:
        raise ValueError('different study/analysis/contrast definitions cannot join')
    for name in ('study_id','contrasts','rng_seed','collection_roots'):
        if producer['runner'][name]!=full_protocol['runner'][name]:raise ValueError('decode collection definition changed')
    if producer['runner']['owner']!='decode' or collection['study_id']!=producer['runner']['study_id']:raise ValueError('decode producer owner/study mismatch')
    if collection_path.resolve()!=(Path(producer['runner']['collection_roots']['decode'])/'collection.json').resolve():
        raise ValueError('decode collection root differs; explicit consumer lineage required')
    if collection['executable_hashes']!=executable_hashes() or collection['used_inputs']!=producer['runner']['used_inputs']:
        raise ValueError('decode executable/used-input identity changed')
    verify_used_inputs(collection)
    owned = [r for r in producer['analysis']['schedule'] if producer['runner']['contrasts'][r['contrast_id']]['collector']=='integrated_decode']
    if collection['owned_schedule_sha256']!=canonical_sha256(owned):raise ValueError('decode owned schedule changed')
    phases = [list(g) for _,g in groupby(producer['analysis']['schedule'],key=lambda r:(r['contrast_id'],r['session_id']))]
    expected = {str(i) for i,p in enumerate(phases) if producer['runner']['contrasts'][p[0]['contrast_id']]['collector']=='integrated_decode'}
    if set(collection['phase_reports'])!=expected:raise ValueError('decode exact phase coverage mismatch')
    normalized = [];eligible = True
    replication_pids={}
    for number in sorted(expected,key=int):
        rows = phases[int(number)];entry = collection['phase_reports'][number];directory = Path(entry['directory'])
        verify_phase_records(entry)
        if lineage=='replication':
            from sec.replication import verify_session
            verify_session(entry['session_admission'],producer)
            if producer['runner']['mode']=='protected':
                from sec.replication import verify_invocation_session
                key=verify_invocation_session(entry['session_admission'],entry['invocation'])
                session=rows[0]['session_id'];identities=replication_pids.setdefault(session,set());identities.add(key)
                if any(identities & others for other,others in replication_pids.items() if other!=session):raise ValueError('independent replication sessions reused an OS process identity')
        if file_binding(Path(entry['evaluation_only']['path']))!=entry['evaluation_only']:raise ValueError('decode diagnostic bytes changed')
        verify_warmup(entry['warmup'],directory/'warmup',producer,contrast=rows[0]['contrast_id'])
        actual,ok = phase_rows(directory,producer,rows[0]['contrast_id'],rows);normalized.extend(actual);eligible &= ok
    if not eligible or collection['effort_eligible'] is not True:raise ValueError('unresolved integrated effort cannot enter mean')
    if file_binding(Path(collection['normalized']['path']))!=collection['normalized']:raise ValueError('normalized decode bytes changed')
    if read_verified_json(collection['normalized']['path'])!={'observations':normalized}:raise ValueError('decode normalized differs from raw journals')
    return tuple(normalized)


def summarize_collection(collection,protocol):
    """Return literal observed endpoints, keeping diagnostic stages separate."""
    from sec.benchmark_reports import completed_phase
    endpoints=[];diagnostics={};resources={}
    for number,entry in collection['phase_reports'].items():
        resources[number]=entry['setup'].get('resources')
        directory=Path(entry['directory'])
        diagnostics[number]=file_binding(directory/'evaluation-only.json')
        for row in completed_phase(directory)['statistical_input']['observations']:
            trace=row['result']['telemetry']['trajectory']
            head=sum(t['head_ns'] for t in trace['step_times'])
            endpoints.append({**{k:row[k] for k in KEYS},'measurement_role':protocol['contrasts'][row['contrast_id']]['measurement_role'],
                'complete_request_us':row['elapsed_ns']/1000,'inner_request_us':trace['request_ns']/1000,
                'prefill_us':trace['prefill_ns']/1000,'ttft_us':trace['ttft_ns']/1000,
                'decode_us':trace['decode_ns']/1000,'per_token_decode_us':[t['decode_ns']/1000 for t in trace['step_times']],
                'body_us':[t['body_ns']/1000 for t in trace['step_times']],
                'head_us':[t['head_ns']/1000 for t in trace['step_times']],
                'head_fraction':head/row['elapsed_ns'],'generated_length':trace['generated_length'],
                'sampled_eos_steps':trace['sampled_eos_steps'],'termination':trace['termination'],
                'workload':trace['workload'],'guarantee':row['guarantee'],
                'scope':'outer complete monotonic request includes durable instrumentation; inner spans nest within it, never summed into it'})
    values=[r['complete_request_us'] for r in endpoints]
    return {'endpoints':endpoints,'resources':resources,'separate_correctness_and_memory':diagnostics,
        'tails':{'request_us':{str(q):float(np.quantile(values,q)) for q in (.5,.9,.99,1.)} if values else {},
                 'scope':'finite observed schedule only; no unobserved-tail bound'},
        'analysis':{'primary_union':'component runner only','paired_and_shifts':'owned rows await verified full-family reconciliation',
                    'replication':'separate lineage','amdahl':'observed head fraction provided; generation transfer assessed after frozen14B'}}
