"""Long-command restart envelope over each operation's own durable children.

Partial operation journals remain authoritative. A completed envelope inventories
all output bytes before commit, so reconciliation executes no collection work.
"""
from __future__ import annotations
from pathlib import Path
import sys
import shlex
from time import monotonic_ns
from uuid import uuid4
from sec.artifacts import canonical_sha256,publish_json,read_verified_json,publish_atomic
from sec.resume import file_binding,verify_used_inputs,validate_resume,record_failure


def _inventory(outputs, excluded=()):
    excluded={Path(p).resolve() for p in excluded};result={}
    for output in outputs:
        output=Path(output).resolve()
        paths=sorted(output.rglob('*')) if output.is_dir() else [output]
        for path in paths:
            if path.is_file() and path.resolve() not in excluded and not any(p in path.parents for p in excluded):
                result[str(path)]=file_binding(path)
    return result


def recover_operation(execute, *, command, identity, used_inputs, outputs, manifest, restart_command, validate_completed=None):
    """Verify identity before reentry, retain attempts, publish completion last.

    Every failed invocation's known wall effort is retained; killed suffixes are
    unknown. Validated native journals/download prefixes/tiles decide what to
    reuse on partial reentry. Completed reconciliation only hashes saved bytes.
    """
    manifest=Path(manifest).resolve();history=manifest.parent/(manifest.name+'.attempts')
    locked={'command':command,'identity':identity,'used_inputs':used_inputs,
            'outputs':[str(Path(p).resolve()) for p in outputs],'restart_command':restart_command}
    verify_used_inputs(locked)
    if manifest.exists():
        saved=read_verified_json(manifest);validate_resume(saved['locked'],locked)
        verify_used_inputs(saved['locked'])
        if saved['status']=='complete':
            if validate_completed:validate_completed(saved['result'])
            if _inventory(outputs,(manifest,history))!=saved['completed_outputs']:
                raise ValueError('completed operation output bytes/child coverage changed')
            return saved['result']
        if saved.get('retained_outputs') is not None and _inventory(outputs,(manifest,history))!=saved['retained_outputs']:
            raise ValueError('partial operation durable child bytes changed')
    else:
        from sec.collect_states import clean_source_commit
        saved={'format':'sec-operation-recovery-v1','status':'ready','locked':locked,
               'producer_source_commit':clean_source_commit(),'attempts':[]}
        publish_json(manifest,saved)
    archived={}
    for name,item in _inventory(outputs,(manifest,history)).items():
        original=Path(name)
        if original.suffix in ('.json','.log','.txt','.prof'):
            destination=history/'prior-bytes'/(item['sha256']+original.suffix)
            publish_atomic(destination,original.read_bytes(),item['sha256'])
            archived[name]=file_binding(destination)
    from sec.collect_states import clean_source_commit
    attempt={'invocation_source_commit':clean_source_commit(),'archived_prior_records':archived,'invocation_id':uuid4().hex,'started_monotonic_ns':monotonic_ns(),
             'prior_outputs':_inventory(outputs,(manifest,history)),
             'unknown_killed_suffix':True,'producer_source_commit':saved['producer_source_commit']}
    publish_json(history/(attempt['invocation_id']+'-begin.json'),attempt)
    saved.pop('retained_outputs',None)
    saved['status']='running';saved['attempts'].append(file_binding(history/(attempt['invocation_id']+'-begin.json')))
    publish_json(manifest,saved)
    print(restart_command,flush=True)
    try:
        result=execute()
        if not isinstance(result,dict) or result.get('status') not in ('complete','qualified','verified','reproduced','generated'):
            saved['status']='interrupted';saved['result']=result;saved['retained_outputs']=_inventory(outputs,(manifest,history))
        else:
            verify_used_inputs(locked)
            if validate_completed:validate_completed(result)
            saved.update(status='complete',result=result,completed_outputs=_inventory(outputs,(manifest,history)))
        attempt.update(elapsed_ns=monotonic_ns()-attempt['started_monotonic_ns'],status=saved['status'],unknown_killed_suffix=False)
        publish_json(history/(attempt['invocation_id']+'-end.json'),attempt)
        publish_json(manifest,saved)
        return result
    except BaseException as error:
        attempt.update(elapsed_ns=monotonic_ns()-attempt['started_monotonic_ns'],status='interrupted',failure_type=type(error).__name__,message=str(error))
        publish_json(history/(attempt['invocation_id']+'-end.json'),attempt)
        saved['status']='interrupted';saved['retained_outputs']=_inventory(outputs,(manifest,history));publish_json(manifest,saved)
        record_failure(error,attempt,history)
        raise


RECOVERABLE={'qualify-baselines','verify-method','qualify-backend','build-gumbel-table','verify-gumbel-table',
             'acquire','collect-states','bench-native','reproduce-historical','build-sketch','diagnose-bounds','pilot','pilot-warmup','confirm'}


def recover_cli(arguments,execute):
    """Bind the CLI's actual configuration and declared operation destinations."""
    if arguments.command=='confirm':return execute(arguments)  # confirm owns its strict protocol envelope.
    from sec.config import load_config
    from sec.resume import dependency_bindings
    command=arguments.command
    config=load_config(arguments.config) if hasattr(arguments,'config') else {}
    outputs=[];inputs={};input_paths=[]
    if hasattr(arguments,'out'):outputs.append(arguments.out)
    if hasattr(arguments,'config'):input_paths.append(arguments.config)
    if command in ('qualify-baselines','verify-method'):
        settings=config['baselines']['qualification'] if command=='qualify-baselines' else config['sec']['verification']
        if command=='verify-method':outputs.append(Path(settings['out']))
        input_paths.extend(Path(settings[k]) for k in ('state_manifest','sketch_root','table_manifest'))
        input_paths.extend(Path(settings['asset_manifest_root'])/(model+'.json') for model in ('smol','qwen'))
    elif command=='acquire':
        settings=config['assets']
        import json
        inventory=json.loads(Path(settings['pinned_inventory']).read_text())
        entries=[entry for group in ('models','datasets') for entry in inventory[group].values() if entry['repository'] in {v['repository'] for v in settings[group]}]
        outputs.extend(Path(entry['directory']) for entry in entries)
        outputs.extend(Path(settings['manifest_root'])/(name+'.json') for group in ('models','datasets') for name,entry in inventory[group].items() if entry in entries)
        outputs.append(Path(settings['manifest_root'])/'acquisition.json')
        input_paths.append(Path(settings['pinned_inventory']))
    elif command=='collect-states':
        settings=config['workload'];outputs.append(Path(settings['state_root']))
        input_paths.append(Path(settings['assets_config']))
        assets=load_config(Path(settings['assets_config']))['assets']
        input_paths.extend(Path(assets['manifest_root'])/(name+'.json') for name in ('smol','qwen','wikitext','human_eval','gsm8k'))
    elif command=='bench-native':
        settings=config['pilot'];outputs.append(Path(settings['native_results_root']))
        input_paths.append(Path(settings['workload_config']))
        workload=load_config(Path(settings['workload_config']))['workload'];input_paths.append(Path(workload['state_root']))
        input_paths.append(Path(workload['assets_config']))
        assets=load_config(Path(workload['assets_config']))['assets']
        input_paths.extend(Path(assets['manifest_root'])/(model+'.json') for model in ('smol','qwen'))
    elif command=='build-sketch':
        settings=config['method']['asset_build'];outputs.append(Path(settings['out']));input_paths.extend(Path(settings['manifest_root'])/(model+'.json') for model in ('smol','qwen'))
    elif command=='diagnose-bounds':
        settings=config['pilot']['bounds_diagnostic'];outputs.append(Path(settings['out']))
        input_paths.extend(Path(settings[k]) for k in ('state_manifest','sketch_root','qualification_manifest'))
    elif command=='reproduce-historical':
        input_paths.extend([arguments.bundle,arguments.assets])
        assets=load_config(arguments.assets)['assets'];input_paths.append(Path(assets['manifest_root'])/'smol.json')
    elif command=='verify-gumbel-table':
        # The verifier updates status/checkpoint on its own manifest. Bind the
        # immutable table geometry/payload here; its exact original bytes remain
        # in each verifier's operation-specific checkpoint.
        import json
        table=json.loads(arguments.manifest.read_text());inputs['table-payload']=file_binding(arguments.manifest.parent/table['payload_file'])
        outputs.append(arguments.manifest.parent)
    elif command in ('pilot','pilot-warmup'):
        settings=config['pilot']['measurement'];input_paths.extend(Path(settings[k]) for k in ('state_manifest','sketch_root','table_manifest','uniform_table_manifest'))
        input_paths.extend(Path(settings['asset_manifest_root'])/(model+'.json') for model in ('smol','qwen'))
    if not outputs:raise ValueError('operation requires a declared output destination')
    # Hash actual source, schemas, lock/interpreter and installed content before
    # any child is skipped. The operation's loaders independently verify targets.
    input_paths.extend(operation_source_paths())
    inputs.update(transitive_inputs(input_paths))
    inputs.update(dependency_bindings(('numpy','gmpy2','safetensors','mlx','mlx-lm','jsonschema','pyyaml','packaging')))
    identity={k:str(v) if isinstance(v,Path) else v for k,v in vars(arguments).items() if k!='resume_manifest'}
    if command=='verify-gumbel-table':identity['table_geometry']={k:table[k] for k in ('format','entries','payload_file','payload_sha256','payload_bytes','generation_precision_bits','mantissa_bits','table_exponents','prefix_bits') if k in table}
    destination=Path(outputs[0]);destination=destination.parent if destination.suffix else destination
    manifest=arguments.resume_manifest or destination/(command+'-resume-manifest.json')
    invocation=[sys.executable,'-m','sec',command]
    for key,value in vars(arguments).items():
        if key not in ('command','resume_manifest') and value is not None:invocation.extend(['--'+key.replace('_','-'),str(value)])
    invocation.extend(['--resume-manifest',str(manifest)])
    def execute_bound():
        original_resume=arguments.resume_manifest
        if command in ('qualify-baselines','verify-method'):arguments.resume_manifest=manifest
        try:return execute(arguments)
        finally:arguments.resume_manifest=original_resume
    result=recover_operation(execute_bound,command=command,identity=identity,used_inputs=inputs,
        outputs=outputs,manifest=manifest,restart_command=shlex.join(invocation),
        validate_completed=lambda result:validate_operation_outputs(arguments,config,result))
    if result.get('status') not in ('complete','qualified','verified','reproduced','generated'):raise SystemExit(130)
    return result


def transitive_inputs(paths, *, contexts=None):
    """Walk recognized manifests; model/tokenizer JSON payloads stay opaque.

    Explicit contexts bind declared manifest roles. Every referenced payload is
    hashed; payload suffix/key spelling never makes it another manifest.
    """
    import json
    from sec.assets import verify_file
    bindings=_inventory(paths);pending=list(bindings);seen=set()
    contexts={str(Path(path).resolve()):kind for path,kind in (contexts or {}).items()}
    while pending:
        name=pending.pop()
        if name in seen or (Path(name).suffix!='.json' and name not in contexts):continue
        seen.add(name);path=Path(name)
        try:value=json.loads(path.read_text())
        except (UnicodeError,json.JSONDecodeError) as error:
            if name in contexts:raise ValueError('declared manifest is not JSON') from error
            continue
        if not isinstance(value,dict):
            if name in contexts:raise ValueError('declared manifest must be an object')
            continue
        if value.get('format')=='sec-verified-json-v1':value=read_verified_json(path)
        kind=contexts.get(name)
        if kind is None:
            if value.get('format')=='sec-frozen-token-states-v2':kind='token_plan'
            elif value.get('status')=='verified' and 'directory' in value and 'files' in value:kind='asset'
            elif isinstance(value.get('identity'),dict) and 'tiles' in value:kind='sketch'
            elif value.get('split') in ('development','protected') and isinstance(value.get('identity'),dict):kind='collection'
            elif value.get('format') in ('dyadic-side-exponent-mantissa-gumbel-f32le-v1','uniform-prefix-gumbel-f32le-v1'):kind='table'
        children=[];manifest_children=[]
        if kind=='token_plan':
            from sec.token_plan import validate_plan_shape
            validate_plan_shape(value)
            linked={k:value[k] for k in ('partition_manifest','source_inventory')}
            linked.update(value['source_manifests']);verify_used_inputs({'used_inputs':linked})
            children.extend(Path(value[k]['path']) for k in ('partition_manifest','source_inventory'))
            manifest_children.extend((Path(item['path']),'asset') for item in value['source_manifests'].values())
        elif kind=='asset':
            if not isinstance(value.get('directory'),str) or not isinstance(value.get('files'),dict) or not value['files']:raise ValueError('malformed declared asset manifest')
            root=Path(value['directory']).resolve()
            for child,metadata in value['files'].items():
                payload=(root/child).resolve()
                if not payload.is_relative_to(root) or not isinstance(metadata,dict):raise ValueError('malformed asset payload metadata')
                verify_file(payload,metadata['sha256'],metadata['bytes']);children.append(payload)
        elif kind=='sketch':
            if not isinstance(value.get('tiles'),list) or not isinstance(value.get('model_manifest'),str):raise ValueError('malformed declared sketch manifest')
            for tile in value['tiles']:
                if not isinstance(tile,dict) or not isinstance(tile.get('path'),str):raise ValueError('malformed sketch tile metadata')
                payload=path.parent/tile['path'];verify_file(payload,tile['sha256'],tile['bytes']);children.append(payload)
            manifest_children.append((Path(value['model_manifest']),'asset'))
        elif kind=='table':
            if not isinstance(value.get('payload_file'),str) or not isinstance(value.get('payload_sha256'),str):raise ValueError('malformed declared table manifest')
            payload=path.parent/value['payload_file'];verify_file(payload,value['payload_sha256'],value['payload_bytes']);children.append(payload)
        elif kind=='collection':
            if not isinstance(value.get('models'),dict):raise ValueError('malformed declared collection manifest')
            for model in value['models'].values():
                if not isinstance(model,dict) or not isinstance(model.get('documents'),dict):raise ValueError('malformed collection model metadata')
                for document in model['documents'].values():
                    payload=Path(document['path']);metadata=document['shard'];verify_file(payload,metadata['sha256'],metadata['bytes']);children.append(payload)
        for child in children:bindings[str(child.resolve())]=file_binding(child)
        for child,child_kind in manifest_children:
            key=str(child.resolve());contexts[key]=child_kind
            if key not in bindings:bindings[key]=file_binding(child)
            pending.append(key)
    return bindings


def validate_operation_outputs(arguments,config,result):
    """Operation-specific durable coverage; status alone never admits a parent."""
    import json
    def read(path):return json.loads(Path(path).read_text())
    def complete(value,status='complete'):
        if value.get('status')!=status:raise ValueError('operation completed-child status mismatch')
    def models(value):
        if set(value['models'])!={'smol','qwen'}:raise ValueError('operation missing scheduled model children')
        for model in value['models'].values():complete(model)
    command=arguments.command
    if command in ('pilot','pilot-warmup'):
        if result['status']!='complete':raise ValueError('pilot did not finish')
        if command=='pilot':
            from sec.pilot_measurement import normalize_phase
            collection=read_verified_json(arguments.out/'measurement'/'collection.json')
            design=config['pilot']['calibration'];expected={f'{s}/{m}/q{f["bits"]}-g{f["group_size"]}' for s in design['session_ids'] for m in design['models'] for f in design['formats']}
            if set(collection['phases'])!=expected:raise ValueError('pilot phase coverage changed')
            from sec.benchmark_reports import completed_phase
            for phase in collection['phases'].values():
                completed_phase(Path(phase['directory'])/'warmup');completed_phase(Path(phase['directory'])/'measured')
            verify_used_inputs(collection['identity'])
        return
    if command=='acquire':
        settings=config['assets'];inventory=read(settings['pinned_inventory']);names={name for group in ('models','datasets') for name,entry in inventory[group].items() if entry['repository'] in {v['repository'] for v in settings[group]}}
        if set(result['sources'])!=names:raise ValueError('acquisition child coverage changed')
        from sec.assets import verify_manifest
        for item in result['sources'].values():verify_manifest(read(item['manifest']))
    elif command=='collect-states':
        collection=read(Path(config['workload']['state_root'])/'collection.json');complete(collection);models(collection)
        from sec.collect_states import read_state_shard
        for model in collection['models'].values():
            if set(model['documents'])!=set(collection['identity']['selected_document_ids']):raise ValueError('document shard coverage changed')
            for entry in model['documents'].values():read_state_shard(Path(entry['path']),entry['shard'])
    elif command=='bench-native':
        report=read(Path(config['pilot']['native_results_root'])/'benchmark.json');complete(report);models(report)
        for model in report['models'].values():
            if set(model['configs'])!={dtype+'/'+mode for dtype in ('bfloat16','float32') for mode in ('compiled','eager')}:raise ValueError('native configuration coverage changed')
            for child in model['configs'].values():
                complete(child)
                if len(child['samples'])!=len(model['state_labels'])*config['pilot']['timing_repeats']:raise ValueError('native repeat coverage changed')
    elif command in ('qualify-baselines','verify-method'):
        root=arguments.out if command=='qualify-baselines' else Path(config['sec']['verification']['out'])
        report=read(root/'development.json');complete(report);models(report)
        admission=read(root/'runtime-qualification.json');complete(admission,'qualified')
        from sec.runtime_admission import validate_admission
        settings=config['baselines']['qualification'] if command=='qualify-baselines' else config['sec']['verification']
        validate_admission(root/'runtime-qualification.json',table_manifest=settings['table_manifest'])
        for model in report['models'].values():
            if any(k.startswith('pending') for k in model):raise ValueError('completed verification has pending sample')
            if command=='verify-method':
                if set(model['samples'])!={'dense_certified','dense_fused','selective_gumbel','dispatched_selective_gumbel'} or set(model['forced_paths'])!={'cpu','dense','masked_dense','source_domain'}:raise ValueError('verification child coverage changed')
            else:
                rows=config['baselines']['qualification']['rows_per_group']
                expected={f'{m}/rows-{r}' for r in rows for m in ('dense_certified','dense_fused')}|{f'native_dense/{d}/{c}' for d in ('bfloat16','float32') for c in ('compiled','eager')}
                if set(model['candidates'])!=expected or set(model['cpu_controls'])!={'squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel'}:raise ValueError('baseline candidate coverage changed')
                for child in [*model['candidates'].values(),*model['cpu_controls'].values()]:complete(child)
    elif command=='qualify-backend':
        root=arguments.out;report=read(root/'qualification.json');complete(report,'qualified')
        if set(report['qualification_ids'])!={'operation-wise','scalar-radius'}:raise ValueError('backend variant coverage changed')
        for identity in report['qualification_ids'].values():
            child=read(root/(identity+'.json'));complete(child,'qualified')
            if child['qualification_id']!=identity:raise ValueError('backend qualification child identity changed')
        transitive_inputs([root/'provenance.json'])
    elif command in ('build-gumbel-table','verify-gumbel-table'):
        path=arguments.out/'manifest.json' if command=='build-gumbel-table' else arguments.manifest
        table=read(path);transitive_inputs([path])
        expected=(1<<table['prefix_bits']) if 'prefix_bits' in table else 2*table['table_exponents']*(1<<table['mantissa_bits'])
        if table['entries']!=expected:raise ValueError('table entry coverage changed')
        if command=='verify-gumbel-table' and (table['status']!='verified' or table['verified_entries']!=expected):raise ValueError('table verification prefix incomplete')
    elif command=='build-sketch':
        from sec.certificates import load_sketch
        settings=config['method']['asset_build']
        for model in ('smol','qwen'):
            for bits in settings['bits_grid']:
                for group in settings['groups']:
                    path=Path(settings['out'])/f'{model}-q{bits}-g{group}'/'manifest.json'
                    asset=load_sketch(path)
                    if (asset.bits,asset.group_size)!=(bits,group):raise ValueError('sketch layout mismatch')
                    proof=read(path.parent/'independent-verification.json')
                    if proof.get('status')!='verified':raise ValueError('sketch independent proof missing')
    elif command=='diagnose-bounds':
        settings=config['pilot']['bounds_diagnostic'];root=Path(settings['out'])
        for model in ('smol','qwen'):
            for bits in (4,6,8):
                for group in (32,64):
                    sketch=read(Path(settings['sketch_root'])/f'{model}-q{bits}-g{group}'/'manifest.json')
                    record=read(root/f'{sketch["identity"]["weight_sha256"][:12]}-q{bits}-g{group}.json');complete(record)
                    if not record['states'] or not record['production']:raise ValueError('bounds diagnostic child coverage incomplete')
    elif command=='reproduce-historical':
        record=read(arguments.out/'reproduction.json');complete(record,'reproduced')
        from sec.assets import file_sha256
        if record['bundle_sha256']!=file_sha256(arguments.bundle) or not record['results'] or len(record['results'])!=len(record['comparison']['results']):raise ValueError('historical configuration/input coverage mismatch')
    else:raise ValueError('missing operation completion validator')


def operation_source_paths():
    paths=[p for root in ('sec','schemas') for p in Path(root).rglob('*') if p.suffix in ('.py','.json','.metal','.mm')]
    return [*paths,Path('requirements.lock'),Path('pyproject.toml'),Path(sys.executable)]


def operation_binding(manifest,command,config,out,*,method=None,split=None):
    """Reverify the original complete CLI byte inventory, never a trust flag."""
    if manifest is None:return None
    saved=read_verified_json(Path(manifest));locked=saved['locked']
    if saved.get('format')!='sec-operation-recovery-v1' or locked['command']!=command:raise ValueError('wrong original operation binding')
    if str(Path(out).resolve()) not in locked['outputs']:raise ValueError('operation output binding changed')
    from sec.config import load_config
    config_path=Path(locked['identity']['config'])
    verify_used_inputs(locked)
    if canonical_sha256(load_config(config_path))!=canonical_sha256(config):raise ValueError('operation configuration binding changed')
    if method is not None and (locked['identity'].get('method')!=method or locked['identity'].get('split')!=split):raise ValueError('operation method/split binding changed')
    settings=config['baselines']['qualification'] if command=='qualify-baselines' else config['sec']['verification']
    paths=[*operation_source_paths(),config_path,Path(settings['state_manifest']),Path(settings['sketch_root']),Path(settings['table_manifest'])]
    paths.extend(Path(settings['asset_manifest_root'])/(name+'.json') for name in ('smol','qwen'))
    required=transitive_inputs(paths)
    original={str(Path(item['path']).resolve()):item['sha256'] for item in locked['used_inputs'].values() if 'path' in item}
    if any(original.get(name)!=item['sha256'] for name,item in required.items()):raise ValueError('original operation lacks matching complete used-source/input bytes; new lineage required')
    from sec.resume import dependency_bindings
    dependencies=dependency_bindings(('numpy','gmpy2','safetensors','mlx','mlx-lm','jsonschema','pyyaml','packaging'))
    if any(locked['used_inputs'].get(name)!=item for name,item in dependencies.items()):raise ValueError('original installed dependency content binding changed or missing')
    return {'format':'sec-operation-byte-proof-v1','operation_manifest':str(Path(manifest).resolve()),
        'locked_sha256':canonical_sha256(locked),'used_inputs_sha256':canonical_sha256(locked['used_inputs']),
        'config_sha256':canonical_sha256(config),'producer_source_commit':saved['producer_source_commit']}


def check_operation_binding(original,current):
    if original is None and current is None:return
    if original is None:raise ValueError('legacy partial journal lacks original full used-byte evidence; new lineage required')
    if current is None:raise ValueError('partial journal requires its original operation resume manifest')
    validate_resume(original,current)


def operation_invocation(source,producer,binding):
    return {'invocation_id':uuid4().hex,'source_commit':source,'producer_source_commit':producer,
        'operation_binding_sha256':None if binding is None else canonical_sha256(binding)}
