"""Development pilot collection using complete boundaries and durable journals."""
from __future__ import annotations
import gc
import json
from pathlib import Path
import sys
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.contracts import TapeKey
from sec.random_tape import address_for_block
from sec.resume import phase_input_binding, file_binding, committed_block, statistical_input, verify_used_inputs, resolve_hidden


class ConstantDispatch:
    """Measured constant policy, including its actual call/branch overhead.

    Used unchanged by later runners. It does no prescan and makes no claim
    about an unmeasured candidate-fraction threshold policy.
    """
    def __init__(self, method):
        self.method=method
        self.method_id='constant_dispatch/'+method.method_id
    def __getattr__(self, name):return getattr(self.method,name)
    def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
        return self.method.sample(h,sample_id,rng_seed,temperature_f32_bits)


def _close_runtimes(runtimes):
    # Keep the loop temporary inside this scope: a closed runtime still retains
    # its source oracle/native adapter until every Python owner is released.
    for runtime in runtimes.values():runtime.close()


def development_guard(path, documents):
    # Read only the metadata manifest before opening any state/body payload.
    collection=json.loads(Path(path).read_text())
    if collection.get('split',collection.get('identity',{}).get('split'))!='development':
        raise ValueError('development collection required; protected states remain sealed')
    selected=collection['identity']['selected_document_ids']
    if not documents or len(set(documents))!=len(documents) or not set(documents)<=set(selected):
        raise ValueError('documents outside verified development collection')
    if any('/test/' in d or '/protected/' in d for d in documents):raise ValueError('development documents only')
    return collection


def make_schedule(methods, states, *, model, seed, session, repeats, tapes, used, restart, format_id, regime='varied', temperature_f32_bits=0x3f800000):
    from sec.config import temperature_route
    temperature_route(temperature_f32_bits)
    if any(type(x) is not int or x<1 for x in (repeats,tapes)):raise ValueError('positive statistical design counts required')
    from sec.method_order import randomized_orders,order_identity
    if not states:raise ValueError('nonempty frozen state pool required')
    state_order=sorted(states);method_ids=[method.method_id for method in methods]
    stratum={'model':model,'format_id':format_id,'session_id':session,'regime':regime}
    if regime=='varied':
        cells=[(state,tape,repeat) for repeat in range(repeats) for tape in range(tapes) for state in state_order]
    else:
        cells=[(state,tape,repeat) for state in state_order for tape in range(tapes) for repeat in range(repeats)]
    orders=randomized_orders(method_ids,seed,stratum,len(cells));indices={m:i for i,m in enumerate(method_ids)}
    blocks=[];ids={}
    for (state_id,tape,repeat),order in zip(cells,orders):
        provenance=states[state_id]['provenance']
        # Keep the original tape mapping independent of method order/format/session/repeat.
        logical=[model,provenance['document_id'],provenance['position'],tape]
        sample=int(canonical_sha256(['pilot-draw-v1',*logical])[:16],16)
        if sample in ids and ids[sample]!=logical:raise ValueError('sample address collision')
        ids[sample]=logical
        blocks.append([{'method_index':indices[name],'method_id':name,'state_id':state_id,
            'sample_id':sample,'rng_seed':seed,'repeat':repeat,'session_id':session,'model_id':model,
            'document_id':provenance['document_id'],'position':provenance['position'],
            'tape_index':tape,'format_id':format_id,'regime':regime} for name in order])
    return {'blocks':blocks,'used_inputs':used,'temperature_f32_bits':temperature_f32_bits,'restart_command':restart,
        'method_order':order_identity(method_ids,seed,stratum),'state_order':state_order,
        'state_cadence':'pool-per-tape-repeat' if regime=='varied' else 'state-tape-repeat'}



def normalize_warmup_window(directory, *, temperature_f32_bits=None):
    """Verify a complete journal and expose explicit logical pairing identities."""
    from sec.method_order import order_identity,randomized_orders
    from sec.resume import validate_resume
    directory=Path(directory);manifest=read_verified_json(directory/'resume.json')
    verify_used_inputs(manifest);manifest_hash=canonical_sha256(manifest)
    if temperature_f32_bits is not None and manifest['temperature_f32_bits']!=temperature_f32_bits:
        raise ValueError('warmup temperature differs from frozen contrast')
    policy=manifest.get('method_order',{})
    if not policy.get('rule') or policy!=order_identity(policy.get('methods',[]),policy['rule'].get('seed'),policy.get('stratum')):
        raise ValueError('warmup randomized method-order identity changed')
    orders=randomized_orders(policy['methods'],policy['rule']['seed'],policy['stratum'],len(manifest['blocks']))
    if tuple(tuple(r['method_id'] for r in block) for block in manifest['blocks'])!=orders:
        raise ValueError('warmup actual method order differs from its declared seed')
    for reference in manifest['hidden_states'].values():resolve_hidden(reference,directory)
    expected={};blocks=set()
    for number,members in enumerate(manifest['blocks']):
        block=canonical_sha256({'schedule':members,'timing_policy':'complete-serial-monotonic-ns-v1',
            'run_manifest_sha256':manifest_hash,'used_inputs':phase_input_binding(manifest,directory/'resume.json')})
        blocks.add(block)
        for position,member in enumerate(members):
            key=(block,member['method_index'])
            if key in expected:raise ValueError('duplicate warmup scheduled identity')
            expected[key]=(number,position,member,canonical_sha256(members))
    actual={p.name for p in (directory/'blocks').iterdir() if p.is_dir()}
    if actual!=blocks:raise ValueError('warmup block coverage changed')
    data=statistical_input(directory)
    if not data['complete_latency_mean_eligible']:raise ValueError('partial/unresolved warmup effort cannot calibrate a completed mean')
    values={name:[] for name in policy['methods']};seen=set();strict={}
    for row in data['observations']:
        key=(row['block_id'],row['method_index'])
        if key not in expected or key in seen:raise ValueError('warmup observed identity missing or duplicated')
        seen.add(key);number,position,member,order_hash=expected[key]
        validate_resume(member,{k:row[k] for k in member if k in row})
        raw=dict(row);digest=raw.pop('raw_record_sha256')
        if canonical_sha256(raw)!=digest:raise ValueError('warmup raw record hash changed')
        reference=manifest['hidden_states'][row['state_id']];provenance=reference['producer_provenance']
        if (provenance.get('source_split') not in ('train','validation')
            or provenance['document_id']!=row['document_id'] or provenance['position']!=row['position']):
            raise ValueError('warmup development hidden provenance mismatch')
        if (row['block_number']!=number or row['regime']!='warmup_trend' or not row['complete_boundary']
            or not row['synchronized'] or row['temperature_f32_bits']!=manifest['temperature_f32_bits']
            or (row['status'],row['guarantee']) not in (('certified','certified_real_head'),('native_finite','empirical_only'))):
            raise ValueError('warmup complete-boundary/order/guarantee identity mismatch')
        if row['guarantee']=='certified_real_head':strict.setdefault(row['block_id'],set()).add(row['token_id'])
        identity={'member':member,'block_number':number,'serial_position':position,'ordered_block_sha256':order_hash,
            'hidden_sha256':reference['sha256'],'temperature_f32_bits':manifest['temperature_f32_bits']}
        values[row['method_id']].append({'pair_id':canonical_sha256(identity),'identity':identity,
            'elapsed_us':row['elapsed_ns']/1000,'raw_record_sha256':digest})
    if seen!=set(expected) or any(len(tokens)!=1 for tokens in strict.values()):
        raise ValueError('incomplete warmup identities or strict same-tape mismatch')
    return {'format':'sec-warmup-window-v1','run_manifest_sha256':manifest_hash,
        'directory':str(directory.resolve()),'methods':values}


def normalize_phase(directory, *, protocol_id, input_sha256, contrast_id, baseline_id, sec_id, current_source=True, comparison_role='strict_same_tape'):
    """Join committed raw rows to immutable hidden provenance and exact schedule.

    Historical read-only normalization may opt out of current executable checks;
    raw manifests/commits/payload hashes remain verified and producer unchanged.
    """
    if comparison_role not in ('strict_same_tape','native_practical'):raise ValueError('unknown comparison role')
    directory=Path(directory);manifest=read_verified_json(directory/'resume.json')
    if current_source:verify_used_inputs(manifest)
    for reference in manifest['hidden_states'].values():resolve_hidden(reference,directory)
    expected=set();rows=[];schedule=[]
    for members in manifest['blocks']:
        block=canonical_sha256({'schedule':members,'timing_policy':'complete-serial-monotonic-ns-v1',
            'run_manifest_sha256':canonical_sha256(manifest),'used_inputs':phase_input_binding(manifest,directory/'resume.json')})
        expected.add(block)
        committed=committed_block(block,directory)
        if committed is None:raise ValueError('unfinished pilot schedule; resume original draws')
        rows.extend(committed)
    actual={p.name for p in (directory/'blocks').iterdir() if p.is_dir()}
    if actual!=expected:raise ValueError('unexpected committed block coverage')
    data=statistical_input(directory)
    if not data['complete_latency_mean_eligible']:raise ValueError('partial/unresolved work cannot become completed pilot mean')
    result=[]
    for row in rows:
        if row['method_id'] not in (baseline_id,sec_id):continue
        raw=dict(row);digest=raw.pop('raw_record_sha256')
        if canonical_sha256(raw)!=digest:raise ValueError('raw row hash changed')
        reference=manifest['hidden_states'][row['state_id']]
        provenance=reference['producer_provenance']
        if provenance['document_id']!=row['document_id'] or provenance['position']!=row['position']:
            raise ValueError('hidden-state provenance differs from timing row')
        if provenance.get('source_split') not in ('train','validation'):raise ValueError('development provenance required')
        if row['regime']!='varied' or not row['complete_boundary'] or not row['synchronized']:
            raise ValueError('pilot needs complete physical head timings')
        native=comparison_role=='native_practical' and row['method_id']==baseline_id
        if (row['guarantee']!=('empirical_only' if native else 'certified_real_head')
            or row['status']!=('native_finite' if native else 'certified')):
            raise ValueError('comparison guarantee/status mismatch')
        address=address_for_block(TapeKey(row['rng_seed'],row['sample_id'],0,'gumbel',1),0)
        tape=canonical_sha256({'mapping':'philox4x32-10-tape-v1','address_row_zero':address})
        value=dict(contrast_id=contrast_id,document_id=row['document_id'],session_id=row['session_id'],
            position=str(row['position']),tape_id=tape,repeat=row['repeat'],method_id=row['method_id'],
            protocol_id=protocol_id,input_sha256=input_sha256,workload_role='complete_head',status='complete',
            correct=True,comparison_role=comparison_role,elapsed_us=row['elapsed_ns']/1000,elapsed_lower_us=row['elapsed_ns']/1000,
            partial_effort=False,lineage_sha256=digest)
        result.append(value)
    # Same-tape token coupling, even if elapsed means would otherwise look good.
    paired={}
    for row in rows:
        if row['method_id'] in (baseline_id,sec_id):
            paired.setdefault((row['state_id'],row['sample_id'],row['repeat']),set()).add(row['token_id'])
    if comparison_role=='strict_same_tape' and any(len(tokens)!=1 for tokens in paired.values()):raise ValueError('strict same-tape winner mismatch')
    return tuple(result)


def collect_development(config, out):
    """Execute fixed development design; all statistical counts have frozen roles.

    Reentry resumes durable blocks. Warmup is a separate complete invocation for
    each prepared graph/shape; forced paths are separate from natural incidence.
    """
    from sec.development_tuning import sampling_design
    sampling_design(config)
    from sec.benchmark import run_balanced_blocks
    from sec.benchmark_study import prepare_model, ensure_admission, runtime_config, used_inputs, resources, benchmark_payloads
    from sec.collect_states import clean_source_commit
    from sec.methods import prepare_method
    settings=config['pilot']['measurement'];design=config['pilot']['calibration'];out=Path(out)
    development_guard(Path(settings['state_manifest']),design['document_ids'])
    source=clean_source_commit();out.mkdir(parents=True,exist_ok=True)
    identity={'config_sha256':canonical_sha256(config),'source_commit':source,'design':design,
        'used_inputs':used_inputs(settings,Path(design['config_path'])),'documents':design['document_ids'],'partition':'development_only'}
    sampling=sampling_design(config)
    if sampling['explicit']:identity['sampling_design']=sampling
    path=out/'collection.json'
    if path.exists():
        report=read_verified_json(path)
        identity['source_commit']=report['identity']['source_commit']
        if identity!=report['identity']:raise ValueError('pilot source/config changed; new destination required')
    else:
        report={'status':'running','identity':identity,'phases':{},'forced':{},'protected_outcomes':'sealed'}
        publish_json(path,report)
    admission=ensure_admission(out);cfg=runtime_config(settings,admission)
    report['admission']=file_binding(admission)
    restart=f'{sys.executable} -m sec pilot --config {design["config_path"]} --out {out.parent}'
    tuning=None
    if 'tuning' in design:
        from sec.development_tuning import collect_tuning
        tuning=collect_tuning(config,out/'tuning',{**identity,'restart_command':restart},admission,cfg)
        if tuning['status']!='complete':return {**report,'status':'interrupted'}
        report['tuning']=tuning
        if (out/'tuning'/'tuning.json').exists():report['tuning_binding']=file_binding(out/'tuning'/'tuning.json')
        publish_json(path,report)
    for session in design['session_ids']:
        for model in design['models']:
            for fmt in ([tuning['selected_formats'][model]] if tuning else design['formats']):
                method_configs={m:{**cfg,**c} for m,c in tuning['method_configs'][model].items()} if tuning else {}
                name=f'{session}/{model}/q{fmt["bits"]}-g{fmt["group_size"]}'
                directory=out/name
                forced_key=f'{model}/{name.split(chr(47))[-1]}'
                if name in report['phases']:
                    # Verify journals and bytes, never repeat a completed study.
                    from sec.benchmark_reports import completed_phase,verify_payloads
                    entry=report['phases'][name];verify_payloads(entry['payload_bindings'])
                    completed_phase(directory/'warmup');completed_phase(directory/'measured')
                    if 'trend_warmup' not in entry:raise ValueError('new pilot lineage required for precision-calibrated warmup')
                    for look in entry['trend_warmup']['looks']:
                        for window in look['windows']:completed_phase(Path(window['directory']))
                    if not design['force_slow_paths'] or forced_key in report['forced']:
                        continue
                asset,oracle,states,metadata=prepare_model(model,settings,identity,fmt['bits'],fmt['group_size'],load_native=True)
                methods=[];runtimes={}
                try:
                    for method_id in ('selective_gumbel',*design['baseline_candidates']):
                        method=prepare_method(method_id,asset,method_configs.get(method_id,cfg),oracle)
                        methods.append(method)
                        if getattr(method,'runtime',None) is not None:runtimes[id(method.runtime)]=method.runtime
                    del method
                    methods += [ConstantDispatch(m) for m in list(methods)]
                    used={**identity['used_inputs'],'asset':file_binding(asset.manifest_path),'admission':file_binding(admission)}
                    options=dict(model=model,seed=settings['seed'],session=session,used=used,restart=restart,format_id=name.split('/')[-1])
                    warm_states={next(iter(states)):next(iter(states.values()))}
                    warm=run_balanced_blocks(tuple(methods),warm_states,make_schedule(methods,warm_states,repeats=1,tapes=1,regime='warmup',**options),directory/'warmup')
                    if warm['status']!='complete':return {**report,'status':'interrupted'}
                    trend=calibrate_warmup(methods,warm_states,options,directory/'warmup-trend',max(design.get('absolute_resolutions_us',[1000.])))
                    if trend['status']!='complete':return {**report,'status':'interrupted'}
                    measured=run_balanced_blocks(tuple(methods),states,make_schedule(methods,states,repeats=design['timing_repeats'],tapes=design['tapes_per_position'],**options),directory/'measured')
                    if measured['status']!='complete':return {**report,'status':'interrupted'}
                    if not measured['statistical_input']['complete_latency_mean_eligible']:raise ValueError('pilot has unfinished effort; completed-only calibration forbidden')
                    report['phases'].setdefault(name,{**metadata,'directory':str(directory.resolve()),'format':fmt,'model':model,'session':session,
                        'measured':measured,'warmup':warm,'trend_warmup':trend,'resources':resources(asset,oracle,runtimes=tuple(runtimes.values())),
                        'payload_bindings':benchmark_payloads(model,settings,identity,asset)})
                    publish_json(path,report)
                finally:
                    _close_runtimes(runtimes)
                # Stress one unchanged draw per model/format, in its own scope.
                forced_key=f'{model}/{name.split("/")[-1]}'
                if design['force_slow_paths'] and forced_key not in report['forced']:
                    forced={}
                    for label,options in (('cpu',{'force_path':'cpu'}),('dense',{'force_path':'dense'}),
                        ('masked_dense',{'forced_dense_threshold':0}),('source_domain',{})):
                        method=prepare_method('dispatched_selective_gumbel',asset,{**method_configs.get('selective_gumbel',cfg),'test_mode':True,**options},oracle)
                        state=next(iter(states.values()));hidden=state['h']
                        if label=='source_domain':hidden=hidden.astype('float64')
                        single={'0':{'h':hidden,'provenance':state['provenance']}}
                        try:
                            result=run_balanced_blocks((method,),single,make_schedule([method],single,model=model,seed=settings['seed'],
                                session=session,repeats=1,tapes=1,used=used,restart=restart,format_id=forced_key,regime='forced_'+label),out/'forced'/forced_key/label)
                            if result['status']!='complete':return {**report,'status':'interrupted'}
                            if not result['statistical_input']['complete_latency_mean_eligible']:raise ValueError('forced-path cost retains unfinished effort')
                            natural=report['phases'][name]['measured']['statistical_input']['observations']
                            outcome=result['statistical_input']['observations'][0]
                            matched=[r for r in natural if r['sample_id']==outcome['sample_id'] and r['method_id']=='selective_gumbel']
                            if not matched or any(r['token_id']!=outcome['token_id'] for r in matched):
                                raise ValueError('forced transition changed original draw winner')
                            forced[label]=result
                        finally:
                            if method.runtime is not None:method.runtime.close()
                    report['forced'][forced_key]=forced;publish_json(path,report)
                    del method
                del methods,runtimes,asset,oracle,states;gc.collect()
                import mlx.core as mx
                mx.clear_cache()
                print(json.dumps({'pilot_phase':name,'status':'complete'}),flush=True)
    report['status']='complete';publish_json(path,report);return report


def calibrate_warmup(methods, states, schedule_options, out, precision_us):
    """Durable successive windows after separate compilation warmup; no cap."""
    from sec.benchmark import run_balanced_blocks
    from sec.pilot_calibration import warmup_trend, warmup_rule
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    looks=[];stable_count=0;window_repeats=2;elapsed=0.;look=1
    while True:
        windows=[];bindings=[]
        for window in (0,1):
            directory=out/f'look-{look}'/f'window-{window}'
            schedule=make_schedule(methods,states,repeats=window_repeats,tapes=1,
                regime='warmup_trend',**schedule_options)
            result=run_balanced_blocks(tuple(methods),states,schedule,directory)
            if result['status']!='complete':return {'status':'interrupted','looks':looks,'rule':warmup_rule(precision_us)}
            if not result['statistical_input']['complete_latency_mean_eligible']:raise ValueError('warmup retains unfinished effort; no completed-only calibration')
            normalized=normalize_warmup_window(directory,temperature_f32_bits=schedule_options.get('temperature_f32_bits',0x3f800000))
            values={method:[row['elapsed_us'] for row in records] for method,records in normalized['methods'].items()}
            elapsed+=sum(sum(times) for times in values.values())
            windows.append(normalized)
            bindings.append({'directory':str(directory.resolve()),'run_manifest_sha256':normalized['run_manifest_sha256'],
                'window_means_us':{m:sum(v)/len(v) for m,v in values.items()}})
        decision=warmup_trend(windows[0],windows[1],precision_us=precision_us,look=look)
        stable_count=stable_count+1 if decision['stable'] else 0
        looks.append({'window_repeats':window_repeats,'windows':bindings,'decision':decision})
        summary={'status':'complete' if stable_count>=2 else 'running','looks':looks,
            'total_elapsed_us':elapsed,'rule':warmup_rule(precision_us),'consecutive_stable_comparisons':stable_count}
        publish_json(out/'calibration.json',summary)
        print(json.dumps({'warmup_look':look,'window_repeats':window_repeats,'stable':decision['stable']}),flush=True)
        if stable_count>=2:return summary
        window_repeats*=2;look+=1


def rehearse_warmup(config, out):
    """Focused actual validation after a warmup-only source correction.

    Both configured model/format shapes, one immutable development state each;
    no replacement of previous natural/forced timing studies or producer IDs.
    """
    from sec.development_tuning import sampling_design
    sampling_design(config)
    from sec.benchmark import run_balanced_blocks
    from sec.benchmark_study import prepare_model,ensure_admission,runtime_config,used_inputs
    from sec.collect_states import clean_source_commit
    from sec.methods import prepare_method
    settings=config['pilot']['measurement'];design=config['pilot']['calibration']
    if config['pilot']['partition']!='development_only':raise ValueError('development only')
    development_guard(settings['state_manifest'],design['document_ids'])
    out=Path(out);source=clean_source_commit();admission=ensure_admission(out);cfg=runtime_config(settings,admission)
    tuning=None
    if 'tuning' in design:
        from sec.development_tuning import collect_tuning
        identity={'source_commit':source,'documents':design['document_ids'],'used_inputs':used_inputs(settings,Path(design['config_path'])),
            'config_sha256':canonical_sha256(config),'restart_command':f'{sys.executable} -m sec pilot-warmup --config {design["config_path"]} --out {out}'}
        tuning=collect_tuning(config,out/'tuning',identity,admission,cfg)
        if tuning['status']!='complete':return tuning
    identity={'source_commit':source,'documents':design['document_ids'],'used_inputs':used_inputs(settings,Path(design['config_path']))}
    result={'status':'running','source_commit':source,'config_sha256':canonical_sha256(config),'admission':file_binding(admission),'used_inputs':identity['used_inputs'],
        'phase':'focused_development_warmup','protected_outcomes':'sealed','authorizes_protected':False,'models':{}}
    saved=out/'manifest.json'
    if saved.exists():
        from sec.benchmark_reports import completed_phase
        previous=read_verified_json(saved);verify_used_inputs(previous)
        if any(previous[key]!=result[key] for key in ('config_sha256','admission','used_inputs')):raise ValueError('focused warmup identity changed')
        for key,entry in previous['models'].items():
            if entry['trend']['status']!='complete':continue
            if completed_phase(out/key/'compilation')!=entry['compilation']:raise ValueError('compilation evidence changed')
            if read_verified_json(out/key/'trend'/'calibration.json')!=entry['trend']:raise ValueError('trend evidence changed')
            for look in entry['trend']['looks']:
                for window in look['windows']:completed_phase(Path(window['directory']))
        if previous['status']=='complete':
            expected={f'{model}/q{fmt["bits"]}-g{fmt["group_size"]}' for model in design['models'] for fmt in ([tuning['selected_formats'][model]] if tuning else design['formats'])}
            if set(previous['models'])!=expected:raise ValueError('completed warmup missing declared shapes')
            return previous
        result=previous
    for model in design['models']:
        for fmt in ([tuning['selected_formats'][model]] if tuning else design['formats']):
            method_configs={m:{**cfg,**c} for m,c in tuning['method_configs'][model].items()} if tuning else {}
            key=f'{model}/q{fmt["bits"]}-g{fmt["group_size"]}'
            if key in result['models'] and result['models'][key]['trend']['status']=='complete':continue
            asset,oracle,states,meta=prepare_model(model,settings,identity,fmt['bits'],fmt['group_size'])
            methods=[];runtimes={}
            try:
                for name in ('selective_gumbel',*design['baseline_candidates']):
                    method=prepare_method(name,asset,method_configs.get(name,cfg),oracle)
                    methods.append(method)
                    if getattr(method,'runtime',None) is not None:runtimes[id(method.runtime)]=method.runtime
                del method
                methods += [ConstantDispatch(m) for m in list(methods)]
                single={next(iter(states)):next(iter(states.values()))}
                used={**identity['used_inputs'],'asset':file_binding(asset.manifest_path),'admission':file_binding(admission)}
                options=dict(model=model,seed=settings['seed'],session='task12A-focused-warmup',used=used,
                    restart=f'{sys.executable} -m sec pilot-warmup --config {design["config_path"]} --out {out}',format_id=key)
                compilation=run_balanced_blocks(tuple(methods),single,make_schedule(methods,single,repeats=1,tapes=1,regime='compilation_warmup',**options),out/key/'compilation')
                if compilation['status']!='complete':return {**result,'status':'interrupted'}
                trend=calibrate_warmup(methods,single,options,out/key/'trend',max(design['absolute_resolutions_us']))
                result['models'][key]={'compilation':compilation,'trend':trend,'state_provenance':single[next(iter(single))]['provenance']}
                if trend['status']!='complete':return {**result,'status':'interrupted'}
                publish_json(out/'manifest.json',result)
            finally:
                _close_runtimes(runtimes)
            del methods,runtimes,asset,oracle,states;gc.collect()
            import mlx.core as mx
            mx.clear_cache()
    result['status']='complete';publish_json(out/'manifest.json',result);return result
