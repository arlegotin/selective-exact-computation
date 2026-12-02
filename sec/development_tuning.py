"""Closed R18 development grids and physical-phase selection, never protected work.

Format selection precedes parameter selection. This is a staged design, not a
claim to the optimum of the format/parameter Cartesian product. Every candidate
has its own real journals; session vectors are combined only by the estimator.
"""
from pathlib import Path
import gc
import json
import math
from time import perf_counter
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.resume import file_binding

RULE = 'minimum_complete_document_session_mean_v1'
METHODS = ('native_dense', 'dense_certified', 'dense_fused', 'selective_gumbel')


def sampling_design(config):
    """Prospective routing; historical omission never authorizes a final pilot."""
    settings=config['pilot']['measurement'];design=config['pilot']['calibration']
    policy=design.get('tuning',{});seed=policy.get('seed',settings['seed'])
    final=design.get('mode')=='final_development_pilot'
    if type(seed) is not int or seed<0:raise ValueError('nonnegative integer tuning seed required')
    if ('seed' in policy and seed==settings['seed']) or (final and 'seed' not in policy):
        raise ValueError('final/disjoint selection requires an explicit distinct tuning seed')
    if final and 'prior_domain_evidence' not in policy:
        raise ValueError('final incidence requires bound prior-domain evidence')
    return {'rule':'selection-incidence-disjoint-v1','selection_seed':seed,
        'calibration_seed':settings['seed'],'explicit': 'seed' in policy,
        'prior_domain_evidence':policy.get('prior_domain_evidence')}


def _sampling_domains(rows, seed):
    import hashlib
    from sec.contracts import TapeKey
    from sec.random_tape import address_for_block
    domains=set();keys=set();native=set()
    for row in rows:
        if row['rng_seed']!=seed:raise ValueError('actual draw seed differs from declared sampling seed')
        method=underlying_method(row['method_id'])
        if method=='native_dense':
            native.add(hashlib.sha256(f'sec-native-v1|{seed}|{row["sample_id"]}'.encode()).digest()[:8].hex())
        elif method in METHODS:
            address=address_for_block(TapeKey(seed,row['sample_id'],0,'gumbel',1),0)
            domains.add(canonical_sha256(address));keys.add(tuple(address[2]))
        else:raise ValueError('unknown actual sampling method')
    return domains,keys,native


def sampling_evidence(selection, incidence, *, selection_seed, calibration_seed,
                      prior=None, require_disjoint=True):
    """Compare actual call addresses; repetition/role labels are not fresh draws."""
    selected,selection_keys,native=_sampling_domains(selection,selection_seed)
    if not selected or not incidence:raise ValueError('actual selection and incidence draws required')
    if any(row['method_id']!='selective_gumbel' for row in incidence):
        raise ValueError('selected S2 observations required for incidence')
    measured,incidence_keys,_=_sampling_domains(incidence,calibration_seed)
    prior={} if prior is None else prior
    overlap=selected&measured
    historical=measured&set(prior.get('strict_domains',[]))
    historical_keys=incidence_keys&{tuple(key) for key in prior.get('strict_key_namespaces',[])}
    eligible=not (overlap or historical or historical_keys)
    if require_disjoint and not eligible:
        raise ValueError('selected incidence overlaps selection or known prior random domains')
    return {'rule':'selection-incidence-disjoint-v1','eligible':eligible,
        'selection_domains':sorted(selected),'incidence_domains':sorted(measured),
        'selection_key_namespaces':[list(key) for key in sorted(selection_keys)],
        'incidence_key_namespaces':[list(key) for key in sorted(incidence_keys)],
        'native_selection_keys':sorted(native),'overlap_domains':sorted(overlap),
        'prior_overlap_domains':sorted(historical),
        'prior_overlap_key_namespaces':[list(key) for key in sorted(historical_keys)],
        'scope':'fixed selected method conditional on each stored state; distinct pseudorandom domains, not held-out documents'}


def _verified_phase(binding):
    """Join actual calls to the immutable scheduled identities before deriving RNG."""
    from sec.report_synthesis import historical_phase
    result,raw,manifest=historical_phase(binding)
    expected={(number,member['method_index']):member for number,block in enumerate(manifest['blocks']) for member in block}
    if len(expected)!=sum(map(len,manifest['blocks'])):raise ValueError('duplicate scheduled sampling cell')
    seen=set()
    for row in raw['observations']:
        key=(row['block_number'],row['method_index'])
        if key not in expected or key in seen:raise ValueError('actual sampling phase coverage differs')
        if any(row.get(k)!=v for k,v in expected[key].items()):
            raise ValueError('actual draw seed/sample identity differs from bound schedule')
        seen.add(key)
    if seen!=set(expected):raise ValueError('actual sampling phase is incomplete')
    return result,raw,manifest


def selection_exposure(record, *, order_cache=None, historical=False):
    """Every candidate's measured AND compilation draws, including nonwinners."""
    cache={} if order_cache is None else order_cache
    candidates=[candidate for items in record['format_frontier'].values() for candidate in items]
    candidates += [candidate for methods in record['tuning'].values() for items in methods.values() for candidate in items]
    rows=[];phases=[];seen_orders=set();seen_phases=set()
    for candidate in candidates:
        binding=candidate['order_evidence'];key=canonical_sha256([binding,historical] if historical else binding)
        if key not in cache:cache[key]=verify_candidate_order(binding,historical=historical)
        order=cache[key]
        matching=[choice for choice,members in order['members'].items() if members==candidate['measurements']]
        if len(matching)!=1:raise ValueError('selection phase list differs from actual ordered candidate')
        if key in seen_orders:continue
        seen_orders.add(key)
        for phase in order['sampling_phases']:
            digest=canonical_sha256(phase)
            if digest in seen_phases:raise ValueError('reused physical phase across selection grids')
            seen_phases.add(digest);phases.append(phase)
        rows.extend(order['sampling_rows'])
    return {'rows':rows,'measurements':phases}


def collection_sampling_evidence(collection, sampling):
    """Recompute selection/incidence coverage from bound physical journals."""
    from sec.report_evidence import read
    if 'tuning' not in collection:raise ValueError('bound actual selection evidence required')
    if 'tuning_binding' in collection and read(collection['tuning_binding'])!=collection['tuning']:
        raise ValueError('actual tuning differs from bound collection')
    selection=selection_exposure(collection['tuning'])
    incidence=[];phases=[]
    for entry in collection['phases'].values():
        binding=file_binding(Path(entry['directory'])/'measured'/'result.json')
        result,raw,_=_verified_phase(binding)
        if result!=entry['measured'] or not raw['complete_latency_mean_eligible']:
            raise ValueError('actual calibration differs from bound complete phase')
        phases.append(binding)
        incidence.extend(row for row in raw['observations'] if row['method_id']=='selective_gumbel')
    if len({canonical_sha256(binding) for binding in phases})!=len(phases):
        raise ValueError('reused selected-pair calibration phase')
    prior_binding=sampling['prior_domain_evidence']
    prior=verify_prior_domains(prior_binding) if prior_binding is not None else None
    domains=sampling_evidence(selection['rows'],incidence,
        selection_seed=sampling['selection_seed'],calibration_seed=sampling['calibration_seed'],
        prior=prior,require_disjoint=sampling['explicit'])
    from sec.pilot_calibration import tail_diagnostics
    from sec.contracts import TapeKey
    from sec.random_tape import address_for_block
    from sec.evidence_refs import resolve
    tails=[]
    for row in incidence:
        telemetry=resolve(row['result']['telemetry'])
        tails.append({'state_id':row['document_id']+':'+str(row['position']),
            'model_id':row['model_id'],'format_id':row['format_id'],
            'tape_domain':canonical_sha256(address_for_block(TapeKey(row['rng_seed'],row['sample_id'],0,'gumbel',1),0)),
            'event':bool(telemetry.get('fallback_reason') or telemetry.get('exact_refinement_rows',0) or telemetry.get('forced_path')),
            'forced':False})
    diagnostic=tail_diagnostics(tails);diagnostic['post_selection_eligible']=domains['eligible']
    if not domains['eligible']:
        for scope in diagnostic['scopes'].values():
            scope['zero_event_upper']=None
            scope['interval_scope']='ineligible after selection; retained domain/event counts only'
    selection_phases=selection['measurements']
    if collection.get('identity',{}).get('design',{}).get('mode')=='final_development_pilot':
        # These are evidence inventories, not execution-order ledgers. The
        # in-memory producer and canonical JSON reader must publish one view.
        # Historical/nonfinal proofs retain their original reference ordering.
        selection_phases=sorted(selection_phases,key=canonical_sha256)
        phases=sorted(phases,key=canonical_sha256)
    return {**domains,'natural_incidence':diagnostic,
        'sampling_design':sampling,'selection_measurements':selection_phases,
        'incidence_measurements':phases,'prior_domain_evidence':prior_binding}


def prior_domain_record(sources):
    """Bound known history only; scheduled exposure never creates timing trials."""
    import copy
    from sec.report_evidence import read,bound
    from sec.contracts import TapeKey
    from sec.random_tape import address_for_block
    if not sources or len({canonical_sha256(source) for source in sources})!=len(sources):
        raise ValueError('distinct bound known prior sources required')
    measurements=[];scheduled=[];scopes=[];domains=set();keys=set();native=set();seen_phases=set()
    def calls(rows):
        for row in rows:
            seed=row['rng_seed'];sample=row['sample_id']
            address=address_for_block(TapeKey(seed,sample,0,'gumbel',1),0)
            # Conservative exclusion covers unrecorded counters and other
            # historical methods sharing the recorded argument seed. It is not
            # a claim that every such method consumed a strict Gumbel draw.
            keys.add(tuple(address[2]))
            method=underlying_method(row['method_id'])
            if method in ('D0','native_dense'):
                _,_,actual=_sampling_domains([{**row,'method_id':'native_dense'}],seed);native.update(actual)
            elif method in ('D1','D2','S2','dense_certified','dense_fused','selective_gumbel'):
                domains.add(canonical_sha256(address))
    def physical(binding,expected=None):
        digest=canonical_sha256(binding)
        if digest in seen_phases:return
        result,raw,_=_verified_phase(binding)
        if expected is not None and result!=expected:raise ValueError('prior phase differs from bound collection')
        seen_phases.add(digest);calls(raw['observations']);measurements.append(binding)
    def result_phase(result):
        path=Path(result['resume_manifest']).parent/'result.json'
        physical(file_binding(path),result)
    for source in sources:
        if set(source)-{'kind','evidence','provenance'}:raise ValueError('unknown prior exposure descriptor')
        for provenance in source.get('provenance',[]):bound(provenance)
        binding=source['evidence'];kind=source['kind']
        if kind=='measurement':
            physical(binding)
            scopes.append({'kind':kind,'evidence':binding,'timing_eligible':False,
                'scope':'historical exposure only; original completion/effort remains in its bound result'})
        elif kind=='pilot_collection':
            collection=read(binding)
            if 'tuning' in collection:
                if 'tuning_binding' in collection and read(collection['tuning_binding'])!=collection['tuning']:
                    raise ValueError('historical tuning differs from collection binding')
                for phase in selection_exposure(collection['tuning'],historical=True)['measurements']:physical(phase)
            for entry in collection['phases'].values():
                result_phase(entry['warmup']);result_phase(entry['measured'])
                for look in entry.get('trend_warmup',{}).get('looks',[]):
                    for window in look['windows']:
                        phase=file_binding(Path(window['directory'])/'result.json')
                        if read(phase)['run_manifest_sha256']!=window['run_manifest_sha256']:
                            raise ValueError('historical warmup differs from bound collection')
                        physical(phase)
            for paths in collection.get('forced',{}).values():
                for result in paths.values():result_phase(result)
            scopes.append({'kind':kind,'evidence':binding,'timing_eligible':False,
                'scope':'all phases recorded in this collection; off-collection incomplete work requires separate scheduled exposure'})
        elif kind=='scheduled_exposure':
            manifest=read(binding)
            if 'blocks' in manifest:
                rows=[member for block in manifest['blocks'] for member in block]
            elif manifest.get('format')=='sec-development-recovery-v1':rows=manifest['schedule']
            else:raise ValueError('unknown immutable historical schedule exposure')
            if not rows or 'method_bindings' not in manifest or 'used_inputs' not in manifest:
                raise ValueError('bound scheduled exposure provenance incomplete')
            calls(rows);scheduled.append(binding)
            scopes.append({'kind':kind,'evidence':binding,'timing_eligible':False,
                'scheduled_calls':len(rows),'scope':'all scheduled keys conservatively excluded; no completed mean or trial count'})
        elif kind=='routing_proof':
            routing=read(binding)
            if routing.get('format')!='sec-development-domain-routing-v1' or not routing.get('grids') or not routing.get('paired'):
                raise ValueError('complete bound routing root required')
            if len({canonical_sha256(g) for g in routing['grids']})!=len(routing['grids']):
                raise ValueError('reused routing grid binding')
            for grid_binding in routing['grids']:
                grid=read(grid_binding)
                if grid.get('status')!='complete' or len(grid['results'])!=len(grid['candidates']):
                    raise ValueError('incomplete routing candidate grid')
                exposure=selection_exposure({'format_frontier':{},'tuning':{
                    grid['model']:{grid['method']:grid['results']}}},historical=True)
                for phase in exposure['measurements']:physical(phase)
            for phase in routing['paired']:physical(phase)
            scopes.append({'kind':kind,'evidence':binding,'timing_eligible':False,
                'scope':'all bound routing grids, compilation phases and paired journals; no final incidence claim'})
        elif kind=='legacy_baseline':
            import subprocess,yaml,re
            legacy=read(binding)
            if set(legacy)!={'format','report','configuration','source_commit','source_files'} or legacy['format']!='sec-legacy-baseline-exposure-v1':
                raise ValueError('bound legacy baseline provenance required')
            report=read(legacy['report']);config=yaml.safe_load(bound(legacy['configuration']).read_text())
            commit=legacy['source_commit']
            if not re.fullmatch('[0-9a-f]{40}',commit) or report['identity']['source_commit']!=commit:
                raise ValueError('legacy baseline source identity differs')
            if canonical_sha256(config)!=report['identity']['config_sha256']:
                raise ValueError('legacy baseline configuration differs from actual recorded identity')
            required={'sec/baseline_tuning.py','sec/methods/native_dense.py','sec/random_tape.py'}
            if set(legacy['source_files'])!=required:raise ValueError('legacy argument/key mapping source coverage differs')
            for relative,snapshot in legacy['source_files'].items():
                result=subprocess.run(['git','show',f'{commit}:{relative}'],capture_output=True)
                if result.returncode or result.stdout!=bound(snapshot).read_bytes():
                    raise ValueError('legacy mapping source differs from original Git object')
            settings=config['baselines']['qualification'];seed=settings['seed'];repeats=settings['repeats']
            if type(seed) is not int or seed<0 or type(repeats) is not int or repeats<1:
                raise ValueError('invalid original baseline schedule arguments')
            keys.add(tuple(address_for_block(TapeKey(seed,0,0,'gumbel',1),0)[2]))
            native_scheduled=0
            for model in report['models'].values():
                count=len(model['state_provenance']['references'])*repeats
                for name,candidate in model['candidates'].items():
                    method=name.split('/')[0]
                    if method not in ('native_dense','dense_certified','dense_fused'):
                        raise ValueError('unknown original baseline method')
                    samples=candidate['samples']
                    if any(type(r['sample_id']) is not int or not 0<=r['sample_id']<count for r in samples):
                        raise ValueError('original baseline sample differs from declared schedule')
                    if 'unfinished' in candidate:
                        pending=candidate['unfinished']
                        if pending['seed']!=seed or not 0<=pending['sample_id']<count:
                            raise ValueError('original pending baseline arguments differ')
                    if method=='native_dense':
                        # Original compilation indices are within this declared
                        # repeated schedule. Unentered keys remain exposure only.
                        calls({'method_id':method,'rng_seed':seed,'sample_id':i} for i in range(count))
                        native_scheduled+=count
                    else:calls({**r,'method_id':method,'rng_seed':seed} for r in samples)
            scopes.append({'kind':kind,'evidence':binding,'timing_eligible':False,
                'original_status':report['status'],'native_scheduled_calls':native_scheduled,
                'scope':'recorded legacy configuration and Git mapping; entire strict key namespace and declared native schedule excluded, no completed mean/trials'})
        else:raise ValueError('unknown prior-domain source kind')
    if len({canonical_sha256(binding) for binding in measurements})!=len(measurements):
        raise ValueError('reused prior physical measurement')
    if len({canonical_sha256(binding) for binding in scheduled})!=len(scheduled):
        raise ValueError('reused prior scheduled exposure')
    return {'format':'sec-development-domain-exclusions-v1','sources':copy.deepcopy(sources),
        'measurements':measurements,'scheduled_exposures':scheduled,'exposure_scopes':scopes,
        'strict_domains':sorted(domains),'strict_key_namespaces':[list(key) for key in sorted(keys)],
        'native_keys':sorted(native),
        'scope':'known bound development history, not a global discovery registry or fresh-trial dataset'}


def verify_prior_domains(binding):
    from sec.report_evidence import read
    record=read(binding)
    if record.get('format')!='sec-development-domain-exclusions-v1':raise ValueError('known prior-domain proof required')
    actual=prior_domain_record(record['sources'])
    if record!=actual:raise ValueError('prior domain/exposure sets differ from bound actual provenance')
    return actual


def resolved_collection_config(collection):
    """Reproduce resolution from original config bytes, never a claimed design."""
    import yaml
    from sec.report_evidence import bound
    from sec.pilot_calibration import incidence_count
    identity=collection['identity']
    config=yaml.safe_load(bound(identity['used_inputs']['configuration']).read_text())
    design=config['pilot']['calibration']
    design['tapes_per_position']=max(design['tapes_per_position'],incidence_count(design['tail_zero_event_resolution']))
    if design!=identity['design'] or canonical_sha256(config)!=identity['config_sha256']:
        raise ValueError('prospective resolved design differs from original bound configuration')
    if file_binding(Path(design['config_path']))!=identity['used_inputs']['configuration']:
        raise ValueError('prospective configuration path differs from original binding')
    return config


def verify_collection_coverage(collection, config):
    """Exact final allocation, including compilation versus measured selection.

    Local journal completeness cannot establish prospective completeness. Join
    the original configuration and every stored position to each actual phase.
    Reconstruct only schedules here; no model preparation or sampling occurs.
    """
    import json
    from types import SimpleNamespace
    from sec.collect_states import read_state_shard
    from sec.pilot_measurement import make_schedule
    from sec.report_evidence import read,bound,tuning_configuration
    from sec.resume import used_input_entries,resolve_hidden
    if config!=resolved_collection_config(collection):
        raise ValueError('prospective configuration differs from summary input')
    design=config['pilot']['calibration'];settings=config['pilot']['measurement']
    identity=collection['identity'];inputs=identity['used_inputs']
    if design['mode']!='final_development_pilot' or collection.get('status')!='complete':
        raise ValueError('complete final prospective collection required')
    for name in ('models','document_ids','session_ids','baseline_candidates'):
        if not design[name] or len(set(design[name]))!=len(design[name]):
            raise ValueError('distinct prospective allocation required')
    if set(design['models'])!={'smol','qwen'} or set(design['baseline_candidates'])!={'dense_certified','dense_fused'}:
        raise ValueError('prospective model/method coverage differs')
    if identity['documents']!=design['document_ids']:
        raise ValueError('prospective document coverage differs')
    if file_binding(Path(settings['state_manifest']))!=inputs['state_manifest']:
        raise ValueError('prospective state inventory binding differs')
    inventory=json.loads(bound(inputs['state_manifest']).read_text())
    if inventory.get('status')!='complete' or inventory.get('split')!='development':
        raise ValueError('complete development state inventory required')
    if not set(design['document_ids'])<=set(inventory['identity']['selected_document_ids']):
        raise ValueError('prospective documents absent from state inventory')
    states={}
    for model in design['models']:
        states[model]={}
        for doc in design['document_ids']:
            item=inventory['models'][model]['documents'][doc];shard=item['shard']
            values=read_state_shard(Path(item['path']),shard);positions=shard['position']
            if (shard['document_id']!=doc or shard['source_split']!='validation' or
                len(positions)!=len(values) or len(set(positions))!=len(positions) or not positions):
                raise ValueError('prospective state inventory position coverage differs')
            for position,h in zip(positions,values):
                states[model][str(len(states[model]))]={'h':h,'provenance':{
                    'document_id':doc,'position':position,'sha256':shard['sha256'],
                    'dataset':shard['dataset'],'source_split':shard['source_split']}}
    record=read(collection['tuning_binding'])
    if record!=collection['tuning']:raise ValueError('prospective tuning binding differs')
    _frontier_coverage(record,design=design,require_full=True)
    seen=set();incidence=[]
    def phase(binding,model,fmt,session,methods,configs,*,compilation=False,tuning=False):
        digest=canonical_sha256(binding)
        if digest in seen:raise ValueError('reused prospective physical phase')
        seen.add(digest)
        result,raw,manifest=_verified_phase(binding)
        if not raw['complete_latency_mean_eligible']:raise ValueError('incomplete prospective phase')
        used=used_input_entries(manifest)
        if any(used.get(k)!=v for k,v in inputs.items()):
            raise ValueError('prospective phase configuration/state binding differs')
        pool=states[model]
        if compilation:pool={next(iter(pool)):next(iter(pool.values()))}
        if set(manifest['hidden_states'])!=set(pool):raise ValueError('prospective state coverage differs')
        for key,state in pool.items():
            reference=manifest['hidden_states'][key]
            actual=resolve_hidden(reference,Path(result['resume_manifest']).parent)
            expected=state['h']
            if (reference['producer_provenance']!=state['provenance'] or actual.dtype!=expected.dtype or
                actual.shape!=expected.shape or actual.tobytes()!=expected.tobytes()):
                raise ValueError('prospective stored state identity differs')
        bindings=manifest['method_bindings']
        if [m['method_id'] for m in bindings]!=methods:
            raise ValueError('prospective method coverage differs')
        for method,prepared in zip(methods,bindings):
            actual=tuning_configuration(underlying_method(method),prepared['config'],binding=prepared,
                temperature=manifest['temperature_f32_bits'],effective=True)
            if actual!=configs[underlying_method(method)]:
                raise ValueError('prospective selected configuration differs from actual method')
            if underlying_method(method)!='native_dense' and actual.get('table_manifest')!=settings['table_manifest']:
                raise ValueError('prospective method table configuration differs')
        allocation=design['tuning'] if tuning else design
        expected=make_schedule([SimpleNamespace(method_id=m) for m in methods],pool,
            model=model,seed=design['tuning']['seed'] if tuning else settings['seed'],session=session,
            repeats=1 if compilation else allocation['timing_repeats'],
            tapes=1 if compilation else allocation['tapes_per_position'],used=used,
            restart=manifest['restart_command'],format_id=f'q{fmt["bits"]}-g{fmt["group_size"]}',
            regime='warmup' if compilation else 'tuning' if tuning else 'varied')
        if any(manifest.get(k)!=v for k,v in expected.items() if k!='used_inputs'):
            raise ValueError('prospective allocated schedule coverage/sample mapping differs')
        if not tuning and not compilation:
            incidence.extend(r for r in raw['observations'] if r['method_id']=='selective_gumbel')
        return result
    cells=set()
    methods=['selective_gumbel',*design['baseline_candidates']]
    methods+=['constant_dispatch/'+m for m in methods]
    for entry in collection['phases'].values():
        cell=(entry['model'],entry['session'])
        if cell in cells or cell[0] not in states or cell[1] not in design['session_ids']:
            raise ValueError('prospective calibration phase coverage differs')
        cells.add(cell);model,session=cell;fmt=record['selected_formats'][model]
        if entry['format']!=fmt:raise ValueError('prospective selected format differs')
        actual=phase(file_binding(Path(entry['directory'])/'measured'/'result.json'),
            model,fmt,session,methods,record['method_configs'][model])
        if actual!=entry['measured']:raise ValueError('prospective calibration result differs')
    if cells!={(m,s) for m in design['models'] for s in design['session_ids']}:
        raise ValueError('prospective model/session calibration coverage differs')
    domains,_,_=_sampling_domains(incidence,settings['seed'])
    if len(domains)!=sum(map(len,states.values()))*design['tapes_per_position']:
        raise ValueError('prospective unique allocated tape coverage differs')
    # Verify costs/minima and complete Latin slots before inspecting each role's
    # allocation. Compilation deliberately uses only the first stored position.
    cache={}
    verify_tuning_selection(collection['tuning_binding'],require_full=True,design=design,order_cache=cache)
    if set(record['grids'])!={f'{m}/{g}' for m in design['models'] for g in ('frontier',*METHODS)}:
        raise ValueError('prospective tuning grid inventory coverage differs')
    orders={}
    for model in design['models']:
        groups=[('format_frontier','selective_gumbel',record['format_frontier'][model])]
        groups += [('parameter_tuning',method,items) for method,items in record['tuning'][model].items()]
        for role,method,items in groups:
            bindings={canonical_sha256(c['order_evidence']):c['order_evidence'] for c in items}
            if len(bindings)!=1:raise ValueError('prospective candidates split across Latin grids')
            key,binding=next(iter(bindings.items()))
            if key in orders:raise ValueError('reused prospective tuning grid')
            orders[key]=binding;order=cache[key]['record']
            grid=read(record['grids'][f'{model}/{"frontier" if role=="format_frontier" else method}'])
            if grid.get('status')!='complete' or grid['results']!=items or grid['identity']!=order['identity']:
                raise ValueError('prospective tuning grid binding differs')
            if (order['role']!=role or order['model']!=model or order['method']!=method or
                order['session_prefix']!=design['tuning']['session_id'] or
                order['candidate_order']['rule']['seed']!=settings['seed'] or
                order['identity']!={**identity,'restart_command':order['identity']['restart_command']}):
                raise ValueError('prospective tuning identity/role differs')
            for slot,entry in order['phases'].items():
                round_id,choice=slot.split('/')
                candidate=next(c for c in order['candidates'] if canonical_sha256(c)==choice)
                cfg=tuning_configuration(method,candidate['configuration'],effective=True)
                if role=='format_frontier' and (cfg['rows_per_group']!=4 or cfg['group_indexing']!='division'):
                    raise ValueError('prospective common frontier configuration differs')
                session=f'{design["tuning"]["session_id"]}/{role}/{method}/round-{round_id}'
                for name in ('warmup','measurement'):
                    phase(entry[name],model,candidate['format'],session,[method],{method:cfg},
                        compilation=name=='warmup',tuning=True)
    return record


def verify_pilot_sampling(pilot):
    """Freeze/R18 join to the actual configuration, collection and raw domains."""
    from sec.report_evidence import read
    if 'sampling_domains' not in pilot['result']:
        raise ValueError('actual post-selection sampling domain evidence required')
    collection=read(pilot['measurement_manifest']);identity=collection['identity']
    if identity['design']!=pilot['resolved_design']:
        raise ValueError('pilot sampling design differs from actual collection')
    config=resolved_collection_config(collection)
    if pilot['config_sha256']!=identity['config_sha256']:
        raise ValueError('pilot sampling configuration differs from actual collection')
    sampling=sampling_design(config)
    if not sampling['explicit'] or identity.get('sampling_design')!=sampling:
        raise ValueError('final pilot requires bound disjoint sampling design')
    if config['pilot']['calibration']['mode']!='final_development_pilot':
        raise ValueError('final sampling design required')
    verify_collection_coverage(collection,config)
    actual=collection_sampling_evidence(collection,sampling)
    if pilot['result']['sampling_domains']!=actual:
        raise ValueError('stored sampling domains differ from bound actual draws')
    if pilot['result'].get('natural_incidence')!=actual['natural_incidence']:
        raise ValueError('stored incidence trials differ from bound actual draws')
    return actual


def candidate_grid(method, base, *, rehearsal=False):
    if method == 'native_dense':
        choices = [{'logits_dtype':dtype, 'compiled':compiled}
                   for dtype in ('bfloat16','float32') for compiled in (False,True)]
        return [choices[0], choices[-1]] if rehearsal else choices
    rows = (1,8) if rehearsal else (1,2,4,8)
    choices = [{**base, 'rows_per_group':n} for n in rows]
    if method == 'selective_gumbel':
        # The subset still matches both indexing choices at each admitted row.
        choices = [{**c,'group_indexing':mode} for c in choices for mode in ('division','shift')]
    if method not in METHODS:raise ValueError('closed development tuning method required')
    return choices


def select_tuning_candidates(tuning):
    selected = {}
    for model, methods in tuning.items():
        selected[model] = {}
        for method, candidates in methods.items():
            from sec.report_evidence import tuning_configuration
            hashes = [canonical_sha256(tuning_configuration(method,c['configuration'],effective=True)) for c in candidates]
            if not candidates or len(set(hashes)) != len(hashes):
                raise ValueError('distinct measured tuning configurations required')
            if any(c.get('eligible') is not True or not c.get('measurements') or
                   not math.isfinite(c['mean_complete_cost_us']) or c['mean_complete_cost_us']<=0 for c in candidates):
                raise ValueError('unfinished or ineligible tuning candidate; retain whole cycle')
            selected[model][method] = min(candidates, key=lambda c:(c['mean_complete_cost_us'],canonical_sha256(c['configuration'])))
    return selected


def underlying_method(method):
    method = method.removeprefix('constant_dispatch/')
    return 'selective_gumbel' if method=='dispatched_selective_gumbel' else method


def validate_selected_formats(protocol, selected, *, require_explicit=False):
    """Join each model's selected format/pair to its declared bound asset."""
    if set(protocol['contrasts'])!=set(protocol['runner']['contrasts']):
        raise ValueError('declared and runner contrast coverage differs')
    from sec.preregister import contrast_sec_config,REQUIRED_SECONDARIES
    required={protocol['analysis'].get('primary_id'),*REQUIRED_SECONDARIES}
    for contrast,spec in protocol['runner']['contrasts'].items():
        definition=protocol['contrasts'][contrast]
        if set(spec['method_configs'])!={definition['baseline_id'],definition['sec_id']}:
            raise ValueError('method configuration coverage differs from declared pair')
        if require_explicit and 'sec_config' not in definition:
            raise ValueError('new final protocol requires explicit selected model format')
        choice=selected.get(definition['model'],{})
        fmt=contrast_sec_config(protocol,contrast)
        if fmt!=choice.get('sec_config'):
            raise ValueError('frozen model format differs from measured selected format')
        path=Path(spec['sketch_manifest'])
        if file_binding(path) not in protocol['runner']['used_inputs'].values():
            raise ValueError('selected sketch manifest must match actual bound bytes')
        asset=json.loads(path.read_text())
        if ({k:asset.get('identity',{}).get(k) for k in ('bits','group_size')}!=fmt
            or asset.get('certificate_id')!=spec['certificate_id']):
            raise ValueError('selected format/certificate differs from actual sketch manifest')
        if (contrast in required and definition.get('comparison_role')=='strict_same_tape'
            and underlying_method(definition['baseline_id'])!=choice.get('baseline_id')):
            raise ValueError('required strict comparison differs from selected model baseline')


def validate_selected_configs(protocol, selected):
    """Compare frozen per-model choices before any protected body/head access."""
    from sec.report_evidence import tuning_configuration
    validate_selected_formats(protocol,selected,require_explicit=True)
    for contrast, spec in protocol['runner']['contrasts'].items():
        definition = protocol['contrasts'][contrast]
        model = definition['model']
        if model not in selected or 'method_configs' not in selected[model]:
            raise ValueError('measured selected model configuration missing')
        for method, config in spec['method_configs'].items():
            underlying = underlying_method(method)
            expected = selected[model]['method_configs'].get(underlying)
            actual = tuning_configuration(underlying,config,temperature=int(definition['temperature_f32_bits'],16),effective=True)
            if expected is None or actual != expected:
                raise ValueError('frozen method configuration differs from measured selected configuration')


def _grid(config, out, identity, admission, model, method, candidates, role):
    """One complete Latin cycle of real singleton phases; resume exact journals.

    A phase contains one candidate and one physical round. Each candidate visits
    every serial position once. Rounds are explicit fixed sessions; within-method
    state/tape/repeat/round targets are identical across candidate configurations.
    Compilation calls precede each phase and do not enter the ranking.
    """
    from sec.benchmark import run_balanced_blocks
    from sec.benchmark_study import prepare_model, resources, benchmark_payloads, HostNative
    from sec.benchmark_reports import completed_phase, verify_payloads
    from sec.methods import prepare_method
    from sec.method_order import randomized_orders, order_identity
    from sec.pilot_measurement import make_schedule,_close_runtimes
    from sec.report_evidence import tuning_configuration, tuning_candidate
    settings=config['pilot']['measurement'];design=config['pilot']['calibration']
    sampling=sampling_design(config)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    ids=[canonical_sha256(c) for c in candidates]
    stratum={'model':model,'method':method,'role':role}
    order=randomized_orders(ids,settings['seed'],stratum,len(ids))
    record={'identity':identity,'role':role,'model':model,'method':method,
        'candidate_order':order_identity(ids,settings['seed'],stratum),'round_orders':[list(x) for x in order],
        'candidates':candidates,'phases':{},'status':'running'}
    if sampling['explicit']:record['sampling_design']=sampling
    path=out/'grid.json'
    if path.exists():
        previous=read_verified_json(path)
        for key in ('identity','role','model','method','candidate_order','round_orders','candidates'):
            if previous[key]!=record[key]:raise ValueError('tuning source/design changed; new output required')
        if previous.get('sampling_design')!=record.get('sampling_design'):
            raise ValueError('tuning sampling seed changed; new output required')
        record=previous
    else:publish_json(path,record)
    for round_index, sequence in enumerate(order):
        session=f'{design["tuning"]["session_id"]}/{role}/{method}/round-{round_index}'
        for position, choice in enumerate(sequence):
            key=f'{round_index}/{choice}';directory=out/key
            if key in record['phases']:
                entry=record['phases'][key]
                verify_payloads(entry['payload_bindings'])
                if completed_phase(directory/'measured')!=entry['measured'] or completed_phase(directory/'warmup')!=entry['warmup']:
                    raise ValueError('tuning physical phase changed')
                continue
            candidate=candidates[ids.index(choice)];fmt=candidate['format'];cfg=candidate['configuration']
            asset,oracle,states,meta=prepare_model(model,settings,identity,fmt['bits'],fmt['group_size'],load_native=method=='native_dense')
            prepared=[];runtimes={}
            try:
                start=perf_counter();prepared.append(prepare_method(method,asset,cfg,oracle))
                if method=='native_dense':prepared[0]=HostNative(prepared[0]);prepared[0].method_id=method
                runtimes={id(m.runtime):m.runtime for m in prepared if getattr(m,'runtime',None) is not None}
                preparation=perf_counter()-start
                used={**identity['used_inputs'],'asset':file_binding(asset.manifest_path),'admission':file_binding(admission)}
                options=dict(model=model,seed=sampling['selection_seed'],session=session,used=used,
                    restart=identity['restart_command'],format_id=f'q{fmt["bits"]}-g{fmt["group_size"]}')
                warm_states={next(iter(states)):next(iter(states.values()))}
                warm=run_balanced_blocks(tuple(prepared),warm_states,make_schedule(prepared,warm_states,repeats=1,tapes=1,regime='warmup',**options),directory/'warmup')
                if warm['status']!='complete':return {'status':'interrupted','grid':file_binding(path)}
                measured=run_balanced_blocks(tuple(prepared),states,make_schedule(prepared,states,
                    repeats=design['tuning']['timing_repeats'],tapes=design['tuning']['tapes_per_position'],regime='tuning',**options),directory/'measured')
                if measured['status']!='complete':return {'status':'interrupted','grid':file_binding(path)}
                if not measured['statistical_input']['complete_latency_mean_eligible']:raise ValueError('unfinished tuning effort; retain whole candidate cycle')
                from sec.resume import method_binding
                binding=method_binding(prepared[0])
                record['phases'][key]={**meta,'configuration':tuning_configuration(method,binding['config'],binding=binding,temperature=0x3f800000,effective=True),
                    'format':fmt,'session':session,'serial_position':position,'warmup':warm,'measured':measured,
                    'method_preparation_seconds':preparation,'resources':resources(asset,oracle,runtimes=tuple(runtimes.values())),
                    'payload_bindings':benchmark_payloads(model,settings,identity,asset)}
                publish_json(path,record)
            finally:
                _close_runtimes(runtimes)
                del prepared,runtimes,asset,oracle,states
                gc.collect()
                import mlx.core as mx
                mx.clear_cache()
    order_record={k:record[k] for k in ('identity','role','model','method','candidate_order','round_orders','candidates')}
    if 'sampling_design' in record:order_record['sampling_design']=record['sampling_design']
    order_record['session_prefix']=design['tuning']['session_id']
    order_record['phases']={key:{'measurement':file_binding(out/key/'measured'/'result.json'),
        'warmup':file_binding(out/key/'warmup'/'result.json')} for key in record['phases']}
    order_path=out/'order.json';publish_json(order_path,order_record)
    order_binding=file_binding(order_path);order_cache={}
    result=[]
    for candidate,choice in zip(candidates,ids):
        entries=[record['phases'][f'{r}/{choice}'] for r in range(len(order))]
        item={'configuration':entries[0]['configuration'], 'format':candidate['format'],'order_evidence':order_binding,
            'measurements':[file_binding(out/f'{r}/{choice}'/'measured'/'result.json') for r in range(len(order))]}
        verified=tuning_candidate(model,method,item,order_cache=order_cache)
        item.update(eligible=True,mean_complete_cost_us=verified['cost'],schedule_sha256=verified['schedule_sha256'])
        result.append(item)
    record.update(status='complete',results=result);publish_json(path,record)
    return {'status':'complete','candidates':result,'grid':file_binding(path)}


def collect_tuning(config, out, identity, admission, base):
    design=config['pilot']['calibration'];policy=design['tuning']
    sampling=sampling_design(config)
    if policy['version']!='staged-independent-v1':raise ValueError('unknown tuning design')
    rehearsal=policy['profile']=='rehearsal_subset'
    if rehearsal and design['mode']!='development_rehearsal':raise ValueError('subset tuning cannot authorize final pilot')
    if set(design['baseline_candidates'])!={'dense_certified','dense_fused'}:
        raise ValueError('independent tuning requires both strict dense baselines')
    tuning={};frontier={};formats={};grids={}
    for model in design['models']:
        front=_grid(config,Path(out)/model/'frontier',identity,admission,model,'selective_gumbel',
            [{'format':fmt,'configuration':{**base,'rows_per_group':4,'group_indexing':'division'}} for fmt in design['formats']], 'format_frontier')
        if front['status']!='complete':return front
        frontier[model]=front['candidates'];grids[f'{model}/frontier']=front['grid']
        chosen=min(front['candidates'],key=lambda c:(c['mean_complete_cost_us'],canonical_sha256(c['format'])))
        fmt=chosen['format'];formats[model]=fmt;tuning[model]={}
        for method in METHODS:
            result=_grid(config,Path(out)/model/method,identity,admission,model,method,
                [{'format':fmt,'configuration':c} for c in candidate_grid(method,base,rehearsal=rehearsal)],'parameter_tuning')
            if result['status']!='complete':return result
            tuning[model][method]=result['candidates'];grids[f'{model}/{method}']=result['grid']
    selected=select_tuning_candidates(tuning)
    result={'status':'complete','format':'sec-development-tuning-v1','selection_rule':RULE,'profile':policy['profile'],
        'format_frontier':frontier,'selected_formats':formats,'tuning':tuning,'grids':grids,
        'selected':{model:{method:canonical_sha256(item['configuration']) for method,item in methods.items()} for model,methods in selected.items()},
        'method_configs':{model:{method:item['configuration'] for method,item in methods.items()} for model,methods in selected.items()},
        'final_calibration_bindings':'incomplete until actual final calibration/freeze/workload/forecast',
        'scope':'staged format then independent parameters; no joint global optimum claim'}
    if sampling['explicit']:result['sampling_design']=sampling
    publish_json(Path(out)/'tuning.json',result);return result


def _historical_configuration(method,config,manifest,*,binding=None):
    """Original admission/source join for exposure only; never current admission."""
    import os
    from sec.report_evidence import read,tuning_configuration
    from sec.resume import used_input_entries
    config=dict(config)
    if 'qualification_manifest' in config:
        used=used_input_entries(manifest);admission=used['admission']
        if Path(config['qualification_manifest']).resolve()!=Path(admission['path']).resolve():
            raise ValueError('historical admission path differs from original phase')
        qualification=read(admission);identity=qualification['identity']
        if (qualification['status']!='qualified' or
            qualification['qualification_id']!='retained-'+canonical_sha256(identity) or
            any(qualification.get(k)!=v for k,v in identity.items()) or
            canonical_sha256(qualification['checks'])!=identity['checks_sha256'] or
            qualification['qualification_id']!=config.get('qualification_id')):
            raise ValueError('historical admission canonical identity differs')
        for relative,digest in qualification['source_hashes'].items():
            path=os.path.normpath('sec/'+relative)
            prefix='source:' if path.startswith('sec/') else 'schema:' if path.startswith('schemas/') else None
            if prefix is not None and used.get(prefix+path,{}).get('sha256')!=digest:
                raise ValueError('historical admission source differs from bound original phase')
        config.pop('qualification_manifest');config.pop('qualification_id')
    return tuning_configuration(method,config,binding=binding,
        temperature=manifest['temperature_f32_bits'],effective=True)


def verify_candidate_order(binding, *, historical=False):
    """Join seeded outer slots to actual phase bindings, cells and physical order."""
    from sec.report_evidence import read,tuning_configuration
    from sec.report_synthesis import historical_phase
    from sec.method_order import randomized_orders,order_identity
    record=read(binding);policy=record['candidate_order']
    candidates=record['candidates'];ids=[canonical_sha256(c) for c in candidates]
    if len(set(ids))!=len(ids):raise ValueError('duplicate candidate order slot')
    if policy!=order_identity(ids,policy['rule']['seed'],{'model':record['model'],'method':record['method'],'role':record['role']}):
        raise ValueError('candidate order identity differs')
    orders=randomized_orders(ids,policy['rule']['seed'],policy['stratum'],len(ids))
    if record['round_orders']!=[list(x) for x in orders]:raise ValueError('candidate order cycle differs')
    expected={f'{r}/{choice}' for r,sequence in enumerate(orders) for choice in sequence}
    if set(record['phases'])!=expected:raise ValueError('incomplete candidate order cycle')
    seen=set();end=None;members={choice:[] for choice in ids};outcomes={};sampling_rows=[];sampling_phases=[]
    for r,sequence in enumerate(orders):
        session=f'{record["session_prefix"]}/{record["role"]}/{record["method"]}/round-{r}'
        for choice in sequence:
            phase=record['phases'][f'{r}/{choice}'];candidate=candidates[ids.index(choice)]
            for role in ('warmup','measurement'):
                bound=phase[role];digest=canonical_sha256(bound)
                if digest in seen:raise ValueError('reused candidate phase binding')
                seen.add(digest)
                result,raw,manifest=_verified_phase(bound)
                if not raw['complete_latency_mean_eligible']:raise ValueError('unfinished candidate phase')
                method=record['method'];bindings=manifest['method_bindings']
                if len(bindings)!=1 or bindings[0]['method_id']!=method:raise ValueError('candidate phase method differs')
                if historical:
                    actual=_historical_configuration(method,bindings[0]['config'],manifest,binding=bindings[0])
                    expected_config=_historical_configuration(method,candidate['configuration'],manifest)
                else:
                    actual=tuning_configuration(method,bindings[0]['config'],binding=bindings[0],temperature=manifest['temperature_f32_bits'],effective=True)
                    expected_config=tuning_configuration(method,candidate['configuration'],temperature=manifest['temperature_f32_bits'],effective=True)
                if actual!=expected_config:raise ValueError('candidate phase configuration differs from order slot')
                rows=raw['observations'];fmt=candidate['format']
                expected_seed=record.get('sampling_design',{}).get('selection_seed',policy['rule']['seed'])
                if any(row['rng_seed']!=expected_seed for row in rows):
                    raise ValueError('selection raw seed differs from actual grid sampling design')
                sampling_rows.extend({key:row[key] for key in ('method_id','rng_seed','sample_id','raw_record_sha256')} for row in rows)
                sampling_phases.append(bound)
                from sec.resume import used_input_entries
                asset=read(used_input_entries(manifest)['asset'])
                if {k:asset['identity'][k] for k in ('bits','group_size')}!=fmt:
                    raise ValueError('candidate phase actual asset format differs from order slot')
                if not rows or any(row['session_id']!=session or row['model_id']!=record['model'] or
                    row['format_id']!=f'q{fmt["bits"]}-g{fmt["group_size"]}' or row['regime']!=('warmup' if role=='warmup' else 'tuning') for row in rows):
                    raise ValueError('candidate phase cells differ from order slot')
                first=min(row['started_monotonic_ns'] for row in rows)
                last=max(row['ended_monotonic_ns'] for row in rows)
                if end is not None and first<end:raise ValueError('actual candidate phase execution order differs')
                end=last
                for row in rows:
                    expected_status='native_finite' if method=='native_dense' else 'certified'
                    expected_guarantee='empirical_only' if method=='native_dense' else 'certified_real_head'
                    provenance=manifest['hidden_states'][row['state_id']]['producer_provenance']
                    if (row['status']!=expected_status or row['guarantee']!=expected_guarantee or
                        not row['complete_boundary'] or not row['synchronized'] or
                        provenance['source_split'] not in ('train','validation') or
                        provenance['document_id']!=row['document_id'] or provenance['position']!=row['position']):
                        raise ValueError('candidate physical boundary/development provenance differs')
                if method!='native_dense':
                    for row in rows:
                        target=(row['state_id'],row['sample_id'],row['rng_seed'])
                        if row['status']!='certified' or row['guarantee']!='certified_real_head':raise ValueError('strict tuning phase is uncertified')
                        if target in outcomes and outcomes[target]!=row['token_id']:raise ValueError('strict tuning same-tape winner differs')
                        outcomes[target]=row['token_id']
            members[choice].append(phase['measurement'])
    return {'record':record,'members':members,'sampling_rows':sampling_rows,'sampling_phases':sampling_phases}


def _frontier_coverage(record, *, require_full=False, design=None):
    models=set(record['tuning'])
    if not models or any(set(record[k])!=models for k in ('format_frontier','selected_formats','selected','method_configs')):
        raise ValueError('format frontier model coverage differs from tuned models')
    if require_full and models!={'smol','qwen'}:
        raise ValueError('full format frontier requires both models')
    formats=design['formats'] if design is not None else None
    if require_full:
        supported=[{'bits':b,'group_size':g} for b in (4,6,8) for g in (32,64)]
        if formats is not None and sorted(formats,key=canonical_sha256)!=sorted(supported,key=canonical_sha256):
            raise ValueError('full prospective frontier requires all six supported formats')
        formats=supported
    if design is not None and models!=set(design['models']):
        raise ValueError('prospective frontier model coverage differs')
    for candidates in record['format_frontier'].values():
        actual=[canonical_sha256(c['format']) for c in candidates]
        if not actual or len(set(actual))!=len(actual) or (formats is not None and set(actual)!={canonical_sha256(f) for f in formats}):
            raise ValueError('prospective format frontier coverage differs')


def verify_tuning_selection(binding, *, require_full=False, design=None, order_cache=None):
    """Recompute current evidence minima; recorded summaries are never authority."""
    from sec.report_evidence import read,tuning_candidate
    record=read(binding)
    if record.get('format')!='sec-development-tuning-v1' or record.get('status')!='complete' or record.get('selection_rule')!=RULE:
        raise ValueError('complete current independent tuning evidence required')
    if require_full and record.get('profile')!='full_grid':raise ValueError('full tuning grid required for freeze')
    _frontier_coverage(record,require_full=require_full,design=design)
    cache={} if order_cache is None else order_cache
    verified={}
    for model,methods in record['tuning'].items():
        if set(methods)!=set(METHODS):raise ValueError('all independent method configurations required')
        verified[model]={}
        for method,candidates in methods.items():
            schedules=set();verified[model][method]=[]
            for item in candidates:
                if 'order_evidence' not in item:raise ValueError('actual candidate order evidence required')
                value=tuning_candidate(model,method,item,order_cache=cache)
                schedules.add(value['schedule_sha256'])
                verified[model][method].append({**item,'mean_complete_cost_us':value['cost'],'eligible':True})
            if len(schedules)!=1:raise ValueError('tuning candidate target/schedule differs')
            # Closed profile coverage is checked against actual configurations.
            configs=[c['configuration'] for c in candidates]
            if method=='native_dense':expected=candidate_grid(method,{},rehearsal=record['profile']=='rehearsal_subset')
            else:
                base={k:v for k,v in configs[0].items() if k not in ('rows_per_group','group_indexing')}
                expected=candidate_grid(method,base,rehearsal=record['profile']=='rehearsal_subset')
            if len(configs)!=len(expected) or {canonical_sha256(c) for c in configs}!={canonical_sha256(c) for c in expected}:
                raise ValueError('actual tuning grid configuration coverage differs')
    selected=select_tuning_candidates(verified)
    hashes={model:{method:canonical_sha256(item['configuration']) for method,item in methods.items()} for model,methods in selected.items()}
    configs={model:{method:item['configuration'] for method,item in methods.items()} for model,methods in selected.items()}
    if record['selected']!=hashes or record['method_configs']!=configs:raise ValueError('recorded selected configuration differs from measured minimum')
    for model,candidates in record['format_frontier'].items():
        actual=[];schedules=set()
        for item in candidates:
            value=tuning_candidate(model,'selective_gumbel',item,order_cache=cache)
            schedules.add(value['schedule_sha256']);actual.append({**item,'mean_complete_cost_us':value['cost']})
        if len(schedules)!=1:raise ValueError('format frontier matched target/schedule differs')
        fmt=min(actual,key=lambda c:(c['mean_complete_cost_us'],canonical_sha256(c['format'])))['format']
        if record['selected_formats'][model]!=fmt or any(c['format']!=fmt for cs in record['tuning'][model].values() for c in cs):
            raise ValueError('selected format differs from staged measured frontier')
    return record


def validate_pilot_tuning(pilot):
    verify_pilot_sampling(pilot)
    if 'tuning' not in pilot['result']:raise ValueError('bound actual selected tuning evidence required')
    measured=verify_tuning_selection(pilot['result']['tuning'],require_full=True)
    if set(measured['method_configs'])!={'smol','qwen'}:raise ValueError('both models require actual independent tuning')
    for model,configs in measured['method_configs'].items():
        selected=pilot['result']['selected'].get(model,{})
        if selected.get('method_configs')!=configs or selected.get('sec_config')!=measured['selected_formats'][model]:
            raise ValueError('pilot selected configuration differs from bound actual tuning minimum')
    from sec.report_evidence import read,tuning_configuration,tuning_cost
    from sec.report_synthesis import historical_phase
    collection=read(pilot['measurement_manifest'])
    if collection.get('status')!='complete' or collection.get('tuning_binding')!=pilot['result']['tuning']:
        raise ValueError('selected-pair calibration binding differs from actual tuning')
    for model,configs in measured['method_configs'].items():
        rows=[];sessions=set()
        for entry in collection['phases'].values():
            if entry['model']!=model:continue
            if entry['format']!=measured['selected_formats'][model]:raise ValueError('calibration format differs from selected format')
            directory=Path(entry['directory'])/'measured'
            result,raw,manifest=historical_phase(file_binding(directory/'result.json'))
            if result!=entry['measured'] or not raw['complete_latency_mean_eligible']:raise ValueError('actual selected-pair calibration phase differs')
            for binding in manifest['method_bindings']:
                method=underlying_method(binding['method_id'])
                actual=tuning_configuration(method,binding['config'],binding=binding,temperature=manifest['temperature_f32_bits'],effective=True)
                if actual!=configs.get(method):raise ValueError('calibrated method differs from measured selected configuration')
            sessions.add(entry['session']);rows.extend(raw['observations'])
        if sessions!=set(pilot['resolved_design']['session_ids']):raise ValueError('selected-pair calibration crossed sessions incomplete')
        candidates=('dense_certified','dense_fused')
        costs={method:tuning_cost([r for r in rows if r['method_id']==method],method) for method in candidates}
        if pilot['result']['selected'][model]['baseline_id']!=min(candidates,key=lambda m:(costs[m],m)):
            raise ValueError('selected baseline differs from actual common calibration minimum')
    return measured
