"""Development-only sampling design and complete-cost constant dispatch fitting."""
from __future__ import annotations
from collections import defaultdict
import math
from pathlib import Path
from sec.artifacts import canonical_sha256, publish_json
from sec.contracts import JsonMap
from sec.analysis import KEYS, analyze_paired, _aggregate
from sec.pilot_measurement import collect_development, normalize_phase
from sec.development_tuning import select_tuning_candidates
from sec.pilot_calibration import (variance_components, precision_plan, calibrate_bootstrap,
                                   tail_diagnostics, repetition_plan, incidence_count)


def fit_dispatch(development_observations: tuple[JsonMap,...]) -> JsonMap:
    """Select the smaller document-equal mean among measured constant wrappers.

    Rows may supply directly measured wrapper costs; explicit measured overhead
    is also accepted for synthetic/reproduction fixtures. No threshold fit is
    inferred from candidate counts or stage-only times.
    """
    if not development_observations:raise ValueError('development observations required')
    bydoc=defaultdict(list)
    for r in development_observations:
        if r['partition']!='development' or not r['complete']:raise ValueError('completed development-only dispatch costs required')
        dense=r['dense_wrapper_us'] if 'dense_wrapper_us' in r else r['baseline_us']+r.get('dispatch_overhead_us',0)
        sec=r['sec_wrapper_us'] if 'sec_wrapper_us' in r else r['sec_us']+r.get('dispatch_overhead_us',0)
        if not ('dense_wrapper_us' in r and 'sec_wrapper_us' in r) and 'dispatch_overhead_us' not in r:
            raise ValueError('measured wrapper cost/overhead required')
        if any(not math.isfinite(x) or x<=0 for x in (dense,sec)):raise ValueError('positive complete costs required')
        bydoc[r['document_id']].append((dense,sec))
    costs=[math.fsum(math.fsum(v[i] for v in values)/len(values) for values in bydoc.values())/len(bydoc) for i in (0,1)]
    selected=0 if costs[0]<=costs[1] else 1
    return {'policy':'always_dense' if selected==0 else 'pure_sec','mean_complete_cost_us':costs[selected],
        'candidate_mean_costs_us':dict(zip(('always_dense','pure_sec'),costs)),'training_documents':len(bydoc),
        'policy_class':'constant complete-cost wrapper; no postscan or state-dependent threshold claim',
        'training_sha256':canonical_sha256(development_observations)}


def _protocol(rows, config, contrast='primary', baseline=None, sec='selective_gumbel'):
    design=config['pilot']['calibration']
    schedule=[{k:r[k] for k in KEYS} for r in rows]
    return {'protocol_id':'development-pilot','input_sha256':canonical_sha256(config),
        'baseline_id':baseline,'sec_id':sec,'session_ids':design['session_ids'],'primary_id':contrast,'secondary_ids':[],
        'population_documents':len(design['document_ids']),'schedule':schedule,'schedule_sha256':canonical_sha256(schedule),
        'bootstrap_resamples':design['diagnostic_bootstrap_resamples'],'bootstrap_seed':design['bootstrap_seed'],
        'alpha':.05,'inference':'model_based_fixed_sessions'}


def summarize_development(collection, config):
    design=config['pilot']['calibration'];candidates={};allrows={};tails=[];warmups=[]
    from sec.development_tuning import sampling_design,collection_sampling_evidence,verify_collection_coverage
    sampling=sampling_design(config)
    if 'tuning' in collection:
        if design['mode']=='final_development_pilot':verify_collection_coverage(collection,config)
        domains=collection_sampling_evidence(collection,sampling)
    elif sampling['explicit'] or design['mode']=='final_development_pilot':
        raise ValueError('actual selection domain evidence required')
    else:
        domains={'eligible':False,'reason':'legacy calibration participates in format selection; no fresh selected-configuration trials'}
    for model in design['models']:
        for fmt in ([collection['tuning']['selected_formats'][model]] if 'tuning' in collection else design['formats']):
            format_id=f'q{fmt["bits"]}-g{fmt["group_size"]}'
            phases=[entry for entry in collection['phases'].values() if entry['model']==model and entry['format']==fmt]
            for baseline in design['baseline_candidates']:
                rows=tuple(r for entry in phases for r in normalize_phase(Path(entry['directory'])/'measured',
                    protocol_id='development-pilot',input_sha256=canonical_sha256(config),contrast_id='primary',baseline_id=baseline,sec_id='selective_gumbel'))
                protocol=_protocol(rows,config,baseline=baseline)
                result=analyze_paired(rows,protocol)
                if result['status']!='complete':raise ValueError('incomplete development calibration')
                docs,vectors,crossed=_aggregate(rows,design['session_ids'],(baseline,'selective_gumbel'))
                key=f'{model}/{format_id}/{baseline}'
                candidates[key]={'analysis':result,'baseline_mean_us':math.fsum(v[0] for v in vectors)/len(vectors),
                    'sec_mean_us':math.fsum(v[1] for v in vectors)/len(vectors),'format':fmt,'model':model,'baseline_id':baseline,
                    'vectors':vectors,'documents':docs}
                allrows[key]=rows
            for entry in phases:
                measured=entry['measured']['statistical_input']['observations']
                for row in measured:
                    if row['method_id']!='selective_gumbel':continue
                    telemetry=row['result']['telemetry']
                    from sec.contracts import TapeKey
                    from sec.random_tape import address_for_block
                    domain=canonical_sha256(address_for_block(TapeKey(row['rng_seed'],row['sample_id'],0,'gumbel',1),0))
                    event=bool(telemetry.get('fallback_reason') or telemetry.get('exact_refinement_rows',0) or telemetry.get('forced_path'))
                    tails.append({'state_id':row['document_id']+':'+str(row['position']),'model_id':model,'format_id':format_id,
                        'tape_domain':domain,'event':event,'forced':False})
                warmups.extend({'phase':entry['directory'],'method_id':r['method_id'],'elapsed_us':r['elapsed_ns']/1000}
                    for r in entry['warmup']['statistical_input']['observations'])
    selections={};calibrations={}
    for model in design['models']:
        options={k:v for k,v in candidates.items() if v['model']==model}
        # Select fastest baseline across its same-target format replays; select
        # SEC independently. Recompute selected matched comparison within format.
        selected_baseline=min(design['baseline_candidates'],key=lambda b:(math.fsum(v['baseline_mean_us'] for v in options.values() if v['baseline_id']==b)/sum(v['baseline_id']==b for v in options.values()),b))
        key=min((k for k,v in options.items() if v['baseline_id']==selected_baseline),key=lambda k:options[k]['sec_mean_us'])
        chosen=options[key];rows=allrows[key];paired=defaultdict(dict)
        for r in rows:paired[tuple(r[k] for k in KEYS[:-1])][r['method_id']]=r
        effects=[]
        for values in paired.values():
            b=values[selected_baseline];s=values['selective_gumbel']
            effects.append({**b,'effect_us':b['elapsed_us']-s['elapsed_us']})
        components=variance_components(effects)
        mc=calibrate_bootstrap(chosen['vectors'],design['endpoint_tolerance_us'],design['log_ratio_tolerance'],.05,
            len(design['secondary_ids']),design['bootstrap_seed'],design['tail_probability_tolerance'])
        dispatch_rows=[]
        for entry in collection['phases'].values():
            if entry['model']!=model or entry['format']!=chosen['format']:continue
            normalized=normalize_phase(Path(entry['directory'])/'measured',protocol_id='development-pilot',
                input_sha256=canonical_sha256(config),contrast_id='primary',baseline_id='constant_dispatch/'+selected_baseline,sec_id='constant_dispatch/selective_gumbel')
            docs,vec,_=_aggregate(normalized,[entry['session']],('constant_dispatch/'+selected_baseline,'constant_dispatch/selective_gumbel'))
            dispatch_rows.extend(dict(document_id=d,state_id=d,baseline_us=v[0],sec_us=v[1],dense_wrapper_us=v[0],
                sec_wrapper_us=v[1],partition='development',complete=True) for d,v in zip(docs,vec))
        dispatch=fit_dispatch(tuple(dispatch_rows))
        selections[model]={'baseline_id':selected_baseline,'sec_config':chosen['format'],'dispatch':dispatch,'candidate_key':key}
        if 'tuning' in collection:selections[model]['method_configs']=collection['tuning']['method_configs'][model]
        planning_effects=list(chosen['analysis']['document_effects_us'].values())
        calibrations[model]={'variance':components,'precision':precision_plan(planning_effects,design['absolute_resolutions_us'],design['population_documents']),
            'bootstrap':mc,'timing_repeat_plan':repetition_plan(components,min(design['absolute_resolutions_us']),
                min(len({r['position'] for r in rows if r['document_id']==d}) for d in chosen['documents']),design['tapes_per_position'])}
    trend_calibrations={key:entry['trend_warmup'] for key,entry in collection['phases'].items()}
    trend_rule=next(iter(trend_calibrations.values()))['rule']
    if any(x['rule']!=trend_rule or x['status']!='complete' for x in trend_calibrations.values()):raise ValueError('inconsistent or incomplete precision warmup')
    forced_costs={key:{label:max(r['elapsed_ns']/1000 for r in result['statistical_input']['observations'])
        for label,result in paths.items()} for key,paths in collection['forced'].items()}
    from sec.method_order import order_rule
    incidence=domains['natural_incidence'] if 'natural_incidence' in domains else tail_diagnostics(tails)
    incidence['post_selection_eligible']=domains['eligible']
    if not domains['eligible']:
        for scope in incidence['scopes'].values():
            scope['zero_event_upper']=None
            scope['interval_scope']='ineligible after selection; retained domain/event counts only'
    return {**({'tuning':collection['tuning_binding']} if 'tuning_binding' in collection else {}),'selected':selections,'candidates':candidates,'calibration':calibrations,'natural_incidence':incidence,
        'sampling_domains':domains,
        'method_order':order_rule(config['pilot']['measurement']['seed']),
        'forced_path_cost_us':forced_costs,'tail_cost_scope':'observed stress maxima are scenario costs, never proved global upper bounds',
        'warmup':{'rule':'compilation call followed by precision-linked successive-window trend calibration',
            'trend_rule':trend_rule,'trend_calibrations':trend_calibrations,
            'observed_first_calls':warmups,'drift_policy':'retain all drift/slow outcomes; no thermal exclusion'},
        'memory_context':{'profile':'batch-one immutable collected positions','small_batch_admitted':False,
            'contexts':'all collection positions retained; decode short/long definitions require Task14A fit/memory evidence'},
        'resource_forecast':{'measurement_seconds':math.fsum(r['elapsed_ns'] for e in collection['phases'].values() for r in e['measured']['statistical_input']['observations'])/1e9,
            'termination_rule':False,'scope':'measured development complete calls only; setup/forced paths separate'}}


def pilot(config: JsonMap, out: Path) -> JsonMap:
    if config.get('pilot',{}).get('partition')!='development_only':raise ValueError('pilot requires development partition')
    if 'calibration' not in config['pilot']:raise ValueError('Task12 development calibration config required; historical Task11 starter counts are not calibration')
    from sec.config import validate_record
    validate_record('config',config)
    import copy
    config=copy.deepcopy(config)
    design=config['pilot']['calibration']
    from sec.development_tuning import sampling_design
    sampling_design(config)
    if any(not d.startswith('wikitext/validation/') for d in design['document_ids']):
        raise ValueError('primary pilot calibration requires WikiText validation documents; keep other corpora separate')
    design['tapes_per_position']=max(design['tapes_per_position'],incidence_count(design['tail_zero_event_resolution']))
    if design['mode']=='final_development_pilot' and ('tuning' not in design or design['tuning']['profile']!='full_grid'):
        raise ValueError('final pilot requires full current independent tuning')
    if design['mode'] not in ('development_rehearsal','final_development_pilot'):raise ValueError('unknown development pilot mode')
    collection=collect_development(config,Path(out)/'measurement')
    if collection['status']!='complete':return {'status':'interrupted','protected_outcomes':'sealed'}
    result=summarize_development(collection,config)
    manifest={'status':'complete','phase':design['mode'],'authorizes_protected':False,
        'config_sha256':canonical_sha256(config),'source_commit':collection['identity']['source_commit'],
        'used_inputs':collection['identity']['used_inputs'],'admission':collection['admission'],
        'measurement_manifest':__import__('sec.resume',fromlist=['file_binding']).file_binding(Path(out)/'measurement'/'collection.json'),
        'protected_outcomes':'sealed','result':result,
        'resolved_design':design,
        'freeze_ready':design['mode']=='final_development_pilot' and all(
            set(collection['forced'].get(f'{m}/q{f["bits"]}-g{f["group_size"]}',{}))=={'cpu','dense','masked_dense','source_domain'}
            for m in design['models'] for f in ([collection['tuning']['selected_formats'][m]] if 'tuning' in collection else design['formats']))}
    publish_json(Path(out)/'manifest.json',manifest)
    return manifest
