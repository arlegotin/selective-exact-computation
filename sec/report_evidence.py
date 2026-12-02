"""Closed requirement contracts and authoritative, applicable review receipts."""
from pathlib import Path
import hashlib
import json
import zipfile
from sec.artifacts import canonical_sha256,read_verified_json

REVIEW_TOPICS={
 'scientific_claim_scope':('target','baseline_fairness','protected_design','negative_results','tail_limits','novelty'),
 'numerical_statistical_validity':('exact_target','numerical_chain','same_tape_fallback','locked_analysis','censoring','replication'),
 'implementation_recovery':('source_identity','contracts','transactional_recovery','raw_lineage','fresh_reproduction','report_coverage')}
REQUIRED_KINDS={
 'R01':{'study','assets','controls','reproduction'},'R02':{'source_review'},'R03':{'source_review','recovery'},
 'R04':{'source_review','study'},'R05':{'source_review','qualification'},'R06':{'source_review','qualification'},
 'R07':{'source_audit','historical_diagnostic'},'R08':{'source_review','qualification'},
 'R09':{'source_review','qualification'},'R10':{'source_review','qualification'},
 'R11':{'source_review','qualification','controls'},'R12':{'source_review','qualification'},
 'R13':{'source_review','qualification'},'R14':{'assets'},'R15':{'partitions'},
 'R16':{'baselines','controls'},'R17':{'synthesis'},'R18':{'calibration','controls'},
 'R19':{'study'},'R20':{'study','controls','synthesis'},'R21':{'refinement'},
 'R22':{'source_review'},'R23':{'source_review','reproduction'},'R24':{'source_review','recovery'},
 'R25':{'synthesis','reproduction','reviews'}}
MODEL_REVISIONS={'smol':'93efa2f097d58c2a74874c7e644dbc9b0cee75a2','qwen':'da87bfb608c14b7cf20ba1ce41287e8de496c0cd'}


def bound(binding):
    from sec.report import verified_evidence
    return verified_evidence(binding)


def read(binding):
    from sec.report import read_index
    return read_index(bound(binding))


def review_subject(study,source_hashes):
    return {'study_sha256':canonical_sha256(study),'source_hashes':source_hashes}


def verify_review(binding,purpose,subject):
    receipt=read(binding)
    if set(receipt)!={'format','issuer','purpose','subject','assessment','verdict'} or receipt['format']!='sec-review-receipt-v1' or receipt['issuer']!='controller':
        raise ValueError('authoritative review receipt required')
    assessment=read(receipt['assessment'])
    if assessment.get('format')!='sec-review-assessment-v1' or receipt['purpose']!=purpose or assessment['purpose']!=purpose:
        raise ValueError('review purpose differs')
    if receipt['subject']!=subject or assessment['subject']!=subject:raise ValueError('review subject/study/source differs')
    if receipt['verdict']!='approved' or assessment['verdict']!='approved' or assessment['open_findings']:
        raise ValueError('review verdict is not approved or findings remain')
    if not assessment['reviewer'] or assessment['reviewer']==assessment['author']:raise ValueError('independent reviewer required')
    if set(assessment['checks'])!=set(REVIEW_TOPICS[purpose]):raise ValueError('review assessment coverage incomplete')
    for check in assessment['checks'].values():
        if check['outcome'] not in ('passed','resolved') or not check['reason'] or not check['evidence']:
            raise ValueError('review check incomplete')
        for evidence in check['evidence']:bound(evidence)
    return assessment


def source_audit(binding):
    from sec.audit_sources import SOURCE_HASHES
    record=read(binding)
    if record.get('status')!='verified' or record.get('source_sha256')!=SOURCE_HASHES:
        raise ValueError('pinned original source audit required')
    if record.get('verified_entry_count')!=38 or len(record.get('entries',[]))!=38:
        raise ValueError('all 38 archive members required')
    for name,digest in SOURCE_HASHES.items():
        if hashlib.sha256((Path('docs/math')/name).read_bytes()).hexdigest()!=digest:raise ValueError('original source bytes changed')
    with zipfile.ZipFile('docs/math/beyond_quantization_reproducible.zip') as archive:
        manifest=archive.read('MANIFEST.json')
        if hashlib.sha256(manifest).hexdigest()!=record['archive_manifest_sha256']:raise ValueError('archive manifest differs')
        expected=json.loads(manifest)['files']
        actual={r['path']:{k:r[k] for k in ('path','bytes','sha256')} for r in record['entries'] if r['verified'] is True}
        if actual!={r['path']:r for r in expected}:raise ValueError('archive member coverage differs')
        for entry in expected:
            payload=archive.read(entry['path'])
            if len(payload)!=entry['bytes'] or hashlib.sha256(payload).hexdigest()!=entry['sha256']:raise ValueError('archive child changed')
    return record


def legacy_coverage(kind,record):
    if kind=='controls':
        return {'models':sorted(record['models']),
                'formats':{m:sorted(v['formats']) for m,v in record['models'].items()},
                'families':{m:sorted(v['families']) for m,v in record['models'].items()}}
    if kind=='baselines':
        return {'models':sorted(record['models']),
                'candidates':{m:sorted(v['candidates']) for m,v in record['models'].items()},
                'cpu_controls':{m:sorted(v['cpu_controls']) for m,v in record['models'].items()}}
    if kind=='historical_diagnostic':
        return {'state_shape':record['official_states_shape'],
                'formats':sorted([[r['bits'],r['group_size']] for r in record['results']])}
    if kind=='resources':
        return {'models':sorted(record['models']),
                'live_cache_count':{m:v['resources']['kv_ownership']['cache_count'] for m,v in record['models'].items()},
                'kv_capacity_bytes':{m:sum(a['bytes'] for a in v['resources']['kv_ownership']['allocations']) for m,v in record['models'].items()}}
    raise ValueError('unknown legacy artifact kind')


def legacy_payload(binding,kind):
    wrapper=read(binding)
    if set(wrapper)!={'format','kind','artifact','receipt'} or wrapper['format']!='sec-legacy-evidence-v1' or wrapper['kind']!=kind:
        raise ValueError('specific legacy artifact and historical review chain required')
    receipt=read(wrapper['receipt'])
    if receipt.get('format')!='sec-historical-review-receipt-v1' or receipt.get('verdict')!='accepted_historical' or receipt.get('issuer')!='controller':
        raise ValueError('authoritative accepted historical receipt required')
    if receipt['artifact']!=wrapper['artifact'] or receipt['artifact_kind']!=kind:
        raise ValueError('historical receipt artifact/kind differs')
    if receipt['authorizes_current_or_protected'] is not False or not receipt['coverage'] or not receipt['review_scope']:
        raise ValueError('historical receipt scope missing')
    if not receipt['review_chain'] or not receipt['byte_audits'] or not receipt['producer_sources']:
        raise ValueError('historical review/source/byte chain incomplete')
    for item in receipt['review_chain']+receipt['byte_audits']:bound(item)
    bound(receipt['observed_ledger_snapshot'])
    import subprocess
    for producer in receipt['producer_sources'].values():
        if not producer['source_hashes']:raise ValueError('historical source inventory empty')
        for name,digest in producer['source_hashes'].items():
            if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('invalid historical Git path')
            result=subprocess.run(['git','show',producer['source_commit']+':'+name],capture_output=True,check=True)
            if hashlib.sha256(result.stdout).hexdigest()!=digest:raise ValueError('historical Git/source correspondence differs')
    inventory=read(receipt['quantitative_inventory'])
    if inventory.get('format')!='sec-historical-quantitative-inventory-v1' or inventory['artifact']!=wrapper['artifact']:
        raise ValueError('historical quantitative inventory differs')
    if inventory['roles']['report']!=wrapper['artifact'] or inventory['count']!=len(inventory['files']):
        raise ValueError('historical quantitative coverage missing')
    for item in inventory['roles'].values():
        if inventory['files'].get(item['path'],{}).get('sha256')!=item['sha256']:raise ValueError('quantitative role outside inventory')
        bound(item)
    record=read(wrapper['artifact'])
    if receipt['coverage']!=legacy_coverage(kind,record):raise ValueError('historical quantitative coverage differs')
    producer=record.get('identity',{}).get('source_commit',record.get('source_commit'))
    if producer and producer not in {p['source_commit'] for p in receipt['producer_sources'].values()}:
        raise ValueError('historical producer not covered by receipt')
    identities=record.get('identity',{}).get('used_inputs',{})
    source_entries={name.split(':',1)[1]:value['sha256'] for name,value in identities.items() if name.startswith(('source:','schema:'))}
    if source_entries:
        maps=[p['source_hashes'] for p in receipt['producer_sources'].values() if p['source_commit']==producer]
        if not maps or any(maps[0].get(name)!=digest for name,digest in source_entries.items()):
            raise ValueError('historical actual used source inventory not covered')
    return record,wrapper,receipt


def historical_diagnostic(binding):
    record,_,receipt=legacy_payload(binding,'historical_diagnostic')
    inventory=read(receipt['quantitative_inventory'])
    for role,key in (('supplied_results','supplied_results_sha256'),('official_states','official_states_sha256'),('source_script','source_script_sha256')):
        if inventory['roles'][role]['sha256']!=record[key]:raise ValueError('historical quantitative raw role differs')
    if record.get('status')!='reproduced' or record.get('bundle_sha256')!='0f56badf29ad418aff9eef27403a58b635ecd64bb030ada572a13ba5f79692f9':
        raise ValueError('original historical reproduction required')
    if record['checkpoint']['weight_sha256']!='80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1' or record['official_states_shape']!=[29,576]:
        raise ValueError('historical checkpoint/state identity differs')
    keys={(r['bits'],r['group_size']) for r in record['results']}
    if keys!={(b,g) for b in (3,4,6,8) for g in (64,576)}:raise ValueError('historical diagnostic coverage incomplete')
    if {(r['bits'],r['group_size']) for r in record['comparison']['results']}!=keys:raise ValueError('historical comparison coverage incomplete')
    if any(r['states']!=29 or r['guarantee']!='historical_empirical_only' for r in record['results']):raise ValueError('historical states/guarantee differs')
    # Actual supplied source and state identities, not an invented "reproduced" label.
    with zipfile.ZipFile('docs/math/beyond_quantization_reproducible.zip') as archive:
        hashes={hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
    for key in ('official_states_sha256','source_script_sha256','supplied_results_sha256'):
        if record[key] not in hashes:raise ValueError('historical source/state/result not in pinned archive')
    if not any(p['source_hashes'].get('sec/diagnose_bounds.py')==record['implementation_sha256'] for p in receipt['producer_sources'].values()):
        raise ValueError('historical diagnostic implementation not covered by producer snapshot')
    import numpy as np
    with zipfile.ZipFile('docs/math/beyond_quantization_reproducible.zip') as archive:
        expected=json.loads(archive.read('research_real_head/head_results.json'))['results']
    observed={(r['bits'],r['group_size']):r for r in record['results']};comparisons=[]
    for old in expected:
        actual=observed[old['bits'],old['group_size']];differences={}
        for name,target in old.items():
            if isinstance(target,(int,float,list)):
                a,b=np.asarray(actual[name]),np.asarray(target)
                if a.shape!=b.shape or not np.allclose(a,b,rtol=1e-8,atol=1e-9):raise ValueError('historical empirical comparison differs')
                differences[name]=float(np.max(np.abs(a-b)))
        comparisons.append({'bits':old['bits'],'group_size':old['group_size'],'maximum_absolute_differences':differences})
    if record['comparison']['relative_tolerance']!=1e-8 or record['comparison']['absolute_tolerance']!=1e-9 or record['comparison']['results']!=comparisons:
        raise ValueError('historical saved comparisons differ from actual original results')
    return record


def asset_manifest(binding):
    record=read(binding)
    if record.get('revision') not in MODEL_REVISIONS.values() or record.get('status')!='verified':
        raise ValueError('verified pinned original model asset required')
    if record['source_dtype']!='bfloat16' or not record['files'] or not record['license']:raise ValueError('asset dtype/files/license absent')
    from sec.assets import verify_file
    for name,item in record['files'].items():verify_file(Path(record['directory'])/name,item['sha256'],item['bytes'])
    return record


def tuning_cost(rows,method):
    from sec.analysis import _aggregate
    from statistics import mean
    normalized=[{**r,'elapsed_us':r['elapsed_ns']/1000,'tape_id':r['tape_index']} for r in rows]
    _,vectors,_=_aggregate(normalized,sorted({r['session_id'] for r in rows}),(method,))
    return mean(v[0] for v in vectors)


def tuning_configuration(method,config,*,binding=None,temperature=None,effective=False):
    """Kernel choices, with separately verified execution context removed."""
    result=dict(config)
    if temperature is not None and 'temperature_f32_bits' in result and result['temperature_f32_bits']!=temperature:
        raise ValueError('tuning temperature differs from actual target')
    if 'qualification_manifest' in result:
        qualification=read({'path':str(Path(result['qualification_manifest']).resolve()),'sha256':hashlib.sha256(Path(result['qualification_manifest']).read_bytes()).hexdigest()})
        from sec.runtime_build import source_hashes
        identity=qualification['identity']
        if qualification['status']!='qualified' or qualification['qualification_id']!='retained-'+canonical_sha256(identity) or any(qualification.get(k)!=v for k,v in identity.items()) or canonical_sha256(qualification['checks'])!=identity['checks_sha256']:
            raise ValueError('tuning admission canonical identity differs')
        if qualification['qualification_id']!=result.get('qualification_id') or qualification['source_hashes']!=source_hashes():
            raise ValueError('tuning execution admission/source differs')
    elif 'qualification_id' in result:raise ValueError('qualification ID without actual admission')
    for key in ('qualification_manifest','qualification_id','temperature_f32_bits'):result.pop(key,None)
    if method=='native_dense' and binding is not None:
        for key in ('compiled','logits_dtype'):
            if key in result and result[key]!=binding[key]:raise ValueError('native tuning choices contradict actual prepared binding')
            result[key]=binding[key]
    if effective and method in ('native_dense','dense_certified','dense_fused','selective_gumbel'):
        if method=='native_dense':
            allowed={'compiled','logits_dtype'}
            result.setdefault('compiled',True);result.setdefault('logits_dtype','bfloat16')
            if type(result['compiled']) is not bool or result['logits_dtype'] not in ('bfloat16','float32'):
                raise ValueError('invalid effective native choices')
        else:
            allowed={'rows_per_group','table_manifest'}
            result.setdefault('rows_per_group',4)
            if type(result['rows_per_group']) is not int or result['rows_per_group'] not in (1,2,4,8):
                raise ValueError('invalid effective row layout')
            if method=='selective_gumbel':
                allowed.add('group_indexing');result.setdefault('group_indexing','division')
                if result['group_indexing'] not in ('division','shift'):raise ValueError('invalid effective indexing choice')
        if set(result)-allowed:raise ValueError('unknown or irrelevant tuning configuration keys')
    return result


def tuning_candidate(model,method,item,*,order_cache=None):
    """Verify each physical phase; combine session vectors, never raw journals."""
    from sec.report_synthesis import historical_phase
    from sec.resume import used_input_entries,resolve_hidden
    from sec.confirm import executable_hashes
    if 'order_evidence' in item:
        from sec.development_tuning import verify_candidate_order
        cache={} if order_cache is None else order_cache
        key=canonical_sha256(item['order_evidence'])
        if key not in cache:cache[key]=verify_candidate_order(item['order_evidence'])
        order=cache[key];record=order['record']
        if record['model']!=model or record['method']!=method:raise ValueError('candidate order method/model differs')
        matching=[choice for choice,c in zip([canonical_sha256(c) for c in record['candidates']],record['candidates'])
                  if tuning_configuration(method,c['configuration'],effective=True)==item['configuration'] and c['format']==item['format']]
        if len(matching)!=1 or item['measurements']!=order['members'][matching[0]]:
            raise ValueError('candidate phases differ from actual ordered cycle slots')
    bindings=item.get('measurements')
    if bindings is None:bindings=[item['measurement']]
    if not bindings or len({canonical_sha256(b) for b in bindings})!=len(bindings):
        raise ValueError('distinct physical tuning phases required')
    observations=[];targets=[];seen=set()
    fields=('method_id','sample_id','rng_seed','state_id','repeat','session_id','model_id','document_id','position','tape_index','regime')
    sources=executable_hashes()
    for binding in bindings:
        result,raw,manifest=historical_phase(binding)
        inputs=used_input_entries(manifest)
        for name,digest in sources.items():
            if name.startswith(('sec/','schemas/')):
                key=('source:' if name.startswith('sec/') else 'schema:')+name
                if inputs.get(key,{}).get('sha256')!=digest:raise ValueError('tuning measurement uses another executable source')
        for reference in manifest['hidden_states'].values():resolve_hidden(reference,Path(result['resume_manifest']).parent)
        configs=[tuning_configuration(method,m['config'],binding=m,temperature=manifest['temperature_f32_bits'],effective='measurements' in item) for m in manifest['method_bindings'] if m['method_id']==method]
        rows=[r for r in raw['observations'] if r['method_id']==method]
        if configs!=[item['configuration']] or not rows or any(r['model_id']!=model for r in rows):
            raise ValueError('tuning configuration/model differs from actual measured method')
        if not raw['complete_latency_mean_eligible']:raise ValueError('unfinished tuning work')
        for row in rows:
            cell=canonical_sha256({k:row[k] for k in fields})
            if cell in seen:raise ValueError('duplicated tuning physical cell')
            seen.add(cell)
        observations.extend(rows)
        targets.append({'temperature_f32_bits':manifest['temperature_f32_bits'],
            'hidden_states':{k:v['sha256'] for k,v in manifest['hidden_states'].items()}})
    if len({canonical_sha256(t) for t in targets})!=1:raise ValueError('tuning target changed across physical sessions')
    schedule={'cells':sorted([{k:r[k] for k in fields} for r in observations],key=canonical_sha256),**targets[0]}
    return {'cost':tuning_cost(observations,method),'schedule_sha256':canonical_sha256(schedule)}


def calibration(binding):
    """R18 explicitly requires SEC and dense per-method candidate measurements."""
    from sec.report_synthesis import historical_phase
    record=read(binding)
    if record.get('format')!='sec-calibration-evidence-v1':raise ValueError('actual per-method calibration evidence required')
    required={'native_dense','dense_certified','dense_fused','selective_gumbel'}
    if set(record['tuning'])!={'smol','qwen'} or set(record['selected'])!={'smol','qwen'}:
        raise ValueError('both-model independent tuning coverage incomplete')
    order_cache={}
    for model,methods in record['tuning'].items():
        if set(methods)!=required or set(record['selected'][model])!=required:raise ValueError('independent SEC/dense tuning coverage incomplete')
        for method,candidates in methods.items():
            choices=[];effective_choices=[];costs={};schedules=set()
            for item in candidates:
                verified=tuning_candidate(model,method,item,order_cache=order_cache)
                choice=canonical_sha256(item['configuration']);choices.append(choice)
                effective_choices.append(canonical_sha256(tuning_configuration(method,item['configuration'],effective=True)))
                costs[choice]=verified['cost']
                schedules.add(verified['schedule_sha256'])
            if len(set(effective_choices))<2 or len(set(effective_choices))!=len(choices):raise ValueError('independent tuning requires distinct measured candidate configurations')
            if len(schedules)!=1:raise ValueError('tuning candidate target/schedule differs')
            if record['selected'][model][method] not in choices:raise ValueError('selected tuning configuration was not measured')
            if record.get('selection_rule')!='minimum_complete_document_session_mean_v1' or record['selected'][model][method]!=min(choices,key=lambda c:(costs[c],c)):
                raise ValueError('selected tuning configuration differs from actual weighted complete-cost minimum')
    import yaml
    from sec.preregister import validate_protocol,_source_order_gate
    protocol=yaml.safe_load(bound(record['protocol']).read_text());validate_protocol(protocol)
    pilot=read(record['calibration']);freeze=read(record['freeze'])
    if pilot.get('phase')!='final_development_pilot' or pilot.get('freeze_ready') is not True or pilot.get('authorizes_protected') is not False:
        raise ValueError('actual final development calibration required')
    from sec.development_tuning import verify_pilot_sampling,validate_selected_formats
    verify_pilot_sampling(pilot)
    if freeze.get('status')!='protocols_frozen' or freeze['pilot']!=record['calibration'] or record['protocol'] not in freeze['protocols'].values():
        raise ValueError('calibration/freeze/protocol applicability differs')
    _source_order_gate(freeze['source_ready_evidence'])
    if protocol['pilot_manifest_sha256']!=record['calibration']['sha256']:raise ValueError('protocol uses another pilot')
    selected=pilot['result']['selected']['qwen'];physical=pilot['result']['calibration']['qwen'];mc=physical['bootstrap']
    if protocol['selected_baseline_id']!=selected['baseline_id'] or protocol['sec_config']!=selected['sec_config'] or protocol['dispatch']!=selected['dispatch']:
        raise ValueError('protocol selection differs from actual calibration')
    if not mc['stable'] or protocol['analysis']['bootstrap_resamples']!=mc['resamples'] or protocol['analysis']['bootstrap_seed']!=pilot['resolved_design']['bootstrap_seed']:
        raise ValueError('protocol bootstrap calibration differs')
    if protocol['counts']['documents'] not in {p['documents'] for p in physical['precision']} or protocol['counts']['timing_repeats']<physical['timing_repeat_plan']['repeats']:
        raise ValueError('protocol count calibration differs')
    if protocol['calibration']['method_order']!=pilot['result']['method_order'] or protocol['calibration']['warmup_rule']!=pilot['result']['warmup']['trend_rule']:
        raise ValueError('method order/warmup calibration differs')
    qualification=read(pilot['admission'])
    from sec.runtime_build import source_hashes
    if qualification['qualification_id']!=protocol['qualification_id'] or qualification['source_hashes']!=source_hashes():
        raise ValueError('calibration qualification/source differs')
    if set(freeze['protocols'])!={'component','decode','replication'}:raise ValueError('all frozen protocol applicability required')
    if set(pilot['result']['selected'])!={'smol','qwen'}:raise ValueError('both-model calibration selection required')
    for protocol_binding in freeze['protocols'].values():
        current=yaml.safe_load(bound(protocol_binding).read_text());validate_protocol(current)
        validate_selected_formats(current,pilot['result']['selected'],require_explicit=True)
        if current['pilot_manifest_sha256']!=record['calibration']['sha256'] or current['qualification_id']!=qualification['qualification_id']:
            raise ValueError('frozen protocol calibration/qualification differs')
        for contrast,spec in current['runner']['contrasts'].items():
            model=current['contrasts'][contrast]['model']
            for method,config in spec['method_configs'].items():
                underlying=method.removeprefix('constant_dispatch/')
                if underlying=='dispatched_selective_gumbel':underlying='selective_gumbel'
                selected_config=tuning_configuration(underlying,config,temperature=int(current['contrasts'][contrast]['temperature_f32_bits'],16))
                if underlying not in record['selected'][model] or canonical_sha256(selected_config)!=record['selected'][model][underlying]:
                    raise ValueError('frozen per-model method configuration differs from measured selected setting')
    workload=read(record['workload_admission'])
    expected={name:{'batch_size':v['batch_size'],'context_tokens':v['context_tokens']} for name,v in protocol['contrasts'].items()}
    if workload.get('format')!='sec-workload-admission-v1' or workload['protocol']!=record['protocol'] or workload['profiles']!=expected:
        raise ValueError('actual workload/context/batch coverage differs')
    if workload['small_batch_disposition']['decision'] not in ('admitted','not_admitted') or not workload['small_batch_disposition']['reason']:
        raise ValueError('prospective batch disposition absent')
    bound(workload['small_batch_disposition']['evidence'])
    forecast=read(record['forecast'])
    from sec.evidence_refs import resolve
    from sec.report import storage_forecast
    observed=resolve(forecast['observed']);estimate=forecast['estimate']
    if estimate!=storage_forecast(observed,estimate['counts'],available_bytes=estimate['available_bytes']):
        raise ValueError('forecast differs from measured observation source/counts')

    return record


def verify_requirement(requirement,entries,study,audit,synthesis):
    if not isinstance(entries,list) or not entries:raise ValueError('typed requirement evidence absent')
    if any(set(e)!={'kind','evidence'} for e in entries):raise ValueError('closed typed evidence descriptor required')
    kinds={e['kind'] for e in entries}
    if kinds!=REQUIRED_KINDS[requirement]:raise ValueError('wrong artifact kind or incomplete requirement coverage: '+requirement)
    from sec.confirm import executable_hashes
    subject=review_subject(study,executable_hashes())
    checked=[]
    for item in entries:
        kind=item['kind'];binding=item['evidence'];record=read(binding)
        if kind=='source_audit':source_audit(binding)
        elif kind=='historical_diagnostic':historical_diagnostic(binding)
        elif kind=='source_review':
            assessment=verify_review(binding,record['purpose'],subject)
            requirements=assessment.get('requirements',{})
            if requirement not in requirements or not requirements[requirement]['evidence'] or requirements[requirement]['outcome'] not in ('passed','resolved'):
                raise ValueError('source assessment does not cover requirement')
            for evidence in requirements[requirement]['evidence']:bound(evidence)
        elif kind=='assets':
            if record.get('format')!='sec-assets-evidence-v1' or set(record['models'])!=set(MODEL_REVISIONS):raise ValueError('both pinned model assets required')
            for model,b in record['models'].items():
                if asset_manifest(b)['revision']!=MODEL_REVISIONS[model]:raise ValueError('model asset assignment differs')
        elif kind=='qualification':
            if binding!=study.get('qualification'):raise ValueError('qualification belongs to another study')
            # audit_study already executes the strict admission in the original
            # producer prefix. A fresh reader must not reinterpret its paths as
            # a consumer admission. This private call chain carries no bypass.
            if audit is None or audit['study_sha256']!=canonical_sha256(study) or audit['qualification_id']!=record['qualification_id']:
                raise ValueError('original producer qualification audit absent or inapplicable')
        elif kind=='study':
            if record!=study or audit is None:raise ValueError('exact complete delivered study evidence required')
        elif kind=='synthesis':
            from sec.report_synthesis import validate_final_synthesis
            if record!=synthesis:raise ValueError('saved synthesis differs from actual raw-derived report')
            validate_final_synthesis(synthesis)
        elif kind=='reproduction':
            from sec.reproduce import verify_reproduction_proof
            verify_reproduction_proof(bound(binding),final=True,study=study)
        elif kind=='reviews':
            if set(record)!=set(REVIEW_TOPICS):raise ValueError('three distinct assessment purposes required')
            for purpose,b in record.items():verify_review(b,purpose,subject)
        elif kind=='calibration':
            value=calibration(binding)
            if value['protocol']!=study.get('protocol') or read(value['freeze'])['protocols']['replication']!=study.get('replication_protocol'):raise ValueError('calibration applies to another primary/replication study')
        elif kind=='controls':
            from sec.report_synthesis import control_summary
            matches=[v for v in (synthesis or {}).get('controls',[]) if v['provenance']['wrapper']==binding]
            control_coverage(matches[0] if len(matches)==1 else control_summary(binding))
        elif kind=='baselines':
            record,_,receipt=legacy_payload(binding,'baselines')
            quantitative=read(receipt['quantitative_inventory'])
            development=read(quantitative['roles']['development'])
            if record.get('status')!='task8_development_baselines_qualified' or set(record.get('models',{}))!={'smol','qwen'}:
                raise ValueError('both-model baseline qualification required')
            if not record['runtime_qualification_id'] or not record['source_commit']:raise ValueError('baseline producer missing')
            for name,model in record['models'].items():
                raw_model=development['models'][name]
                expected={f'{m}/rows-{n}' for m in ('dense_certified','dense_fused') for n in (1,2,4,8)}|{f'native_dense/{dtype}/{mode}' for dtype in ('bfloat16','float32') for mode in ('eager','compiled')}
                if set(model['candidates'])!=expected:raise ValueError('historical native/dense candidate grid incomplete')
                if set(raw_model['candidates'])!=set(model['candidates']):raise ValueError('baseline raw candidate coverage differs')
                if raw_model['selected']!={k:v['configuration'] for k,v in model['selected'].items()}:raise ValueError('baseline selected raw configuration differs')
                for key,candidate in model['candidates'].items():
                    raw=raw_model['candidates'][key]
                    from statistics import mean
                    if raw['status']!='complete' or candidate['measured_draws']!=len(raw['samples']) or not raw['samples']:
                        raise ValueError('baseline candidate raw samples incomplete')
                    if mean(row['seconds'] for row in raw['samples'])!=raw['mean_seconds'] or candidate['mean_seconds']!=raw['mean_seconds']:
                        raise ValueError('baseline candidate mean differs from raw timings')
                if set(model['selected'])!={'native_dense','dense_certified','dense_fused'} or set(model['bindings'])!={'dense_certified','dense_fused'}:
                    raise ValueError('required baseline coverage incomplete')
                if set(model['cpu_controls'])!={'squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel'}:
                    raise ValueError('CPU control coverage incomplete')
                for selected in model['selected'].values():
                    candidate=model['candidates'][selected['configuration']]
                    if {k:v for k,v in selected.items() if k!='configuration'}!=candidate or candidate['measured_draws']<=0:
                        raise ValueError('selected baseline lacks actual candidate measurement')
                if any(v['status']!='certified' or v['seconds']<0 for v in model['cpu_controls'].values()):raise ValueError('CPU control unfinished')
        elif kind=='partitions':
            partitions(binding)
        elif kind=='recovery':
            recovery(binding,study)
        elif kind=='refinement':
            if record['decision'] not in ('not_activated','completed') or not record['reason']:raise ValueError('conditional refinement disposition missing')
            bound(record['evidence'])
            if record['decision']=='completed':
                for key in ('bottleneck','cost_hypothesis','matched_control','correctness_proof','falsifier','fresh_confirmation'):bound(record[key])
        else:raise ValueError('unknown requirement artifact kind')
        checked.append(item)
    return checked


def partitions(binding):
    from sec.data import load_documents,partition_documents
    from sec.collect_states import _partition_manifest
    record=read(binding)
    revisions={'wikitext':'b08601e04326c79dfdd32d625aee71d232d685c3','human_eval':'b9453e8f1865df0a0057a1383767caa400acfbcf','gsm8k':'3101c7d5072418e28b9008a6636bde82a006892c'}
    if record.get('format')!='sec-partition-evidence-v1' or set(record['datasets'])!=set(revisions):raise ValueError('all pinned workload partitions required')
    roots=set()
    for name,b in record['datasets'].items():
        path=bound(b);data=read(b);roots.add(path.resolve().parent)
        if path.name!=name+'.json' or data.get('status')!='verified' or data['revision']!=revisions[name]:raise ValueError('dataset pin incomplete')
    if len(roots)!=1:raise ValueError('dataset manifest namespace differs')
    # Existing loader verifies every pinned byte and emits prompts, never answers.
    documents=load_documents(roots.pop())
    expected=_partition_manifest(partition_documents(documents,{'deduplicate':True}),documents)
    if read(record['partitions'])!=expected:raise ValueError('partition membership differs from pinned source prompts')
    return expected


def control_coverage(value):
    """Inspect actual derived measurements, not the presence of family labels."""
    def measured(phase,methods):
        observed=phase.get('methods',{})
        if not methods<=set(observed) or not phase.get('complete_latency_mean_eligible') or any(observed[m]['rows']<=0 for m in methods):
            raise ValueError('control measurement coverage incomplete or unresolved')
    cpu={'squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel'}
    full=cpu|{'full_squeeze','full_residual_race','full_dense_gumbel'}
    required={'regimes','optimizations','cpu_concrete','common_box','locality','physical_row_permutation','uniform_prefix','profile'}
    if set(value['models'])!={'smol','qwen'} or value['status']!='complete':raise ValueError('both-model control coverage incomplete')
    for model in value['models'].values():
        if set(model['formats'])!={f'q{b}-g{g}' for b in (4,6,8) for g in (32,64)}:raise ValueError('format control coverage incomplete')
        for item in model['formats'].values():
            if item['status']!='complete':raise ValueError('format control unfinished')
            measured(item['measurement'],{'selective_gumbel','dense_certified'})
        f=model['families']
        if not required<=set(f):raise ValueError('attribution family coverage incomplete')
        measured(f['cpu_concrete'],cpu);measured(f['optimizations'],{'native_eager','native_compiled','dense_certified','dense_fused'})
        for name in ('common_fp32','zero_width','widened'):measured(f['common_box'][name],full)
        measured(f['common_box']['permutation'],cpu)
        if set(f['regimes']['runs'])!={'hot','varied','body_interleaved'}:raise ValueError('cache regime coverage incomplete')
        for phase in f['regimes']['runs'].values():measured(phase,{'selective_gumbel','dispatched_selective_gumbel','dense_certified'})
        if {r['layout'] for r in f['locality']}!={'actual','contiguous','random'} or any(r['elapsed_ns']<=0 or r['K']<=0 for r in f['locality']):raise ValueError('equal-K locality coverage incomplete')
        physical=f['physical_row_permutation'];uniform=f['uniform_prefix'];profile=f['profile']
        if not physical['records'] or any(r['elapsed_ns']<=0 for r in physical['records']) or not physical['permutation_sha256']:raise ValueError('physical permutation coverage incomplete')
        if not uniform['records'] or len(uniform['tail_cases'])!=2 or not uniform['enclosure_contract'] or not uniform['continuation']:raise ValueError('uniform prefix/tail continuation coverage incomplete')
        if profile['elapsed_ns_with_profile_overhead']<=0 or not profile['telemetry']:raise ValueError('profile attribution measurement missing')
        bound(profile['file']);bound(physical['mapped_original'])
    return value


def recovery(binding,study):
    """Join a retained interruption to its real continuation and whole replay."""
    from sec.report_synthesis import historical_phase
    from sec.evidence_refs import resolve
    record=read(binding)
    if record.get('format')!='sec-recovery-evidence-v1' or record['study_sha256']!=canonical_sha256(study):raise ValueError('recovery study applicability differs')
    interruption=resolve(read(record['interruption']))
    if interruption.get('status')!='unresolved' or not interruption.get('result',{}).get('resume_state'):
        raise ValueError('actual retained interruption state required')
    continued,raw,manifest=historical_phase(record['continuation'])
    replay,whole,replay_manifest=historical_phase(record['replay'])
    fields=('blocks','temperature_f32_bits','method_bindings','hidden_states')
    for key in fields:
        if key=='hidden_states':
            # Stored shard locators differ, exact hidden byte identities do not.
            a={k:v['sha256'] for k,v in manifest[key].items()};b={k:v['sha256'] for k,v in replay_manifest[key].items()}
        else:a,b=manifest[key],replay_manifest[key]
        if a!=b:raise ValueError('recovery whole replay target/schedule differs')
    selectors=lambda rows:[{k:r.get(k) for k in ('method_id','sample_id','rng_seed','state_id','token_id','guarantee','status')} for r in rows]
    if not raw['observations'] or selectors(raw['observations'])!=selectors(whole['observations']):raise ValueError('recovery whole replay selectors differ')
    if not any(r==interruption for r in raw['unfinished_work']):raise ValueError('interruption not retained in continued raw journal')
    progress=read_verified_json(Path(continued['resume_manifest']).parent/'progress.json')
    if progress['pending'] is not None or not any(r['prior_attempt']==interruption['attempt_id'] and r['status']=='certified' for r in progress['continuations']):
        raise ValueError('interrupted logical draw has no completed continuation')
    reconciliation=read(record['reconciliation'])
    from sec.resume import file_binding
    if reconciliation.get('status')!='passed' or reconciliation.get('pending','absent') is not None or reconciliation.get('no_preparation_or_sampling_calls')!=0 or reconciliation['result']!=record['continuation'] or reconciliation['progress']!=file_binding(Path(continued['resume_manifest']).parent/'progress.json'):
        raise ValueError('completed reconciliation lineage differs')
    return {'retained_interruption':interruption,'continuations':progress['continuations'],'raw':record,
            'scope':'diagnostic continuation plus whole replay; retained partial effort never a completed latency substitute'}
