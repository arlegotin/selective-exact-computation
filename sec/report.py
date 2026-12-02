"""Raw-bound interim synthesis and conservative final requirement audit."""
from pathlib import Path
import json
import yaml
from sec.artifacts import publish_json, read_verified_json, canonical_sha256
from sec.contracts import JsonMap
from sec.resume import file_binding

REQUIREMENTS = tuple(f'R{i:02}' for i in range(1, 26))
REVIEWS = ('scientific_claim_scope', 'numerical_statistical_validity', 'implementation_recovery')


def verified_evidence(binding):
    """Bindings are locators, never evidence of their own validity."""
    path = Path(binding['path'])
    try:
        if file_binding(path) != binding:
            raise ValueError('evidence bytes changed: '+str(path))
    except OSError as error:
        raise ValueError('evidence missing: '+str(path)) from error
    return path


def read_index(path):
    value = json.loads(Path(path).read_text())
    return read_verified_json(path) if value.get('format') == 'sec-verified-json-v1' else value


def verify_producer_context(producer):
    """Check actual original bytes without substituting fresh installed paths."""
    from sec.confirm import executable_hashes
    from sec.assets import file_sha256
    root=Path(producer['project_root']).resolve()
    expected=executable_hashes()
    if producer['executable_hashes'] != expected:
        raise ValueError('producer executable inventory differs from current consumer source')
    for name,digest in expected.items():
        if file_sha256(root/name)!=digest:
            raise ValueError('producer source bytes changed: '+name)
    if Path(producer['dependency_lock']['path']).resolve()!=(root/'requirements.lock').resolve():
        raise ValueError('producer lock locator differs')
    verified_evidence(producer['dependency_lock'])
    invocation=Path(producer['executable']).absolute()
    if not invocation.is_relative_to(Path(producer['prefix']).absolute()):
        raise ValueError('producer invocation outside original prefix')
    if file_binding(invocation)!=producer['python_binding']:
        raise ValueError('producer executable bytes changed')
    return root,invocation


def producer_verification(request, response):
    """Closed local original-prefix read-only verifier; never run a model body."""
    import os
    import subprocess
    request=Path(request).resolve();response=Path(response).resolve()
    document=read_verified_json(request)
    root,interpreter=verify_producer_context(document['producer'])
    environment={key:value for key,value in os.environ.items() if key not in ('PYTHONPATH','PYTHONHOME')}
    environment['PYTHONDONTWRITEBYTECODE']='1'
    command=[str(interpreter),'-m','sec','verify-study','--request',str(request),'--out',str(response)]
    with Path(str(response)+'.log').open('w') as stream:
        completed=__import__('subprocess').run(command,cwd=root,env=environment,stdout=stream,stderr=subprocess.STDOUT)
    if completed.returncode:raise ValueError('producer verification failed; see '+str(response)+'.log')
    result=read_verified_json(response)
    if result['request']!=file_binding(request) or result['producer']!=document['producer']:
        raise ValueError('producer verification response lineage differs')
    for key in ('protocol','component','integrated','replication_protocol','replication','qualification'):
        if result['bindings'][key]!=document['study'][key]:raise ValueError('producer response input lineage differs')
        verified_evidence(result['bindings'][key])
    return result


def _producer_rows(study):
    from sec.confirm import normalize_collection
    from sec.decode import normalize_collection as integrated, normalize_replication_collection
    from sec.replication import validate_parent_link
    from sec.runtime_admission import validate_admission
    protocol=yaml.safe_load(verified_evidence(study['protocol']).read_text())
    replica=yaml.safe_load(verified_evidence(study['replication_protocol']).read_text())
    if protocol['runner']['mode']!='protected' or replica['runner']['mode']!='protected':
        raise ValueError('development collection cannot establish final delivery')
    primary=normalize_collection(verified_evidence(study['component']),protocol)
    decode=integrated(verified_evidence(study['integrated']),protocol)
    validate_parent_link(replica,protocol)
    secondary=normalize_replication_collection(verified_evidence(study['replication']),replica)
    qualification=json.loads(verified_evidence(study['qualification']).read_text())
    validate_admission(study['qualification']['path'],qualification_id=protocol['qualification_id'])
    if qualification['qualification_id']!=protocol['qualification_id']:raise ValueError('study qualification ID differs')
    from sec.report_synthesis import collection_summary
    synthesis={'component':collection_summary(study['component'],protocol,integrated=False),
               'integrated':collection_summary(study['integrated'],protocol,integrated=True),
               'replication':collection_summary(study['replication'],replica,integrated=True)}
    return {'synthesis':synthesis,'primary':list(primary),'decode':list(decode),'secondary':list(secondary),
            'qualification_id':qualification['qualification_id'],
            'bindings':{key:study[key] for key in ('protocol','component','integrated','replication_protocol','replication','qualification')}}


def verify_study_request(request, out):
    """Original-prefix CLI target. Existing admissions retain their full checks."""
    from sec.reproduce import consumer_identity
    document=read_verified_json(request);producer=document['producer']
    verify_producer_context(producer)
    actual=consumer_identity()
    if any(actual[key]!=producer[key] for key in ('project_root','prefix','executable','import_path','executable_hashes','dependency_lock','packages')):
        raise ValueError('producer prefix/import/environment differs from bound original')
    result={**_producer_rows(document['study']),'request':file_binding(Path(request)),'producer':producer,
            'verification_scope':'original producer prefix; read-only normalization, no new sampling'}
    publish_json(out,result)
    return result


def audit_study(study, verification_directory=None):
    """Read original sealed evidence and independently recompute locked inference."""
    from sec.analysis import analyze_paired
    from sec.replication import analyze
    protocol=yaml.safe_load(verified_evidence(study['protocol']).read_text())
    replica=yaml.safe_load(verified_evidence(study['replication_protocol']).read_text())
    producer=study.get('producer')
    if producer is not None and Path(producer['project_root']).resolve()!=Path.cwd().resolve():
        import tempfile
        directory=Path(verification_directory) if verification_directory else Path(tempfile.mkdtemp(prefix='sec-producer-verification-'))
        directory.mkdir(parents=True,exist_ok=True)
        request=directory/'request.json';response=directory/'response.json'
        publish_json(request,{'producer':producer,'study':study})
        data=producer_verification(request,response)
    else:
        data=_producer_rows(study)
    primary,decode,secondary=(data[key] for key in ('primary','decode','secondary'))
    result = analyze_paired(tuple(primary)+tuple(decode), protocol['analysis'])
    if result['status'] != 'complete':
        raise ValueError('full family is incomplete')
    saved = read_verified_json(verified_evidence(study['analysis']))
    if saved != result:
        raise ValueError('saved analysis differs from locked raw-derived inference')
    replication = analyze(secondary, replica)
    ledger = read_verified_json(verified_evidence(study['resolved_samples']))
    expected = {'primary_schedule_sha256': protocol['analysis']['schedule_sha256'],
                'primary_rows': len(primary)+len(decode), 'replication_rows':len(secondary),
                'primary_lineages': [r['lineage_sha256'] for r in tuple(primary)+tuple(decode)],
                'replication_lineages': [r['lineage_sha256'] for r in secondary]}
    if ledger != expected:
        raise ValueError('resolved logical sample ledger differs from raw committed schedule')
    data['synthesis']['head_vs_request']={'complete_head_primary':{k:result[k] for k in ('primary_effect_us','primary_ci_us','aggregate_mean_ratio')},
        'locked_secondary':result['secondary'],'locked_descriptive':result['descriptive'],
        'projection_source':'literal per-request head fractions and Amdahl limits in integrated endpoints',
        'scope':'head primary, frozen request contrasts and head-elimination projections have distinct workloads; no inferred generation speedup',
        'provenance':{'analysis':study['analysis'],'component':study['component'],'integrated':study['integrated']}}
    return {'analysis': result, 'replication': replication, 'ledger': expected,
            'synthesis':data['synthesis'],'study_sha256':canonical_sha256(study),
            'protocol': study['protocol'], 'raw_collections': {k:study[k] for k in ('component','integrated','replication')},
            'qualification_id': data['qualification_id']}


def delivery_status(run_index: JsonMap) -> JsonMap:
    """A valid negative/imprecise result can deliver; missing work cannot."""
    reasons = {}
    study = None
    try:
        study = audit_study(run_index['study'])
    except (KeyError, ValueError, OSError, TypeError) as error:
        for requirement in ('R01','R03','R04','R17','R18','R19','R20','R24','R25'):
            reasons[requirement] = 'required complete study audit: '+str(error)
    from sec.report_synthesis import synthesize,validate_final_synthesis
    from sec.report_evidence import verify_requirement,verify_review,review_subject
    try:
        synthesis=synthesize(run_index.get('synthesis',[]),study)
    except (KeyError,ValueError,OSError,TypeError) as error:
        synthesis=None
        for key in ('R17','R20','R25'):reasons[key]='required synthesis: '+str(error)
    try:
        validate_final_synthesis(synthesis or {})
    except (KeyError,ValueError,OSError,TypeError) as error:
        for key in ('R17','R20','R25'):reasons[key]='required synthesis: '+str(error)
    for requirement in REQUIREMENTS:
        try:verify_requirement(requirement,run_index.get('requirements',{}).get(requirement),run_index.get('study',{}),study,synthesis)
        except (KeyError,ValueError,OSError,TypeError) as error:reasons[requirement]=str(error)
    try:
        disposition = run_index['refinement_disposition']
        records=[read_index(verified_evidence(e['evidence'])) for e in run_index.get('requirements',{}).get('R21',[]) if e['kind']=='refinement']
        if records!=[disposition]:raise ValueError('index refinement disposition differs from requirement evidence')
        verified_evidence(disposition['evidence'])
        if disposition['decision'] not in ('not_activated','completed') or not disposition['reason']:
            raise ValueError('conditional refinement disposition missing')
        if disposition['decision']=='completed':
            for key in ('bottleneck','cost_hypothesis','matched_control','correctness_proof','falsifier','fresh_confirmation'):
                verified_evidence(disposition[key])
    except (KeyError, ValueError, OSError, TypeError) as error:
        reasons['R21'] = str(error)
    try:
        from sec.reproduce import verify_reproduction_proof
        verify_reproduction_proof(verified_evidence(run_index['reproduction']), final=True, study=run_index['study'])
    except (KeyError, ValueError, OSError, TypeError) as error:
        reasons['R23'] = 'fresh reproduction: '+str(error)
    from sec.confirm import executable_hashes
    subject=review_subject(run_index.get('study',{}),executable_hashes())
    for purpose in REVIEWS:
        try:verify_review(run_index['reviews'][purpose],purpose,subject)
        except (KeyError,ValueError,OSError,TypeError) as error:reasons['R25']='review '+purpose+': '+str(error)
    return {'status':'in_progress' if reasons else 'delivered', 'open_requirements':sorted(reasons),
            'reasons':reasons, 'study':study,
            'optional_hardware_counters_block_delivery':False,'synthesis':synthesis}


def storage_forecast(observations, counts, *, available_bytes):
    """An operational estimate with named observations, never a stopping quota."""
    ordinary = observations['ordinary']
    if ordinary['rows'] <= 0 or any(type(counts[k]) is not int or counts[k]<0 for k in ('component_rows','integrated_rows','retained_copies')):
        raise ValueError('observed ordinary rows and prospective nonnegative counts required')
    rows = counts['component_rows']+counts['integrated_rows']
    estimated = rows*ordinary['bytes']/ordinary['rows']*counts['retained_copies']
    model = 'observed_ordinary_bytes_per_row'
    if 'storage_components' in ordinary:
        components=ordinary['storage_components']
        if any(type(counts.get(key)) is not int or counts[key]<0 for key in ('phases','checkpoints','blocks')):
            raise ValueError('actual phase/checkpoint/block counts required for component forecast')
        if any(value<0 for value in components.values()):raise ValueError('nonnegative observed storage components required')
        estimated=(components['fixed_bytes']+counts['phases']*components['per_phase_bytes']
            +counts['checkpoints']*components['per_checkpoint_bytes']+counts['blocks']*components['per_block_bytes']
            +rows*components['other_per_measured_row_bytes'])*counts['retained_copies']
        model='explicit_phase_checkpoint_block_components'
    stress = observations.get('interrupted')
    return {'counts':counts, 'observations':observations, 'available_bytes':available_bytes,
            'ordinary_estimated_bytes':estimated,'estimate_model':model,
            'ordinary_estimated_control_seconds':rows*ordinary['control_seconds']/ordinary['rows'],
            'fits_observed_available':estimated <= available_bytes,
            'interrupted_scenario':None if stress is None else {'observed_bytes':stress['bytes'],'observed_rows':stress['rows'],
                'scope':'one retained stress case; not an incidence estimate or per-row extrapolation'},
            'stopping_quota':False, 'scope':'observed rates and explicit assumptions; no universal resource or tail bound'}


def report(run_index: Path, out: Path, include_failed_runs: bool = True) -> JsonMap:
    index = read_index(run_index)
    if index.get('format') != 'sec-run-index-v2':
        raise ValueError('versioned evidence index required')
    from jsonschema import Draft202012Validator
    Draft202012Validator(json.loads((Path(__file__).resolve().parent.parent/'schemas/evidence-index.schema.json').read_text())).validate(index)
    runs=[]
    for entry in index.get('runs', []):
        verified_evidence(entry['evidence'])
        if include_failed_runs or entry['outcome'] not in ('failed','invalid','interrupted'):
            runs.append(entry)
    from sec.report_synthesis import synthesize,render_sections
    delivery=delivery_status(index)
    synthesis=delivery['synthesis']
    if synthesis is None:raise ValueError('supplied synthesis inputs failed validation: '+str(delivery['reasons']))
    result={'format':'sec-report-v2','synthesis':synthesis,'index':file_binding(Path(run_index)),
            'delivery':delivery,'runs':runs,'include_failed_runs':include_failed_runs,
            'limitations':index.get('limitations',[]),'reviews':index.get('reviews',{}),
            'interpretation':{
                'target':'certified real original BF16 head with exact saved inputs; D0 native finite law remains distinct',
                'weights':'equal repeats/tapes/positions within document; equal fixed sessions; unweighted documents',
                'ratios':'ratio of aggregate means, not mean of per-draw ratios',
                'inference':'model-based document vectors conditional on fixed sessions; finite-census statistic/coverage separate',
                'tails':'unseen-tail bootstrap failure remains material; Monte Carlo endpoint stability is not coverage',
                'timing':'complete head/request endpoints; device totals and overlapping conditional profiles are not additive',
                'memory':'original weights retained; sketch/metadata/table/scratch/KV and every live wrapper counted separately',
                'novelty':'internal proof/review does not establish priority or hardware optimality'},
            'storage_forecast':index.get('storage_forecast')}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    publish_json(out/'summary.json',result)
    lines=['# Selective exact computation — evidence report','', 'Status: **'+result['delivery']['status']+'**.', '',
           'Every row below binds its original evidence bytes; historical producers are retained.','',
           '| Run | Outcome | Original producer | Evidence SHA-256 |','|---|---|---|---|']
    for run in runs:
        lines.append('| '+ ' | '.join(str(run.get(k,'')) for k in ('id','outcome','producer_source_commit'))+' | '+run['evidence']['sha256']+' |')
    lines.extend(['','Open requirements: '+', '.join(result['delivery']['open_requirements'])+'.',''])
    lines.extend(result['interpretation'].values())
    lines.extend(['',*result['limitations'],''])
    if result['delivery']['study']:
        lines.extend(['```json',json.dumps(result['delivery']['study'],indent=2),'```'])
    lines.extend(render_sections(synthesis))
    (out/'RESULTS.md').write_text('\n'.join(lines))
    return result
