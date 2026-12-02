"""Strict protocol validation and separate non-self-referential source binding."""
from __future__ import annotations
import json
import math
from pathlib import Path
import subprocess
import yaml
from sec.artifacts import canonical_sha256, canonical_bytes, publish_atomic, publish_json, read_verified_json
from sec.assets import file_sha256
from sec.config import load_config, validate_record
from sec.contracts import JsonMap
from sec.resume import file_binding, verify_used_inputs

REQUIRED_SECONDARIES={'smol','code','math','hot','body','short_context','long_context','temperature'}


def contrast_sec_config(protocol, contrast):
    """Explicit model format, with unchanged historical global-format fallback."""
    return protocol['contrasts'][contrast].get('sec_config', protocol['sec_config'])


def _concrete(value):
    if value is None:raise ValueError('unresolved protocol field')
    if isinstance(value,str) and (not value.strip() or value.lower() in {'tbd','todo','pilot_output','placeholder','pending'}):
        raise ValueError('placeholder protocol field')
    if isinstance(value,dict):
        for child in value.values():_concrete(child)
    if isinstance(value,list):
        for child in value:_concrete(child)


def validate_protocol(protocol: JsonMap) -> None:
    if protocol.get('phase')=='replication':
        from sec.replication import validate_protocol as validate_replication
        validate_replication(protocol);_concrete(protocol);return
    validate_record('protocol',protocol);_concrete(protocol)
    analysis=protocol['analysis'];schedule=analysis['schedule']
    if analysis['schedule_sha256']!=canonical_sha256(schedule):raise ValueError('schedule hash mismatch')
    sessions=analysis['session_ids']
    if len(sessions)!=protocol['counts']['sessions']:raise ValueError('session count mismatch')
    if protocol['session_weights']!={s:1/len(sessions) for s in sessions}:raise ValueError('equal frozen session weights required')
    if set(analysis['secondary_ids']+analysis.get('descriptive_ids',[]))!=set(protocol['secondary_roles']):raise ValueError('secondary family and roles differ')
    if not REQUIRED_SECONDARIES<=set(protocol['secondary_roles']):raise ValueError('required secondary contrasts missing')
    if analysis['baseline_id']!=protocol['selected_baseline_id']:raise ValueError('baseline selection differs')
    from sec.analysis import KEYS, analyze_paired
    from sec.config import temperature_route
    if protocol['protocol_id']!=analysis['protocol_id']:raise ValueError('protocol identity contradicts analysis')
    contrasts=protocol['contrasts'];ids={analysis['primary_id'],*analysis['secondary_ids'],*analysis.get('descriptive_ids',[])}
    if set(contrasts)!=ids or set(analysis['contrast_methods'])!=ids:raise ValueError('every scheduled contrast needs one concrete definition/pair')
    for name,definition in contrasts.items():
        pair={key:definition[key] for key in ('baseline_id','sec_id','comparison_role')}
        if analysis['contrast_methods'][name]!=pair:raise ValueError('contrast method pair contradicts authoritative definition')
        role='primary' if name==analysis['primary_id'] else protocol['secondary_roles'][name]
        expected_role='primary' if name==analysis['primary_id'] else 'primary_gated_holm' if name in analysis['secondary_ids'] else 'descriptive'
        if definition['inference_role']!=role or role!=expected_role:raise ValueError('contrast inference family/role mismatch')
        temperature_route(int(definition['temperature_f32_bits'],16))
        if definition['population_documents']!={'wikitext':62,'humaneval':129,'gsm8k':1319}[definition['dataset']]:
            raise ValueError('contrast population differs from pinned independent workload census')
        if len({r['document_id'] for r in schedule if r['contrast_id']==name})>definition['population_documents']:
            raise ValueError('contrast exceeds independent population')
    primary_definition=contrasts[analysis['primary_id']]
    if contrast_sec_config(protocol,analysis['primary_id'])!=protocol['sec_config']:
        raise ValueError('primary format differs from global primary configuration')
    from sec.method_order import ordered_protocol_schedule
    if schedule!=ordered_protocol_schedule(schedule,analysis['contrast_methods'],protocol['calibration']['method_order']):
        raise ValueError('actual method order differs from frozen seed/strata')
    for key,value in {'model':'qwen','dataset':'wikitext','regime':'varied','batch_size':1,'temperature_f32_bits':'0x3f800000','comparison_role':'strict_same_tape'}.items():
        if primary_definition[key]!=value:raise ValueError('primary contrast definition changed')
    if analysis['population_documents']!=primary_definition['population_documents']:raise ValueError('primary population contradicts definition')
    if (contrasts['smol']['model']!='smol' or contrasts['code']['dataset']!='humaneval' or contrasts['math']['dataset']!='gsm8k'
        or contrasts['hot']['regime']!='hot' or contrasts['body']['regime']!='body_interleaved'
        or contrasts['temperature']['temperature_f32_bits']=='0x3f800000'
        or contrasts['short_context']['context_tokens']!=protocol['contexts']['short_tokens']
        or contrasts['long_context']['context_tokens']!=protocol['contexts']['long_tokens']
        or protocol['contexts']['short_tokens']>=protocol['contexts']['long_tokens']):
        raise ValueError('required family contrast does not define its declared distinction')
    # Empty observations validate the entire frozen cell design without opening
    # any outcome. Secondary and descriptive schedules need pairing/crossing too.
    analyze_paired((),analysis)
    keys=[tuple(r[k] for k in KEYS) for r in schedule]
    if len(set(keys))!=len(keys):raise ValueError('duplicate schedule identity')
    primary=[r for r in schedule if r['contrast_id']==analysis['primary_id']]
    docs={r['document_id'] for r in primary}
    if len(docs)!=protocol['counts']['documents'] or len(docs)>analysis['population_documents']:
        raise ValueError('document count/population mismatch')
    for d in docs:
        for s in sessions:
            rows=[r for r in primary if r['document_id']==d and r['session_id']==s]
            positions={r['position'] for r in rows}
            if len(positions)!=protocol['counts']['positions_per_document'][d]:raise ValueError('position count mismatch')
            for p in positions:
                tapes={r['tape_id'] for r in rows if r['position']==p}
                if len(tapes)!=protocol['counts']['tapes_per_position']:raise ValueError('tape count mismatch')
                for t in tapes:
                    for m in (analysis['baseline_id'],analysis['sec_id']):
                        repeats={r['repeat'] for r in rows if r['position']==p and r['tape_id']==t and r['method_id']==m}
                        if repeats!=set(range(protocol['counts']['timing_repeats'])):raise ValueError('repeat/method count mismatch')
    if not set(sessions)=={r['session_id'] for r in schedule}:raise ValueError('session schedule mismatch')
    if protocol['primary']!={'model':'qwen','batch_size':1,'temperature_f32_bits':'0x3f800000','regime':'varied','support':'full_softmax'}:
        raise ValueError('primary workload must be Qwen batch-one tau-one varied full softmax')
    # Sensitivity vectors are frozen analyzer inputs, never reconstructed later.
    # Sum the actual equal-session position weights. Position sets may overlap
    # without being identical; method/tape/repeat rows never add contributions.
    state_contributions={}
    for document in sorted(docs):
        for session in sorted(sessions):
            positions={r['position'] for r in primary
                       if r['document_id']==document and r['session_id']==session}
            weight=1/(len(docs)*len(sessions)*len(positions))
            for position in sorted(positions):
                state_contributions.setdefault(canonical_sha256([document,position]),[]).append(weight)
    state_weights={state:math.fsum(values) for state,values in sorted(state_contributions.items())}
    expected_scope={'contrast_id':analysis['primary_id'],'model':primary_definition['model'],
        'sec_config':protocol['sec_config'],'temperature_f32_bits':primary_definition['temperature_f32_bits']}
    declared_costs=set(protocol['tail']['sensitivity_costs_us']);used_costs=set()
    incidence_hash=protocol['artifact_hashes'].get(protocol['tail']['incidence_artifact'])
    for scenario in analysis['tail_scenarios']:
        if scenario['scope']!=expected_scope:raise ValueError('tail scenario scope differs from selected primary configuration')
        if (len(scenario['state_ids'])!=len(scenario['state_weights'])
            or set(scenario['state_ids'])!=set(state_weights)):
            raise ValueError('tail scenario states differ from frozen primary cells')
        if any(not math.isclose(weight,state_weights[state],rel_tol=1e-12,abs_tol=1e-15)
               for state,weight in zip(scenario['state_ids'],scenario['state_weights'])):
            raise ValueError('tail scenario weights differ from primary document/session/position aggregation')
        if incidence_hash is None or scenario['incidence_artifact_sha256']!=incidence_hash:
            raise ValueError('tail scenario incidence artifact must match the bound evidence')
        used_costs.update(scenario['additional_sec_cost_us'])
    if used_costs!=declared_costs:raise ValueError('tail scenario costs differ from frozen sensitivity cost grid')
    for path in (protocol['calibration']['evidence'],protocol['tail']['incidence_artifact'],protocol['contexts']['fit_memory_evidence']):
        if path not in protocol['artifact_hashes']:raise ValueError('named evidence must be hash-bound')
    for path,digest in protocol['artifact_hashes'].items():
        if file_sha256(Path(path))!=digest:raise ValueError('artifact hash mismatch: '+path)


def _source_order_gate(bindings):
    required={'13A':{'sec/confirm.py'},'14A':{'sec/decode.py'},'16A':{'sec/report.py','sec/reproduce.py'}}
    for phase in ('13A','14A','16A'):
        binding=bindings[phase]
        if file_binding(Path(binding['path']))!=binding:raise ValueError('source-ready evidence binding mismatch')
        evidence=read_verified_json(Path(binding['path']))
        if evidence.get('phase')!=phase or evidence.get('status')!='source_ready' or evidence.get('reviewed') is not True:
            raise ValueError('source-freeze order gate requires reviewed '+phase)
        if not required[phase]<=set(evidence.get('source_hashes',{})):raise ValueError('source-ready executable inventory missing')
        for path,digest in evidence['source_hashes'].items():
            if file_sha256(Path(path))!=digest:raise ValueError('source-ready bytes changed')
        subprocess.run(['git','merge-base','--is-ancestor',evidence['source_commit'],'HEAD'],check=True,capture_output=True)


def freeze_protocol(draft: Path, pilot_manifest: Path, out: Path) -> JsonMap:
    config=load_config(Path(draft))
    bundle=config['confirmation'].get('locked_protocols')
    if not isinstance(bundle,dict) or set(bundle)!={'component','decode','replication','source_ready_evidence'}:
        raise ValueError('concrete component/decode protocols and source-ready evidence required')
    from sec.confirm import validate_runner
    for role in ('component','decode'):
        validate_protocol(bundle[role]);validate_runner(bundle[role])
        if bundle[role]['runner']['owner']!=role or bundle[role]['runner']['mode']!='protected':raise ValueError('frozen runner owner/mode mismatch')
    validate_protocol(bundle['replication']);validate_runner(bundle['replication'])
    if bundle['replication']['runner']['mode']!='protected':raise ValueError('replication freeze requires protected mode')
    _source_order_gate(bundle['source_ready_evidence'])
    pilot=read_verified_json(Path(pilot_manifest))
    if pilot.get('phase')!='final_development_pilot' or not pilot.get('freeze_ready') or pilot.get('authorizes_protected'):
        raise ValueError('final current-source pilot required; rehearsal cannot authorize freeze')
    verify_used_inputs(pilot)
    admission=pilot['admission']
    if file_binding(Path(admission['path']))!=admission:raise ValueError('qualification artifact changed')
    qualification=json.loads(Path(admission['path']).read_text())
    from sec.runtime_build import source_hashes
    if qualification.get('status')!='qualified' or qualification['source_hashes']!=source_hashes():
        raise ValueError('current-source qualification required')
    from sec.development_tuning import validate_pilot_tuning,validate_selected_configs
    validate_pilot_tuning(pilot)
    selected=pilot['result']['selected']['qwen']
    for role in ('component','decode','replication'):
        validate_selected_configs(bundle[role],pilot['result']['selected'])
    for role in ('component','decode'):
        p=bundle[role]
        if p['calibration']['method_order']!=pilot['result']['method_order']:
            raise ValueError('protocol method order differs from development seed/rule')
        if p['calibration']['warmup_rule']!=pilot['result']['warmup']['trend_rule']:
            raise ValueError('protocol warmup differs from development-calibrated rule')
        calibration=pilot['result']['calibration']['qwen'];mc=calibration['bootstrap']
        if (p['analysis']['bootstrap_resamples']!=mc['resamples'] or p['analysis']['bootstrap_seed']!=pilot['resolved_design']['bootstrap_seed']
            or not mc['stable'] or p['calibration']['endpoint_tolerance_us']!=mc['endpoint_tolerance_us']
            or p['calibration']['log_ratio_tolerance']!=mc['log_ratio_tolerance']
            or p['counts']['documents'] not in {item['documents'] for item in calibration['precision']}
            or p['counts']['timing_repeats']<calibration['timing_repeat_plan']['repeats']):
            raise ValueError('protocol differs from development-calibrated counts/bootstrap precision')
        if p['pilot_manifest_sha256']!=file_sha256(Path(pilot_manifest)):raise ValueError('pilot binding mismatch')
        if p['qualification_id']!=qualification['qualification_id']:raise ValueError('qualification ID mismatch')
        if p['selected_baseline_id']!=selected['baseline_id'] or p['sec_config']!=selected['sec_config'] or p['dispatch']!=selected['dispatch']:
            raise ValueError('protocol must use development-selected baseline/format/dispatch')
    component,decode=bundle['component'],bundle['decode']
    if component['analysis']!=decode['analysis'] or component['contrasts']!=decode['contrasts']:raise ValueError('component/decode require common full analysis/schedule identity')
    for name in ('study_id','contrasts','rng_seed','collection_roots'):
        if component['runner'][name]!=decode['runner'][name]:raise ValueError('component/decode collection ownership identity differs')
    from sec.replication import validate_parent_link
    validate_parent_link(bundle['replication'],component)
    from sec.collect_states import clean_source_commit
    clean_source_commit()
    out=Path(out);out.mkdir(parents=True,exist_ok=True);bindings={}
    for role,filename in (('component','confirmatory.yaml'),('decode','decode_confirmatory.yaml'),('replication','replication_confirmatory.yaml')):
        payload=yaml.safe_dump(bundle[role],sort_keys=True).encode()
        import hashlib
        publish_atomic(out/filename,payload,hashlib.sha256(payload).hexdigest())
        bindings[role]=file_binding(out/filename)
    result={'status':'protocols_frozen','authorizes_protected':False,'protocols':bindings,
        'pilot':file_binding(Path(pilot_manifest)),'source_ready_evidence':bundle['source_ready_evidence'],
        'next':'commit protocol files, then seal_run_binding on clean executable source; no protected run before binding'}
    publish_json(out/'freeze-manifest.json',result);return result


def seal_run_binding(protocol_root: Path, out: Path) -> JsonMap:
    """Called after committing protocol bytes; output stays outside that commit."""
    from sec.collect_states import clean_source_commit
    commit=clean_source_commit();frozen=read_verified_json(Path(protocol_root)/'freeze-manifest.json')
    for binding in frozen['protocols'].values():
        if file_binding(Path(binding['path']))!=binding:raise ValueError('protocol changed before binding')
    if file_binding(Path(frozen['pilot']['path']))!=frozen['pilot']:raise ValueError('pilot changed before binding')
    for binding in frozen['protocols'].values():
        subprocess.run(['git','ls-files','--error-unmatch',binding['path']],check=True,capture_output=True)
        changed=subprocess.run(['git','status','--porcelain','--',binding['path']],check=True,capture_output=True,text=True).stdout
        if changed.strip():raise ValueError('commit protocol bytes before separate binding')
    pilot=read_verified_json(frozen['pilot']['path']);verify_used_inputs(pilot)
    _source_order_gate(frozen['source_ready_evidence'])
    sources={}
    for directory in ('sec','schemas'):
        for path in sorted(Path(directory).rglob('*')):
            if path.suffix in ('.py','.metal','.mm','.json'):sources[str(path)]=file_sha256(path)
    for path in (Path('requirements.lock'),Path('pyproject.toml'),Path('protocol/analysis.md')):sources[str(path)]=file_sha256(path)
    used=dict(pilot['used_inputs'])
    for protocol_binding in frozen['protocols'].values():
        protocol=yaml.safe_load(Path(protocol_binding['path']).read_text())
        for name,item in protocol['runner']['used_inputs'].items():
            if name in used and used[name]!=item:raise ValueError('conflicting sealed used input identity')
            used[name]=item
    verify_used_inputs({'used_inputs':used})
    binding={'status':'bound','source_commit':commit,'executable_hashes':sources,'protocols':frozen['protocols'],
        'pilot':frozen['pilot'],'used_inputs':used,'authorization_scope':'only declared protected schedules; changed used bytes require requalification/rebinding/amendment'}
    publish_json(Path(out),binding);return binding
