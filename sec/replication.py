"""Separate descriptive integrated replication: frozen plan, observed session.

Future output hashes, dates and thermal readings are never invented at freeze.
Actual verified primary collection/session evidence controls later admission.
"""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import yaml
from sec.analysis import KEYS, _aggregate, bootstrap_summary
from sec.artifacts import canonical_sha256, read_verified_json
from sec.config import validate_record
from sec.resume import file_binding


def validate_protocol(protocol):
    validate_record('replication',protocol)
    from sec.method_order import ordered_protocol_schedule
    analysis=protocol['analysis'];schedule=analysis['schedule']
    sessions=analysis['session_ids'];contrasts=protocol['contrasts']
    if not sessions or len(set(sessions))!=len(sessions):raise ValueError('distinct replication sessions required')
    if protocol['session_weights']!={s:1/len(sessions) for s in sessions}:raise ValueError('equal replication session weights required')
    if analysis['protocol_id']!=protocol['protocol_id'] or analysis['schedule_sha256']!=canonical_sha256(schedule):raise ValueError('replication analysis identity changed')
    if set(analysis['contrast_methods'])!=set(contrasts) or set(analysis['measurement_roles'])!=set(contrasts):raise ValueError('replication contrast coverage changed')
    keys=[tuple(row[k] for k in KEYS) for row in schedule]
    if not keys or len(set(keys))!=len(keys):raise ValueError('empty/duplicate replication cells')
    for contrast,definition in contrasts.items():
        if definition['inference_role']!='descriptive':raise ValueError('replication has no formal family/gate')
        pair={k:definition[k] for k in ('baseline_id','sec_id','comparison_role')}
        if analysis['contrast_methods'][contrast]!=pair or pair['baseline_id']==pair['sec_id']:raise ValueError('replication method pair differs')
        if analysis['measurement_roles'][contrast]!=definition['measurement_role']:raise ValueError('replication endpoint role differs')
        selected=[row for row in schedule if row['contrast_id']==contrast]
        methods=(pair['baseline_id'],pair['sec_id'])
        if not selected or any(r['session_id'] not in sessions or r['method_id'] not in methods for r in selected):raise ValueError('replication session/method differs')
        paired={tuple(r[k] for k in KEYS[:-1]) for r in selected}
        if any((*key,method) not in keys for key in paired for method in methods):raise ValueError('unpaired replication cell')
        docs={r['document_id'] for r in selected}
        if any(not any(r['document_id']==doc and r['session_id']==session for r in selected) for doc in docs for session in sessions):raise ValueError('uncrossed replication sessions')
    if set(r['contrast_id'] for r in schedule)!=set(contrasts):raise ValueError('replication schedule has foreign contrasts')
    if schedule!=ordered_protocol_schedule(schedule,analysis['contrast_methods'],protocol['calibration']['method_order']):raise ValueError('replication balanced method order changed')
    policy=protocol['runner']['replication']
    if set(policy['contrast_ids'])!=set(contrasts) or protocol['runner']['study_id']==policy['parent_study_id'] or protocol['protocol_id']==policy['parent_protocol_id']:
        raise ValueError('separate replication/parent scope identity required')
    if any(spec['collector']!='integrated_decode' for spec in protocol['runner']['contrasts'].values()):raise ValueError('replication contains phantom component cells')


def validate_parent_link(replica,parent):
    """Freeze exact selected work from one prespecified primary session template."""
    from sec.method_order import ordered_protocol_schedule
    policy=replica['runner']['replication']
    if (policy['parent_study_id']!=parent['runner']['study_id'] or policy['parent_protocol_id']!=parent['protocol_id']
        or policy['parent_analysis_sha256']!=canonical_sha256(parent['analysis']) or policy['parent_collection_roots']!=parent['runner']['collection_roots']):
        raise ValueError('replication parent linkage differs')
    if policy['template_session_id'] not in parent['analysis']['session_ids']:raise ValueError('replication template session absent')
    for field in ('qualification_id','sec_config','pilot_manifest_sha256','artifact_hashes'):
        if replica[field]!=parent[field]:raise ValueError('replication frozen calibration/source configuration differs: '+field)
    if set(replica['analysis']['session_ids']) & set(parent['analysis']['session_ids']):raise ValueError('replication requires distinct fresh session IDs')
    for field in ('bootstrap_resamples','bootstrap_seed','alpha','inference','input_sha256'):
        if replica['analysis'][field]!=parent['analysis'][field]:raise ValueError('replication descriptive analysis/bootstrap convention differs')
    expected_calibration={**parent['calibration'],'session_order':replica['analysis']['session_ids']}
    if replica['calibration']!=expected_calibration:raise ValueError('replication frozen calibration/method order differs')
    if replica['runner']['rng_seed']!=parent['runner']['rng_seed']:raise ValueError('replication tape replay seed changed')
    if Path(replica['runner']['collection_roots']['decode']).resolve() in {Path(p).resolve() for p in parent['runner']['collection_roots'].values()}:
        raise ValueError('replication must have a separate output lineage')
    for contrast in policy['contrast_ids']:
        if contrast not in parent['contrasts'] or parent['runner']['contrasts'][contrast]['collector']!='integrated_decode':raise ValueError('replication workload is not selected integrated parent work')
        expected={**parent['contrasts'][contrast],'inference_role':'descriptive'}
        if replica['contrasts'][contrast]!=expected or replica['runner']['contrasts'][contrast]!=parent['runner']['contrasts'][contrast]:raise ValueError('replication original workload/source/method changed')
    expected=[{**row,'session_id':session} for session in replica['analysis']['session_ids']
        for row in parent['analysis']['schedule'] if row['contrast_id'] in policy['contrast_ids'] and row['session_id']==policy['template_session_id']]
    expected=ordered_protocol_schedule(expected,replica['analysis']['contrast_methods'],replica['calibration']['method_order'])
    if replica['analysis']['schedule']!=expected:raise ValueError('replication must complete exact frozen template cells')


def session_observation():
    from sec.environment import _command
    from sec.process_identity import observe_process,utc_now
    identity=observe_process()
    power=_command(['/usr/bin/pmset','-g','batt']);thermal=_command(['/usr/bin/pmset','-g','therm'])
    return {'observed_utc':utc_now(),'process_id':os.getpid(),'process_identity':identity,
        'power':power,'thermal':thermal,'initialization':'fresh_process_before_target_preparation',
        'scope':'required normalized OS process start; optional actual power/thermal status/error; no invented cold hardware'}


def parent_evidence(protocol):
    """Validate actual future parent bytes at consumption, without model work."""
    from sec.confirm import normalize_collection as component
    from sec.decode import normalize_collection as integrated
    policy=protocol['runner']['replication'];paths={k:Path(root)/'collection.json' for k,root in policy['parent_collection_roots'].items()}
    if not all(p.is_file() for p in paths.values()):return {'status':'awaiting_parent','reason':'both completed parent collections are required'}
    collections={k:read_verified_json(p) for k,p in paths.items()}
    if any(c.get('effort_eligible') is not True or not c.get('phase_reports') or any(e.get('status')!='complete' for e in c['phase_reports'].values()) for c in collections.values()):
        return {'status':'awaiting_parent','reason':'parent measurement collection/effort is not complete'}
    binding=collections['component']['protocol']
    if file_binding(Path(binding['path']))!=binding:raise ValueError('replication parent protocol bytes changed')
    parent=yaml.safe_load(Path(binding['path']).read_text());validate_parent_link(protocol,parent)
    if parent['runner']['mode']!='protected':raise ValueError('protected replication requires protected parent collections')
    component(paths['component'],parent);integrated(paths['decode'],parent)
    invocations=[entry['invocation'] for collection in collections.values() for entry in collection['phase_reports'].values()]
    if not invocations or any(not i.get('started_utc') or not i.get('ended_utc') or not i.get('process_id') for i in invocations):
        return {'status':'awaiting_parent','reason':'verified durable parent UTC end/process evidence is missing'}
    from sec.process_identity import process_key,utc_time
    identities={};ends=[]
    for invocation in invocations:
        try:
            key=process_key(invocation.get('process_identity'),at=invocation['started_utc'])
            start=utc_time(invocation['started_utc']);end=utc_time(invocation['ended_utc'])
            if key[0]!=invocation['process_id'] or end<start:raise ValueError('parent invocation/process time differs')
        except ValueError:
            return {'status':'awaiting_parent','reason':'verified normalized parent OS process/start evidence missing or incoherent'}
        identities.setdefault(key,invocation['process_identity']);ends.append(end)
    return {'status':'ready','collections':{k:file_binding(p) for k,p in paths.items()},
        'parent_completed_utc':max(ends).isoformat(),'parent_process_identities':[identities[k] for k in sorted(identities)],
        'scope':'actual verified parent completion and normalized OS process records, never mtime, bare PID or predicted dates'}


def admit_session(protocol,observation=None):
    if protocol['runner']['mode']=='development_rehearsal':return {'status':'development_only','freeze_ready':False,'scope':'synthetic/development session coverage; no independent-day claim'}
    parent=parent_evidence(protocol)
    if parent['status']!='ready':return parent
    from sec.process_identity import process_key,utc_time
    observed=observation or session_observation()
    try:
        now=utc_time(observed.get('observed_utc'));end=utc_time(parent['parent_completed_utc'])
        key=process_key(observed.get('process_identity'),at=observed['observed_utc'])
        if key[0]!=observed.get('process_id'):raise ValueError('session PID/OS process identity differs')
        start=utc_time(observed['process_identity']['started_utc'])
        parent_keys={process_key(identity) for identity in parent['parent_process_identities']}
    except (ValueError,KeyError) as error:
        return {'status':'awaiting_session','reason':'required verified OS process/start evidence unavailable or incoherent: '+str(error),'parent':parent,'observed':observed}
    if now.date()<=end.date() or start<=end or key in parent_keys:
        return {'status':'awaiting_session','reason':'fresh day and successful OS process start strictly after actual parent completion required','parent':parent,'observed':observed}
    if observed['initialization']!=protocol['runner']['replication']['thermal_initialization']:raise ValueError('replication initialization policy changed')
    return {'status':'ready','parent':parent,'observed':observed}


def verify_session(record,protocol):
    if protocol['runner']['mode']=='development_rehearsal':
        if record.get('status')!='development_only' or record.get('freeze_ready') is not False:raise ValueError('development replication is nonfreezeable')
        return
    expected=admit_session(protocol,record['observed'])
    if record!=expected or record['status']!='ready':raise ValueError('replication observed session/parent binding differs')


def invocation_process_key(invocation):
    from sec.process_identity import process_key,utc_time
    key=process_key(invocation.get('process_identity'),at=invocation['started_utc'])
    if key[0]!=invocation.get('process_id'):raise ValueError('invocation PID/OS process identity differs')
    if 'ended_utc' in invocation and utc_time(invocation['ended_utc'])<utc_time(invocation['started_utc']):raise ValueError('invocation end precedes start')
    return key


def verify_invocation_session(record,invocation):
    from sec.process_identity import process_key,utc_time
    observed=record['observed']
    key=process_key(observed.get('process_identity'),at=observed['observed_utc'])
    if key!=invocation_process_key(invocation) or key[0]!=observed.get('process_id'):
        raise ValueError('replication OS process identity differs from measured invocation')
    if not utc_time(invocation['started_utc'])<=utc_time(observed['observed_utc'])<=utc_time(invocation['ended_utc']):
        raise ValueError('replication observed time differs from measured invocation')
    return key


def analyze(observations,protocol):
    """Existing document bootstrap, descriptive only, without a formal gate."""
    analysis=protocol['analysis'];expected={tuple(r[k] for k in KEYS) for r in analysis['schedule']}
    actual={tuple(r[k] for k in KEYS):r for r in observations}
    if set(actual)!=expected or len(actual)!=len(observations):raise ValueError('replication exact schedule coverage differs')
    if any(r['protocol_id']!=protocol['protocol_id'] or r['input_sha256']!=analysis['input_sha256'] or r['partial_effort'] or r['status']!='complete' for r in observations):raise ValueError('replication complete input identity required')
    results={}
    for contrast,definition in protocol['contrasts'].items():
        selected=[r for r in observations if r['contrast_id']==contrast]
        if any(r['workload_role']!=definition['measurement_role'] or not r['correct'] for r in selected):raise ValueError('replication correctness/endpoint differs')
        docs,vectors,crossed=_aggregate(selected,analysis['session_ids'],(definition['baseline_id'],definition['sec_id']))
        summary=bootstrap_summary(vectors,analysis['bootstrap_resamples'],analysis['bootstrap_seed'],analysis['alpha'])
        summary.pop('p_two_sided')
        if len(docs)<2:summary.update(ci=None,ratio_ci=None,interval_missing_reason='one document cannot identify document-distribution variation')
        results[contrast]={**summary,'documents':docs,'vectors':vectors,'crossed':crossed,
            'interval_role':'ordinary marginal descriptive, model based conditional on these recorded sessions; no gate/Holm or future-session inference'}
    return {'status':'complete','role':'separate_descriptive_replication','contrasts':results,
        'parent_primary_union_unchanged':True,'input_sha256':canonical_sha256(observations)}
