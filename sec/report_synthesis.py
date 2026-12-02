"""Bound descriptive views of existing journals; no new inferential estimator."""
from pathlib import Path
import math
import statistics
from sec.artifacts import canonical_sha256,read_verified_json
from sec.resume import file_binding,statistical_input,phase_input_binding,committed_block
from sec.evidence_refs import resolve,reference


def load(binding):
    from sec.report import verified_evidence,read_index
    return read_index(verified_evidence(binding))


def historical_phase(binding):
    """Immutable journal verification, NOT current producer environment admission.

    Historical source/installed identities remain recorded, not reinterpreted as
    current files. Final study eligibility still comes from strict normalizers.
    """
    result=load(binding);root=Path(result['resume_manifest']).parent
    manifest=read_verified_json(root/'resume.json');digest=canonical_sha256(manifest)
    if result['run_manifest_sha256']!=digest:raise ValueError('historical phase manifest differs')
    expected={canonical_sha256({'schedule':members,'timing_policy':'complete-serial-monotonic-ns-v1',
        'run_manifest_sha256':digest,'used_inputs':phase_input_binding(manifest,root/'resume.json')}) for members in manifest['blocks']}
    actual={p.name for p in (root/'blocks').iterdir() if p.is_dir()}
    if not expected or actual!=expected or any(committed_block(block,root) is None for block in expected):
        raise ValueError('historical phase committed schedule coverage differs')
    raw=statistical_input(root)
    if resolve(result['statistical_input'])!=raw:raise ValueError('historical result differs from raw committed observations')
    return result,raw,manifest


def missing(reason):return {'value':None,'reason':reason}


def request_endpoint(row,role,raw):
    t=row['result']['telemetry']['trajectory'];n=t['generated_length'];outer=row['elapsed_ns']
    if outer<=0 or n<0 or len(t['step_times'])!=n:raise ValueError('invalid request timing/output coverage')
    head=sum(step['head_ns'] for step in t['step_times']);fraction=head/outer
    if not 0<=fraction<1:raise ValueError('nested head timing outside complete request')
    return {'method_id':row['method_id'],'document_id':row.get('document_id'),'sample_id':row['sample_id'],
        'measurement_role':role,'guarantee':row['guarantee'],'workload':t['workload'],
        'complete_request_us':outer/1000,'inner_request_us':t['request_ns']/1000,
        'ttft_us':t['ttft_ns']/1000,'prefill_us':t['prefill_ns']/1000,'decode_us':t['decode_ns']/1000,
        'decode_us_per_generated_token':t['decode_ns']/1000/n if n else None,
        'decode_per_token_missing_reason':None if n else 'no generated tokens',
        'tokens_per_request_second':n*1e9/outer,'prompt_tokens':sum(t['prefill_chunk_lengths']),
        'resolved_prefill_calls':t['prefill_chunk_lengths'],'context_offsets':t['kv_offsets'],
        'generated_tokens':n,'sampled_eos_steps':t['sampled_eos_steps'],'termination':t['termination'],
        'head_us':head/1000,'head_fraction':fraction,'amdahl_head_elimination_speedup':1/(1-fraction),
        'amdahl_scope':'projection assuming unchanged non-head work and complete head elimination; not measured generation savings',
        'stage_scope':'nested instrumented diagnostic spans; never added to outer complete endpoint',
        'memory':t.get('memory') or missing(t.get('memory_missing_reason','not recorded in this timing pass; see separate resource/correctness record')),
        'provenance':{'raw':raw,'analysis':None,'analysis_reason':'literal descriptive row, no formal interval'}}


def telemetry_metrics(value):
    """Only literal named counters/scalars; large state stays in bound raw rows."""
    if not isinstance(value,dict):return {}
    result={}
    for key,item in value.items():
        if key.isdecimal():continue
        if item is None or isinstance(item,(bool,int,float)) or isinstance(item,str) and len(item)<=256:
            result[key]=item
        elif isinstance(item,dict) and key in ('reason_counts','candidate_causes','fallback','counters','effort','ambiguity'):
            result[key]=telemetry_metrics(item)
    return result


def phase_summary(binding):
    result,raw,manifest=historical_phase(binding);rows=raw['observations'];by_method={}
    retained=statistical_input(Path(result['resume_manifest']).parent,compact=True) if raw['unfinished_work'] or raw['partial_attempts'] else raw
    for row in rows:by_method.setdefault(row['method_id'],[]).append(row)
    return {'provenance':{'result':binding,'resume':file_binding(Path(result['resume_manifest']))},
        'producer_input_identity':reference(Path(result['resume_manifest']),['used_inputs']),'source_scope':'immutable journal reader; containing current normalizer or historical receipt establishes its own admission scope',
        'methods':{method:{'rows':len(values),'complete_elapsed_us':[r['elapsed_ns']/1000 for r in values],
            'descriptive_row_mean_us':statistics.fmean(r['elapsed_ns']/1000 for r in values) if raw['complete_latency_mean_eligible'] else None,
            'mean_missing_reason':None if raw['complete_latency_mean_eligible'] else 'unfinished or partial attempts prohibit a completed-only latency mean',
            'guarantees':sorted({r['guarantee'] for r in values}),
            'telemetry':[{'metrics':telemetry_metrics(resolve(r['result']['telemetry'])),
                'raw_selector':{'result':binding,'block_id':r.get('block_id'),'attempt_id':r.get('attempt_id'),'sample_id':r.get('sample_id'),'method_id':r['method_id']}} for r in values]} for method,values in by_method.items()},
        'scope':'literal observed rows and descriptive row mean; formal document/session effects use locked analyzer only',
        'unfinished_work':retained['unfinished_work'],'partial_attempts':retained['partial_attempts'],
        'complete_latency_mean_eligible':raw['complete_latency_mean_eligible'],
        'method_configurations':manifest['method_bindings']}


def collection_summary(binding,protocol,*,integrated):
    collection=load(binding);sections={'endpoints':[],'phases':[],'resources':[],'preprocessing':[],'failures':[],'environments':{}}
    for number,entry in collection['phase_reports'].items():
        directory=Path(entry['directory']);result_binding=file_binding(directory/'result.json')
        phase=phase_summary(result_binding);sections['phases'].append(phase)
        admission_binding=entry['setup']['admission'];admission=load(admission_binding)
        sections['environments'][admission['qualification_id']]={'device':admission['device'],'environment':admission['environment'],
            'build_id':admission['build_id'],'source_hashes':admission['source_hashes'],'provenance':{'admission':admission_binding},
            'scope':'original producer environment and qualification, never retagged to a reader'}
        provenance={'collection':binding,'result':result_binding,'analysis':None,'analysis_reason':'literal descriptive observation'}
        sections['preprocessing'].append({'phase':number,'preparation_elapsed_ns':entry['preparation_elapsed_ns'],
            'scope':entry.get('preparation_effort_scope','outside measured endpoint'),
            'warmup':entry['warmup'],'invocation':entry['invocation'],
            'compile_and_warmup_observed':phase_summary(file_binding(directory/'warmup/compilation/result.json')) if (directory/'warmup/compilation/result.json').exists() else missing('no separate compilation warmup journal'),
            'isolated_compile_seconds':missing('first compilation/warmup call is recorded together; not an isolated compiler timer'),
            'provenance':provenance})
        diagnostic=load(entry['evaluation_only']) if 'evaluation_only' in entry else None
        sections['resources'].append({'phase':number,'setup':entry['setup'].get('resources',missing('setup resource measurement absent')),
            'counters':entry.get('resource_counters',missing('optional hardware counters unavailable')),
            'separate_correctness':({'binding':entry['evaluation_only'],
                'resources_after_measured_before_correctness':diagnostic.get('resources_after_measured_before_correctness',missing('not supplied by this component diagnostic')),
                'resources_after_correctness':diagnostic.get('resources_after_correctness',missing('not supplied by this component diagnostic')),
                'resource_scope':diagnostic.get('resource_scope',diagnostic.get('scope')),
                'trajectories':diagnostic.get('trajectories',missing('component diagnostic has no autoregressive trajectory'))}
                if diagnostic is not None else missing('no separate integrated correctness record')),
            'scope':'actual recorded allocation/peak scope; overlapping process peaks and buffers are not summed',
            'provenance':provenance})
        sections['failures'].append({'phase':number,'unfinished_work':phase['unfinished_work'],'partial_attempts':phase['partial_attempts'],'provenance':provenance})
        if integrated:
            _,raw,_=historical_phase(result_binding)
            for row in raw['observations']:
                role=protocol['contrasts'][row['contrast_id']]['measurement_role']
                sections['endpoints'].append(request_endpoint(row,role,{'path':row['raw_observation_path'],'sha256':row['raw_observation_sha256']}) if 'raw_observation_path' in row else request_endpoint(row,role,result_binding))
    endpoints=sections['endpoints'];values=sorted(row['complete_request_us'] for row in endpoints)
    sections['tails']={'observed_request_us':values,'maximum_observed_us':max(values) if values else None,
        'scope':'finite observed schedule; no unobserved-tail bound; locked sensitivity/censoring reported separately','provenance':{'collection':binding}}
    sections['provenance']={'collection':binding,'protocol':collection['protocol']}
    return sections


def control_summary(binding):
    from sec.report_evidence import legacy_payload
    report,wrapper,receipt=legacy_payload(binding,'controls')
    if report.get('identity',{}).get('kind')!='attribution-controls':raise ValueError('not an authoritative attribution report')
    models={}
    for name,record in report['models'].items():
        formats={}
        for key,item in record['formats'].items():
            measurement=item.get('measurement');derived=None
            if measurement:
                path=Path(measurement['resume_manifest']).parent/'result.json';derived=phase_summary(file_binding(path))
                if load(file_binding(path))!=measurement:raise ValueError('control measurement differs from committed result')
            formats[key]={'status':item['status'],'measurement':derived,'resources':item.get('resources',missing('format not completed')),
                'preprocessing_ns':item.get('setup_ns'),'method_preparation_ns':item.get('method_preparation_ns'),
                'logical_traffic':item.get('logical_traffic',missing('format not completed')),
                'approximate':item.get('approximate',missing('not applicable to this format'))}
        families={}
        def derive(value):
            if isinstance(value,dict):
                if 'resume_manifest' in value and 'statistical_input' in value:
                    path=Path(value['resume_manifest']).parent/'result.json'
                    saved=load(file_binding(path))
                    if any(value.get(k)!=v for k,v in saved.items()):raise ValueError('control family raw result differs')
                    return {**phase_summary(file_binding(path)),'separate_annotations':{k:v for k,v in value.items() if k not in saved}}
                if set(value)=={'path','sha256'}:load_or_bytes(value)
                return {k:(telemetry_metrics(v) if k=='telemetry' else derive(v)) for k,v in value.items()}
            if isinstance(value,list):return [derive(v) for v in value]
            return value
        families=derive(record.get('families',{}))
        models[name]={'status':record.get('status'),'formats':formats,'families':families}
    return {'models':models,'status':report['status'],'producer':report['identity'],
        'provenance':{'report':wrapper['artifact'],'historical_receipt':wrapper['receipt'],'wrapper':binding},'scope':'development attribution; queries, modeled traffic, measured latency and separate profiled overhead are distinct'}


def load_or_bytes(binding):
    from sec.report import verified_evidence
    return verified_evidence(binding)


def resource_summary(binding):
    from sec.report_evidence import legacy_payload
    record,wrapper,receipt=legacy_payload(binding,'resources')
    if record['status']!='complete' or set(record['models'])!={'smol','qwen'}:
        raise ValueError('corrected both-model resource evidence incomplete')
    expected={'smol':(90,17694720),'qwen':(84,88080384)}
    for model,item in record['models'].items():
        ledger=item['resources'];kv=ledger['kv_ownership'];count,capacity=expected[model]
        if kv['cache_count']!=count or sum(a['bytes'] for a in kv['allocations'])!=capacity:
            raise ValueError('all three live KV wrappers must be covered by corrected resource evidence')
        allocations={a['allocation_id']:a['bytes'] for a in ledger['allocations']}
        if not {'source-original','native-model'}<=set(allocations):raise ValueError('original/tied head and body resource ownership absent')
        if ledger['hardware_counters'] is None and not ledger['hardware_counters_reason']:raise ValueError('optional counter null requires reason')
        if ledger['resident_bytes'] is None and not ledger['resident_bytes_reason']:raise ValueError('residency null requires reason')
        bound=load_or_bytes(item['asset_manifest'])
    return {'data':record,'provenance':{'artifact':wrapper['artifact'],'historical_receipt':wrapper['receipt']},
        'scope':'corrected all-live KV/resource replay; old incomplete subtotal retained as a limitation; historical qualification only'}


def synthesize(entries,study_audit=None):
    """Closed source kinds; absent sections stay explicit in interim reports."""
    result={'format':'sec-synthesis-v1','development':[],'assets':[],'controls':[],'resources':[],'calibration':[],
            'study':None if study_audit is None else study_audit.get('synthesis'),
            'inference':None if study_audit is None else {'primary_full_family':study_audit['analysis'],'replication':study_audit['replication'],
                'provenance':{'protocol':study_audit['protocol'],'raw_collections':study_audit['raw_collections']}}}
    for entry in entries:
        if set(entry)!={'kind','evidence'}:raise ValueError('closed synthesis source fields required')
        kind=entry['kind'];binding=entry['evidence']
        if kind=='component_phase':result['development'].append(phase_summary(binding))
        elif kind=='integrated_collection':
            import yaml
            from sec.decode import normalize_collection
            collection=load(binding);protocol=yaml.safe_load(load_or_bytes(collection['protocol']).read_text())
            normalize_collection(Path(binding['path']),protocol)
            result['development'].append(collection_summary(binding,protocol,integrated=True))
        elif kind=='development_controls':result['controls'].append(control_summary(binding))
        elif kind=='asset':
            from sec.report_evidence import asset_manifest
            result['assets'].append({'artifact':asset_manifest(binding),'provenance':{'manifest':binding}})
        elif kind=='resource_measurement':result['resources'].append(resource_summary(binding))
        elif kind=='calibration':
            from sec.report_evidence import calibration
            result['calibration'].append(calibration(binding))
        else:raise ValueError('unknown synthesis artifact kind')
    return result


def validate_final_synthesis(result):
    if result.get('format')!='sec-synthesis-v1' or not result.get('study') or not result.get('inference'):
        raise ValueError('mandatory study synthesis section absent')
    for key in ('assets','controls','resources','calibration'):
        if not result.get(key):raise ValueError('mandatory synthesis section absent: '+key)
    for key in ('component','integrated','replication'):
        section=result['study'][key]
        if not section['phases'] or not section['resources'] or not section['preprocessing']:
            raise ValueError('mandatory raw endpoint/resource synthesis incomplete')
        if key!='component' and not section['endpoints']:raise ValueError('integrated endpoint synthesis absent')
    return result


def render_sections(result):
    lines=['## Raw-derived endpoints, resources and controls',
        'Formal effects and intervals use the unchanged locked document/session analyzer. Additional rows are descriptive under their recorded workload roles.']
    def requests(value):
        if isinstance(value,dict):
            if 'complete_request_us' in value and 'ttft_us' in value:yield value
            else:
                for v in value.values():yield from requests(v)
        elif isinstance(value,list):
            for v in value:yield from requests(v)
    rows=list(requests(result))
    if rows:
        lines+=['| Method | Role | Request us | TTFT us | Decode us/token | Tokens/request second | Prompt/output | EOS/termination | Head fraction | Amdahl projection | Raw SHA |',
                '|---|---|---:|---:|---:|---:|---|---|---:|---:|---|']
        for row in rows:
            lines.append('| '+' | '.join(map(str,[row['method_id'],row['measurement_role'],row['complete_request_us'],row['ttft_us'],row['decode_us_per_generated_token'],row['tokens_per_request_second'],f"{row['prompt_tokens']}/{row['generated_tokens']}",row['termination'],row['head_fraction'],row['amdahl_head_elimination_speedup'],row['provenance']['raw']['sha256']]))+' |')
    else:lines.append('No integrated endpoint observations supplied; final delivery remains open.')
    import json
    for key,title in [('study','Complete component/integrated/replication, preprocessing, memory, failures and tails'),('controls','Candidate/fallback causes and matched attribution controls'),('calibration','Per-method tuning, selected configurations and calibration'),('assets','Actual assets and license identities'),('resources','Measured resources with original scope'),('development','Development observations'),('inference','Locked formal analysis and separate replication')]:
        lines.extend(['### '+title,'```json',json.dumps(result.get(key),indent=2),'```'])
    return lines
