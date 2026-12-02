"""Protocol-bound component collection with commit-last complete sample journals.

Development rehearsals positively require development provenance. Protected
reconstruction is reachable only after verifying the separate source seal.
"""
from __future__ import annotations
from itertools import groupby
from pathlib import Path
import gc
import os
from datetime import datetime,timezone
import json
import shlex
import sys
from time import monotonic_ns
from uuid import uuid4
import yaml
from sec.analysis import KEYS,analyze_paired
from sec.artifacts import canonical_sha256,publish_json,read_verified_json
from sec.assets import file_sha256
from sec.benchmark import run_balanced_blocks
from sec.benchmark_reports import completed_phase
from sec.contracts import JsonMap
from sec.preregister import validate_protocol,contrast_sec_config
from sec.resume import file_binding,verify_used_inputs,validate_resume,resolve_hidden,record_failure,statistical_input


def sample_identity(protocol,row):
    """Same original tape across methods, repeats and fixed measured sessions."""
    definition=protocol['contrasts'][row['contrast_id']]
    return int(canonical_sha256(['confirmation-draw-v1',definition['model'],row['document_id'],row['position'],row['tape_id']])[:16],16)


def executable_hashes():
    paths=[p for root in ('sec','schemas') for p in Path(root).rglob('*') if p.suffix in ('.py','.json','.metal','.mm')]
    paths.extend(map(Path,('requirements.lock','pyproject.toml','protocol/analysis.md')))
    return {str(p):file_sha256(p) for p in sorted(paths)}


def validate_runner(protocol):
    """Validate executable collection definitions without opening state outcomes."""
    runner=protocol.get('runner')
    if not isinstance(runner,dict):raise ValueError('executable runner definitions required')
    if runner.get('owner') not in ('component','decode') or not runner.get('study_id'):raise ValueError('explicit collection owner/study required')
    if runner.get('mode') not in ('development_rehearsal','protected'):raise ValueError('explicit runner mode required')
    if type(runner.get('rng_seed')) is not int or runner['rng_seed']<0:raise ValueError('frozen RNG seed required')
    if set(runner.get('contrasts',{}))!=set(protocol['contrasts']):raise ValueError('runner contrast coverage differs from analysis schedule')
    if runner['mode']=='protected' and (not runner.get('run_binding') or runner.get('warmup_policy','precision')!='precision'):raise ValueError('protected runner needs separate binding locator and precision warmup')
    verify_used_inputs(runner)
    bound={str(Path(v['path']).resolve()):v['sha256'] for v in runner['used_inputs'].values() if 'path' in v}
    for contrast,definition in runner['contrasts'].items():
        pair=protocol['analysis']['contrast_methods'][contrast]
        if set(definition['method_configs'])!={pair['baseline_id'],pair['sec_id']}:raise ValueError('runner method coverage differs')
        for name in ('state_manifest','model_manifest','sketch_manifest','admission_manifest','warmup_state_manifest'):
            path=Path(definition[name]).resolve()
            if str(path) not in bound or file_sha256(path)!=bound[str(path)]:raise ValueError('runner actual input must be bound: '+name)
        if not definition.get('certificate_id'):raise ValueError('concrete certificate required')
        collector=definition['collector']
        role=protocol['contrasts'][contrast].get('measurement_role')
        if protocol['analysis'].get('measurement_roles',{}).get(contrast)!=role or not protocol['contrasts'][contrast].get('endpoint'):raise ValueError('frozen measurement role/endpoint required')
        if collector=='component_head' and role!='complete_head':raise ValueError('component head endpoint requires complete_head role')
        if collector not in ('component_head','integrated_decode'):raise ValueError('unknown collection owner')
        if protocol['contrasts'][contrast]['regime']=='body_interleaved' and collector!='integrated_decode':
            raise ValueError('body-interleaved cells require actual integrated collector')
    if protocol['phase']!='replication' and protocol['analysis']['measurement_roles'][protocol['analysis']['primary_id']]!='complete_head':raise ValueError('primary remains complete head')
    from sec.decode import validate_decode_definitions
    validate_decode_definitions(protocol)
    # Detect improbable 64-bit sample-address collision before collection.
    draws={}
    for row in protocol['analysis']['schedule']:
        sample=sample_identity(protocol,row)
        value=(protocol['contrasts'][row['contrast_id']]['model'],row['document_id'],row['position'],row['tape_id'])
        if sample in draws and draws[sample]!=value:raise ValueError('frozen sample address collision')
        draws[sample]=value


def _admit(protocol,path):
    validate_protocol(protocol);validate_runner(protocol)
    runner=protocol['runner']
    from sec.operation_recovery import transitive_inputs
    declared={str(Path(v['path']).resolve()):v['sha256'] for v in runner['used_inputs'].values() if 'path' in v}
    for spec in runner['contrasts'].values():
        inputs=[Path(spec[name]) for name in ('state_manifest','model_manifest','sketch_manifest','admission_manifest','warmup_state_manifest')]
        for config in spec['method_configs'].values():
            inputs.extend(Path(value) for key,value in config.items() if key.endswith('_manifest') and isinstance(value,str))
        contexts={spec[name]:kind for name,kind in [('state_manifest','collection'),('warmup_state_manifest','collection'),('model_manifest','asset'),('sketch_manifest','sketch')]}
        # Protected token plans are opaque frozen body inputs, not state collections.
        if runner['mode']=='protected' or spec.get('collector')=='integrated_decode':contexts.pop(spec['state_manifest'],None)
        if spec.get('collector')=='integrated_decode':contexts.pop(spec['warmup_state_manifest'],None)
        for config in spec['method_configs'].values():
            contexts.update({value:'table' for key,value in config.items() if key in ('table_manifest','uniform_table_manifest')})
        for name,item in transitive_inputs(inputs,contexts=contexts).items():
            if declared.get(name)!=item['sha256']:raise ValueError('actual transitive runner payload is not bound: '+name)
    if runner['mode']=='protected' and runner.get('warmup_policy','precision')!='precision':raise ValueError('protected runner requires frozen precision warmup')
    if runner['mode']=='protected':
        from sec.collect_states import clean_source_commit
        clean_source_commit()
        binding=read_verified_json(Path(runner['run_binding']))
        if binding['status']!='bound' or binding['executable_hashes']!=executable_hashes():raise ValueError('protected executable source binding changed')
        if file_binding(path) not in binding['protocols'].values():raise ValueError('protected protocol is not sealed')
        verify_used_inputs(binding)
        if not {'python_executable','dependency_lock'}<=set(binding['used_inputs']):raise ValueError('protected interpreter/dependency lock binding missing')
        if not any(k.startswith('dependency:') for k in binding['used_inputs']):raise ValueError('protected dependency content binding missing')
        for used in runner['used_inputs'].values():
            if used not in binding['used_inputs'].values() and used['sha256'] not in protocol['artifact_hashes'].values():
                raise ValueError('runner input absent from sealed artifacts')
        for contrast,spec in runner['contrasts'].items():
            if spec['collector']=='component_head':preflight_contrast(protocol,contrast)
        # The same full non-model integrated validator runs before either owner
        # can prepare a target, including every later workload and warmup plan.
        from sec.decode import validate_decode
        validate_decode(protocol)


def preflight_contrast(protocol,contrast):
    """Admit actual physical inputs and all state metadata before body loading."""
    from sec.certificates import load_sketch,verify_certificates
    from sec.runtime_admission import validate_admission
    spec=protocol['runner']['contrasts'][contrast]
    definition=protocol['contrasts'][contrast]
    asset=load_sketch(Path(spec['sketch_manifest']))
    verify_certificates(asset)
    fmt=contrast_sec_config(protocol,contrast)
    if (asset.certificate_id!=spec['certificate_id'] or
        (asset.bits,asset.group_size)!=(fmt['bits'],fmt['group_size'])):
        raise ValueError('selected SEC format/certificate mismatch')
    model=json.loads(Path(spec['model_manifest']).read_text())
    if (model['weight_sha256']!=asset.weight_sha256
        or model['files']['tokenizer.json']['sha256']!=asset.vocabulary_sha256
        or (model['V'],model['d'],model['revision'])!=(asset.V,asset.d,asset.model_revision)):
        raise ValueError('model/head target mismatch')
    admission=None
    for config in spec['method_configs'].values():
        _,_,admission=validate_admission(spec['admission_manifest'],
            table_manifest=config.get('table_manifest','assets/gumbel_tables/dyadic-v1/manifest.json'),
            qualification_id=protocol['qualification_id'],rows_per_group=config.get('rows_per_group',4))
        temperature=int(definition['temperature_f32_bits'],16)
        if config.get('temperature_f32_bits',temperature)!=temperature:
            raise ValueError('method temperature differs from frozen contrast')
    if protocol['runner']['mode']=='protected':
        from sec.token_plan import validate_token_plan
        plan=json.loads(Path(spec['state_manifest']).read_text())
        from sec.token_plan import validate_plan_shape
        validate_plan_shape(plan)
        source=plan['source_identity']
        if source.get('model_class_sha256')!=file_sha256(Path(source.get('model_class_source',''))):
            raise ValueError('protected model class source changed')
        if source.get('checkpoint_sha256')!=model['weight_sha256'] or source.get('tokenizer_sha256')!=model['files']['tokenizer.json']['sha256']:
            raise ValueError('protected token plan/model target mismatch')
        required={(r['document_id'],str(r['position'])) for r in protocol['analysis']['schedule'] if r['contrast_id']==contrast}
        from sec.model_adapter import ModelAdapter,BOS_POLICY
        if source['bos_policy']!=BOS_POLICY:raise ValueError('protected BOS policy mismatch')
        encoder=ModelAdapter.load_encoder(Path(spec['model_manifest']))
        validate_token_plan(plan,definition,required,encode=encoder,vocabulary_size=asset.V)
    return asset,admission


def prepare_contrast(protocol,contrast,out):
    """Load only admitted targets; reconstruct protected h from frozen token plans."""
    import numpy as np
    from sec.diagnose_bounds import development_states
    from sec.model_adapter import ModelAdapter
    from sec.oracles import CpuHeadOracle
    from sec.methods import prepare_method
    from sec.pilot_measurement import ConstantDispatch,development_guard
    from sec.benchmark_study import HostNative
    from sec.collect_states import clean_source_commit
    clean_source_commit()
    spec=protocol['runner']['contrasts'][contrast];definition=protocol['contrasts'][contrast]
    if protocol['runner']['mode']=='development_rehearsal':
        development_guard(spec['state_manifest'],sorted({r['document_id'] for r in protocol['analysis']['schedule'] if r['contrast_id']==contrast}))
    asset,admission=preflight_contrast(protocol,contrast)
    adapter=ModelAdapter.load(Path(spec['model_manifest']))
    if adapter.source_identity['checkpoint_sha256']!=asset.weight_sha256:raise ValueError('model/head target mismatch')
    target={'model_revision':asset.model_revision,'weight_sha256':asset.weight_sha256,'vocabulary_sha256':asset.vocabulary_sha256,'d':asset.d}
    rows=[r for r in protocol['analysis']['schedule'] if r['contrast_id']==contrast]
    documents=sorted({r['document_id'] for r in rows});required={(r['document_id'],str(r['position'])) for r in rows}
    def development(path,docs):
        collection=development_guard(path,docs)
        values,provenance=development_states(Path(path),target,{'documents':docs})
        return {canonical_sha256([ref['document_id'],str(ref['position'])]):{'h':h,'provenance':{**ref,'chunk_tokens':collection['models'][definition['model']]['documents'][ref['document_id']]['shard']['chunk_tokens'],
                    'producer_source_commit':provenance['producer_source_commit']}}
                for h,ref in zip(values,provenance['references'])}
    warm_manifest=json.loads(Path(spec['warmup_state_manifest']).read_text())
    warm_docs=warm_manifest['identity']['selected_document_ids']
    warm=development(spec['warmup_state_manifest'],warm_docs)
    # One fixed development state covers this prepared graph/shape; no protected
    # outcome enters trend calibration or any selection rule.
    warm={next(iter(warm)):next(iter(warm.values()))}
    if protocol['runner']['mode']=='development_rehearsal':
        states=development(spec['state_manifest'],documents)
    else:
        from sec.token_plan import validate_token_plan
        plan=json.loads(Path(spec['state_manifest']).read_text())
        planned=validate_token_plan(plan,definition,required,encode=adapter.encode,
            vocabulary_size=asset.V,source_identity=adapter.source_identity)
        import mlx.core as mx
        states={}
        # Every planned document/token/window has passed before the first body.
        for item in planned:
            ids=item['input_ids'];index=item['selected_index']
            h=adapter.final_hidden(mx.array([ids],dtype=mx.int32),adapter.new_cache());mx.eval(h);mx.synchronize()
            if h.dtype!=mx.bfloat16:raise ValueError('protected body hidden dtype mismatch')
            key=(item['document_id'],item['position']);state=canonical_sha256(list(key))
            states[state]={'h':np.array(h[0,index].astype(mx.float32)),
                'provenance':{**item['provenance'],'token_plan':file_binding(Path(spec['state_manifest']))}}
    states={k:v for k,v in states.items() if (v['provenance']['document_id'],str(v['provenance']['position'])) in required}
    if {(v['provenance']['document_id'],str(v['provenance']['position'])) for v in states.values()}!=required:raise ValueError('scheduled state coverage mismatch')
    for item in states.values():
        provenance=item['provenance'];dataset=provenance.get('dataset')
        if dataset is not None and {'human_eval':'humaneval'}.get(dataset,dataset)!=definition['dataset']:raise ValueError('scheduled dataset differs from state producer')
        if protocol['runner']['mode']=='development_rehearsal' and isinstance(definition['context_tokens'],int):
            actual=int(provenance['position'])%provenance['chunk_tokens']+1
            if actual!=definition['context_tokens']:raise ValueError('stored development state context differs from frozen contrast')
    oracle=CpuHeadOracle(asset,prepare_sketch=True);oracle.adapter=adapter
    methods=[]
    for name,config in spec['method_configs'].items():
        underlying=name.removeprefix('constant_dispatch/')
        temperature=int(definition['temperature_f32_bits'],16)
        if config.get('temperature_f32_bits',temperature)!=temperature:raise ValueError('method temperature differs from frozen contrast')
        cfg={**config,'temperature_f32_bits':temperature,'qualification_manifest':spec['admission_manifest'],'qualification_id':admission['qualification_id']}
        method=prepare_method(underlying,asset,cfg,oracle)
        if underlying=='native_dense':method=HostNative(method)
        if name.startswith('constant_dispatch/'):method=ConstantDispatch(method)
        if method.method_id!=name:raise ValueError('actual method differs from frozen method ID')
        methods.append(method)
    runtimes={id(m.runtime):m.runtime for m in methods if getattr(m,'runtime',None) is not None}
    def close():
        for runtime in runtimes.values():runtime.close()
        gc.collect()
        import mlx.core as mx
        mx.clear_cache()
    from sec.benchmark_study import resources
    runtime=next(iter(runtimes.values()),None)
    ledger=resources(asset,oracle,runtimes=tuple(runtimes.values()))
    return tuple(methods),states,warm,{'resources':ledger,'asset':file_binding(asset.manifest_path),'admission':file_binding(Path(spec['admission_manifest']))},close


def run_warmup(protocol,contrast,methods,states,out,restart):
    from sec.pilot_measurement import make_schedule,calibrate_warmup
    from sec.pilot_calibration import warmup_rule
    definition=protocol['contrasts'][contrast];rule=protocol['calibration']['warmup_rule']
    if rule!=warmup_rule(rule['planned_precision_us']):raise ValueError('frozen warmup rule differs from executable')
    options=dict(model=definition['model'],seed=protocol['runner']['rng_seed'],session='compilation-and-trend',
        used=protocol['runner']['used_inputs'],restart=restart,format_id=canonical_sha256(contrast_sec_config(protocol,contrast)),
        temperature_f32_bits=int(definition['temperature_f32_bits'],16))
    schedule=make_schedule(methods,states,repeats=1,tapes=1,regime='compilation_warmup',**options)
    compilation=run_balanced_blocks(methods,states,schedule,Path(out)/'compilation')
    if compilation['status']!='complete':return {'status':'interrupted','compilation':compilation}
    if protocol['runner'].get('warmup_policy')=='development_functional':
        if protocol['runner']['mode']!='development_rehearsal':raise ValueError('functional warmup is development-only')
        return {'status':'complete','compilation':compilation,'freeze_ready':False,'scope':'finite functional compilation coverage; no convergence or protected authorization'}
    trend=calibrate_warmup(methods,states,options,Path(out)/'trend',rule['planned_precision_us'])
    return {'status':trend['status'],'compilation':compilation,'trend':trend,'scope':'separate development-state cost; excluded from protected head latency'}


def _phase_rows(directory,protocol,contrast,expected):
    """Verify exact schedule, hidden provenance, raw hashes, target and coupling."""
    result=completed_phase(directory);manifest=read_verified_json(Path(directory)/'resume.json')
    spec=protocol['runner']['contrasts'][contrast];definition=protocol['contrasts'][contrast]
    verified_provenance={}
    if protocol['runner']['mode']=='protected':
        from sec.token_plan import validate_token_plan
        plan=json.loads(Path(spec['state_manifest']).read_text())
        required={(r['document_id'],str(r['position'])) for r in protocol['analysis']['schedule'] if r['contrast_id']==contrast}
        verified_provenance={(v['document_id'],v['position']):{**v['provenance'],'token_plan':file_binding(Path(spec['state_manifest']))}
            for v in validate_token_plan(plan,definition,required)}
    rows=result['statistical_input']['observations'];bykey={}
    for row in rows:
        raw=dict(row);digest=raw.pop('raw_record_sha256')
        if canonical_sha256(raw)!=digest:raise ValueError('raw confirmation observation hash mismatch')
        key=tuple(row[k] for k in KEYS)
        if key in bykey:raise ValueError('duplicate collected cell')
        reference=manifest['hidden_states'][row['state_id']];resolve_hidden(reference,directory)
        provenance=reference['producer_provenance']
        if (provenance['document_id'],str(provenance['position']))!=(row['document_id'],row['position']):raise ValueError('hidden provenance mismatch')
        split=provenance.get('source_split')
        if protocol['runner']['mode']=='development_rehearsal' and (split not in ('train','validation') or '/test/' in row['document_id']):raise ValueError('development provenance required')
        if protocol['runner']['mode']=='protected' and provenance!=verified_provenance.get((row['document_id'],str(row['position']))):
            raise ValueError('verified protected source/partition/token provenance required')
        native=definition['comparison_role']=='native_practical' and row['method_id']==definition['baseline_id']
        if (row['status'],row['guarantee'])!=(('native_finite','empirical_only') if native else ('certified','certified_real_head')):raise ValueError('method guarantee mismatch')
        if not native and row['result']['certificate_id']!=spec['certificate_id']:raise ValueError('certificate mismatch')
        if row['sample_id']!=sample_identity(protocol,row) or row['rng_seed']!=protocol['runner']['rng_seed']:raise ValueError('original sample/tape mapping changed')
        if row['temperature_f32_bits']!=int(definition['temperature_f32_bits'],16) or row['regime']!=definition['regime']:raise ValueError('workload definition mismatch')
        bykey[key]=row
    expected_keys=[tuple(row[k] for k in KEYS) for row in expected]
    if set(bykey)!=set(expected_keys):raise ValueError('collected schedule coverage mismatch')
    normalized=[];tokens={}
    for key in expected_keys:
        row=bykey[key];tokens.setdefault(key[:-1],set()).add(row['token_id'])
        normalized.append({**{k:row[k] for k in KEYS},'protocol_id':protocol['protocol_id'],
            'input_sha256':protocol['analysis']['input_sha256'],'workload_role':'complete_head','comparison_role':definition['comparison_role'],'status':'complete',
            'correct':True,'elapsed_us':row['elapsed_ns']/1000,'elapsed_lower_us':row['elapsed_ns']/1000,
            'partial_effort':False,'lineage_sha256':row['raw_record_sha256']})
    if definition['comparison_role']=='strict_same_tape' and any(len(t)!=1 for t in tokens.values()):raise ValueError('strict same-tape winner mismatch')
    return normalized,history_eligibility(directory,protocol)


def confirm(protocol:Path,out:Path,resume_manifest:Path|None=None)->JsonMap:
    protocol=Path(protocol).resolve();out=Path(out).resolve()
    return _collect(protocol,out,resume_manifest)



def collection_restart_command(protocol,out,resume_manifest=None,*,owner):
    """Resolved owned destination and selected envelope in every return path."""
    protocol=Path(protocol).resolve();out=Path(out).resolve()
    envelope=Path(resume_manifest).resolve() if resume_manifest is not None else out/'resume-manifest.json'
    return shlex.join([sys.executable,'-m','sec','confirm' if owner=='component' else 'confirm-decode',
        '--protocol',str(protocol),'--out',str(out),'--resume-manifest',str(envelope)])


def _collect(protocol,out,resume_manifest=None,*,backend=None):
    protocol=Path(protocol).resolve();out=Path(out).resolve()
    document=yaml.safe_load(protocol.read_text());_admit(document,protocol)
    owner='component' if backend is None else 'decode'
    prepare=prepare_contrast if backend is None else backend.prepare_contrast
    phase_rows=_phase_rows if backend is None else backend.phase_rows
    evaluate=evaluate_only if backend is None else backend.evaluate_only
    if backend is not None and document['runner']['mode']!='protected':backend.validate_decode(document)
    if document['runner']['owner']!=owner:raise ValueError('collector requires '+owner+' ownership')
    if out!=Path(document['runner']['collection_roots'][owner]).resolve():raise ValueError('output differs from declared collection root; explicit consumer lineage required')
    out.mkdir(parents=True,exist_ok=True);path=Path(resume_manifest).resolve() if resume_manifest else out/'resume-manifest.json'
    restart=collection_restart_command(protocol,out,path,owner=owner)
    identity={'protocol':file_binding(protocol),'out':str(out),'used_inputs':document['runner']['used_inputs'],
              'executable_hashes':executable_hashes(),'restart_command':restart}
    import subprocess
    current_commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    identity['producer_source_commit']=read_verified_json(path)['producer_source_commit'] if path.exists() else current_commit
    if path.exists():validate_resume(read_verified_json(path),identity)
    else:publish_json(path,identity)
    schedule=document['analysis']['schedule'];phases=[]
    for _,group in groupby(schedule,key=lambda r:(r['contrast_id'],r['session_id'])):
        rows=list(group);phases.append({'contrast':rows[0]['contrast_id'],'rows':rows})
    plan={'schedule_sha256':canonical_sha256(schedule),'phases':phases}
    if (out/'plan.json').exists():validate_resume(read_verified_json(out/'plan.json'),plan)
    else:publish_json(out/'plan.json',plan)
    report_path=out/'report.json';previous=read_verified_json(report_path) if report_path.exists() else None
    if previous and previous['status']=='invalid':return previous
    normalized=[];eligible=True;archived_previous=False
    report=previous or {'status':'running','analysis':None,'phases':{},'restart_command':restart,
        'authorizes_protected':False,'mode':document['runner']['mode'],'protocol':identity['protocol'],'producer_source_commit':identity['producer_source_commit']}
    for number,phase in enumerate(phases):
        contrast=phase['contrast'];directory=out/'phases'/str(number)
        phase_owner='component' if document['runner']['contrasts'][contrast]['collector']=='component_head' else 'decode'
        if phase_owner!=owner:continue
        if str(number) in report['phases'] and report['phases'][str(number)]['status']=='complete':
            verify_phase_records(report['phases'][str(number)])
            evaluation=report['phases'][str(number)]['evaluation_only']
            if file_binding(Path(evaluation['path']))!=evaluation:raise ValueError('evaluation-only record changed')
            verify_warmup(report['phases'][str(number)]['warmup'],directory/'warmup',document,contrast=contrast)
            rows,ok=phase_rows(directory,document,contrast,phase['rows']);normalized.extend(rows);eligible &= ok;continue
        if previous is not None and not archived_previous:
            snapshot=out/('report-'+canonical_sha256(previous)+'.json');publish_json(snapshot,previous);report['previous_report']=file_binding(snapshot)
            archived_previous=True
        started=monotonic_ns();close=lambda:None
        from sec.process_identity import observe_process
        process_identity=observe_process()
        invocation={'source_commit':current_commit,'producer_source_commit':identity['producer_source_commit'],'invocation_id':uuid4().hex,'started_monotonic_ns':started,'started_utc':datetime.now(timezone.utc).isoformat(),'process_id':os.getpid(),'process_identity':process_identity,'prior_record':report['phases'].get(str(number))}
        entry={'status':'preparing','phase':'preparing','directory':str(directory),'setup':None,
            'setup_missing_reason':'preparation has not returned; completed setup counters are unknown',
            'resource_counters':None,'resource_counters_missing_reason':'preparation has not returned',
            'warmup':None,'result':None,'invocation':invocation,'preparation_complete':False,
            'preparation_effort_scope':'phase wall including durable setup markers; not a sampler latency'}
        report['phases'][str(number)]=entry;report['status']='running'
        report.pop('failure',None);report.pop('failure_record',None)
        try:
            if document['runner']['mode']=='protected':
                from sec.replication import invocation_process_key
                try:invocation_process_key(invocation)
                except ValueError as error:
                    admission={'status':'awaiting_session','reason':str(error)}
                    publish_waiting_phase(directory,entry,report_path,report,admission);break
            if backend is not None and document['phase']=='replication':
                from sec.replication import admit_session,invocation_process_key
                admission=admit_session(document)
                if admission['status']=='ready':
                    from sec.process_identity import process_key
                    if process_key(admission['observed']['process_identity'],at=admission['observed']['observed_utc'])!=invocation_process_key(invocation):
                        admission={'status':'awaiting_session','reason':'observed OS process identity differs from invocation'}
                if admission['status']=='ready':
                    current_session=phase['rows'][0]['session_id']
                    for old_number,old_entry in report['phases'].items():
                        if old_entry['status']=='complete' and phases[int(old_number)]['rows'][0]['session_id']!=current_session and invocation_process_key(old_entry['invocation'])==invocation_process_key(invocation):
                            admission={'status':'awaiting_session','reason':'each independent replication session requires a fresh process'}
                            break
                if admission['status'] not in ('ready','development_only'):
                    publish_waiting_phase(directory,entry,report_path,report,admission);break
                entry['session_admission']=admission
            publish_phase(directory,'preparing',entry,report_path,report)
            methods,states,warm_states,metadata,close=prepare(document,contrast,directory)
            entry.update(phase='warmup',status='running',setup=metadata,preparation_elapsed_ns=monotonic_ns()-started,
                resource_counters=metadata.get('resources'),preparation_complete=True)
            entry.pop('setup_missing_reason')
            if entry['resource_counters'] is not None:entry.pop('resource_counters_missing_reason')
            else:entry['resource_counters_missing_reason']='preparer returned no resource ledger; counters remain unknown'
            publish_phase(directory,'setup',entry,report_path,report)
            warm=run_warmup(document,contrast,methods,warm_states,directory/'warmup',restart)
            entry['warmup']=warm;invocation['elapsed_ns']=monotonic_ns()-started
            if warm['status']!='complete':
                entry['status']='interrupted';report['status']='interrupted'
                publish_phase(directory,'warmup',entry,report_path,report);break
            entry['phase']='measured'
            publish_phase(directory,'warmup',entry,report_path,report)
            indices={m.method_id:i for i,m in enumerate(methods)};blocks=[]
            for _,group in groupby(phase['rows'],key=lambda r:tuple(r[k] for k in KEYS[:-1])):
                blocks.append([{**r,'method_index':indices[r['method_id']],
                    'state_id':canonical_sha256([r['document_id'],r['position']]),'sample_id':sample_identity(document,r),
                    'rng_seed':document['runner']['rng_seed'],'regime':document['contrasts'][contrast]['regime']} for r in group])
            runtime_schedule={'blocks':blocks,'used_inputs':identity['used_inputs'],
                'temperature_f32_bits':int(document['contrasts'][contrast]['temperature_f32_bits'],16),'restart_command':restart}
            result=run_balanced_blocks(methods,states,runtime_schedule,directory)
            invocation['elapsed_ns']=monotonic_ns()-started
            entry.update(status=result['status'],result=result)
            if result['status']!='complete':
                report['status']='interrupted';publish_phase(directory,'collection',entry,report_path,report);break
            entry['evaluation_only']=evaluate(document,contrast,methods,states,directory)
            rows,ok=phase_rows(directory,document,contrast,phase['rows']);normalized.extend(rows);eligible &= ok
            entry['phase']='complete';invocation['elapsed_ns']=monotonic_ns()-started
            invocation['ended_utc']=datetime.now(timezone.utc).isoformat()
            publish_phase(directory,'complete',entry,report_path,report)
        except BaseException as error:
            failure_elapsed_ns=monotonic_ns()-started
            failure=record_failure(error,{'phase':number,'invocation':invocation,'elapsed_ns':monotonic_ns()-started},out)
            from sec.failures import describe_failure
            report.update(status='interrupted' if isinstance(error,(KeyboardInterrupt,MemoryError,OSError)) else 'invalid',
                failure=describe_failure(error),failure_record=str(failure),analysis=None)
            invocation['elapsed_ns']=monotonic_ns()-started
            invocation['ended_utc']=datetime.now(timezone.utc).isoformat()
            entry.update(status=report['status'],failure=report['failure'],failure_record=str(failure))
            if entry['phase']=='preparing':
                entry['preparation_elapsed_ns']=failure_elapsed_ns
                entry['setup_missing_reason']='preparation failed before a completed setup snapshot; counters remain unknown'
            from sec.failures import secondary_write
            if not secondary_write(error,lambda:publish_phase(directory,'failure',entry,report_path,report)):raise error
            break
        finally:
            close();methods=None;states=None;warm_states=None;close=None
            gc.collect()
    else:
        report['effort_eligible']=eligible
        publish_json(out/'normalized.json',{'observations':normalized})
        owned=[r for r in schedule if document['runner']['contrasts'][r['contrast_id']]['collector']==('component_head' if owner=='component' else 'integrated_decode')]
        collection={'format':'sec-confirmation-collection-v1' if owner=='component' else 'sec-decode-collection-v1','owner':owner,'study_id':document['runner']['study_id'],
            'protocol':file_binding(protocol),'owned_schedule_sha256':canonical_sha256(owned),
            'executable_hashes':identity['executable_hashes'],'used_inputs':identity['used_inputs'],'producer_source_commit':identity['producer_source_commit'],
            'phase_reports':{k:entry for k,entry in report['phases'].items() if entry['status']=='complete'},
            'normalized':file_binding(out/'normalized.json'),'effort_eligible':eligible}
        if backend is not None:
            collection['lineage']=document['runner'].get('decode_lineage','primary')
            collection['resume_manifest']=file_binding(path)
        publish_json(out/'collection.json',collection)
        if owner=='decode':
            report.update(status='awaiting_finalization',collection_status='integrated_collection_complete',analysis=None)
            report['integrated']=backend.summarize_collection(collection,document)
            if document['phase']=='replication':
                from sec.replication import analyze
                report['replication_analysis']=analyze(tuple(normalized),document) if eligible else {'status':'unresolved_effort'}
        elif len(normalized)!=len(schedule):
            report['status']='awaiting_integrated';report['collection_status']='component_collection_complete'
            external=Path(document['runner']['collection_roots']['decode'])/'collection.json'
            if external.exists():
                try:
                    from sec.decode import normalize_collection as normalize_integrated
                    external_rows=normalize_integrated(external,document)
                    normalized.extend(external_rows)
                    if len(normalized)!=len(schedule):raise ValueError('integrated collection leaves missing scheduled cells')
                    if eligible:
                        report['analysis']=analyze_paired(tuple(normalized),document['analysis']);report['status']=report['analysis']['status']
                        report['integrated_collection']=file_binding(external)
                except BaseException as error:
                    from sec.failures import describe_failure
                    record_failure(error,{'scope':'full-family external collection validation; no inference'},out)
                    report.update(status='invalid',analysis=None,failure=describe_failure(error))
        elif not eligible:report['status']='unresolved_effort'
        else:
            report['analysis']=analyze_paired(tuple(normalized),document['analysis']);report['status']=report['analysis']['status']
            publish_json(out/'normalized.json',{'observations':normalized})
    if executable_hashes()!=identity['executable_hashes']:raise ValueError('executable bytes changed during confirmation')
    verify_used_inputs(identity)
    if previous and previous['status']=='complete' and report==previous:return previous
    publish_json(report_path,report)
    print(json.dumps({'status':report['status'],'restart_command':restart}),flush=True)
    return report


def history_eligibility(directory,protocol):
    """Retain old effort; only a frozen genuine external-event policy admits replay."""
    data=statistical_input(directory)
    if data['complete_latency_mean_eligible']:return True
    failures=[read_verified_json(p) for p in (Path(directory)/'failures').glob('*.json')]
    mapping={'external_interrupt':'operator_interrupt','controlled_interrupt':'operator_interrupt'}
    allowed=set(protocol['exclusions']['external_failures'])
    if not failures or any(mapping.get(f['reason']) not in allowed for f in failures):return False
    progress=read_verified_json(Path(directory)/'progress.json')
    if progress['pending'] is not None:return False
    continued={c['prior_attempt'] for c in progress['continuations'] if c['status'] in ('certified','native_finite')}
    if any(row['attempt_id'] not in continued for row in data['unfinished_work']):return False
    return True


def normalize_collection(collection_path,protocol):
    """Verified component producer for Task14/final full-family join.

    Task14 provides the corresponding integrated normalizer. Both must verify
    their own raw child journals and the sealed producer protocol before union.
    Replication has no owned cells here and cannot enter the primary union.
    """
    collection_path=Path(collection_path);collection=read_verified_json(collection_path)
    if collection['format']!='sec-confirmation-collection-v1' or collection['owner']!='component':raise ValueError('not a component collection')
    producer_path=Path(collection['protocol']['path'])
    if file_binding(producer_path)!=collection['protocol']:raise ValueError('producer protocol changed')
    producer=yaml.safe_load(producer_path.read_text());_admit(producer,producer_path)
    if producer['analysis']!=protocol['analysis'] or producer['runner']['study_id']!=protocol['runner']['study_id']:raise ValueError('different study/analysis cannot join')
    for name in ('contrasts','rng_seed','collection_roots'):
        if producer['runner'][name]!=protocol['runner'][name]:raise ValueError('producer collection definition changed')
    if producer['runner']['owner']!='component' or collection['study_id']!=producer['runner']['study_id']:raise ValueError('producer collection owner mismatch')
    if collection['executable_hashes']!=executable_hashes():raise ValueError('collection executable identity changed')
    if collection['used_inputs']!=producer['runner']['used_inputs']:raise ValueError('collection actual used-input identity changed')
    verify_used_inputs(collection)
    owned=[r for r in producer['analysis']['schedule'] if producer['runner']['contrasts'][r['contrast_id']]['collector']=='component_head']
    if collection['owned_schedule_sha256']!=canonical_sha256(owned):raise ValueError('owned schedule changed')
    phases=[list(g) for _,g in groupby(producer['analysis']['schedule'],key=lambda r:(r['contrast_id'],r['session_id']))]
    expected={str(n) for n,rows in enumerate(phases) if producer['runner']['contrasts'][rows[0]['contrast_id']]['collector']=='component_head'}
    if set(collection['phase_reports'])!=expected:raise ValueError('component phase coverage mismatch')
    normalized=[];eligible=True
    for number in sorted(expected,key=int):
        rows=phases[int(number)];entry=collection['phase_reports'][number]
        verify_phase_records(entry)
        if file_binding(Path(entry['evaluation_only']['path']))!=entry['evaluation_only']:raise ValueError('evaluation-only record changed')
        verify_warmup(entry['warmup'],Path(entry['directory'])/'warmup',producer,contrast=rows[0]['contrast_id'])
        actual,ok=_phase_rows(Path(entry['directory']),producer,rows[0]['contrast_id'],rows)
        normalized.extend(actual);eligible &= ok
    if not eligible or collection['effort_eligible'] is not True:raise ValueError('unresolved effort cannot join a completed mean')
    if file_binding(Path(collection['normalized']['path']))!=collection['normalized']:raise ValueError('normalized component bytes changed')
    if read_verified_json(collection['normalized']['path'])!={'observations':normalized}:raise ValueError('normalized component differs from raw journals')
    return tuple(normalized)


def verify_warmup(record,directory,protocol,*,contrast=None):
    """Reconcile compilation/trend children without measuring another call."""
    if record['status']!='complete':raise ValueError('warmup is unfinished')
    if record.get('fixture_only') and protocol['runner']['mode']=='development_rehearsal':return
    directory=Path(directory)
    expected=int(protocol['contrasts'][contrast]['temperature_f32_bits'],16) if contrast is not None else 0x3f800000
    compilation_manifest=read_verified_json(directory/'compilation'/'resume.json')
    if compilation_manifest['temperature_f32_bits']!=expected:
        raise ValueError('warmup temperature differs from frozen contrast')
    def verify_format(manifest):
        if (contrast is not None and manifest['method_order']['stratum']['format_id']
            !=canonical_sha256(contrast_sec_config(protocol,contrast))):
            raise ValueError('warmup format differs from frozen contrast')
    verify_format(compilation_manifest)
    if completed_phase(directory/'compilation')!=record['compilation']:raise ValueError('warmup compilation child changed')
    if protocol['runner'].get('warmup_policy')=='development_functional':
        if protocol['runner']['mode']!='development_rehearsal' or record.get('freeze_ready') is not False:raise ValueError('functional warmup cannot freeze')
        return
    trend=read_verified_json(directory/'trend'/'calibration.json')
    if trend!=record['trend'] or trend['status']!='complete' or trend['rule']!=protocol['calibration']['warmup_rule']:raise ValueError('frozen warmup trend evidence changed')
    for look in trend['looks']:
        for window in look['windows']:
            from sec.pilot_measurement import normalize_warmup_window
            verify_format(read_verified_json(Path(window['directory'])/'resume.json'))
            completed_phase(Path(window['directory']))
            normalize_warmup_window(Path(window['directory']),temperature_f32_bits=expected)


def evaluate_only(protocol,contrast,methods,states,directory):
    """Prespecified true-row queries after timing; never returned to preparation."""
    selected=protocol['runner']['contrasts'][contrast].get('evaluation_rows',[])
    path=Path(directory)/'evaluation-only.json'
    record={'scope':'post_timing_evaluation_only','selection_or_tuning_access':False,'rows':selected,'states':{}}
    if selected:
        method=next(m for m in methods if getattr(m,'runtime',None) is not None)
        runtime=method.runtime
        if any(type(i) is not int or not 0<=i<runtime.asset.V for i in selected):raise ValueError('evaluation row outside original vocabulary')
        for state,item in states.items():
            values=runtime.cpu_oracle.exact_dyadic_rows(item['h'],tuple(selected),runtime.asset)
            record['states'][state]={str(i):{'numerator':value.numerator,'denominator':value.denominator} for i,value in values.items()}
    publish_json(path,record);return file_binding(path)


def publish_waiting_phase(directory,entry,report_path,report,admission):
    """Retain a verifiable pre-body invocation when session admission waits."""
    entry.update(status=admission['status'],phase='waiting',session_admission=admission,
        setup_missing_reason='session admission is waiting; this invocation performed no target preparation',
        resource_counters_missing_reason='no target preparation in this waiting invocation')
    entry['invocation']['ended_utc']=datetime.now(timezone.utc).isoformat()
    report.update(status=admission['status'],session_admission=admission,analysis=None)
    publish_phase(directory,'waiting',entry,report_path,report)


def publish_phase(directory,stage,entry,report_path,report):
    """Durable invocation stage first, parent report last; no measured work."""
    path=Path(directory)/'invocations'/entry['invocation']['invocation_id']/(stage+'.json')
    if path.exists():validate_resume(read_verified_json(path),entry)
    else:publish_json(path,entry)
    entry.setdefault('stage_records',{})[stage]=file_binding(path)
    publish_json(report_path,report)


def verify_phase_records(entry):
    """Keep setup/ambient history linked, including superseded invocations."""
    required=({'preparing','setup','warmup','complete'} if entry['status']=='complete' else
        {'waiting'} if entry['status'] in ('awaiting_parent','awaiting_session') else {'preparing'})
    if not required<=set(entry.get('stage_records',{})):raise ValueError('phase durable stage coverage changed')
    verify_used_inputs({'used_inputs':entry['stage_records']})
    if entry['status']=='complete':
        complete=read_verified_json(entry['stage_records']['complete']['path'])
        if complete['invocation']!=entry['invocation']:raise ValueError('completed durable invocation metadata changed')
    prior=entry['invocation'].get('prior_record')
    if prior is not None:verify_phase_records(prior)
