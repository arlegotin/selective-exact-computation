"""Finite current-source formal review fix1 development verification.

One original Qwen body-interleaved strict pair, functional warmup and separate
correctness replay. The full two-model/domain/native/nonunit actual recovery
fixture remains explicitly attributed to immutable source1d0e54c and its lineage.
No unfinished draw is induced here. Any needed resume archives actual mutable
controls before continuing the original portable cursor.
"""
import copy
import hashlib
import json
from pathlib import Path
import sys
import yaml
ROOT=Path.cwd();sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from sec.artifacts import canonical_sha256,publish_json,read_verified_json,publish_atomic
from sec.resume import file_binding
from sec.operation_recovery import transitive_inputs
from sec.decode import decode_compare,normalize_collection
BASE=ROOT/'artifacts/measurement/task14A-review-fix1';OUT=BASE/'rehearsal';PROTOCOL=BASE/'development-protocol.yaml'
mode=sys.argv[1]
if mode not in ('initialize','run','resume','reconcile'):raise ValueError('explicit development fixture mode required')


def initialize():
    from test_preregister import concrete_protocol
    from sec.collect_states import clean_source_commit
    from sec.benchmark_study import ensure_admission,used_inputs
    from sec.model_adapter import ModelAdapter,BOS_POLICY
    from sec.token_plan import load_development_documents,validate_token_plan
    from sec.method_order import ordered_protocol_schedule
    source=clean_source_commit()
    admission=ensure_admission(OUT);qualification=json.loads(admission.read_text())
    # Import original builtin class code before installed-content inventory.
    # This loads no model weights and evaluates no body.
    import importlib
    for name in ('llama','qwen3'):importlib.import_module('mlx_lm.models.'+name)
    docs=load_development_documents(Path('assets/manifests'),Path('assets/manifests/partitions.json'),
        {'wikitext/validation/0','HumanEval/21','gsm8k/train/4360'})
    fixture=BASE/'draft-fixture';fixture.mkdir(exist_ok=True)
    p=concrete_protocol.__wrapped__(fixture)
    p['protocol_id']=p['analysis']['protocol_id']='task14A-finite-development'
    p['qualification_id']=qualification['qualification_id']
    p['selected_baseline_id']=p['analysis']['baseline_id']='dense_certified'
    p['analysis']['sec_id']='selective_gumbel';p['analysis']['bootstrap_resamples']=99
    p['analysis']['session_ids']=['s1'];p['session_weights']={'s1':1.};p['counts']['sessions']=1
    p['calibration']['session_order']=['s1'];p['counts'].update(documents=1,positions_per_document={'wikitext/validation/0':1},tapes_per_position=1,timing_repeats=1)
    p['analysis']['descriptive_ids']=['native'];p['secondary_roles']['native']='descriptive'
    p['contrasts']['native']=copy.deepcopy(p['contrasts']['primary'])
    p['contrasts']['native'].update(inference_role='descriptive',baseline_id='D0',comparison_role='native_practical')
    owned={'body':('qwen','wikitext/validation/0','body_interleaved',1),
        'smol':('smol','wikitext/validation/0','natural_eos',2),
        'temperature':('qwen','wikitext/validation/0','fixed_work_replay',2),
        'code':('qwen','HumanEval/21','fixed_work_replay',2),
        'math':('qwen','gsm8k/train/4360','natural_eos',2),
        'native':('qwen','wikitext/validation/0','natural_eos',2)}
    # Preflight/process/restart verification. The unchanged1d0 full two-model
    # numerical/recovery fixture is preserved in its original source/lineage.
    owned={'body':owned['body']}
    plans={};model_manifests={m:json.loads(Path(f'assets/manifests/{m}.json').read_text()) for m in ('qwen','smol')}
    for model,docid,_,_ in owned.values():
        if (model,docid) in plans:continue
        manifest=model_manifests[model];doc=docs[docid]
        encoder=ModelAdapter.load_encoder(Path(f'assets/manifests/{model}.json'));tokens=list(encoder(doc['text']))
        module=ROOT/f'.venv/lib/python3.12/site-packages/mlx_lm/models/{"llama" if model=="smol" else "qwen3"}.py'
        identity={'model_class_source':str(module),'model_class_sha256':file_binding(module)['sha256'],
            'checkpoint_sha256':manifest['weight_sha256'],'tokenizer_sha256':manifest['files']['tokenizer.json']['sha256'],
            'head':'model.model.embed_tokens.as_linear','tied_identity':True,'body_dtype':'bfloat16','hidden_dtype':'bfloat16','kv_dtype':'bfloat16','bos_policy':BOS_POLICY}
        plan={'format':'sec-frozen-token-states-v2','split':'development','source_identity':identity,
            'partition_manifest':file_binding(Path('assets/manifests/partitions.json')),'source_inventory':file_binding(Path('configs/pinned_sources.json')),
            'source_manifest_root':'assets/manifests','source_manifests':{d:file_binding(Path(f'assets/manifests/{d}.json')) for d in ('wikitext','human_eval','gsm8k')},
            'window_policy':'fresh_prefix_ending_at_position',
            'documents':[{'document_id':docid,'dataset':doc['dataset'],'source_split':doc['source_split'],
                'text_sha256':hashlib.sha256(doc['text'].encode()).hexdigest(),'token_count':len(tokens),
                'token_ids_sha256':hashlib.sha256(__import__('numpy').asarray(tokens,dtype='<i4').tobytes()).hexdigest()}],
            'states':[{'document_id':docid,'position':'15','window_start':0,'input_ids':tokens[:16],'selected_index':15}]}
        validate_token_plan(plan,{'dataset':{'human_eval':'humaneval'}.get(doc['dataset'],doc['dataset']),'context_tokens':16},
            {(docid,'15')},encode=encoder,vocabulary_size=manifest['V'],partition='development')
        path=BASE/'plans'/f'{model}-{docid.replace("/","-")}.json';path.parent.mkdir(exist_ok=True);path.write_text(json.dumps(plan,sort_keys=True))
        plans[(model,docid)]=path
    original=Path('artifacts/states/development-cache1g-v1/collection.json');view=json.loads(original.read_text())
    view['consumer_view']={'source_collection':file_binding(original),'producer_identity':copy.deepcopy(view['identity']),'scope':'development metadata view only; original payload/producers unchanged'}
    view['identity']['selected_document_ids']=['wikitext/validation/0']
    for model in view['models'].values():model['documents']={d:v for d,v in model['documents'].items() if d=='wikitext/validation/0'}
    head_states=BASE/'development-head-state-view.json';head_states.write_text(json.dumps(view,sort_keys=True))
    settings={'state_manifest':str(head_states),'table_manifest':'assets/gumbel_tables/dyadic-v1/manifest.json','uniform_table_manifest':'assets/gumbel_tables/uniform-prefix-v1/manifest.json'}
    used=used_inputs(settings);used.update(transitive_inputs([Path(settings['table_manifest']),Path(settings['uniform_table_manifest'])]))
    definitions={};schedule=[]
    for contrast,definition in p['contrasts'].items():
        baseline='D0' if contrast=='native' else 'dense_certified'
        definition.update(baseline_id=baseline,sec_id='selective_gumbel')
        if contrast in owned:
            model,docid,kind,length=owned[contrast];plan=plans[(model,docid)]
            role='complete_body_step' if kind=='body_interleaved' else 'complete_request'
            definition.update(model=model,context_tokens=16,measurement_role=role,endpoint=role+':'+kind)
        else:model=definition['model'];docid='wikitext/validation/0';plan=head_states;definition.update(measurement_role='complete_head',endpoint='complete head')
        sketch=Path(f'artifacts/sketches/task7-v1/{model}-q6-g64/manifest.json');sketch_record=json.loads(sketch.read_text())
        spec={'collector':'integrated_decode' if contrast in owned else 'component_head',
            'state_manifest':str(plan),'warmup_state_manifest':str(plan),'model_manifest':f'assets/manifests/{model}.json',
            'sketch_manifest':str(sketch),'admission_manifest':str(admission),'certificate_id':sketch_record['certificate_id'],
            'method_configs':{method:{'rows_per_group':4,'table_manifest':settings['table_manifest']} for method in (baseline,'selective_gumbel')}}
        if contrast in owned:spec['decode_workload']={'kind':kind,'max_new_tokens':length,'context_limit':64,'prefill_chunk_lengths':[8,8],
            'eos_token_ids':[0 if model=='smol' else 151643],'cache_policy':'fresh_full_kv','instrumentation':'separate_correctness_pass'}
        definitions[contrast]=spec
        for method in (baseline,'selective_gumbel'):schedule.append(dict(contrast_id=contrast,document_id=docid,position='15',session_id='s1',tape_id='functional-tape0',repeat=0,method_id=method))
        used.update(transitive_inputs([Path(spec[k]) for k in ('state_manifest','warmup_state_manifest','model_manifest','sketch_manifest','admission_manifest')]))
    p['analysis']['contrast_methods']={c:{k:d[k] for k in ('baseline_id','sec_id','comparison_role')} for c,d in p['contrasts'].items()}
    p['analysis']['measurement_roles']={c:d['measurement_role'] for c,d in p['contrasts'].items()}
    p['analysis']['schedule']=ordered_protocol_schedule(schedule,p['analysis']['contrast_methods'],p['calibration']['method_order']);p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    scenario=p['analysis']['tail_scenarios'][0];scenario.update(state_ids=[canonical_sha256(['wikitext/validation/0','15'])],state_weights=[1.],probability_upper=[.1],additional_sec_cost_us=[10.]);p['tail']['sensitivity_costs_us']=[10.]
    p['exclusions']['external_failures']=['operator_interrupt']
    used['development_driver']=file_binding(Path(__file__));used['fixture_source']=file_binding(ROOT/'tests/test_preregister.py');used['analysis_contract']=file_binding(Path('protocol/analysis.md'))
    p['runner']={'mode':'development_rehearsal','owner':'decode','study_id':'task14A-finite-development','rng_seed':73019,'warmup_policy':'development_functional',
        'contrasts':definitions,'used_inputs':used,'collection_roots':{'component':str(BASE/'not-collected-component'),'decode':str(OUT)}}
    PROTOCOL.write_text(yaml.safe_dump(p,sort_keys=True))
    publish_json(BASE/'rehearsal-design.json',{'source_commit':source,'driver':file_binding(Path(__file__)),'protocol':file_binding(PROTOCOL),'admission':file_binding(admission),
        'scope':'current-source formal review fix1 verification: one Qwen BF16 development body-interleaved strict pair, actual functional warmup and separate h/KV/tape replay; full unchanged1d0 numerical/recovery evidence retains its original attribution',
        'warmup':'actual configured compilation functional only; physical convergence deferred12B',
        'freeze_ready':False,'authorizes_protected':False,'task14_complete':False})
    print(json.dumps({'status':'initialized','source':source,'admission':str(admission),'protocol':str(PROTOCOL)}),flush=True)


def archive_controls():
    """Actual bytes before reentry; no reconstruction of overwritten pointers."""
    records={}
    for path in [OUT/'report.json',*sorted((OUT/'phases').glob('*/progress.json'))]:
        if not path.exists():continue
        payload=path.read_bytes();digest=hashlib.sha256(payload).hexdigest()
        archive=BASE/'control-snapshots'/(digest+'.json')
        publish_atomic(archive,payload,digest)
        records[str(path)]={'observed_sha256':digest,'immutable_archive':file_binding(archive)}
    publish_json(BASE/(mode+'-prior-control-snapshots.json'),{'scope':'byte-exact observed controls before resume/reconciliation; no historical reconstruction','records':records})


if mode=='initialize':initialize();sys.exit(0)
if mode in ('resume','reconcile'):archive_controls()
import sec.decode as runner
import sec.benchmark as benchmark
if mode=='reconcile':
    runner.prepare_contrast=lambda *a:(_ for _ in ()).throw(AssertionError('completed reconcile prepared a model/head'))
result=decode_compare(PROTOCOL,OUT,OUT/'resume-manifest.json')
publish_json(BASE/(mode+'-result.json'),result)
if mode in ('resume','reconcile'):
    p=yaml.safe_load(PROTOCOL.read_text());rows=normalize_collection(OUT/'collection.json',p)
    assert len(rows)==2 and result['analysis'] is None and result['effort_eligible'] is True
    assert result['status']=='awaiting_finalization'
    publish_json(BASE/(mode+'-normalized-proof.json'),{'rows':len(rows),'roles':sorted({r['workload_role'] for r in rows}),
        'collection':file_binding(OUT/'collection.json'),'analysis':None,'component_collection_absent':True,'freeze_ready':False})
print(json.dumps({'status':result['status'],'collection_status':result.get('collection_status'),'analysis':result['analysis']}),flush=True)
sys.exit(130 if result['status']=='interrupted' else 0)
