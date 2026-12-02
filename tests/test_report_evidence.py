"""Typed delivery evidence must be applicable and substantively complete."""
import copy
from pathlib import Path
import pytest
from sec.artifacts import publish_json,read_verified_json,canonical_sha256
from sec.resume import file_binding


def test_r07_rejects_unrelated_bound_bytes(tmp_path):
    from sec.report_evidence import verify_requirement
    path=tmp_path/'unrelated.txt';path.write_text('all fine')
    with pytest.raises(ValueError):verify_requirement('R07',[{'kind':'source_audit','evidence':file_binding(path)}],{},None,None)


def test_source_audit_requires_all_38_actual_members(tmp_path):
    from sec.report_evidence import source_audit
    from sec.audit_sources import audit_sources
    audit=tmp_path/'audit.json';audit_sources(Path.cwd(),audit)
    original=__import__('json').loads(audit.read_text())
    assert source_audit(file_binding(audit))['verified_entry_count']==38
    changed=copy.deepcopy(original);changed['entries'].pop();changed['verified_entry_count']=37
    path=tmp_path/'incomplete.json';publish_json(path,changed)
    with pytest.raises(ValueError,match='38|coverage'):source_audit(file_binding(path))


def test_review_receipt_uses_assessment_verdict_and_exact_subject(tmp_path):
    from sec.report_evidence import verify_review,review_subject,REVIEW_TOPICS
    subject=review_subject({'protocol':{'path':'fixture','sha256':'a'*64}}, {'sec/report.py':'b'*64})
    evidence=tmp_path/'inspection.md';evidence.write_text('Explicit synthetic source inspection; not an actual project approval.')
    purpose='scientific_claim_scope'
    assessment={'format':'sec-review-assessment-v1','reviewer':'independent-fixture','author':'producer-fixture','purpose':purpose,
       'subject':subject,'verdict':'approved','checks':{topic:{'outcome':'passed','evidence':[file_binding(evidence)],'reason':'synthetic boundary assessment'} for topic in REVIEW_TOPICS[purpose]},'open_findings':[]}
    path=tmp_path/'assessment.json';publish_json(path,assessment)
    receipt=tmp_path/'receipt.json';publish_json(receipt,{'format':'sec-review-receipt-v1','issuer':'controller','purpose':purpose,'subject':subject,'assessment':file_binding(path),'verdict':'approved'})
    assert verify_review(file_binding(receipt),purpose,subject)['verdict']=='approved'
    assessment['verdict']='needs_fixes';publish_json(path,assessment)
    r=read_verified_json(receipt);r['assessment']=file_binding(path);publish_json(receipt,r)
    with pytest.raises(ValueError,match='verdict|approved'):verify_review(file_binding(receipt),purpose,subject)
    assessment['verdict']='approved';assessment['subject']['study_sha256']='0'*64;publish_json(path,assessment)
    r['assessment']=file_binding(path);publish_json(receipt,r)
    with pytest.raises(ValueError,match='subject|study'):verify_review(file_binding(receipt),purpose,subject)


def populate_typed_negative(tmp_path,monkeypatch,study,analysis_result,rows):
    """Typed positive fixture. Physical model/phase/seal/admission seams synthetic;
    kind/coverage/configuration/review/applicability and locked inference are real.
    """
    from sec.report_evidence import REQUIRED_KINDS,REVIEW_TOPICS,review_subject,MODEL_REVISIONS
    from sec.confirm import executable_hashes
    import subprocess,json,zipfile
    from sec.report import read_index
    def save(name,value):
        path=tmp_path/(name+'.json');publish_json(path,value);return file_binding(path)
    source='sec/analysis.py';digest=file_binding(Path(source))['sha256']
    commit=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    proof=save('synthetic-physical-boundaries',{'scope':'explicit test-only physical boundary; not a real study'})
    def legacy(kind,value,coverage=None,roles=None):
        artifact=save(kind+'-actual-shaped-artifact',value)
        roles={'report':artifact,**(roles or {})}
        inventory=save(kind+'-quantitative',{'format':'sec-historical-quantitative-inventory-v1','artifact':artifact,'roles':roles,'count':len(roles),
             'files':{v['path']:{'sha256':v['sha256']} for v in roles.values()}})
        receipt=save(kind+'-historical-receipt',{'format':'sec-historical-review-receipt-v1','issuer':'controller','verdict':'accepted_historical',
            'artifact':artifact,'artifact_kind':kind,'authorizes_current_or_protected':False,'coverage':__import__('sec.report_evidence',fromlist=['legacy_coverage']).legacy_coverage(kind,value),
            'review_scope':'synthetic legacy acceptance test, no actual project approval','review_chain':[proof],'byte_audits':[proof],
            'observed_ledger_snapshot':proof,'quantitative_inventory':inventory,'producer_sources':{'fixture':{'source_commit':commit,'source_hashes':{source:digest,'sec/diagnose_bounds.py':file_binding(Path('sec/diagnose_bounds.py'))['sha256']}}}})
        return save(kind+'-wrapper',{'format':'sec-legacy-evidence-v1','kind':kind,'artifact':artifact,'receipt':receipt})
    phases={}
    def phase(name,method,config,model='qwen'):
        methods=[method] if isinstance(method,str) else method
        root=tmp_path/name;root.mkdir()
        raw={'observations':[{'method_id':m,'elapsed_ns':1000 if config.get('rows_per_group',4) in (4,8) and config.get('compiled',True) else 2000,'model_id':model,'document_id':'doc','session_id':'session','position':'0','tape_index':0,'repeat':0,'sample_id':17,'rng_seed':9,'state_id':'s','regime':'varied','guarantee':'certified_real_head','result':{'telemetry':{'original_row_reads':2}}} for m in methods],
             'unfinished_work':[],'partial_attempts':[],'complete_latency_mean_eligible':True}
        manifest={'blocks':[[{'method_id':m,'sample_id':17,'rng_seed':9,'state_id':'s'} for m in methods]],'temperature_f32_bits':0x3f800000,'hidden_states':{'s':{'sha256':'a'*64}},'used_inputs':{('source:' if n.startswith('sec/') else 'schema:')+n:{'sha256':h} for n,h in executable_hashes().items() if n.startswith(('sec/','schemas/'))},'method_bindings':[({'method_id':m,'config':{},'compiled':config.get('compiled',True),'logits_dtype':config.get('logits_dtype','bfloat16')} if m=='native_dense' else {'method_id':m,'config':config}) for m in methods]}
        publish_json(root/'resume.json',manifest)
        result={'status':'complete','resume_manifest':str(root/'resume.json'),'statistical_input':raw}
        publish_json(root/'result.json',result);binding=file_binding(root/'result.json');phases[str(root/'result.json')]=(result,raw,manifest)
        return binding,result
    from sec.report_synthesis import historical_phase as actual_phase
    def read_phase(binding):
        from sec.report import verified_evidence
        verified_evidence(binding)
        return phases[str(Path(binding['path']))] if str(Path(binding['path'])) in phases else actual_phase(binding)
    monkeypatch.setattr('sec.report_synthesis.historical_phase',read_phase)
    from sec.resume import resolve_hidden as actual_hidden
    monkeypatch.setattr('sec.resume.resolve_hidden',lambda reference,root:None if str(Path(root)/'result.json') in phases else actual_hidden(reference,root)) # synthetic tuning-state physical bytes only
    controls={'identity':{'kind':'attribution-controls','source_commit':commit},'status':'complete','models':{}}
    for model in ('smol','qwen'):
        formats={}
        for bits in (4,6,8):
            for group in (32,64):
                _,result=phase(f'{model}-{bits}-{group}',['selective_gumbel','dense_certified'],{'bits':bits,'group_size':group})
                formats[f'q{bits}-g{group}']={'status':'complete','measurement':result,'resources':{'scope':'synthetic physical boundary','allocations':[]}}
        cpu=['squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel']
        full=cpu+['full_squeeze','full_residual_race','full_dense_gumbel']
        def measured(name,methods):return phase(model+'-'+name,methods,{})[1]
        families={'cpu_concrete':measured('cpu',cpu),'optimizations':measured('optimized',['native_eager','native_compiled','dense_certified','dense_fused']),
          'common_box':{k:measured(k,cpu if k=='permutation' else full) for k in ('common_fp32','zero_width','widened','permutation')},
          'regimes':{'runs':{k:measured(k,['selective_gumbel','dispatched_selective_gumbel','dense_certified']) for k in ('hot','varied','body_interleaved')}},
          'locality':[{'layout':k,'K':8,'elapsed_ns':10} for k in ('actual','contiguous','random')],
          'physical_row_permutation':{'records':[{'elapsed_ns':10}],'permutation_sha256':'a'*64,'mapped_original':proof},
          'uniform_prefix':{'records':[{'consumed_bits':8}],'tail_cases':[{},{}],'enclosure_contract':'exact enclosure','continuation':'same tape'},
          'profile':{'file':proof,'elapsed_ns_with_profile_overhead':10,'telemetry':{'original_row_reads':2}}}
        controls['models'][model]={'status':'complete','formats':formats,'families':families}
    controls_binding=legacy('controls',controls)
    tuning={};selected={}
    for model,winner in (('smol',8),('qwen',4)):
        tuning[model]={};selected[model]={}
        for method in ('native_dense','dense_certified','dense_fused','selective_gumbel'):
            tuning[model][method]=[]
            for rows_per_group in (1,winner):
                config=({'compiled':rows_per_group==winner,'logits_dtype':'bfloat16'} if method=='native_dense' else {'rows_per_group':rows_per_group});measurement,_=phase('tuning-'+model+'-'+method+'-'+str(rows_per_group),method,config,model)
                tuning[model][method].append({'configuration':config,'measurement':measurement})
            selected[model][method]=canonical_sha256(config)
    monkeypatch.setattr('sec.preregister.validate_protocol',lambda p:None) # synthetic protected seal only
    monkeypatch.setattr('sec.preregister._source_order_gate',lambda p:None) # synthetic physical readiness receipts only
    # This fixture supplies synthetic phase readers, not an actual collection.
    # The real journal/domain join is exercised in test_development_domains;
    # test_r18_rejects_final_claim_without_actual_sampling_domains restores it.
    monkeypatch.setattr('sec.development_tuning.verify_pilot_sampling',lambda p:None)
    import yaml
    from sec.runtime_build import source_hashes
    qualification=Path(study['qualification']['path']);q=json.loads(qualification.read_text());q['source_hashes']=source_hashes();qualification.write_text(json.dumps(q));study['qualification']=file_binding(qualification)
    p=yaml.safe_load(Path(study['protocol']['path']).read_text())
    p.update(selected_baseline_id='dense_certified',sec_config={'bits':6,'group_size':64},dispatch={'policy':'always_dense'},
       counts={'documents':2,'timing_repeats':1},calibration={'method_order':{'seed':1},'warmup_rule':{'fixture':'physical seam'}},
       contrasts={'primary':{'model':'qwen','temperature_f32_bits':'0x3f800000','batch_size':1,'context_tokens':512,
           'sec_config':{'bits':6,'group_size':64},'baseline_id':'dense_certified','sec_id':'selective_gumbel','comparison_role':'strict_same_tape'}})
    p['runner']['contrasts']={'primary':{'method_configs':{m:({'compiled':True,'logits_dtype':'bfloat16'} if m=='native_dense' else {'rows_per_group':4}) for m in ('dense_certified','selective_gumbel')}}}
    formats={'qwen':{'bits':6,'group_size':64},'smol':{'bits':4,'group_size':32}}
    sketches={}
    for model,fmt in formats.items():
        path=tmp_path/(model+'-selected-sketch.json')
        path.write_text(json.dumps({'identity':fmt,'certificate_id':model+'-selected'}))
        sketches[model]=file_binding(path)
    p['runner'].setdefault('used_inputs',{}).update({m+'-sketch':b for m,b in sketches.items()})
    p['runner']['contrasts']['primary'].update(sketch_manifest=sketches['qwen']['path'],certificate_id='qwen-selected')
    pilot=save('final-pilot',{'phase':'final_development_pilot','freeze_ready':True,'authorizes_protected':False,'admission':study['qualification'],
        'resolved_design':{'bootstrap_seed':p['analysis']['bootstrap_seed']},'result':{
        'selected':{m:{'baseline_id':p['selected_baseline_id'],'sec_config':formats[m],'dispatch':p['dispatch']} for m in tuning},
        'calibration':{'qwen':{'bootstrap':{'stable':True,'resamples':p['analysis']['bootstrap_resamples']},'precision':[{'documents':2}],'timing_repeat_plan':{'repeats':1}}},
        'method_order':p['calibration']['method_order'],'warmup':{'trend_rule':p['calibration']['warmup_rule']}}})
    p['pilot_manifest_sha256']=pilot['sha256'];Path(study['protocol']['path']).write_text(yaml.safe_dump(p));study['protocol']=file_binding(Path(study['protocol']['path']))
    replica=copy.deepcopy(p);replica['contrasts']['primary']['model']='smol'
    replica['contrasts']['primary']['sec_config']=formats['smol']
    replica['runner']['contrasts']['primary'].update(sketch_manifest=sketches['smol']['path'],certificate_id='smol-selected')
    replica['runner']['contrasts']['primary']['method_configs']={m:({'compiled':True,'logits_dtype':'bfloat16'} if m=='native_dense' else {'rows_per_group':8}) for m in ('dense_certified','selective_gumbel')}
    Path(study['replication_protocol']['path']).write_text(yaml.safe_dump(replica));study['replication_protocol']=file_binding(Path(study['replication_protocol']['path']))
    freeze=save('freeze',{'status':'protocols_frozen','pilot':pilot,'protocols':{'component':study['protocol'],'decode':study['protocol'],'replication':study['replication_protocol']},'source_ready_evidence':{}})
    workload=save('workload',{'format':'sec-workload-admission-v1','protocol':study['protocol'],'profiles':{'primary':{'batch_size':1,'context_tokens':512}},
       'small_batch_disposition':{'decision':'not_admitted','reason':'synthetic fixture B1 only','evidence':proof}})
    from sec.report import storage_forecast
    from sec.evidence_refs import reference
    observations={'ordinary':{'rows':2,'bytes':100,'control_seconds':1.}}
    measured=save('measured-costs',observations)
    forecast=save('forecast',{'observed':reference(Path(measured['path']),[]),'estimate':storage_forecast(observations,{'component_rows':len(p['analysis']['schedule']),'integrated_rows':0,'retained_copies':1},available_bytes=100000)})
    calibration=save('calibration',{'format':'sec-calibration-evidence-v1','selection_rule':'minimum_complete_document_session_mean_v1','tuning':tuning,'selected':selected,
        'calibration':pilot,'freeze':freeze,'workload_admission':workload,'forecast':forecast,'protocol':study['protocol']})
    # Pinned model/data physical payload validation is a separate integration seam.
    monkeypatch.setattr('sec.report_evidence.asset_manifest',lambda b:read_index(b['path']))
    assets=[save(model+'-asset',{'revision':revision,'source_dtype':'bfloat16','status':'verified','files':{'fixture':proof},'license':'test-only'}) for model,revision in MODEL_REVISIONS.items()]
    assets_binding=save('assets',{'format':'sec-assets-evidence-v1','models':dict(zip(MODEL_REVISIONS,assets))})
    from sec.collect_states import _partition_manifest
    from sec.data import partition_documents
    documents=tuple({'id':name+'/'+split,'dataset':name,'source_split':split,'text':name+' '+split} for name in ('wikitext','gsm8k') for split in ('train','test'))
    documents+=({'id':'HumanEval/21','dataset':'human_eval','source_split':'all','text':'def x():'},)
    monkeypatch.setattr('sec.data.load_documents',lambda root:documents) # pinned dataset bytes physical seam only
    revisions={'wikitext':'b08601e04326c79dfdd32d625aee71d232d685c3','human_eval':'b9453e8f1865df0a0057a1383767caa400acfbcf','gsm8k':'3101c7d5072418e28b9008a6636bde82a006892c'}
    datasets={name:save(name,{'revision':revision,'status':'verified'}) for name,revision in revisions.items()}
    partitions=save('partitions',{'format':'sec-partition-evidence-v1','datasets':datasets,'partitions':save('partition-map',_partition_manifest(partition_documents(documents,{'deduplicate':True}),documents))})
    from sec.audit_sources import audit_sources
    audit_path=tmp_path/'source-audit.json';audit_sources(Path.cwd(),audit_path)
    with zipfile.ZipFile('docs/math/beyond_quantization_reproducible.zip') as archive:
        hashes={name:__import__('hashlib').sha256(archive.read(name)).hexdigest() for name in archive.namelist()}
        names=lambda suffix:next(h for name,h in hashes.items() if name.endswith(suffix))
        original_results=__import__('json').loads(archive.read('research_real_head/head_results.json'))['results']
        historical_roles={}
        for role,name in [('supplied_results','head_results.json'),('official_states','hidden_states.npz'),('source_script','evaluate_head.py')]:
            path=tmp_path/name;path.write_bytes(archive.read('research_real_head/'+name));historical_roles[role]=file_binding(path)
    historical=legacy('historical_diagnostic',{'status':'reproduced','bundle_sha256':'0f56badf29ad418aff9eef27403a58b635ecd64bb030ada572a13ba5f79692f9',
        'checkpoint':{'weight_sha256':'80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1'},'official_states_shape':[29,576],
        'implementation_sha256':file_binding(Path('sec/diagnose_bounds.py'))['sha256'],
        'results':[{**r,'guarantee':'historical_empirical_only'} for r in original_results],
        'comparison':{'relative_tolerance':1e-8,'absolute_tolerance':1e-9,'results':[{'bits':r['bits'],'group_size':r['group_size'],'maximum_absolute_differences':{k:0. for k,v in r.items() if isinstance(v,(int,float,list))}} for r in original_results]},
        'official_states_sha256':names('hidden_states.npz'),'source_script_sha256':names('evaluate_head.py'),'supplied_results_sha256':names('head_results.json')},roles=historical_roles)
    keys={f'{m}/rows-{n}' for m in ('dense_certified','dense_fused') for n in (1,2,4,8)}|{f'native_dense/{dtype}/{mode}' for dtype in ('bfloat16','float32') for mode in ('eager','compiled')}
    candidates={m:{'measured_draws':2,'mean_seconds':1.} for m in keys}
    selected_names={'native_dense':'native_dense/bfloat16/compiled','dense_certified':'dense_certified/rows-4','dense_fused':'dense_fused/rows-4'}
    baseline={'status':'task8_development_baselines_qualified','runtime_qualification_id':'fixture','source_commit':commit,'models':{m:{'selected':{k:{'configuration':v,**candidates[v]} for k,v in selected_names.items()},'candidates':candidates,
        'bindings':{'dense_certified':{},'dense_fused':{}},'cpu_controls':{k:{'status':'certified','seconds':1} for k in ('squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel')}} for m in ('smol','qwen')}}
    baseline_raw=save('baseline-raw',{'models':{m:{'candidates':{k:{'status':'complete','mean_seconds':1.,'samples':[{'seconds':1.},{'seconds':1.}]} for k in candidates},'selected':selected_names} for m in ('smol','qwen')}})
    baseline_binding=legacy('baselines',baseline,roles={'development':baseline_raw})
    recovery=make_recovery_fixture(tmp_path/'recovery-proof',monkeypatch,study)
    subject=review_subject(study,executable_hashes());reviews={}
    for purpose,topics in REVIEW_TOPICS.items():
        assessment=save(purpose+'-assessment',{'format':'sec-review-assessment-v1','purpose':purpose,'reviewer':'independent-fixture-'+purpose,'author':'producer-fixture','subject':subject,'verdict':'approved','open_findings':[],
           'checks':{topic:{'outcome':'passed','reason':'explicit synthetic assessment','evidence':[file_binding(Path(source))]} for topic in topics},
           'requirements':{r:{'outcome':'passed','evidence':[file_binding(Path(source))]} for r,kinds in REQUIRED_KINDS.items() if 'source_review' in kinds}})
        reviews[purpose]=save(purpose+'-receipt',{'format':'sec-review-receipt-v1','issuer':'controller','purpose':purpose,'subject':subject,'assessment':assessment,'verdict':'approved'})
    physical_section={'phases':[{'scope':'synthetic physical normalizer boundary'}],'resources':[{'value':1,'scope':'synthetic measured fixture'}],'preprocessing':[{'seconds':1}],
       'endpoints':[{'measurement_role':'complete_request','complete_request_us':20,'provenance':{'raw':proof}}]}
    monkeypatch.setattr('sec.report_synthesis.collection_summary',lambda *a,**k:physical_section)
    resource_record={'status':'complete','historical_enumerated_kv_subtotal':'explicit incomplete predecessor retained',
        'models':{model:{'asset_manifest':proof,'resources':{'kv_ownership':{'cache_count':count,'allocations':[{'bytes':capacity}]},
             'allocations':[{'allocation_id':'source-original','bytes':1},{'allocation_id':'native-model','bytes':1}],
             'hardware_counters':None,'hardware_counters_reason':'synthetic optional unavailable',
             'resident_bytes':None,'resident_bytes_reason':'synthetic unavailable'}} for model,count,capacity in [('smol',90,17694720),('qwen',84,88080384)]}}
    resource_binding=legacy('resources',resource_record)
    synthesis_entries=[{'kind':'development_controls','evidence':controls_binding},{'kind':'calibration','evidence':calibration},
       *[{'kind':'asset','evidence':b} for b in assets],{'kind':'resource_measurement','evidence':resource_binding}]
    from sec.report import audit_study
    from sec.report_synthesis import synthesize
    synthesis=synthesize(synthesis_entries,audit_study(study))
    disposition={'decision':'not_activated','reason':'negative matched simpler control','evidence':proof}
    by_kind={'study':save('study',study),'assets':assets_binding,'controls':controls_binding,'source_audit':file_binding(audit_path),'historical_diagnostic':historical,
        'source_review':reviews['implementation_recovery'],'qualification':study['qualification'],'baselines':baseline_binding,'partitions':partitions,
        'synthesis':save('synthesis',synthesis),'calibration':calibration,'recovery':recovery,'refinement':save('refinement',disposition),
        'reviews':save('three-reviews',reviews),'reproduction':save('reproduction-boundary',{'scope':'explicit synthetic actual-execution boundary'})}
    return {'requirements':{r:[{'kind':kind,'evidence':by_kind[kind]} for kind in sorted(kinds)] for r,kinds in REQUIRED_KINDS.items()},
        'reviews':reviews,'synthesis':synthesis_entries,'reproduction':by_kind['reproduction'],'refinement_disposition':disposition}


def test_control_names_without_measurements_do_not_establish_coverage():
    from sec.report_evidence import control_coverage
    with pytest.raises(ValueError,match='coverage|measurement'):
        control_coverage({'status':'complete','models':{m:{'formats':{},'families':{}} for m in ('smol','qwen')}})


def test_partition_membership_is_recomputed_from_prompt_documents(tmp_path,monkeypatch):
    from sec.report_evidence import partitions
    from sec.collect_states import _partition_manifest
    from sec.data import partition_documents
    from sec.report import read_index
    documents=tuple({'id':name+'/'+split,'dataset':name,'source_split':split,'text':name+' '+split} for name in ('wikitext','gsm8k') for split in ('train','test'))
    documents+=({'id':'HumanEval/21','dataset':'human_eval','source_split':'all','text':'def x():'},)
    revisions={'wikitext':'b08601e04326c79dfdd32d625aee71d232d685c3','human_eval':'b9453e8f1865df0a0057a1383767caa400acfbcf','gsm8k':'3101c7d5072418e28b9008a6636bde82a006892c'}
    datasets={}
    for name,revision in revisions.items():
        path=tmp_path/(name+'.json');publish_json(path,{'revision':revision,'status':'verified'});datasets[name]=file_binding(path)
    monkeypatch.setattr('sec.data.load_documents',lambda root:documents) # dataset physical bytes only
    expected=_partition_manifest(partition_documents(documents,{'deduplicate':True}),documents)
    path=tmp_path/'membership.json';publish_json(path,expected)
    wrapper=tmp_path/'partitions.json';publish_json(wrapper,{'format':'sec-partition-evidence-v1','datasets':datasets,'partitions':file_binding(path)})
    assert partitions(file_binding(wrapper))==expected
    expected['partitions']['protected'].clear();publish_json(path,expected)
    value=read_index(wrapper);value['partitions']=file_binding(path);publish_json(wrapper,value)
    with pytest.raises(ValueError,match='membership'):partitions(file_binding(wrapper))


def make_recovery_fixture(tmp_path,monkeypatch,study):
    from test_baselines import certified_tiny_asset,cpu_oracle
    from sec.methods import prepare_method
    from sec.benchmark import run_balanced_blocks
    from sec.report_evidence import recovery
    from sec.evidence_refs import resolve
    asset,h,config=certified_tiny_asset.__wrapped__();base=cpu_oracle.__wrapped__((asset,h,config))
    class InterruptOnce(type(base)):
        once=True
        def exact_dyadic_rows(self,*args):
            if self.once:self.once=False;raise MemoryError('typed recovery evidence fixture')
            return super().exact_dyadic_rows(*args)
    method=prepare_method('dense_certified',asset,config,InterruptOnce(asset))
    states={'s':{'h':h,'provenance':{}}}
    schedule={'blocks':[[{'method_index':0,'method_id':method.method_id,'state_id':'s','sample_id':3,'rng_seed':5}]],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    out=tmp_path/'continued';first=run_balanced_blocks((method,),states,schedule,out)
    interruption=next(p for p in out.rglob('row-*.json') if read_verified_json(p)['status']=='unresolved')
    run_balanced_blocks((method,),states,schedule,out)
    replay=tmp_path/'replay';run_balanced_blocks((method,),states,schedule,replay)
    monkeypatch.setattr(method,'sample',lambda *a:pytest.fail('reconciliation sampled'))
    monkeypatch.setattr(method,'resume',lambda *a:pytest.fail('reconciliation resumed'))
    before={str(p):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    run_balanced_blocks((method,),states,schedule,out)
    assert before=={str(p):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    reconcile=tmp_path/'reconcile.json';publish_json(reconcile,{'status':'passed','pending':None,'no_preparation_or_sampling_calls':0,'result':file_binding(out/'result.json'),'progress':file_binding(out/'progress.json')})
    wrapper=tmp_path/'recovery.json';record={'format':'sec-recovery-evidence-v1','study_sha256':canonical_sha256(study),'reconciliation':file_binding(reconcile),
      'interruption':file_binding(interruption),'continuation':file_binding(out/'result.json'),'replay':file_binding(replay/'result.json')};publish_json(wrapper,record)
    return file_binding(wrapper)


def test_recovery_contract_joins_retained_interrupt_continuation_and_whole_replay(tmp_path,monkeypatch):
    from sec.report_evidence import recovery
    study={'fixture':'typed source readiness, no protected outcomes'}
    binding=make_recovery_fixture(tmp_path,monkeypatch,study)
    assert recovery(binding,study)['continuations'][0]['unknown_suffix'] is False
    record=read_verified_json(binding['path']);record['interruption']=record['replay'];publish_json(Path(binding['path']),record)
    with pytest.raises(ValueError,match='interruption'):recovery(file_binding(Path(binding['path'])),study)


def test_tuning_cost_preserves_equal_documents_with_unequal_position_counts():
    from sec.report_evidence import tuning_cost
    rows=[{'method_id':'dense','document_id':d,'session_id':'s','position':str(p),'tape_index':0,'elapsed_ns':latency*1000}
          for d,positions,latency in [('long',3,1),('short',1,9)] for p in range(positions)]
    # Row mean is 3 us, but the existing document-weighted target is 5 us.
    assert tuning_cost(rows,'dense')==5
    assert tuning_cost([{**r,'elapsed_ns':4000} for r in rows],'dense')==4
