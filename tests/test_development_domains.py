"""Actual selection addresses, historical exposure and fixed-trial incidence."""
import copy
from fractions import Fraction
from itertools import product
import pytest
from test_benchmark import benchmark_orchestration


@pytest.fixture(scope='module')
def complete_prospective_journals(tmp_path_factory):
    """Both models, six formats, full real Latin journals; synthetic CPU heads."""
    import json
    import numpy as np
    import yaml
    from pathlib import Path
    from types import SimpleNamespace
    import sec.development_tuning as tuning
    import sec.methods as factory
    from sec.artifacts import canonical_sha256, publish_json
    from sec.benchmark import run_balanced_blocks
    from sec.confirm import executable_hashes
    from sec.contracts import SampleResult
    from sec.pilot_measurement import make_schedule,calibrate_warmup
    from sec.resume import file_binding
    root=tmp_path_factory.mktemp('complete-prospective-journals')
    with pytest.MonkeyPatch.context() as patch:
        case=benchmark_orchestration.__wrapped__(root,patch)
        inventory={'status':'complete','split':'development',
            'identity':{'selected_document_ids':['doc-a','doc-b']},'models':{}}
        states={}
        for model in ('smol','qwen'):
            inventory['models'][model]={'status':'complete','documents':{}}
            states[model]={}
            for doc in ('doc-a','doc-b'):
                values=np.array([[1.,2.],[3.,4.]],dtype=np.float32)
                path=root/f'{model}-{doc}.npz';np.savez(path,states=values)
                binding=file_binding(path)
                shard={**binding,'bytes':path.stat().st_size,'shape':[2,2],
                    'position':[3,7],'document_id':doc,'dataset':'synthetic-fixture','source_split':'validation'}
                inventory['models'][model]['documents'][doc]={'path':str(path),'shard':shard}
                for position,h in zip(shard['position'],values):
                    states[model][str(len(states[model]))]={'h':h,'provenance':{
                        'document_id':doc,'position':position,'sha256':binding['sha256'],
                        'dataset':shard['dataset'],'source_split':'validation'}}
        state_path=Path(case.config['pilot']['measurement']['state_manifest'])
        state_path.write_text(json.dumps(inventory))
        design={'mode':'final_development_pilot','models':['smol','qwen'],
            'formats':[{'bits':b,'group_size':g} for b in (4,6,8) for g in (32,64)],
            'document_ids':['doc-a','doc-b'],'session_ids':['paired-1','paired-2'],
            'baseline_candidates':['dense_certified','dense_fused'],
            'timing_repeats':2,'tapes_per_position':2,'tail_zero_event_resolution':.8,'config_path':str(root/'config.yaml'),
            'diagnostic_bootstrap_resamples':64,'bootstrap_seed':43,'secondary_ids':[],
            'endpoint_tolerance_us':1e6,'log_ratio_tolerance':100.,'tail_probability_tolerance':.25,
            'absolute_resolutions_us':[1e6],'population_documents':2,
            'tuning':{'version':'staged-independent-v1','profile':'full_grid',
                'seed':3321,'session_id':'synthetic-tuning','timing_repeats':1,'tapes_per_position':1}}
        case.config['pilot']['measurement']['seed']=3320
        case.config['pilot']['calibration']=design
        # A real historical schedule exclusion, disjoint from this fixture.
        prior_schedule=root/'prior-schedule.json'
        publish_json(prior_schedule,{'blocks':[[{'method_id':'selective_gumbel','sample_id':1,'rng_seed':3319}]],
            'method_bindings':[{'method_id':'selective_gumbel','owned_target':'synthetic-prior'}],
            'used_inputs':{'state_manifest':file_binding(state_path)}})
        prior=root/'prior.json'
        publish_json(prior,tuning.prior_domain_record([{'kind':'scheduled_exposure','evidence':file_binding(prior_schedule)}]))
        design['tuning']['prior_domain_evidence']=file_binding(prior)
        original_config=copy.deepcopy(case.config)
        original_config['pilot']['calibration']['tapes_per_position']=1
        Path(design['config_path']).write_text(yaml.safe_dump(original_config))
        used={('source:' if p.startswith('sec/') else 'schema:')+p:file_binding(Path(p))
              for p in executable_hashes() if p.startswith(('sec/','schemas/'))}
        used.update(configuration=file_binding(Path(design['config_path'])),state_manifest=file_binding(state_path),
            table_manifest=file_binding(Path(case.config['pilot']['measurement']['table_manifest'])))
        identity={'config_sha256':canonical_sha256(case.config),'design':design,'used_inputs':used,
            'documents':design['document_ids'],'restart_command':'synthetic-fixture-resume',
            'sampling_design':tuning.sampling_design(case.config)}
        def model(name,settings,identity,bits,group,**kw):
            path=root/f'{name}-q{bits}-g{group}.json'
            path.write_text(json.dumps({'identity':{'bits':bits,'group_size':group}}))
            return SimpleNamespace(manifest_path=path,model=name),SimpleNamespace(),states[name],{}
        class Method:
            def __init__(self,name,config):
                self.method_id=name;self.config=dict(config);self.native=name=='native_dense'
                self.guarantee='empirical_only' if self.native else 'certified_real_head'
                if self.native:
                    self.adapter=SimpleNamespace(source_identity={'fixture':'synthetic-native-head'})
                    self.compiled=config['compiled'];self.logits_dtype=config['logits_dtype']
                else:self.binding_id='synthetic-strict-head'
            def sample(self,h,sample,seed,bits):
                return SampleResult(3,'native_finite' if self.native else 'certified',self.guarantee,
                    None if self.native else 'synthetic-certificate',{},None)
            def synchronize(self):pass
        patch.setattr(case.study,'prepare_model',model)
        patch.setattr(factory,'prepare_method',lambda name,asset,config,oracle:Method(name,config))
        record=tuning.collect_tuning(case.config,root/'tuning',identity,
            Path(case.config['pilot']['measurement']['table_manifest']),
            {'table_manifest':case.config['pilot']['measurement']['table_manifest']})
        assert record['status']=='complete'
        def smaller_model(*args,**kwargs):
            asset,oracle,pool,meta=model(*args,**kwargs)
            return asset,oracle,{k:v for k,v in pool.items() if k!='3'},meta
        patch.setattr(case.study,'prepare_model',smaller_model)
        smaller_selection=tuning._grid(case.config,root/'smaller-selection',identity,
            Path(case.config['pilot']['measurement']['table_manifest']),'smol','native_dense',
            [{'format':record['selected_formats']['smol'],'configuration':c}
             for c in tuning.candidate_grid('native_dense',{})],'parameter_tuning')
        patch.setattr(case.study,'prepare_model',model)
        def phase(model,session,tag,*,tapes=2,repeats=2,state_ids=None,methods=None,sample_delta=0):
            fmt=record['selected_formats'][model]
            names=['selective_gumbel','dense_certified','dense_fused']
            names+=['constant_dispatch/'+m for m in names]
            prepared=[Method(m,record['method_configs'][model][tuning.underlying_method(m)]) for m in (methods or names)]
            pool=states[model] if state_ids is None else {k:states[model][k] for k in state_ids}
            schedule=make_schedule(prepared,pool,model=model,seed=3320,session=session,
                repeats=repeats,tapes=tapes,used=used,restart='synthetic-fixture-resume',
                format_id=f'q{fmt["bits"]}-g{fmt["group_size"]}')
            if sample_delta:
                for block in schedule['blocks']:
                    for member in block:member['sample_id']+=sample_delta
            directory=root/tag
            extra={}
            if tag.startswith('paired/'):
                warm_pool={next(iter(pool)):next(iter(pool.values()))}
                options=dict(model=model,seed=3320,session=session,used=used,
                    restart='synthetic-fixture-resume',format_id=f'q{fmt["bits"]}-g{fmt["group_size"]}')
                extra['warmup']=run_balanced_blocks(tuple(prepared),warm_pool,
                    make_schedule(prepared,warm_pool,repeats=1,tapes=1,regime='warmup',**options),directory/'warmup')
                extra['trend_warmup']=calibrate_warmup(prepared,warm_pool,options,directory/'warmup-trend',1e6)
            measured=run_balanced_blocks(tuple(prepared),pool,schedule,directory/'measured')
            assert measured['status']=='complete' and measured['statistical_input']['complete_latency_mean_eligible']
            return {'model':model,'session':session,'format':fmt,'directory':str(directory),'measured':measured,**extra}
        collection={'status':'complete','identity':identity,'tuning':record,
            'tuning_binding':file_binding(root/'tuning'/'tuning.json'),
            'forced':{},'phases':{f'{model}/{session}':phase(model,session,f'paired/{model}/{session}')
                for model in design['models'] for session in design['session_ids']}}
        # Smaller journals are genuinely complete against their own schedules.
        smaller={name:phase('smol','paired-1','smaller/'+name,**kwargs) for name,kwargs in {
            'tape':{'tapes':1},'repeat':{'repeats':1},'state':{'state_ids':['0','1','2']},
            'document':{'state_ids':['0','1']},'sample':{'sample_delta':1},
            'method':{'methods':['selective_gumbel','dense_certified','dense_fused']}}.items()}
    return SimpleNamespace(root=root,config=case.config,collection=collection,smaller=smaller,smaller_selection=smaller_selection)


def prospective_pilot(case,collection,label):
    import sec.development_tuning as tuning
    from sec.artifacts import publish_json,read_verified_json
    from sec.report_evidence import tuning_cost
    from sec.resume import file_binding
    path=case.root/(label+'.json');publish_json(path,collection)
    collection=read_verified_json(path)
    domains=tuning.collection_sampling_evidence(collection,tuning.sampling_design(case.config))
    selected={}
    for model,configs in collection['tuning']['method_configs'].items():
        rows=[r for entry in case.collection['phases'].values() if entry['model']==model
              for r in entry['measured']['statistical_input']['observations']]
        methods=('dense_certified','dense_fused')
        selected[model]={'method_configs':configs,'sec_config':collection['tuning']['selected_formats'][model],
            'baseline_id':min(methods,key=lambda m:(tuning_cost(rows,m),m))}
    return {'phase':'final_development_pilot','freeze_ready':True,'authorizes_protected':False,
        'config_sha256':collection['identity']['config_sha256'],'measurement_manifest':file_binding(path),
        'resolved_design':collection['identity']['design'],
        'result':{'sampling_domains':domains,'natural_incidence':domains['natural_incidence'],
            'tuning':collection['tuning_binding'],'selected':selected}}


@pytest.mark.parametrize('case_name',['complete','tape','repeat','state','document','sample','method','missing_session','missing_model','extra','reused','resolved_design'])
def test_final_prospective_coverage_rejects_complete_but_smaller_journals(complete_prospective_journals,case_name):
    import sec.development_tuning as tuning
    from sec.artifacts import canonical_sha256
    from sec.pilot import summarize_development
    case=complete_prospective_journals
    if case_name=='complete':
        complete=prospective_pilot(case,case.collection,'complete')
        assert tuning.verify_pilot_sampling(complete)['eligible'] is True
        assert tuning.validate_pilot_tuning(complete)==case.collection['tuning']
        # Retain the former tiny fixture's mutable-summary rejection checks,
        # now behind the complete prospective physical evidence boundary.
        forged=copy.deepcopy(complete);forged['result']['sampling_domains']['incidence_domains']=[]
        with pytest.raises(ValueError,match='stored sampling domains'):
            tuning.verify_pilot_sampling(forged)
        forged=copy.deepcopy(complete)
        forged['result']['natural_incidence']=copy.deepcopy(forged['result']['natural_incidence'])
        forged['result']['natural_incidence']['independent_domain_count']=999
        with pytest.raises(ValueError,match='stored incidence trials'):
            tuning.verify_pilot_sampling(forged)
        return
    # Diagnostics have been recomputed for each substituted valid journal.
    smaller=copy.deepcopy(case.collection)
    if case_name in case.smaller:smaller['phases']['smol/paired-1']=case.smaller[case_name]
    elif case_name=='missing_session':smaller['phases'].pop('smol/paired-1')
    elif case_name=='missing_model':
        smaller['phases']={k:v for k,v in smaller['phases'].items() if v['model']!='smol'}
    elif case_name in ('extra','reused'):
        smaller['phases']['extra']=copy.deepcopy(smaller['phases']['smol/paired-1'])
        if case_name=='extra':smaller['phases']['extra']['session']='unallocated-session'
    else:
        smaller['identity']['design']['tapes_per_position']=1
        rewritten=copy.deepcopy(case.config);rewritten['pilot']['calibration']=smaller['identity']['design']
        smaller['identity']['config_sha256']=canonical_sha256(rewritten)
    # The lower-level nonfinal reader already rejects an exact reused phase.
    if case_name in ('extra','reused'):
        with pytest.raises(ValueError,match='prospective|coverage|reused'):
            tuning.verify_collection_coverage(smaller,case.config)
        return
    forged=prospective_pilot(case,smaller,case_name)
    with pytest.raises(ValueError,match='prospective|coverage|allocated'):
        tuning.verify_pilot_sampling(forged)
    with pytest.raises(ValueError,match='prospective|coverage|allocated'):
        tuning.validate_pilot_tuning(forged)
    with pytest.raises(ValueError,match='prospective|coverage|allocated'):
        summarize_development(smaller,case.config)


@pytest.mark.parametrize('label',['empty','model','format'])
def test_final_frontier_requires_every_model_and_declared_format(complete_prospective_journals,label):
    import sec.development_tuning as tuning
    from sec.artifacts import publish_json
    from sec.resume import file_binding
    case=complete_prospective_journals
    record=copy.deepcopy(case.collection['tuning'])
    if label=='empty':record['format_frontier']={}
    elif label=='model':record['format_frontier'].pop('smol')
    else:
        nonwinner=next(c for c in record['format_frontier']['smol'] if c['format']!=record['selected_formats']['smol'])
        record['format_frontier']['smol'].remove(nonwinner)
    path=case.root/('frontier-'+label+'.json');publish_json(path,record)
    with pytest.raises(ValueError,match='frontier|coverage|format'):
        tuning.verify_tuning_selection(file_binding(path),require_full=True)


def test_r18_rejects_smaller_actual_journal_before_freeze_applicability(complete_prospective_journals,monkeypatch):
    from sec.artifacts import publish_json
    from sec.resume import file_binding
    from sec.report_evidence import calibration
    import sec.preregister as preregister
    case=complete_prospective_journals
    smaller=copy.deepcopy(case.collection);smaller['phases']['smol/paired-1']=case.smaller['tape']
    pilot=case.root/'r18-pilot.json';publish_json(pilot,prospective_pilot(case,smaller,'r18-smaller'))
    protocol=case.root/'r18-protocol.yaml';protocol.write_text('{}')
    freeze=case.root/'r18-freeze.json';publish_json(freeze,{})
    # Protocol syntax/applicability is a separate tested boundary. Keep the
    # actual tuning, allocation, state and journal validators fully exercised.
    monkeypatch.setattr(preregister,'validate_protocol',lambda protocol:None)
    record={**case.collection['tuning'],'format':'sec-calibration-evidence-v1',
        'protocol':file_binding(protocol),'calibration':file_binding(pilot),'freeze':file_binding(freeze)}
    path=case.root/'r18.json';publish_json(path,record)
    with pytest.raises(ValueError,match='prospective|coverage|allocated'):
        calibration(file_binding(path))


def test_final_summary_round_trip_keeps_in_memory_producer_order(complete_prospective_journals):
    import sec.development_tuning as tuning
    from sec.artifacts import publish_json,read_verified_json
    from sec.pilot import summarize_development
    case=complete_prospective_journals
    # This is the normal producer path: summarize the returned in-memory
    # collection, then publish and reread the pilot and its sorted JSON inputs.
    result=summarize_development(case.collection,case.config)
    pilot=prospective_pilot(case,case.collection,'round-trip-collection')
    changed=[k for k,v in result['sampling_domains'].items() if v!=pilot['result']['sampling_domains'][k]]
    assert changed==[],f'in-memory versus reloaded final evidence differs: {changed}'
    pilot['result']=result
    path=case.root/'round-trip-pilot.json';publish_json(path,pilot)
    assert tuning.verify_pilot_sampling(read_verified_json(path))==result['sampling_domains']


def test_final_selection_allocation_keeps_compilation_smaller_only(complete_prospective_journals):
    import sec.development_tuning as tuning
    from sec.artifacts import canonical_sha256,publish_json
    from sec.resume import file_binding
    case=complete_prospective_journals;collection=copy.deepcopy(case.collection)
    record=collection['tuning'];items=case.smaller_selection['candidates']
    record['tuning']['smol']['native_dense']=items
    record['grids']['smol/native_dense']=case.smaller_selection['grid']
    chosen=tuning.select_tuning_candidates({'smol':{'native_dense':items}})['smol']['native_dense']
    record['selected']['smol']['native_dense']=canonical_sha256(chosen['configuration'])
    record['method_configs']['smol']['native_dense']=chosen['configuration']
    path=case.root/'smaller-tuning.json';publish_json(path,record);collection['tuning_binding']=file_binding(path)
    # It is a full grid with complete Latin rounds and a valid measured minimum,
    # but its measured states were cropped to the wrong role allocation.
    assert tuning.verify_tuning_selection(file_binding(path),require_full=True)==record
    with pytest.raises(ValueError,match='prospective.*state.*coverage'):
        tuning.verify_collection_coverage(collection,case.config)


@pytest.mark.parametrize('seed', [None, 3319])
@pytest.mark.parametrize('entry', ['collect_development', 'rehearse_warmup'])
def test_final_legacy_or_shared_seed_rejects_before_preparation(monkeypatch, seed, entry):
    import sec.pilot_measurement as measurement
    config={'pilot':{'partition':'development_only','measurement':{'seed':3319,
        'state_manifest':'must-not-open'},'calibration':{'mode':'final_development_pilot',
        'document_ids':['wikitext/validation/0'],'tuning':{'version':'staged-independent-v1','profile':'full_grid'}}}}
    if seed is not None:config['pilot']['calibration']['tuning']['seed']=seed
    def forbidden(*args,**kwargs):
        pytest.fail('final legacy/shared domain reached state access before seed preflight')
    monkeypatch.setattr(measurement,'development_guard',forbidden)
    with pytest.raises(ValueError,match='seed|domain'):
        getattr(measurement,entry)(config,__import__('pathlib').Path('must-not-create'))


def row(seed, sample=7, method='selective_gumbel', **extra):
    return {'method_id':method,'rng_seed':seed,'sample_id':sample,
            'session_id':'one','regime':'tuning',**extra}


def test_selected_zero_event_reuse_is_rejected_despite_role_labels():
    from sec.development_tuning import sampling_evidence
    # Each tuple is equiprobable. Choose a zero-event candidate when possible;
    # reusing its selection draw makes joint zero-events3/8, not1/4.
    zero_cases=0
    for a,b,fresh in product((0,1),repeat=3):
        selected=min(a,b);zero_cases+=selected==fresh==0
        selection=[row(3319,method='dense_certified'),row(3319)]
        incidence=[row(3319,session_id='claimed-holdout',regime='varied')]
        with pytest.raises(ValueError,match='overlap|selection'):
            sampling_evidence(selection,incidence,selection_seed=3319,calibration_seed=3319)
    assert Fraction(zero_cases,8)==Fraction(3,8)


def test_actual_domains_ignore_timing_labels_and_preserve_allocated_trials():
    from sec.development_tuning import sampling_evidence
    selection=[row(3321,method=m,session_id=s) for m in ('selective_gumbel','dense_certified','dense_fused')
               for s in ('round0','round1')]
    incidence=[row(3320,sample=t,session_id=s,repeat=r) for t in (7,8)
               for s in ('s1','s2') for r in range(3)]
    evidence=sampling_evidence(selection,incidence,selection_seed=3321,calibration_seed=3320)
    assert evidence['eligible'] is True
    assert len(evidence['selection_domains'])==1
    assert len(evidence['incidence_domains'])==2
    forged=copy.deepcopy(selection);forged[-1]['rng_seed']=3320
    with pytest.raises(ValueError,match='seed|overlap'):
        sampling_evidence(forged,incidence,selection_seed=3321,calibration_seed=3320)


def test_legacy_overlap_cannot_receive_fresh_trial_eligibility():
    from sec.development_tuning import sampling_evidence
    evidence=sampling_evidence([row(3319)],[row(3319)],selection_seed=3319,
        calibration_seed=3319,require_disjoint=False)
    assert evidence['eligible'] is False
    assert len(evidence['overlap_domains'])==1


@pytest.mark.parametrize('location', ['frontier','nonwinning_parameter'])
def test_bound_selection_includes_every_candidate_and_compilation(benchmark_orchestration,monkeypatch,location):
    import json
    from pathlib import Path
    import sec.development_tuning as tuning
    import sec.methods as factory
    from sec.artifacts import canonical_sha256,publish_json
    from sec.confirm import executable_hashes
    from sec.resume import file_binding
    case=benchmark_orchestration
    prepare_model=case.study.prepare_model
    def model(*args,**kwargs):
        asset,oracle,states,meta=prepare_model(*args,**kwargs)
        asset.manifest_path.write_text(json.dumps({'identity':{'bits':6,'group_size':64}}))
        return asset,oracle,states,meta
    monkeypatch.setattr(case.study,'prepare_model',model)
    prepare=factory.prepare_method
    def method(name,asset,config,oracle):
        result=prepare(name,asset,config,oracle);result.config=dict(config);return result
    monkeypatch.setattr(factory,'prepare_method',method)
    used={('source:' if p.startswith('sec/') else 'schema:')+p:file_binding(Path(p))
          for p in executable_hashes() if p.startswith(('sec/','schemas/'))}
    identity={'used_inputs':used,'documents':['doc'],'restart_command':'fixture-resume'}
    fmt={'bits':6,'group_size':64};grids=[]
    for label,seed,rows in [('chosen',3321,1),('other',3320,8)]:
        case.config['pilot']['calibration']={'config_path':'fixture.yaml','tuning':{
            'session_id':label,'seed':seed,'timing_repeats':1,'tapes_per_position':1}}
        grids.append(tuning._grid(case.config,case.out/label,identity,
            Path(case.config['pilot']['measurement']['table_manifest']),'qwen','selective_gumbel',
            [{'format':fmt,'configuration':{'rows_per_group':rows,'group_indexing':'division'}}],
            'format_frontier' if label=='other' and location=='frontier' else 'parameter_tuning'))
    chosen,other=[g['candidates'][0] for g in grids]
    record={'selected':{'qwen':{'selective_gumbel':canonical_sha256(chosen['configuration'])}},
        'format_frontier':{'qwen':[other] if location=='frontier' else []},
        'tuning':{'qwen':{'selective_gumbel':[chosen]+([other] if location!='frontier' else [])}}}
    assert hasattr(tuning,'selection_exposure'),'bound selection exposure join is absent'
    evidence=tuning.selection_exposure(record)
    assert len(evidence['measurements'])==4 # two actual measured + two compilation phases
    assert len(evidence['rows'])==4
    assert {r['rng_seed'] for r in evidence['rows']}=={3320,3321}
    actual=next(r for r in evidence['rows'] if r['rng_seed']==3320)
    with pytest.raises(ValueError,match='seed|overlap'):
        tuning.sampling_evidence(evidence['rows'],[actual],selection_seed=3321,calibration_seed=3320)
    collection=case.out/'historical-collection.json'
    publish_json(collection,{'status':'complete','tuning':record,'phases':{},'forced':{}})
    prior=tuning.prior_domain_record([{'kind':'pilot_collection','evidence':file_binding(collection)}])
    assert len(prior['measurements'])==4
    omitted=copy.deepcopy(prior);omitted['measurements'].pop()
    publish_json(case.out/'omitted-prior.json',omitted)
    with pytest.raises(ValueError,match='phase|exposure|domain'):
        tuning.verify_prior_domains(file_binding(case.out/'omitted-prior.json'))
    # Actual calibration must be joined to its own journal, not trusted from
    # an inline collection whose seed or stored domain set can be relabeled.
    assert hasattr(tuning,'collection_sampling_evidence'),'actual collection domain join absent'
    calibration_phase=other['measurements'][0]
    measured=__import__('sec.artifacts',fromlist=['read_verified_json']).read_verified_json(calibration_phase['path'])
    paired={'tuning':record,'phases':{'paired':{'directory':str(Path(calibration_phase['path']).parent.parent),
        'measured':measured}}}
    sampling={'selection_seed':3321,'calibration_seed':3320,'explicit':True,'prior_domain_evidence':None}
    with pytest.raises(ValueError,match='seed|overlap'):
        tuning.collection_sampling_evidence(paired,sampling)
    valid=copy.deepcopy(paired)
    valid['tuning']['format_frontier']={'qwen':[]}
    valid['tuning']['tuning']={'qwen':{'selective_gumbel':[chosen]}}
    checked=tuning.collection_sampling_evidence(valid,sampling)
    assert checked['eligible'] is True and len(checked['incidence_domains'])==1
    assert 'natural_incidence' in checked,'actual statewise trial deduplication is absent from freeze join'
    assert checked['natural_incidence']['independent_domain_count']==1
    forged=copy.deepcopy(valid)
    forged['phases']['paired']['measured']['statistical_input']['observations'][0]['rng_seed']=3321
    with pytest.raises(ValueError,match='actual|bound|calibration'):
        tuning.collection_sampling_evidence(forged,sampling)
    # This deliberately partial functional collection has no final-pilot
    # authority. Complete prospective final joins are exercised above.
    routing_path=case.out/'routing-root.json'
    publish_json(routing_path,{'format':'sec-development-domain-routing-v1',
        'grids':[grid['grid'] for grid in grids],'paired':[calibration_phase]})
    proof=tuning.prior_domain_record([{'kind':'routing_proof','evidence':file_binding(routing_path)}])
    assert len(proof['measurements'])==4
    omitted=copy.deepcopy(proof);omitted['measurements'].pop()
    publish_json(case.out/'routing-omitted.json',omitted)
    with pytest.raises(ValueError,match='exposure|domain'):
        tuning.verify_prior_domains(file_binding(case.out/'routing-omitted.json'))


def test_known_prior_namespace_excludes_unseen_counter_without_creating_trials():
    from sec.development_tuning import sampling_evidence
    from sec.contracts import TapeKey
    from sec.random_tape import address_for_block
    # Historical sample9 and new sample99 differ, but the old seed namespace is
    # conservatively excluded when prior counters are incompletely recorded.
    key=list(address_for_block(TapeKey(3320,9,0,'gumbel',1),0)[2])
    prior={'strict_domains':[],'strict_key_namespaces':[key]}
    with pytest.raises(ValueError,match='prior|overlap'):
        sampling_evidence([row(3321)],[row(3320,99)],selection_seed=3321,
                          calibration_seed=3320,prior=prior)


def test_bound_incomplete_schedule_excludes_all_keys_without_completed_trials(tmp_path):
    import numpy as np
    import sec.development_tuning as tuning
    from sec.benchmark import run_balanced_blocks
    from sec.resume import initial_sample_result,file_binding
    from sec.artifacts import publish_json,read_verified_json
    class Pending:
        method_id='selective_gumbel';guarantee='certified_real_head'
        binding_id='synthetic-incomplete-exposure';config={}
        def sample(self,h,sample,seed,bits):
            return initial_sample_result(self,{'sample_id':sample,'rng_seed':seed,'temperature_f32_bits':bits})
        def synchronize(self):pass
    phase=tmp_path/'partial'
    schedule={'blocks':[[{'method_index':0,'method_id':'selective_gumbel','state_id':'s',
        'sample_id':sample,'rng_seed':3320,'repeat':0,'session_id':'old'}] for sample in (9,10)],
        'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'original-exact-resume'}
    result=run_balanced_blocks((Pending(),),{'s':{'h':np.zeros(1),'provenance':{'producer':'synthetic-fixture'}}},schedule,phase)
    assert result['status']=='interrupted' and not (phase/'result.json').exists()
    assert hasattr(tuning,'prior_domain_record'),'known incomplete exposure proof producer absent'
    sources=[{'kind':'scheduled_exposure','evidence':file_binding(phase/'resume.json')}]
    proof=tuning.prior_domain_record(sources)
    assert proof['measurements']==[]
    assert proof['scheduled_exposures']==[file_binding(phase/'resume.json')]
    assert len(proof['strict_key_namespaces'])==1
    assert len(proof['strict_domains'])==2 # includes the unentered scheduled draw
    assert proof['exposure_scopes'][0]['timing_eligible'] is False
    path=tmp_path/'prior.json';publish_json(path,proof)
    verified=tuning.verify_prior_domains(file_binding(path))
    with pytest.raises(ValueError,match='prior|overlap'):
        tuning.sampling_evidence([row(3321)],[row(3320,99)],selection_seed=3321,calibration_seed=3320,prior=verified)
    forged=copy.deepcopy(proof);forged['strict_key_namespaces']=[]
    publish_json(tmp_path/'forged.json',forged)
    with pytest.raises(ValueError,match='domain|exposure'):
        tuning.verify_prior_domains(file_binding(tmp_path/'forged.json'))
    omitted=copy.deepcopy(proof);omitted['scheduled_exposures']=[]
    publish_json(tmp_path/'omitted.json',omitted)
    with pytest.raises(ValueError,match='phase|exposure|domain'):
        tuning.verify_prior_domains(file_binding(tmp_path/'omitted.json'))
    assert read_verified_json(phase/'progress.json')['pending'] is not None


def test_legacy_baseline_exclusion_joins_config_and_original_git(tmp_path):
    import subprocess,yaml
    from pathlib import Path
    import sec.development_tuning as tuning
    from sec.artifacts import publish_json,canonical_sha256
    from sec.resume import file_binding
    commit='28c91100298efe95670c0b20778fe5fd4dc76c4c'
    config={'baselines':{'qualification':{'seed':3320,'repeats':2}}}
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump(config))
    source={}
    for relative in ('sec/baseline_tuning.py','sec/methods/native_dense.py','sec/random_tape.py'):
        snapshot=tmp_path/Path(relative).name
        snapshot.write_bytes(subprocess.run(['git','show',f'{commit}:{relative}'],check=True,capture_output=True).stdout)
        source[relative]=file_binding(snapshot)
    raw=tmp_path/'legacy.json'
    publish_json(raw,{'identity':{'source_commit':commit,'config_sha256':canonical_sha256(config)},
        'status':'running','models':{'synthetic-model':{'state_provenance':{'references':[{'fixture':'state'}]},
        'candidates':{'native_dense/bfloat16/eager':{'samples':[{'sample_id':0}]}}}}})
    root=tmp_path/'legacy-root.json'
    record={'format':'sec-legacy-baseline-exposure-v1','report':file_binding(raw),
        'configuration':file_binding(path),'source_commit':commit,'source_files':source}
    publish_json(root,record)
    evidence=tuning.prior_domain_record([{'kind':'legacy_baseline','evidence':file_binding(root)}])
    assert evidence['measurements']==[] and len(evidence['strict_key_namespaces'])==1
    assert len(evidence['native_keys'])==2 # original declared schedule, not two completed trials
    assert evidence['exposure_scopes'][0]['timing_eligible'] is False
    with pytest.raises(ValueError,match='prior|overlap'):
        tuning.sampling_evidence([row(3321)],[row(3320,999)],selection_seed=3321,calibration_seed=3320,prior=evidence)
    config['baselines']['qualification']['seed']=3322
    path.write_text(yaml.safe_dump(config));record['configuration']=file_binding(path);publish_json(root,record)
    with pytest.raises(ValueError,match='configuration'):
        tuning.prior_domain_record([{'kind':'legacy_baseline','evidence':file_binding(root)}])
    config['baselines']['qualification']['seed']=3320
    path.write_text(yaml.safe_dump(config));record['configuration']=file_binding(path)
    snapshot=Path(source['sec/methods/native_dense.py']['path']);snapshot.write_text('forged original source')
    record['source_files']['sec/methods/native_dense.py']=file_binding(snapshot);publish_json(root,record)
    with pytest.raises(ValueError,match='Git|source'):
        tuning.prior_domain_record([{'kind':'legacy_baseline','evidence':file_binding(root)}])


def test_historical_exposure_keeps_original_admission_after_source_change(benchmark_orchestration,monkeypatch):
    import json
    from pathlib import Path
    from sec.artifacts import canonical_sha256,publish_json
    from sec.resume import file_binding
    import sec.development_tuning as tuning
    import sec.methods as factory
    case=benchmark_orchestration
    original={'development_tuning.py':file_binding(Path('sec/development_tuning.py'))['sha256']}
    monkeypatch.setattr('sec.runtime_build.source_hashes',lambda:original)
    identity={'source_hashes':original,'checks_sha256':canonical_sha256({})}
    q={'status':'qualified','qualification_id':'retained-'+canonical_sha256(identity),
        'identity':identity,**identity,'checks':{}}
    qualification=case.out/'old-qualification.json';publish_json(qualification,q)
    prepare_model=case.study.prepare_model
    def model(*args,**kwargs):
        asset,oracle,states,meta=prepare_model(*args,**kwargs)
        asset.manifest_path.write_text(json.dumps({'identity':{'bits':6,'group_size':64}}))
        return asset,oracle,states,meta
    monkeypatch.setattr(case.study,'prepare_model',model)
    prepare=factory.prepare_method
    def method(name,asset,config,oracle):
        result=prepare(name,asset,config,oracle);result.config=dict(config);return result
    monkeypatch.setattr(factory,'prepare_method',method)
    from sec.confirm import executable_hashes
    used={('source:' if p.startswith('sec/') else 'schema:')+p:file_binding(Path(p))
          for p in executable_hashes() if p.startswith(('sec/','schemas/'))}
    case.config['pilot']['calibration']={'config_path':'fixture.yaml','tuning':{
        'session_id':'synthetic-historical','seed':3321,'timing_repeats':1,'tapes_per_position':1}}
    grid=tuning._grid(case.config,case.out/'old-grid',{'used_inputs':used,'documents':['doc'],'restart_command':'fixture'},
        qualification,'qwen','selective_gumbel',[{'format':{'bits':6,'group_size':64},'configuration':{
        'rows_per_group':4,'group_indexing':'division','qualification_manifest':str(qualification),
        'qualification_id':q['qualification_id']}}],'parameter_tuning')
    candidate=grid['candidates'][0]
    collection=case.out/'old-collection.json'
    publish_json(collection,{'tuning':{'format_frontier':{'qwen':[]},
        'tuning':{'qwen':{'selective_gumbel':[candidate]}}},'phases':{},'forced':{}})
    monkeypatch.setattr('sec.runtime_build.source_hashes',lambda:{'development_tuning.py':'changed-source'})
    with pytest.raises(ValueError,match='admission/source'):
        tuning.verify_candidate_order(candidate['order_evidence'])
    proof=tuning.prior_domain_record([{'kind':'pilot_collection','evidence':file_binding(collection)}])
    assert len(proof['measurements'])==2 and len(proof['strict_domains'])==1
    record=__import__('sec.artifacts',fromlist=['read_verified_json']).read_verified_json(collection)['tuning']
    cache={};tuning.selection_exposure(record,order_cache=cache,historical=True)
    with pytest.raises(ValueError,match='admission/source'):
        tuning.selection_exposure(record,order_cache=cache)
    _,_,manifest=tuning._verified_phase(candidate['measurements'][0])
    from sec.resume import used_input_entries
    altered=copy.deepcopy(manifest);altered['used_inputs']=copy.deepcopy(used_input_entries(manifest))
    altered['used_inputs']['source:sec/development_tuning.py']['sha256']='0'*64
    bound_method=manifest['method_bindings'][0]
    with pytest.raises(ValueError,match='historical admission source'):
        tuning._historical_configuration('selective_gumbel',bound_method['config'],altered,binding=bound_method)
    q['checks']['changed']=True;publish_json(qualification,q)
    with pytest.raises(ValueError):
        tuning.prior_domain_record([{'kind':'pilot_collection','evidence':file_binding(collection)}])
