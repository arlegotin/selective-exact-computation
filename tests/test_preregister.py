from pathlib import Path
import pytest
from sec.pilot import pilot, fit_dispatch
from sec.preregister import freeze_protocol


def test_protected_pilot_rejected_before_open(tmp_path):
    with pytest.raises(ValueError,match='development'):
        pilot({'pilot':{'partition':'protected','evidence':{'path':'DO_NOT_OPEN'}}},tmp_path)
    assert not list(tmp_path.iterdir())


def test_unresolved_draft_cannot_freeze(tmp_path):
    with pytest.raises(ValueError):
        freeze_protocol(Path('configs/confirmation_draft.yaml'),tmp_path/'missing.json',tmp_path/'protocol')
    assert not (tmp_path/'protocol').exists()


def test_dispatch_uses_complete_paired_costs_even_when_sec_loses():
    rows=tuple(dict(document_id=str(d),state_id=str(d),baseline_us=10.,sec_us=20.,
        dispatch_overhead_us=2.,partition='development',complete=True) for d in range(3))
    fitted=fit_dispatch(rows)
    assert fitted['policy']=='always_dense'
    assert fitted['mean_complete_cost_us']==12.
    assert fitted['training_documents']==3
    with pytest.raises(ValueError):fit_dispatch(({**rows[0],'partition':'protected'},))


@pytest.fixture
def concrete_protocol(tmp_path):
    from sec.artifacts import canonical_sha256
    from sec.assets import file_sha256
    artifact=tmp_path/'evidence';artifact.write_text('verified development evidence fixture')
    secondary=['smol','code','math','hot','body','short_context','long_context','temperature']
    schedule=[dict(contrast_id=c,document_id=d,session_id=s,position='0',tape_id='t',repeat=r,method_id=m)
        for c in ['primary']+secondary for d in ['a','b'] for s in ['s1','s2'] for r in range(2) for m in ['dense','sec']]
    protocol=dict(schema_version=1,phase='confirmatory',protocol_id='fixture',pilot_manifest_sha256='a'*64,
        selected_baseline_id='dense',qualification_id='retained-fixture',sec_config={'bits':6,'group_size':64},
        dispatch={'policy':'always_dense','mean_complete_cost_us':2.,'candidate_mean_costs_us':{'always_dense':2.,'pure_sec':3.},
            'training_documents':2,'policy_class':'constant complete-cost wrapper','training_sha256':'a'*64},
        counts={'documents':2,'positions_per_document':{'a':1,'b':1},'tapes_per_position':1,'timing_repeats':2,'sessions':2},
        session_weights={'s1':.5,'s2':.5},primary={'model':'qwen','batch_size':1,'temperature_f32_bits':'0x3f800000','regime':'varied','support':'full_softmax'},
        analysis={'protocol_id':'fixture','input_sha256':'a'*64,'baseline_id':'dense','sec_id':'sec','session_ids':['s1','s2'],
            'primary_id':'primary','secondary_ids':secondary,'population_documents':62,'schedule':schedule,
            'schedule_sha256':canonical_sha256(schedule),'bootstrap_resamples':9999,'bootstrap_seed':71,'alpha':.05,
            'inference':'model_based_fixed_sessions'},
        secondary_roles={c:'primary_gated_holm' for c in secondary},
        assumptions={'document_distribution':'exchangeable WikiText-style benchmark document vectors','independence':'independent document vectors conditional on measured sessions',
            'moment':'regular finite variance mean','finite_census':'realized statistic only; bootstrap is model-based, no FPC','weighting':'repeat/tape/position/session/document equal nested means',
            'interval':'basic error inverted_cdf log-ratio','test':'two-sided add-one conservative ties','rng':'numpy PCG64','reduction':'float64 fsum sorted keys'},
        exclusions={'external_failures':[],'thermal':'retain','unresolved':'unfinished; retain effort and resume original draw'},
        tail={'rationale':'independent fresh tapes per state; no pooling','cost_assumption':'observed stress maximum is scenario, not upper bound',
            'sensitivity_costs_us':[10.,20.],'incidence_artifact':str(artifact)},
        calibration={'evidence':str(artifact),'absolute_resolutions_us':[1.,10.],'warmup':'one completed call per graph/shape',
            'endpoint_tolerance_us':.1,'log_ratio_tolerance':.001,'bootstrap_stable':True,'count_rationale':'pilot variance and finite census',
            'session_order':['s1','s2'],'positions_policy':'all stored eligible positions','random_tape_allocation':'unique model/document/position/tape IDs; repeat/session replay'},
        contexts={'short_tokens':128,'long_tokens':512,'fit_memory_evidence':str(artifact),'small_batch_admitted':False},
        artifact_hashes={str(artifact):file_sha256(artifact)})
    protocol['contrasts']={c:{'model':'smol' if c=='smol' else 'qwen',
        'dataset':'humaneval' if c=='code' else 'gsm8k' if c=='math' else 'wikitext',
        'regime':'hot' if c=='hot' else 'body_interleaved' if c=='body' else 'varied',
        'temperature_f32_bits':'0x3f333333' if c=='temperature' else '0x3f800000','batch_size':1,
        'context_tokens':128 if c=='short_context' else 512 if c=='long_context' else 'all_eligible',
        'population_documents':129 if c=='code' else 1319 if c=='math' else 62,
        'inference_role':'primary' if c=='primary' else 'primary_gated_holm','comparison_role':'strict_same_tape',
        'baseline_id':'dense','sec_id':'sec','definition_rationale':'one declared family-specific contrast, no Cartesian product'} for c in ['primary']+secondary}
    protocol['analysis']['contrast_methods']={c:{k:v[k] for k in ['baseline_id','sec_id','comparison_role']} for c,v in protocol['contrasts'].items()}
    from sec.pilot_calibration import warmup_rule
    protocol['calibration']['warmup_rule']=warmup_rule(10.)
    from sec.method_order import order_rule,ordered_protocol_schedule
    protocol['calibration']['method_order']=order_rule(71)
    protocol['analysis']['schedule']=ordered_protocol_schedule(schedule,protocol['analysis']['contrast_methods'],order_rule(71))
    protocol['analysis']['schedule_sha256']=canonical_sha256(protocol['analysis']['schedule'])
    protocol['analysis']['tail_scenarios']=[{
        'name':'declared-primary-stress','scope':{'contrast_id':'primary','model':'qwen',
            'sec_config':{'bits':6,'group_size':64},'temperature_f32_bits':'0x3f800000'},
        'state_ids':[canonical_sha256([d,'0']) for d in ['a','b']],
        'state_weights':[.5,.5],'probability_upper':[.1,.2],'additional_sec_cost_us':[10.,20.],
        'incidence_artifact_sha256':file_sha256(artifact),
        'probability_interpretation':'pointwise_statewise_conditional_not_joint',
        'transfer_assumption':'Conditional sensitivity assumes these development incidence limits transfer to the declared primary states; no protected incidence is inferred.',
        'cost_interpretation':'additional_sec_cost_baseline_fixed_scenario_not_bound'}]
    return protocol



def test_valid_protocol_and_missing_required_fields(concrete_protocol):
    from sec.preregister import validate_protocol
    import copy
    validate_protocol(concrete_protocol)
    for field in ['counts','qualification_id','selected_baseline_id','exclusions','tail','dispatch','artifact_hashes']:
        bad=copy.deepcopy(concrete_protocol);bad.pop(field)
        with pytest.raises(ValueError):validate_protocol(bad)
    for key in ['documents','timing_repeats','sessions']:
        bad=copy.deepcopy(concrete_protocol);bad['counts'].pop(key)
        with pytest.raises(ValueError):validate_protocol(bad)


def test_protocol_rejects_counts_weights_and_placeholder(concrete_protocol):
    from sec.preregister import validate_protocol
    import copy
    for edit in [lambda p:p['counts'].update(documents=3),lambda p:p['session_weights'].update(s1=.9),
                 lambda p:p.update(qualification_id='pilot_output'),lambda p:p['tail'].update(rationale='')]:
        bad=copy.deepcopy(concrete_protocol);edit(bad)
        with pytest.raises(ValueError):validate_protocol(bad)


def test_cli_exposes_pilot_and_freeze(monkeypatch,capsys):
    import sys
    from sec.__main__ import main
    monkeypatch.setattr(sys,'argv',['sec','--help'])
    with pytest.raises(SystemExit) as result:main()
    assert result.value.code==0
    output=capsys.readouterr().out
    assert 'freeze-protocol' in output and 'pilot' in output


def test_source_order_gate_requires_all_real_executables(tmp_path):
    from sec.preregister import _source_order_gate
    from sec.artifacts import publish_json
    from sec.resume import file_binding
    path=tmp_path/'stage.json';publish_json(path,{'phase':'13A','status':'source_ready','reviewed':True,'source_commit':'a'*40,'source_hashes':{'fake.py':'a'*64}})
    with pytest.raises(ValueError,match='executable'):_source_order_gate({'13A':file_binding(path)})


def test_protocol_binds_named_calibration_artifacts(concrete_protocol):
    from sec.preregister import validate_protocol
    concrete_protocol['calibration']['evidence']='unbound-development.json'
    with pytest.raises(ValueError,match='bound'):validate_protocol(concrete_protocol)


@pytest.fixture
def freeze_case(concrete_protocol,tmp_path,monkeypatch):
    import copy,json,yaml
    import sec.preregister as prereg
    from sec.artifacts import publish_json
    from sec.assets import file_sha256
    from sec.resume import file_binding
    from sec.runtime_build import source_hashes
    admission=tmp_path/'qualification.json'
    admission.write_text(json.dumps({'status':'qualified','qualification_id':'retained-fixture','source_hashes':source_hashes()}))
    p=copy.deepcopy(concrete_protocol)
    evidence=next(iter(p['artifact_hashes']))
    p['analysis']['measurement_roles']={c:'complete_body_step' if c=='body' else 'complete_head' for c in p['contrasts']}
    for c,definition in p['contrasts'].items():definition.update(measurement_role=p['analysis']['measurement_roles'][c],endpoint='complete body step' if c=='body' else 'complete head')
    p['runner']={'mode':'protected','owner':'component','study_id':'freeze-fixture','rng_seed':71,'run_binding':str(tmp_path/'binding.json'),
        'collection_roots':{'component':str(tmp_path/'component'),'decode':str(tmp_path/'decode')},'used_inputs':{'fixture':file_binding(Path(evidence))},
        'contrasts':{c:{**{k:evidence for k in ('state_manifest','model_manifest','sketch_manifest','admission_manifest','warmup_state_manifest')},
            'certificate_id':'residual-fixture','method_configs':{'dense':{},'sec':{}},'collector':'integrated_decode' if c=='body' else 'component_head'} for c in p['contrasts']}}
    p['runner']['contrasts']['body']['decode_workload']={'kind':'body_interleaved','max_new_tokens':1,'context_limit':8192,'prefill_chunk_lengths':[128],'eos_token_ids':[0],'cache_policy':'fresh_full_kv','instrumentation':'separate_correctness_pass'}
    sketch=tmp_path/'selected-sketch.json'
    sketch.write_text(json.dumps({'identity':p['sec_config'],'certificate_id':'residual-fixture'}))
    p['runner']['used_inputs']['selected_sketch']=file_binding(sketch)
    for contrast,spec in p['runner']['contrasts'].items():
        spec['sketch_manifest']=str(sketch)
        p['contrasts'][contrast]['sec_config']=copy.deepcopy(p['sec_config'])
    p['contrasts']['body']['endpoint']='complete_body_step:body_interleaved'
    pilot={'phase':'final_development_pilot','freeze_ready':True,'authorizes_protected':False,'used_inputs':{},'admission':file_binding(admission),
        'resolved_design':{'bootstrap_seed':71},'result':{'selected':{'qwen':{'baseline_id':'dense','sec_config':p['sec_config'],'dispatch':p['dispatch']}},
        'method_order':p['calibration']['method_order'],'warmup':{'trend_rule':p['calibration']['warmup_rule']},'calibration':{'qwen':{'bootstrap':{'resamples':9999,'stable':True,'endpoint_tolerance_us':.1,'log_ratio_tolerance':.001},
            'precision':[{'documents':2,'half_width_us':1.},{'documents':2,'half_width_us':10.}],
            'timing_repeat_plan':{'repeats':2}}}}}
    pilotpath=tmp_path/'pilot.json';publish_json(pilotpath,pilot);p['pilot_manifest_sha256']=file_sha256(pilotpath)
    config=yaml.safe_load(Path('configs/confirmation_draft.yaml').read_text())
    config['confirmation']['locked_protocols']={'component':p,'decode':copy.deepcopy(p),'source_ready_evidence':{x:file_binding(admission) for x in ['13A','14A','16A']}}
    config['confirmation']['locked_protocols']['decode']['runner']['owner']='decode'
    from test_replication import replication_fixture
    config['confirmation']['locked_protocols']['replication']=replication_fixture(p,tmp_path)
    config['missing_fields'].pop('confirmation.locked_protocols')
    draft=tmp_path/'draft.yaml';draft.write_text(yaml.safe_dump(config))
    # External reviewed-stage records and clean Git state are independently
    # tested gates; here exercise real schema/selection/evidence/output behavior.
    monkeypatch.setattr(prereg,'_source_order_gate',lambda bindings:None)
    # Real physical tuning/minimum verification has its own journal fixtures.
    monkeypatch.setattr('sec.development_tuning.validate_pilot_tuning',lambda pilot:None)
    for model in ('qwen','smol'):
        pilot['result']['selected'].setdefault(model,{'sec_config':p['sec_config'],'baseline_id':'dense'})['method_configs']={'dense':{},'sec':{}}
    publish_json(pilotpath,pilot)
    for role in ('component','decode','replication'):
        config['confirmation']['locked_protocols'][role]['pilot_manifest_sha256']=file_sha256(pilotpath)
    draft.write_text(yaml.safe_dump(config))
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    return config,draft,pilotpath,tmp_path/'protocols'


def test_freeze_writes_both_protocols_without_protected_authorization(freeze_case):
    _,draft,pilot,out=freeze_case
    result=freeze_protocol(draft,pilot,out)
    assert result['status']=='protocols_frozen' and not result['authorizes_protected']
    assert (out/'confirmatory.yaml').is_file() and (out/'decode_confirmatory.yaml').is_file()


def test_freeze_cannot_override_calibrated_bootstrap(freeze_case):
    import yaml
    config,draft,pilot,out=freeze_case
    config['confirmation']['locked_protocols']['component']['analysis']['bootstrap_resamples']=100
    draft.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='calibrat'):freeze_protocol(draft,pilot,out)
    assert not out.exists()


def test_rehearsal_never_freezes(freeze_case):
    import yaml
    from sec.artifacts import read_verified_json,publish_json
    from sec.assets import file_sha256
    config,draft,pilot,out=freeze_case
    value=read_verified_json(pilot);value['phase']='development_rehearsal';publish_json(pilot,value)
    for p in ['component','decode']:config['confirmation']['locked_protocols'][p]['pilot_manifest_sha256']=file_sha256(pilot)
    draft.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='rehearsal'):freeze_protocol(draft,pilot,out)
    assert not out.exists()


def test_frozen_contrasts_are_concrete_and_not_contradictory(concrete_protocol):
    import copy
    from sec.preregister import validate_protocol
    for edit in [lambda p:p.pop('contrasts'),lambda p:p['contrasts']['temperature'].update(temperature_f32_bits='0x3f800000'),
        lambda p:p['contrasts']['smol'].update(model='qwen'),lambda p:p['analysis']['contrast_methods']['smol'].update(baseline_id='different')]:
        bad=copy.deepcopy(concrete_protocol);edit(bad)
        with pytest.raises(ValueError):validate_protocol(bad)


def test_freeze_validates_secondary_pairing(concrete_protocol):
    from sec.preregister import validate_protocol
    from sec.artifacts import canonical_sha256
    schedule=concrete_protocol['analysis']['schedule'];schedule.pop()
    concrete_protocol['analysis']['schedule_sha256']=canonical_sha256(schedule)
    with pytest.raises(ValueError,match='unpaired'):validate_protocol(concrete_protocol)


@pytest.mark.parametrize('mutation',['seed','order','split'])
def test_frozen_schedule_must_match_actual_seeded_contiguous_order(concrete_protocol,mutation):
    from sec.preregister import validate_protocol
    from sec.artifacts import canonical_sha256
    p=concrete_protocol;schedule=p['analysis']['schedule']
    if mutation=='seed':p['calibration']['method_order']['seed']+=1
    elif mutation=='order':schedule[0],schedule[1]=schedule[1],schedule[0]
    else:schedule[1],schedule[2]=schedule[2],schedule[1]
    p['analysis']['schedule_sha256']=canonical_sha256(schedule)
    with pytest.raises(ValueError):validate_protocol(p)


def test_freeze_cannot_change_development_order_seed(freeze_case):
    import yaml
    from sec.method_order import ordered_protocol_schedule
    from sec.artifacts import canonical_sha256
    config,draft,pilot,out=freeze_case
    p=config['confirmation']['locked_protocols']['component'];p['calibration']['method_order']['seed']+=1
    p['analysis']['schedule']=ordered_protocol_schedule(p['analysis']['schedule'],p['analysis']['contrast_methods'],p['calibration']['method_order'])
    p['analysis']['schedule_sha256']=canonical_sha256(p['analysis']['schedule'])
    draft.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError,match='order'):freeze_protocol(draft,pilot,out)


@pytest.mark.parametrize('missing',['method_order','pairing'])
def test_order_and_pairing_rule_are_required_before_freeze(concrete_protocol,missing):
    from sec.preregister import validate_protocol
    if missing=='method_order':concrete_protocol['calibration'].pop('method_order')
    else:concrete_protocol['calibration']['warmup_rule'].pop('pairing')
    with pytest.raises(ValueError):validate_protocol(concrete_protocol)


def test_strict_frozen_protocol_reaches_bound_nonempty_tail_sensitivity(freeze_case):
    import yaml
    from sec.analysis import analyze_paired
    from sec.artifacts import canonical_sha256
    from sec.preregister import validate_protocol
    _,draft,pilot,out=freeze_case
    freeze_protocol(draft,pilot,out)
    frozen=yaml.safe_load((out/'confirmatory.yaml').read_text())
    validate_protocol(frozen)
    p=frozen['analysis']
    rows=tuple({**cell,'protocol_id':p['protocol_id'],'input_sha256':p['input_sha256'],
        'workload_role':p.get('measurement_roles',{}).get(cell['contrast_id'],'complete_head'),'status':'complete','correct':True,'partial_effort':False,
        'elapsed_us':10. if cell['method_id']=='dense' else 7.,'elapsed_lower_us':0.,
        'lineage_sha256':canonical_sha256(cell)} for cell in p['schedule'])
    result=analyze_paired(rows,p)
    assert result['primary_effect_us']==3.
    assert len(result['tail_sensitivity'])==1
    scenario=result['tail_sensitivity'][0]
    assert scenario['penalty_us']==pytest.approx(2.5)
    assert scenario['effect_us']==pytest.approx(.5)
    assert scenario['scenario_sha256']==canonical_sha256(p['tail_scenarios'][0])


@pytest.mark.parametrize('mutation',[
    'missing','empty','unequal','negative_weight','wrong_weights','nan','infinite','bad_probability',
    'negative_cost','unlisted_cost','unused_cost','wrong_artifact','artifact_mutation','wrong_state',
    'duplicate_state','duplicate_name','wrong_model','wrong_format','wrong_temperature',
    'wrong_contrast','empty_transfer','joint_claim','empty_ids','boolean_number'])
def test_strict_tail_scenario_rejects_unbound_or_invalid_assumptions(concrete_protocol,mutation):
    import copy
    from sec.preregister import validate_protocol
    p=copy.deepcopy(concrete_protocol);s=p['analysis']['tail_scenarios'][0]
    if mutation=='missing':p['analysis'].pop('tail_scenarios')
    elif mutation=='empty':p['analysis']['tail_scenarios']=[]
    elif mutation=='unequal':s['probability_upper'].pop()
    elif mutation=='negative_weight':s['state_weights']=[-.5,1.5]
    elif mutation=='wrong_weights':s['state_weights']=[.25,.75]
    elif mutation=='nan':s['probability_upper'][0]=float('nan')
    elif mutation=='infinite':s['additional_sec_cost_us'][0]=float('inf')
    elif mutation=='bad_probability':s['probability_upper'][0]=1.1
    elif mutation=='negative_cost':s['additional_sec_cost_us'][0]=-1.
    elif mutation=='unlisted_cost':s['additional_sec_cost_us'][0]=100.
    elif mutation=='unused_cost':p['tail']['sensitivity_costs_us'].append(100.)
    elif mutation=='wrong_artifact':s['incidence_artifact_sha256']='b'*64
    elif mutation=='artifact_mutation':Path(p['tail']['incidence_artifact']).write_text('changed bytes')
    elif mutation=='wrong_state':s['state_ids'][0]='b'*64
    elif mutation=='duplicate_state':s['state_ids'][1]=s['state_ids'][0]
    elif mutation=='duplicate_name':p['analysis']['tail_scenarios'].append(copy.deepcopy(s))
    elif mutation=='wrong_model':s['scope']['model']='smol'
    elif mutation=='wrong_format':s['scope']['sec_config']['bits']=4
    elif mutation=='wrong_temperature':s['scope']['temperature_f32_bits']='0x3f333333'
    elif mutation=='wrong_contrast':s['scope']['contrast_id']='smol'
    elif mutation=='empty_transfer':s['transfer_assumption']=''
    elif mutation=='joint_claim':s['probability_interpretation']='joint_workload_bound'
    elif mutation=='empty_ids':s['state_ids']=[]
    else:s['probability_upper'][0]=True
    with pytest.raises(ValueError):validate_protocol(p)


def test_tail_weights_follow_document_then_position_primary_aggregation(concrete_protocol):
    import copy
    from sec.artifacts import canonical_sha256
    from sec.method_order import ordered_protocol_schedule
    from sec.preregister import validate_protocol
    p=concrete_protocol;a=p['analysis'];original=a['schedule']
    a['schedule']=original+[{**r,'position':'1'} for r in original if r['contrast_id']=='primary' and r['document_id']=='b']
    a['schedule']=ordered_protocol_schedule(a['schedule'],a['contrast_methods'],p['calibration']['method_order'])
    a['schedule_sha256']=canonical_sha256(a['schedule']);p['counts']['positions_per_document']['b']=2
    s=a['tail_scenarios'][0]
    s.update(state_ids=[canonical_sha256([d,pos]) for d,pos in [('a','0'),('b','0'),('b','1')]],
        state_weights=[.5,.25,.25],probability_upper=[.1,.2,.3],additional_sec_cost_us=[10.,20.,20.])
    validate_protocol(p)
    from sec.analysis import analyze_paired
    assert analyze_paired((),a)['tail_sensitivity'][0]['penalty_us']==3.
    shuffled=copy.deepcopy(p);permuted=shuffled['analysis']['tail_scenarios'][0]
    for key in ('state_ids','state_weights','probability_upper','additional_sec_cost_us'):
        permuted[key]=[permuted[key][index] for index in (2,0,1)]
    validate_protocol(shuffled)
    assert analyze_paired((),shuffled['analysis'])['tail_sensitivity'][0]['penalty_us']==3.
    bad=copy.deepcopy(p);bad['analysis']['tail_scenarios'][0]['state_weights']=[1/3]*3
    with pytest.raises(ValueError,match='weight'):validate_protocol(bad)


@pytest.fixture
def overlapping_session_positions(concrete_protocol):
    from sec.artifacts import canonical_sha256
    from sec.method_order import ordered_protocol_schedule
    p=concrete_protocol;a=p['analysis'];original=a['schedule']
    extra=[{**row,'position':'1' if row['session_id']=='s1' else '2'}
           for row in original if row['contrast_id']=='primary' and row['document_id']=='b']
    a['schedule']=ordered_protocol_schedule(original+extra,a['contrast_methods'],p['calibration']['method_order'])
    a['schedule_sha256']=canonical_sha256(a['schedule'])
    p['counts']['positions_per_document']['b']=2
    p['tail']['sensitivity_costs_us']=[20.]
    a['tail_scenarios'][0].update(
        state_ids=[canonical_sha256([d,pos]) for d,pos in [('a','0'),('b','0'),('b','1'),('b','2')]],
        state_weights=[.5,.25,.125,.125],probability_upper=[0.,1.,0.,0.],
        additional_sec_cost_us=[20.]*4)
    return p


def test_overlapping_session_sensitivity_matches_actual_analyzer_counterfactual(overlapping_session_positions):
    from sec.analysis import analyze_paired
    from sec.artifacts import canonical_sha256
    from sec.preregister import validate_protocol
    p=overlapping_session_positions;a=p['analysis']
    validate_protocol(p)
    rows=tuple({**cell,'protocol_id':a['protocol_id'],'input_sha256':a['input_sha256'],
        'workload_role':'complete_head','status':'complete','correct':True,'partial_effort':False,
        'elapsed_us':100. if cell['method_id']=='dense' else 90.,'elapsed_lower_us':0.,
        'lineage_sha256':canonical_sha256(cell)} for cell in a['schedule'])
    counterfactual=tuple({**row,'elapsed_us':row['elapsed_us']+20.}
        if (row['contrast_id'],row['document_id'],row['position'],row['method_id'])==('primary','b','0','sec')
        else row for row in rows)
    original=analyze_paired(rows,a);changed=analyze_paired(counterfactual,a)
    penalty=original['tail_sensitivity'][0]['penalty_us']
    assert original['primary_effect_us']==10.
    assert changed['primary_effect_us']==5.
    assert penalty==original['primary_effect_us']-changed['primary_effect_us']==5.
    assert original['tail_sensitivity'][0]['effect_us']==changed['primary_effect_us']


def test_overlapping_session_positions_reject_union_weights(overlapping_session_positions):
    from sec.preregister import validate_protocol
    p=overlapping_session_positions
    p['analysis']['tail_scenarios'][0]['state_weights']=[.5,1/6,1/6,1/6]
    with pytest.raises(ValueError,match='weight'):validate_protocol(p)


def test_dispatch_accepts_direct_wrapper_only_costs_with_document_equal_weights():
    rows=tuple({'document_id':d,'dense_wrapper_us':a,'sec_wrapper_us':b,
                'partition':'development','complete':True}
               for d,a,b in [('a',1.,10.),('a',1.,10.),('b',21.,2.)])
    fitted=fit_dispatch(rows)
    assert fitted['candidate_mean_costs_us']=={'always_dense':11.,'pure_sec':6.}
    assert fitted['policy']=='pure_sec' and fitted['training_documents']==2
