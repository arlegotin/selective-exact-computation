"""R18 independent choices, retained physical phases and frozen propagation."""
import copy
import pytest
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.resume import file_binding
from test_preregister import concrete_protocol, freeze_case


def test_freeze_rejects_changed_selected_method_before_publication(freeze_case):
    import yaml
    from sec.preregister import freeze_protocol
    config, draft, pilot_path, out = freeze_case
    pilot = read_verified_json(pilot_path)
    # Every model has a real, independently selected setting. No primary-Qwen
    # shortcut may authorize a changed secondary/decode/replication setting.
    for model in {'qwen', 'smol'}:
        pilot['result']['selected'].setdefault(model, {})['method_configs'] = {
            'dense': {'rows_per_group': 8 if model == 'qwen' else 2},
            'sec': {'rows_per_group': 1 if model == 'qwen' else 4}}
    publish_json(pilot_path, pilot)
    for view in ('component', 'decode', 'replication'):
        protocol = config['confirmation']['locked_protocols'][view]
        protocol['pilot_manifest_sha256'] = file_binding(pilot_path)['sha256']
        for contrast, spec in protocol['runner']['contrasts'].items():
            model = protocol['contrasts'][contrast]['model']
            spec['method_configs'] = copy.deepcopy(pilot['result']['selected'][model]['method_configs'])
    for view in ('component', 'decode', 'replication'):
        protocol = config['confirmation']['locked_protocols'][view]
        for spec in protocol['runner']['contrasts'].values():
            spec['method_configs']['sec']['rows_per_group'] = 2
    draft.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='selected.*configuration|configuration.*selected'):
        freeze_protocol(draft, pilot_path, out)
    assert not out.exists()


def test_candidate_cost_preserves_document_and_session_weights():
    from sec.report_evidence import tuning_cost
    # A has one position, B has nine; s2 has more repeats. Correct cost is
    # (mean(2,6) + mean(20,40))/2 = 17, not a pooled row mean.
    rows = [dict(method_id='selective_gumbel', document_id=doc,
                 session_id=session, position=pos, tape_index=0, repeat=rep,
                 elapsed_ns=cost*1000)
            for doc, positions in [('A',1), ('B',9)]
            for session, repeats in [('s1',1), ('s2',3)]
            for pos in range(positions) for rep in range(repeats)
            for cost in [{('A','s1'):2, ('A','s2'):6, ('B','s1'):20, ('B','s2'):40}[doc,session]]]
    assert tuning_cost(rows, 'selective_gumbel') == 17


def test_independent_minimum_is_per_model_and_method_with_hash_ties():
    import sec.pilot as pilot
    assert hasattr(pilot, 'select_tuning_candidates'), 'pilot lacks independent configuration selection'
    from sec.report_evidence import tuning_cost
    def cost(method, rows, best):
        observations=[dict(method_id=method,document_id=d,session_id=session,position=p,repeat=0,tape_index=0,
            elapsed_ns=1000*((2 if d=='short' else 30) if rows==best else (40 if d=='short' else 1))+offset)
            for d,count in [('short',1),('long',9)] for p in range(count)
            for session,offset in [('s1',0),('s2',10000)]]
        return tuning_cost(observations,method)
    tuning = {}
    expected = {'qwen': {'dense_certified':8, 'dense_fused':2, 'selective_gumbel':1},
                'smol': {'dense_certified':2, 'dense_fused':1, 'selective_gumbel':4}}
    for model, methods in expected.items():
        tuning[model] = {}
        for method, best in methods.items():
            tuning[model][method] = [
                {'configuration': {'rows_per_group':rows}, 'mean_complete_cost_us': cost(method,rows,best),
                 'eligible':True, 'measurements':[{'path':f'{model}/{method}/{rows}', 'sha256':'a'*64}]}
                for rows in (1,2,4,8)]
    selected = pilot.select_tuning_candidates(tuning)
    assert {model:{m:v['configuration']['rows_per_group'] for m,v in methods.items()}
            for model,methods in selected.items()} == expected
    choices = tuning['qwen']['selective_gumbel']
    for c in choices:c['mean_complete_cost_us'] = 10
    tied = pilot.select_tuning_candidates(tuning)['qwen']['selective_gumbel']
    assert tied['configuration'] == min((c['configuration'] for c in choices),key=canonical_sha256)
    choices[0]['eligible'] = False
    with pytest.raises(ValueError, match='unfinished|ineligible'):
        pilot.select_tuning_candidates(tuning)

from test_benchmark import benchmark_orchestration


def test_selected_settings_reach_real_warmup_forced_and_wrapper_journals(benchmark_orchestration, monkeypatch):
    import json
    import sec.methods as factory
    import sec.development_tuning as tuning
    from sec.pilot_measurement import collect_development
    case=benchmark_orchestration
    path=__import__('pathlib').Path(case.config['pilot']['measurement']['state_manifest'])
    path.write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['doc']}}))
    case.config['pilot']['calibration']={'document_ids':['doc'],'session_ids':['s1'],'models':['qwen'],
        'formats':[{'bits':6,'group_size':64}],'baseline_candidates':['dense_certified','dense_fused'],
        'config_path':'fixture.yaml','timing_repeats':2,'tapes_per_position':2,'force_slow_paths':True,
        'tuning':{'version':'staged-independent-v1','profile':'full_grid'}}
    configs={'dense_certified':{'rows_per_group':8},'dense_fused':{'rows_per_group':2},
             'selective_gumbel':{'rows_per_group':1,'group_indexing':'shift'}}
    monkeypatch.setattr(tuning,'collect_tuning',lambda *a,**kw:{'status':'complete','method_configs':{'qwen':configs},
        'selected_formats':{'qwen':{'bits':6,'group_size':64}}})
    prepare=factory.prepare_method
    owned=[]
    class Runtime:
        method_binding_id='fixture-owned-target'
        def __init__(self):self.closes=0;owned.append(self)
        def close(self):self.closes+=1
    def prepared(name,asset,config,oracle):
        method=prepare(name,asset,config,oracle);method.config=dict(config);method.runtime=Runtime();return method
    monkeypatch.setattr(factory,'prepare_method',prepared)
    original_resource=case.study.resources
    def resource(*args,**kwargs):
        runtimes=kwargs['runtimes']
        return {**original_resource(*args,**kwargs),'distinct_live_runtimes':len({id(r) for r in runtimes})}
    monkeypatch.setattr(case.study,'resources',resource)
    result=collect_development(case.config,case.out)
    assert result['status']=='complete'
    assert all(r.closes==1 for r in owned)
    assert all(p['resources']['distinct_live_runtimes']==3 for p in result['phases'].values())
    manifests=list(case.out.rglob('resume.json'))
    assert any('forced' in str(path) for path in manifests)
    assert any('warmup-trend' in str(path) for path in manifests)
    for path in manifests:
        manifest=read_verified_json(path)
        for binding in manifest['method_bindings']:
            name=binding['method_id'].removeprefix('constant_dispatch/')
            if name=='dispatched_selective_gumbel':name='selective_gumbel'
            assert binding['config']['rows_per_group']==configs[name]['rows_per_group']
            if name=='selective_gumbel':assert binding['config']['group_indexing']=='shift'


@pytest.mark.parametrize('sampling_seed', [None, 3321])
def test_physical_candidate_cycle_retains_order_and_rejects_reused_phase(benchmark_orchestration, monkeypatch, sampling_seed):
    from sec.development_tuning import _grid
    from sec.confirm import executable_hashes
    import sec.methods as factory
    case=benchmark_orchestration
    original_model=case.study.prepare_model
    def model(*args,**kwargs):
        import json
        asset,oracle,states,meta=original_model(*args,**kwargs)
        asset.manifest_path.write_text(json.dumps({'identity':{'bits':6,'group_size':64}}))
        return asset,oracle,states,meta
    monkeypatch.setattr(case.study,'prepare_model',model)
    case.config['pilot']['calibration']={'config_path':'fixture.yaml', 'tuning':{
        'session_id':'tuning-only','timing_repeats':1,'tapes_per_position':1}}
    if sampling_seed is not None:
        case.config['pilot']['calibration']['tuning']['seed']=sampling_seed
    original=factory.prepare_method
    def prepared(name,asset,config,oracle):
        result=original(name,asset,config,oracle);result.config=dict(config);return result
    monkeypatch.setattr(factory,'prepare_method',prepared)
    used={('source:' if p.startswith('sec/') else 'schema:')+p:file_binding(__import__('pathlib').Path(p))
          for p in executable_hashes() if p.startswith(('sec/','schemas/'))}
    identity={'used_inputs':used,'documents':['doc'],'restart_command':'fixture-resume'}
    candidates=[{'format':{'bits':6,'group_size':64},'configuration':{'rows_per_group':r}} for r in (1,8)]
    result=_grid(case.config,case.out,identity,__import__('pathlib').Path(case.config['pilot']['measurement']['table_manifest']),
                 'qwen','dense_certified',candidates,'parameter_tuning')
    assert result['status']=='complete'
    actual_seeds={member['rng_seed'] for path in case.out.rglob('resume.json')
                  for block in read_verified_json(path)['blocks'] for member in block}
    assert actual_seeds == {case.config['pilot']['measurement']['seed'] if sampling_seed is None else 3321}
    assert all(len(c['measurements'])==2 for c in result['candidates'])
    assert all('order_evidence' in c for c in result['candidates']), 'physical Latin ordering lacks a verified join'
    from sec.development_tuning import verify_candidate_order
    verify_candidate_order(result['candidates'][0]['order_evidence'])
    order=read_verified_json(__import__('pathlib').Path(result['candidates'][0]['order_evidence']['path']))
    entries=list(order['phases'].values())
    entries[1]['measurement']=entries[0]['measurement']
    tampered=case.out/'reused-order.json';publish_json(tampered,order)
    with pytest.raises(ValueError,match='phase|order|slot'):
        verify_candidate_order(file_binding(tampered))


def test_effective_defaults_cannot_manufacture_distinct_candidates():
    from sec.report_evidence import tuning_configuration
    for method in ('dense_certified','dense_fused','selective_gumbel'):
        explicit={'rows_per_group':4}
        if method=='selective_gumbel':explicit['group_indexing']='division'
        assert tuning_configuration(method,{},effective=True) == tuning_configuration(method,explicit,effective=True)
        with pytest.raises(ValueError,match='unknown|irrelevant'):
            tuning_configuration(method,{**explicit,'candidate_label':'fake independent setting'},effective=True)
    with pytest.raises(ValueError,match='unknown|irrelevant'):
        tuning_configuration('dense_fused',{'group_indexing':'shift'},effective=True)


def test_tuning_summary_cannot_replace_actual_measured_minimum(tmp_path,monkeypatch):
    from sec.development_tuning import candidate_grid,verify_tuning_selection
    import sec.report_evidence as evidence
    # The physical reader has separate real-journal coverage above. Here its
    # returned complete costs disagree with a forged summary/selected map.
    fmt={'bits':6,'group_size':64};methods=('native_dense','dense_certified','dense_fused','selective_gumbel')
    tuning={};configs={};selected={}
    for method in methods:
        grid=candidate_grid(method,{},rehearsal=True)
        tuning[method]=[{'configuration':c,'format':fmt,'measurements':[{'path':'physical','sha256':'a'*64}],
            'order_evidence':{'path':'ordered','sha256':'b'*64},'mean_complete_cost_us':1.,'eligible':True} for c in grid]
        configs[method]=grid[-1];selected[method]=canonical_sha256(grid[-1])
    record={'format':'sec-development-tuning-v1','status':'complete','selection_rule':'minimum_complete_document_session_mean_v1',
        'profile':'rehearsal_subset','tuning':{'qwen':tuning},'selected':{'qwen':selected},'method_configs':{'qwen':configs},
        'selected_formats':{'qwen':fmt},'format_frontier':{'qwen':[{'format':fmt}]}}
    path=tmp_path/'tuning.json';publish_json(path,record)
    def physical(model,method,item,**kw):
        first=candidate_grid(method,{},rehearsal=True)[0]
        return {'cost':1. if item['configuration']==first else 100.,'schedule_sha256':'matched'}
    monkeypatch.setattr(evidence,'tuning_candidate',physical)
    with pytest.raises(ValueError,match='selected configuration.*measured minimum'):
        verify_tuning_selection(file_binding(path))


@pytest.mark.parametrize('collector', ['calibration','focused_warmup','tuning'])
def test_closed_owner_releases_previous_original_adapter_before_next_prepare(benchmark_orchestration, monkeypatch, collector):
    import json,weakref
    from pathlib import Path
    import sec.methods as factory
    from sec.pilot_measurement import collect_development,rehearse_warmup
    from sec.development_tuning import _grid
    from sec.confirm import executable_hashes
    case=benchmark_orchestration
    Path(case.config['pilot']['measurement']['state_manifest']).write_text(json.dumps({
        'split':'development','identity':{'selected_document_ids':['doc']}}))
    case.config['pilot']['partition']='development_only'
    design={'document_ids':['doc'],'session_ids':['s1','s2'],'models':['qwen','smol'],
        'formats':[{'bits':6,'group_size':64}],'baseline_candidates':['dense_certified'],
        'config_path':'fixture.yaml','timing_repeats':2,'tapes_per_position':2,
        'absolute_resolutions_us':[1000.],'force_slow_paths':False}
    case.config['pilot']['calibration']=design
    previous=[];prepare_model=case.study.prepare_model
    class Oracle:pass
    class Runtime:
        method_binding_id='fixture-owned-target'
        def __init__(self,oracle):self.source_oracle=oracle
        def close(self):pass # Real close releases the native handle, not source refs.
    def model(*args,**kwargs):
        assert not previous or previous[-1]() is None, 'previous original adapter retained into next preparation'
        asset,_,states,meta=prepare_model(*args,**kwargs)
        asset.manifest_path.write_text(json.dumps({'identity':{'bits':6,'group_size':64}}))
        oracle=Oracle();oracle.runtime=Runtime(oracle);previous.append(weakref.ref(oracle))
        return asset,oracle,states,meta
    monkeypatch.setattr(case.study,'prepare_model',model)
    original=factory.prepare_method
    def prepared(name,asset,config,oracle):
        result=original(name,asset,config,oracle);result.config=dict(config);return result
    monkeypatch.setattr(factory,'prepare_method',prepared)
    if collector=='calibration':result=collect_development(case.config,case.out)
    elif collector=='focused_warmup':result=rehearse_warmup(case.config,case.out)
    else:
        design['tuning']={'session_id':'tuning-only','timing_repeats':1,'tapes_per_position':1}
        used={('source:' if p.startswith('sec/') else 'schema:')+p:file_binding(Path(p))
            for p in executable_hashes() if p.startswith(('sec/','schemas/'))}
        result=_grid(case.config,case.out,{'used_inputs':used,'documents':['doc'],'restart_command':'fixture-resume'},
            Path(case.config['pilot']['measurement']['table_manifest']),'qwen','dense_certified',
            [{'format':{'bits':6,'group_size':64},'configuration':{'rows_per_group':r}} for r in (1,8)],'parameter_tuning')
    assert result['status']=='complete'
