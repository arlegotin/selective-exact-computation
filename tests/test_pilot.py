import math
from pathlib import Path
import numpy as np
import pytest
from sec.pilot_measurement import development_guard, make_schedule, normalize_phase
from sec.pilot_calibration import variance_components, precision_plan, calibrate_bootstrap, tail_diagnostics
from sec.artifacts import canonical_sha256


def test_development_guard_uses_collection_identity(tmp_path):
    import json
    p=tmp_path/'collection.json'
    p.write_text(json.dumps({'identity':{'split':'protected','selected_document_ids':['secret']}}))
    with pytest.raises(ValueError,match='development'):development_guard(p,['secret'])


def test_new_tapes_distinct_across_models_repeats_replay():
    methods=[type('Method',(),{'method_id':name})() for name in ['dense','sec']]
    states={'0':{'provenance':{'document_id':'dev/1','position':4}}}
    kw=dict(seed=12,session='s1',repeats=3,tapes=2,used={},restart='replay',format_id='q6-g64')
    a=make_schedule(methods,states,model='qwen',**kw)
    b=make_schedule(methods,states,model='smol',**kw)
    assert len(a['blocks'])==6
    assert len({row['sample_id'] for block in a['blocks'] for row in block})==2
    assert not ({row['sample_id'] for block in a['blocks'] for row in block}&{row['sample_id'] for block in b['blocks'] for row in block})
    # session and method matching deliberately replay the same tape.
    c=make_schedule(methods,states,model='qwen',**{**kw,'session':'s2'})
    assert {x['sample_id'] for block in a['blocks'] for x in block}=={x['sample_id'] for block in c['blocks'] for x in block}


def test_precision_uses_census_not_repeat_inflation():
    result=precision_plan([1.,101.],half_widths_us=[1.,10.],population=62)
    assert all(x['documents']==62 and x['census'] for x in result)
    assert result[0]['desired_documents']>result[1]['desired_documents']
    assert result[0]['attainable_normal_half_width_us']>1.


def test_mc_calibration_constant_and_variable():
    result=calibrate_bootstrap([[20.,18.],[60.,56.]],endpoint_tolerance_us=1.,log_ratio_tolerance=.1,
        alpha=.05,family_size=3,seed=91,tail_probability_tolerance=.02)
    assert result['resamples']>=120
    assert result['stable']
    assert result['smallest_two_sided_p']<=.05/3
    assert len(result['streams'])==2


def test_variance_repeats_are_not_independent_documents():
    rows=[]
    for d in range(2):
        for p in range(2):
            for t in range(2):
                for r in range(2):rows.append(dict(document_id=str(d),session_id='s',position=p,tape_id=t,repeat=r,effect_us=10*d+2*p+t+(-1 if r==0 else 1)))
    v=variance_components(tuple(rows))
    assert v['timing_repeat_variance_us2']==pytest.approx(2.)
    assert v['document_count']==2
    assert v['tape_cell_count']==8
    assert v['position_variance_us2']>0


def test_tail_bound_counts_actual_domains_not_model_repeat_labels():
    rows=[dict(state_id='s',model_id=m,format_id='q6-g64',tape_domain='same',event=False,forced=False) for m in ['qwen','smol'] for _ in range(4)]
    result=tail_diagnostics(tuple(rows))
    assert result['independent_domain_count']==1
    assert result['scopes']['qwen/q6-g64/s']['fresh_tapes']==1
    assert result['scopes']['qwen/q6-g64/s']['zero_event_upper']==pytest.approx(.95)
    assert result['pooled_bound'] is None


def test_tail_incidence_separates_formats_without_fresh_domain_inflation():
    rows=[dict(state_id='s',model_id=model,format_id=fmt,tape_domain=domain,
               event=fmt=='q4-g64',forced=False)
          for model in ['qwen','smol'] for fmt in ['q4-g64','q6-g64']
          for domain in ['first','second'] for _ in range(4)]
    result=tail_diagnostics(rows)
    assert result['independent_domain_count']==2
    assert len(result['scopes'])==4
    assert result['scopes']['qwen/q4-g64/s']['events']==2
    clean=result['scopes']['qwen/q6-g64/s']
    assert clean['fresh_tapes']==2 and clean['events']==0
    assert clean['zero_event_upper']==pytest.approx(1-math.sqrt(.05))
    assert clean['tape_domains']==['first','second']
    assert result['domain_scopes']['first']==sorted(result['scopes'])
    assert result['pooled_bound'] is None
    with pytest.raises(ValueError,match='conflicting'):
        tail_diagnostics(rows+[{**rows[0],'event':False}])


def test_multiformat_summary_preserves_incidence_configuration(monkeypatch):
    import yaml
    import sec.pilot as module
    from sec.pilot_calibration import warmup_rule
    config=yaml.safe_load(Path('configs/pilot_development.yaml').read_text())
    design=config['pilot']['calibration']
    design['tuning'].pop('seed',None) # explicitly exercise historical omitted-seed summaries
    design.update(models=['qwen'],formats=[{'bits':4,'group_size':64},{'bits':6,'group_size':64}],
        baseline_candidates=['dense_certified'],session_ids=['s1','s2'],document_ids=['a','b'],
        diagnostic_bootstrap_resamples=19)
    phases={}
    for fmt in design['formats']:
        for session in design['session_ids']:
            directory=f'q{fmt["bits"]}/{session}'
            rows=[dict(method_id='selective_gumbel',rng_seed=1,sample_id=d*10+t,
                document_id=doc,position=0,elapsed_ns=1000,
                result={'telemetry':{'exact_refinement_rows':int(fmt['bits']==4)}})
                for d,doc in enumerate(['a','b']) for t in range(2) for repeat in range(2)]
            phases[directory]={'directory':directory,'model':'qwen','format':fmt,'session':session,
                'measured':{'statistical_input':{'observations':rows}},
                'warmup':{'statistical_input':{'observations':[]}},
                'trend_warmup':{'status':'complete','rule':warmup_rule(1000.)}}
    def normalized(path,**kw):
        return tuple(dict(contrast_id='primary',document_id=doc,session_id=path.parent.name,
            position='0',tape_id=str(t),repeat=r,method_id=m,protocol_id=kw['protocol_id'],
            input_sha256=kw['input_sha256'],workload_role='complete_head',status='complete',correct=True,
            elapsed_us=20. if m==kw['baseline_id'] else 10.,elapsed_lower_us=0.,partial_effort=False,
            lineage_sha256=canonical_sha256([str(path),doc,t,r,m]))
            for doc in ['a','b'] for t in range(2) for r in range(2) for m in [kw['baseline_id'],kw['sec_id']])
    monkeypatch.setattr(module,'normalize_phase',normalized)
    result=module.summarize_development({'phases':phases,'forced':{}},config)
    incidence=result['natural_incidence']
    assert incidence['independent_domain_count']==4
    assert incidence['scopes']['qwen/q4-g64/a:0']['events']==2
    assert incidence['scopes']['qwen/q6-g64/a:0']['events']==0
    assert all(v['fresh_tapes']==2 for v in incidence['scopes'].values())
    assert incidence['post_selection_eligible'] is False
    assert all(v['zero_event_upper'] is None for v in incidence['scopes'].values())

from test_benchmark import benchmark_orchestration


def test_driver_journals_fresh_tapes_and_normalization(benchmark_orchestration,monkeypatch):
    import json
    from sec.pilot_measurement import collect_development
    from sec.artifacts import read_verified_json
    case=benchmark_orchestration
    settings=case.config['pilot']['measurement']
    p=Path(settings['state_manifest']);p.write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['doc']}}))
    prepare=case.study.prepare_model
    def prepared(*a,**k):
        asset,oracle,states,meta=prepare(*a,**k)
        states['0']['provenance']['source_split']='train'
        return asset,oracle,states,meta
    monkeypatch.setattr(case.study,'prepare_model',prepared)
    case.config['pilot']['calibration']={'document_ids':['doc'],'session_ids':['s1','s2'],'models':['qwen'],
        'formats':[{'bits':6,'group_size':64}],'baseline_candidates':['dense_certified'],'config_path':'fixture.yaml',
        'timing_repeats':2,'tapes_per_position':2,'force_slow_paths':False}
    collected=collect_development(case.config,case.out)
    assert collected['status']=='complete'
    assert len(collected['phases'])==2
    for entry in collected['phases'].values():
        rows=normalize_phase(Path(entry['directory'])/'measured',protocol_id='test',input_sha256='a'*64,
            contrast_id='primary',baseline_id='dense_certified',sec_id='selective_gumbel')
        assert len(rows)==8
        assert len({r['tape_id'] for r in rows})==2
        assert {r['document_id'] for r in rows}=={'doc'}
    count=len(case.control['samples'])
    assert collect_development(case.config,case.out)==collected
    assert len(case.control['samples'])==count


def test_normalization_rejects_uncommitted_or_wrong_role(benchmark_orchestration,monkeypatch):
    # Full normalization behavior is exercised above; a missing journal cannot
    # be silently replaced by an aggregate report mean.
    with pytest.raises(FileNotFoundError):normalize_phase(benchmark_orchestration.out,protocol_id='x',
        input_sha256='a'*64,contrast_id='primary',baseline_id='dense',sec_id='sec')


def test_completed_natural_phase_does_not_skip_pending_forced_paths(benchmark_orchestration,monkeypatch):
    import json
    from sec.pilot_measurement import collect_development
    from sec.artifacts import publish_json,read_verified_json
    case=benchmark_orchestration;settings=case.config['pilot']['measurement']
    Path(settings['state_manifest']).write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['doc']}}))
    case.config['pilot']['calibration']={'document_ids':['doc'],'session_ids':['s1'],'models':['qwen'],'formats':[{'bits':6,'group_size':64}],
        'baseline_candidates':['dense_certified'],'config_path':'fixture.yaml','timing_repeats':2,'tapes_per_position':2,'force_slow_paths':True}
    result=collect_development(case.config,case.out)
    assert set(result['forced']['qwen/q6-g64'])=={'cpu','dense','masked_dense','source_domain'}
    # Simulate interrupted parent publication after all natural blocks.
    result['forced']={};result['status']='running';publish_json(case.out/'collection.json',result)
    recovered=collect_development(case.config,case.out)
    assert set(recovered['forced']['qwen/q6-g64'])=={'cpu','dense','masked_dense','source_domain'}


def test_primary_pilot_cannot_pool_training_or_math_corpus(tmp_path):
    import yaml
    from sec.pilot import pilot
    config=yaml.safe_load(Path('configs/pilot_development.yaml').read_text())
    config['pilot']['calibration']['document_ids']=['wikitext/validation/0','gsm8k/train/1']
    with pytest.raises(ValueError,match='WikiText validation'):pilot(config,tmp_path)
    assert not list(tmp_path.iterdir())


def test_incidence_count_derived_from_absolute_probability_resolution():
    from sec.pilot_calibration import incidence_count
    assert incidence_count(.8)==2
    assert incidence_count(.05)==59
    assert 1-.05**(1/incidence_count(.05))<=.05


def test_warmup_trend_precision_and_uncertainty():
    from sec.pilot_calibration import warmup_trend
    from test_warmup_pairing import window
    first={'dense':[100.,100.,100.,100.],'sec':[200.,200.,200.,200.]}
    trending={'dense':[200.,200.,200.,200.],'sec':[300.,300.,300.,300.]}
    assert not warmup_trend(window(first),window(trending),precision_us=100.,look=1)['stable']
    settled={k:[x+1 for x in v] for k,v in first.items()}
    assert warmup_trend(window(first),window(settled),precision_us=100.,look=2)['stable']
    noisy={'dense':[1.,199.,1.,199.],'sec':[100.,300.,100.,300.]}
    opposite={k:list(reversed(v)) for k,v in noisy.items()}
    assert not warmup_trend(window(noisy),window(opposite),precision_us=100.,look=3)['stable']
    assert warmup_trend(window(first),window(settled),precision_us=100.,look=2)['allowance_us']==25.


def test_warmup_retains_all_windows_and_requires_successive_stability(tmp_path,monkeypatch):
    import sec.pilot_measurement as measurement
    from sec.contracts import SampleResult
    from itertools import count
    class Method:
        method_id='dense';config={};binding_id='fixture';guarantee='empirical_only'
        def sample(self,*args):return SampleResult(1,'native_finite',self.guarantee,None,{},None)
        def synchronize(self):pass
    ticks=count()
    def clock():
        tick=next(ticks);sample=tick//2
        return sample*1000000+(0 if tick%2==0 else 500000 if 2<=sample<4 else 100000)
    monkeypatch.setattr('sec.benchmark.monotonic_ns',clock)
    states={'0':{'h':np.zeros(1),'provenance':{'document_id':'dev','position':1,'source_split':'validation'}}}
    result=measurement.calibrate_warmup((Method(),),states,
        dict(model='qwen',seed=1,session='s',used={},restart='resume',format_id='q6-g64'),tmp_path,100.)
    assert result['status']=='complete'
    assert len(result['looks'])==3
    assert len(list(tmp_path.glob('look-*/window-*/result.json')))==6
    assert [x['window_repeats'] for x in result['looks']]==[2,4,8]
    assert result['total_elapsed_us']==pytest.approx(3600.)


def test_normalization_verifies_saved_hidden_payload(benchmark_orchestration,monkeypatch):
    import json
    from sec.pilot_measurement import collect_development
    case=benchmark_orchestration;settings=case.config['pilot']['measurement']
    Path(settings['state_manifest']).write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['doc']}}))
    prepare=case.study.prepare_model
    def prepared(*a,**k):
        asset,oracle,states,meta=prepare(*a,**k);states['0']['provenance']['source_split']='train';return asset,oracle,states,meta
    monkeypatch.setattr(case.study,'prepare_model',prepared)
    case.config['pilot']['calibration']={'document_ids':['doc'],'session_ids':['s1'],'models':['qwen'],'formats':[{'bits':6,'group_size':64}],
        'baseline_candidates':['dense_certified'],'config_path':'fixture.yaml','timing_repeats':2,'tapes_per_position':2,'force_slow_paths':False}
    result=collect_development(case.config,case.out)
    directory=Path(next(iter(result['phases'].values()))['directory'])/'measured'
    next(directory.glob('hidden-*.npy')).write_bytes(b'changed payload')
    with pytest.raises(ValueError,match='hidden state hash'):
        normalize_phase(directory,protocol_id='test',input_sha256='a'*64,contrast_id='primary',baseline_id='dense_certified',sec_id='selective_gumbel')


def test_practical_native_tokens_need_not_match_strict_token(tmp_path):
    from sec.contracts import SampleResult
    from sec.benchmark import run_balanced_blocks
    class Method:
        config={};binding_id='fixture-target'
        def __init__(self,name,token,guarantee):self.method_id=name;self.token=token;self.guarantee=guarantee
        def sample(self,*args):return SampleResult(self.token,'native_finite' if self.method_id=='native' else 'certified',self.guarantee,None if self.method_id=='native' else 'fixture-certificate',{},None)
        def synchronize(self):pass
    methods=[Method('native',1,'empirical_only'),Method('sec',2,'certified_real_head')]
    states={'0':{'h':np.zeros(2),'provenance':{'document_id':'dev','position':3,'source_split':'validation'}}}
    schedule=make_schedule(methods,states,model='qwen',seed=1,session='s',repeats=2,tapes=1,used={},restart='resume',format_id='q6-g64')
    run_balanced_blocks(tuple(methods),states,schedule,tmp_path)
    options=dict(protocol_id='p',input_sha256='a'*64,contrast_id='practical',baseline_id='native',sec_id='sec')
    with pytest.raises(ValueError):normalize_phase(tmp_path,**options)
    rows=normalize_phase(tmp_path,comparison_role='native_practical',**options)
    assert all(r['correct'] and r['comparison_role']=='native_practical' for r in rows)


def test_focused_warmup_reconcile_preserves_producer_and_no_new_model(benchmark_orchestration):
    import json
    from sec.pilot_measurement import rehearse_warmup
    case=benchmark_orchestration;settings=case.config['pilot']['measurement']
    Path(settings['state_manifest']).write_text(json.dumps({'split':'development','identity':{'selected_document_ids':['doc']}}))
    case.config['pilot']['partition']='development_only'
    case.config['pilot']['calibration']={'document_ids':['doc'],'session_ids':['s1'],'models':['qwen'],
        'formats':[{'bits':6,'group_size':64}],'baseline_candidates':['dense_certified'],'config_path':'fixture.yaml','absolute_resolutions_us':[1000.]}
    result=rehearse_warmup(case.config,case.out)
    assert result['status']=='complete'
    before=(len(case.control['prepared']),len(case.control['samples']))
    case.control['head']='b'*40
    assert rehearse_warmup(case.config,case.out)==result
    assert (len(case.control['prepared']),len(case.control['samples']))==before
