"""Independent weighting, crossed-vector, tail, and completeness contracts."""
import copy
import itertools
import math
import pytest
from sec.artifacts import canonical_sha256
from sec.analysis import analyze_paired, bootstrap_vectors, holm, zero_event_upper


@pytest.fixture
def two_document_analysis_case():
    rows = []
    for d, (base, secs) in enumerate(((20, (19, 17)), (60, (55, 57)))):
        for s, sec in enumerate(secs):
            for p in range(d + 1):
                for t in range(p + 1):
                    for r in range(d + s + 1):
                        for method, value in (("dense", base), ("sec", sec)):
                            rows.append(dict(contrast_id="primary", document_id=str(d), session_id=str(s),
                                position=str(p), tape_id=str(t), repeat=r, method_id=method,
                                protocol_id="fixture", input_sha256="a"*64, workload_role="complete_head",
                                status="complete", correct=True, elapsed_us=value, elapsed_lower_us=value,
                                partial_effort=False, lineage_sha256=canonical_sha256([d,s,p,t,r,method])))
    keys = ("contrast_id", "document_id", "session_id", "position", "tape_id", "repeat", "method_id")
    schedule = [{k: x[k] for k in keys} for x in rows]
    protocol = dict(protocol_id="fixture", input_sha256="a"*64, baseline_id="dense", sec_id="sec",
        session_ids=["0", "1"], primary_id="primary", secondary_ids=[], population_documents=2,
        schedule=schedule, schedule_sha256=canonical_sha256(schedule), bootstrap_resamples=999,
        bootstrap_seed=71, alpha=.05, inference="model_based_fixed_sessions")
    return tuple(rows), protocol


def test_document_weighting_is_not_token_weighting(two_document_analysis_case):
    observations, protocol = two_document_analysis_case
    result = analyze_paired(observations, protocol)
    assert result["primary_effect_us"] == 3.0
    assert result["independent_document_count"] == 2
    assert result["aggregate_mean_ratio"] == pytest.approx(40/37)
    assert result["change_pct"] == pytest.approx(-7.5)
    assert result["session_weights"] == {"0": .5, "1": .5}
    assert result["finite_schedule"]["census"] is True
    assert result["document_effects_us"] == {"0": 2., "1": 4.}


def test_duplicate_ingestion_is_idempotent_conflicts_rejected(two_document_analysis_case):
    rows, p = two_document_analysis_case
    assert analyze_paired(rows+rows, p) == analyze_paired(rows, p)
    with pytest.raises(ValueError, match="conflicting"):
        analyze_paired(rows+({**rows[0], "elapsed_us": 100},), p)


def test_ordered_two_document_draws():
    vectors = [[20., 18.], [60., 56.]]
    draws = list(itertools.product(range(2), repeat=2))
    effects, ratios = bootstrap_vectors(vectors, draws)
    assert effects == [2., 3., 3., 4.]
    assert ratios == pytest.approx([20/18,40/37,40/37,60/56])


def test_crossed_vectors_are_never_resampled_by_session(two_document_analysis_case):
    rows, p = two_document_analysis_case
    edited=[]
    for row in rows:
        effect = 100 if row['document_id']==row['session_id'] else -100
        edited.append({**row, 'elapsed_us': 200 if row['method_id']=='dense' else 200-effect})
    result=analyze_paired(tuple(edited),p)
    assert result['primary_effect_us']==0
    assert result['primary_ci_us']==[0.,0.]
    assert not result['primary_gate_open']


def test_null_translation_and_sign(two_document_analysis_case):
    rows,p=two_document_analysis_case
    for effect in (0, 4, -4):
        adjusted=tuple({**r,'elapsed_us':20 if r['method_id']=='dense' else 20-effect} for r in rows)
        result=analyze_paired(adjusted,p)
        assert result['primary_effect_us']==effect
        assert result['primary_ci_us']==[effect,effect]
        assert result['primary_gate_open'] == (effect>0)


@pytest.mark.parametrize('change', ['missing','unresolved','partial','incorrect'])
def test_unfinished_or_invalid_never_opens_gate(two_document_analysis_case,change):
    rows,p=two_document_analysis_case
    rows=list(rows)
    if change=='missing':rows.pop()
    if change=='unresolved':rows[-1]={**rows[-1],'status':'unresolved','elapsed_us':None}
    if change=='partial':rows[-1]={**rows[-1],'partial_effort':True}
    if change=='incorrect':rows[-1]={**rows[-1],'correct':False}
    result=analyze_paired(tuple(rows),p)
    assert not result['primary_gate_open']
    if change!='incorrect': assert result['primary_effect_us'] is None


@pytest.mark.parametrize('key,value', [('session_id','replication'),('input_sha256','b'*64),
    ('workload_role','offline_mechanism'),('protocol_id','different')])
def test_input_identity_and_role_rejected(two_document_analysis_case,key,value):
    rows,p=two_document_analysis_case
    with pytest.raises(ValueError):analyze_paired(({**rows[0],key:value},)+rows[1:],p)


def test_holm_pinned_family_and_closed_gate():
    values={'a':.01,'b':.03,'c':.04}
    result=holm(values,True)
    assert [result[k]['adjusted_p'] for k in values]==pytest.approx([.03,.06,.06])
    assert [result[k]['reject'] for k in values]==[True,False,False]
    assert not any(x['reject'] for x in holm(values,False).values())
    assert not holm({'a':.001,'missing':None},True)['missing']['reject']


def test_heavy_tail_is_retained(two_document_analysis_case):
    rows,p=two_document_analysis_case
    template=[r for r in rows if r['document_id']=='0']
    rows=tuple({**r,'document_id':str(d),'elapsed_us':200 if r['method_id']=='dense' else 200-effect}
        for d,effect in enumerate([1]*61+[-100]) for r in template)
    p=copy.deepcopy(p);p['population_documents']=62
    p['schedule']=[{k:r[k] for k in p['schedule'][0]} for r in rows]
    p['schedule_sha256']=canonical_sha256(p['schedule'])
    result=analyze_paired(rows,p)
    assert result['primary_effect_us']==pytest.approx(-39/62)
    assert result['uncertainty']['tail_warning']
    assert not result['primary_gate_open']


def test_zero_event_bound():
    assert zero_event_upper(1)==pytest.approx(.95)
    assert zero_event_upper(100)==pytest.approx(1-.05**.01)
    assert zero_event_upper(0)==1
    for n in (-1, 1.5, True):
        with pytest.raises(ValueError):zero_event_upper(n)


def test_declared_unseen_tail_sensitivity_does_not_replace_mean(two_document_analysis_case):
    rows,p=two_document_analysis_case
    p={**p,'tail_scenarios':[{'name':'stress','state_weights':[.5,.5],'probability_upper':[.1,.2],'additional_sec_cost_us':[10.,20.]}]}
    result=analyze_paired(rows,p)
    assert result['primary_effect_us']==3.
    assert result['tail_sensitivity'][0]['effect_us']==pytest.approx(.5)
    assert result['tail_sensitivity'][0]['penalty_us']==pytest.approx(2.5)


@pytest.mark.parametrize('field,value',[
    ('state_weights',None),('state_weights',[]),('state_weights',[True,False]),
    ('probability_upper',['.1',.2]),('probability_upper',[False,.2]),
    ('additional_sec_cost_us',[10.,True]),('name','')])
def test_low_level_tail_scenarios_reject_invalid_arrays(two_document_analysis_case,field,value):
    _,p=two_document_analysis_case
    scenario={'name':'stress','state_weights':[.5,.5],'probability_upper':[.1,.2],'additional_sec_cost_us':[10.,20.]}
    scenario[field]=value
    with pytest.raises(ValueError,match='tail'):
        analyze_paired((),{**p,'tail_scenarios':[scenario]})


def test_secondary_family_gate_uses_primary_not_secondary_sign(two_document_analysis_case):
    rows,p=two_document_analysis_case
    primary=tuple({**r,'elapsed_us':20.} for r in rows)
    secondary=tuple({**r,'contrast_id':'secondary','elapsed_us':20. if r['method_id']=='dense' else 10.} for r in rows)
    p={**p,'secondary_ids':['secondary']}
    p['schedule']=[{k:r[k] for k in p['schedule'][0]} for r in primary+secondary]
    p['schedule_sha256']=canonical_sha256(p['schedule'])
    result=analyze_paired(primary+secondary,p)
    assert result['secondary']['secondary']['raw_p']<.05
    assert not result['secondary']['secondary']['reject']


def test_secondary_can_use_distinct_selected_baseline(two_document_analysis_case):
    rows,p=two_document_analysis_case
    secondary=tuple({**r,'contrast_id':'smol','method_id':'smol_dense' if r['method_id']=='dense' else 'sec'} for r in rows)
    p={**p,'secondary_ids':['smol'],'contrast_methods':{'smol':{'baseline_id':'smol_dense','sec_id':'sec','comparison_role':'strict_same_tape'}}}
    p['schedule']=[{k:r[k] for k in p['schedule'][0]} for r in rows+secondary];p['schedule_sha256']=canonical_sha256(p['schedule'])
    result=analyze_paired(rows+secondary,p)
    assert result['primary_effect_us']==3.
    assert result['secondary']['smol']['effect_us']==3.
    assert result['secondary']['smol']['baseline_id']=='smol_dense'


def test_descriptive_practical_contrast_is_outside_holm_family(two_document_analysis_case):
    rows,p=two_document_analysis_case
    practical=tuple({**r,'contrast_id':'native','comparison_role':'native_practical'} for r in rows)
    p={**p,'descriptive_ids':['native'],'contrast_methods':{'native':{'baseline_id':'dense','sec_id':'sec','comparison_role':'native_practical'}}}
    p['schedule']=[{k:r[k] for k in p['schedule'][0]} for r in rows+practical];p['schedule_sha256']=canonical_sha256(p['schedule'])
    result=analyze_paired(rows+practical,p)
    assert result['secondary']=={}
    assert result['descriptive']['native']['comparison_role']=='native_practical'
