"""Outcome-independent balanced randomization and explicit replay cadence."""
from types import SimpleNamespace
from collections import Counter
import copy
import numpy as np
import pytest
from sec.pilot_measurement import make_schedule


def scheduling_case():
    methods=tuple(SimpleNamespace(method_id=f'm{i}') for i in range(6))
    states={str(i):{'h':np.array([i],np.float32),'provenance':{
        'document_id':f'wikitext/validation/{i}','position':254,'source_split':'validation'}} for i in range(3)}
    options=dict(model='smol',seed=3319,session='fixed',repeats=4,tapes=2,used={},restart='resume',format_id='q6-g64')
    return methods,states,options


def orders(schedule):return [[r['method_id'] for r in block] for block in schedule['blocks']]


def test_seed_randomizes_actual_method_order_and_preserves_tape_mapping():
    methods,states,options=scheduling_case()
    a=make_schedule(methods,states,**options)
    assert a==make_schedule(methods,states,**options)
    b=make_schedule(methods,states,**{**options,'seed':3320})
    assert orders(a)!=orders(b)
    selected=[r for block in a['blocks'] for r in block if r['state_id']=='0' and r['tape_index']==0]
    assert {r['sample_id'] for r in selected}=={8637825746486805489}
    assert {r['rng_seed'] for r in selected}=={3319}


def test_varied_replay_traverses_fixed_state_pool_before_revisit():
    methods,states,options=scheduling_case()
    schedule=make_schedule(methods,states,**options)
    assert [block[0]['state_id'] for block in schedule['blocks']]==['0','1','2']*8
    cells=Counter((r['state_id'],r['tape_index'],r['repeat'],r['method_id']) for b in schedule['blocks'] for r in b)
    assert len(cells)==3*2*4*6 and set(cells.values())=={1}
    hot=make_schedule(methods,states,**{**options,'regime':'hot'})
    assert [block[0]['state_id'] for block in hot['blocks']][:8]==['0']*8


def test_order_full_cycles_partial_balance_and_growth_prefix():
    methods,states,options=scheduling_case()
    schedule=make_schedule(methods,states,**options)
    sequence=orders(schedule)
    for start in range(0,len(sequence),6):
        cycle=sequence[start:start+6]
        for method in [m.method_id for m in methods]:
            counts=Counter(row.index(method) for row in cycle)
            assert max(counts.get(i,0) for i in range(6))-min(counts.get(i,0) for i in range(6))<=1
    longer=make_schedule(methods,states,**{**options,'repeats':5})
    assert longer['blocks'][:len(schedule['blocks'])]==schedule['blocks']


def test_shared_order_helper_rejects_bad_design_and_balances_partial_cycle():
    from sec.method_order import randomized_orders,order_identity
    actual=randomized_orders(('c','a','b'),71,{'session':'s'},8)
    assert actual==randomized_orders(('a','b','c'),71,{'session':'s'},8)
    assert actual[:5]==randomized_orders(('a','b','c'),71,{'session':'s'},5)
    for start in (0,3,6):
        for m in ('a','b','c'):
            counts=Counter(row.index(m) for row in actual[start:start+3])
            assert max(counts.get(i,0) for i in range(3))-min(counts.get(i,0) for i in range(3))<=1
    assert order_identity(('a','b','c'),71,{'session':'s'})!=order_identity(('a','b','c'),71,{'session':'other'})
    for methods,seed,count in [((),1,2),(('a','a'),1,2),(('a',),True,2),(('a',),1,-1)]:
        with pytest.raises(ValueError):randomized_orders(methods,seed,{},count)


def test_protocol_order_builder_preserves_cells_and_balances_each_stratum():
    from sec.method_order import ordered_protocol_schedule,order_rule
    pairs={'primary':{'baseline_id':'d1','sec_id':'sec'},'smol':{'baseline_id':'d2','sec_id':'sec'}}
    original=[{'contrast_id':c,'session_id':s,'document_id':d,'position':'0','tape_id':'t','repeat':r,'method_id':m}
        for c in pairs for s in ('s1','s2') for r in range(2) for d in ('a','b')
        for m in (pairs[c]['baseline_id'],pairs[c]['sec_id'])]
    result=ordered_protocol_schedule(original,pairs,order_rule(71))
    key=lambda row:tuple(row[k] for k in ('contrast_id','session_id','document_id','position','tape_id','repeat','method_id'))
    assert Counter(map(key,result))==Counter(map(key,original))
    assert ordered_protocol_schedule(result,pairs,order_rule(71))==result
    for c in pairs:
        for s in ('s1','s2'):
            rows=[r for r in result if r['contrast_id']==c and r['session_id']==s]
            assert Counter(r['method_id'] for r in rows[::2])=={pairs[c]['baseline_id']:2,pairs[c]['sec_id']:2}
    broken=copy.deepcopy(original);broken[1],broken[2]=broken[2],broken[1]
    with pytest.raises(ValueError,match='contiguous'):ordered_protocol_schedule(broken,pairs,order_rule(71))
