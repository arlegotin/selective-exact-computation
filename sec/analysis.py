"""Locked paired document inference, conditional on equally weighted sessions.

The document bootstrap is model based. It is never design-based census error
or inference over future sessions. All arithmetic means retain slow outcomes.
"""
from __future__ import annotations
from collections import defaultdict
import math
from statistics import mean
import numpy as np
from sec.artifacts import canonical_sha256
from sec.contracts import JsonMap

KEYS = ('contrast_id','document_id','session_id','position','tape_id','repeat','method_id')


def cell_key(row):
    return tuple(row[k] for k in KEYS)


def zero_event_upper(n: int, alpha: float = .05) -> float:
    if type(n) is not int or n < 0 or not 0 < alpha < 1:
        raise ValueError('nonnegative integer trials and interior alpha required')
    return -math.expm1(math.log(alpha)/n) if n else 1.


def holm(pvalues: JsonMap, gate: bool, alpha: float = .05) -> JsonMap:
    """Missing family members stay in M and cannot produce claims."""
    if any(p is not None and (not math.isfinite(p) or not 0 <= p <= 1) for p in pvalues.values()):
        raise ValueError('invalid p value')
    ordered=sorted(pvalues,key=lambda k:(1 if pvalues[k] is None else pvalues[k], k))
    result={};adjusted=0.;continuing=True
    for rank,key in enumerate(ordered):
        p=1. if pvalues[key] is None else pvalues[key]
        adjusted=max(adjusted,min(1.,(len(ordered)-rank)*p))
        continuing=continuing and p <= alpha/(len(ordered)-rank)
        result[key]={'raw_p':pvalues[key],'adjusted_p':adjusted,
                     'reject':bool(gate and continuing and pvalues[key] is not None),
                     'interval_role':'ordinary marginal descriptive; not simultaneous'}
    return result


def bootstrap_vectors(vectors, draws):
    """Resample whole document vectors; callers may enumerate draws independently."""
    effects=[];ratios=[]
    for indices in draws:
        base=math.fsum(vectors[int(i)][0] for i in indices)/len(indices)
        sec=math.fsum(vectors[int(i)][1] for i in indices)/len(indices)
        effects.append(base-sec);ratios.append(base/sec)
    return effects,ratios


def bootstrap_summary(vectors, resamples, seed, alpha=.05):
    if type(resamples) is not int or resamples < 2 or type(seed) is not int:
        raise ValueError('bootstrap requires integer seed and at least two resamples')
    n=len(vectors)
    rng=np.random.Generator(np.random.PCG64(seed))
    # Stream one replicate at a time: B is a statistical accuracy choice, not
    # a memory allocation ceiling. Sorted order and fsum fix reduction order.
    effects,ratios=bootstrap_vectors(vectors,(rng.integers(0,n,n) for _ in range(resamples)))
    estimate=math.fsum(b-s for b,s in vectors)/n
    ratio=math.fsum(b for b,s in vectors)/math.fsum(s for b,s in vectors)
    errors=np.asarray(effects)-estimate
    logs=np.log(np.asarray(ratios))-math.log(ratio)
    # Empirical inverse CDF: first order statistic with cumulative mass >= q.
    lo,hi=np.quantile(errors,[alpha/2,1-alpha/2],method='inverted_cdf')
    lr,ur=np.quantile(logs,[alpha/2,1-alpha/2],method='inverted_cdf')
    p=min(1.,2*min((1+int(np.count_nonzero(errors<=estimate)))/(resamples+1),
                   (1+int(np.count_nonzero(errors>=estimate)))/(resamples+1)))
    return {'effect':estimate,'ci':[float(estimate-hi),float(estimate-lo)],
            'ratio':ratio,'ratio_ci':[math.exp(math.log(ratio)-ur), math.exp(math.log(ratio)-lr)],
            'p_two_sided':p,'bootstrap_effects':effects,'bootstrap_log_ratios':np.log(ratios).tolist()}


def _aggregate(rows, sessions, methods):
    """Repeat -> tape -> position -> equal fixed session -> equal document."""
    leaves=defaultdict(list)
    for r in rows:
        leaves[(r['document_id'],r['session_id'],r['method_id'],r['position'],r['tape_id'])].append(r['elapsed_us'])
    positions=defaultdict(list)
    for (d,s,m,p,t),values in sorted(leaves.items()):positions[(d,s,m,p)].append(math.fsum(values)/len(values))
    cells=defaultdict(list)
    for (d,s,m,p),values in sorted(positions.items()):cells[(d,s,m)].append(math.fsum(values)/len(values))
    cells={key:math.fsum(values)/len(values) for key,values in cells.items()}
    documents=sorted({r['document_id'] for r in rows})
    vectors=[];crossed={}
    for d in documents:
        crossed[d]={s:{m:cells[(d,s,m)] for m in methods} for s in sessions}
        vectors.append([math.fsum(cells[(d,s,m)] for s in sessions)/len(sessions) for m in methods])
    return documents,vectors,crossed


def analyze_paired(observations: tuple[JsonMap,...], protocol: JsonMap) -> JsonMap:
    """Analyze only the exact frozen schedule and immutable paired identities.

    Missing/unresolved/partial work returns diagnostics without a completed
    estimate; extra rows (including later replication) or identity drift fail.
    """
    if protocol.get('inference')!='model_based_fixed_sessions':raise ValueError('unsupported inference design')
    sessions=protocol['session_ids'];methods=(protocol['baseline_id'],protocol['sec_id'])
    if not sessions or len(set(sessions))!=len(sessions) or methods[0]==methods[1]:raise ValueError('invalid sessions/methods')
    if protocol['schedule_sha256']!=canonical_sha256(protocol['schedule']):raise ValueError('schedule hash mismatch')
    expected={cell_key(x) for x in protocol['schedule']}
    if not expected or len(expected)!=len(protocol['schedule']):raise ValueError('empty/duplicate scheduled identities')
    contrasts=[protocol['primary_id'],*protocol['secondary_ids'],*protocol.get('descriptive_ids',[])]
    specs={c:protocol.get('contrast_methods',{}).get(c,{'baseline_id':methods[0],'sec_id':methods[1],'comparison_role':'strict_same_tape'}) for c in contrasts}
    pairs={c:(specs[c]['baseline_id'],specs[c]['sec_id']) for c in contrasts}
    if pairs[protocol['primary_id']]!=methods:raise ValueError('primary method IDs contradict globals')
    if any(a==b for a,b in pairs.values()):raise ValueError('identical method IDs cannot define paired comparison')
    if any(spec['comparison_role'] not in ('strict_same_tape','native_practical') for spec in specs.values()):raise ValueError('unknown comparison guarantee role')
    if len(set(contrasts))!=len(contrasts):raise ValueError('duplicate family ID')
    if any(k[0] not in contrasts or k[2] not in sessions or k[-1] not in pairs.get(k[0],()) for k in expected):
        raise ValueError('schedule role differs from locked methods/sessions/family')
    # Full crossing and method pairing is checked independently of observed rows.
    paired={k[:-1] for k in expected}
    if any((*k,m) not in expected for k in paired for m in pairs[k[0]]):raise ValueError('unpaired schedule')
    for c in contrasts:
        ds={k[1] for k in expected if k[0]==c}
        if not ds or any(not any(k[:3]==(c,d,s) for k in expected) for d in ds for s in sessions):
            raise ValueError('schedule lacks whole crossed document/session vectors')
    roles=protocol.get('measurement_roles',{})
    if roles and (set(roles)!=set(contrasts) or any(role not in ('complete_head','complete_body_step','complete_request') for role in roles.values()) or roles[protocol['primary_id']]!='complete_head'):
        raise ValueError('invalid frozen measurement roles')
    unique={}
    for row in observations:
        key=cell_key(row)
        if key not in expected:raise ValueError('unscheduled row or later replication')
        if (row['protocol_id']!=protocol['protocol_id'] or row['input_sha256']!=protocol['input_sha256']
            or row['workload_role']!=protocol.get('measurement_roles',{}).get(key[0],'complete_head') or len(row['lineage_sha256'])!=64):raise ValueError('input identity/measurement role mismatch')
        if row.get('comparison_role','strict_same_tape')!=specs[key[0]]['comparison_role']:raise ValueError('comparison guarantee role mismatch')
        if not math.isfinite(row['elapsed_lower_us']) or row['elapsed_lower_us']<0:raise ValueError('invalid elapsed lower bound')
        if key in unique and unique[key]!=row:raise ValueError('conflicting duplicate observation')
        if row['status'] not in ('complete','unresolved'):raise ValueError('unknown outcome status')
        if row['status']=='complete' and (not isinstance(row['elapsed_us'],(int,float)) or not math.isfinite(row['elapsed_us']) or row['elapsed_us']<=0):
            raise ValueError('positive finite complete latency required')
        unique[key]=row
    missing=expected-unique.keys()
    unfinished=[r for r in unique.values() if r['status']!='complete' or r['partial_effort']]
    results={};vectors_primary=[]
    for c in contrasts:
        selected=[row for key,row in sorted(unique.items()) if key[0]==c]
        incomplete=any(k[0]==c for k in missing) or any(r['contrast_id']==c for r in unfinished)
        if incomplete:results[c]=None;continue
        docs,vectors,crossed=_aggregate(selected,sessions,pairs[c])
        summary=bootstrap_summary(vectors,protocol['bootstrap_resamples'],protocol['bootstrap_seed'],protocol['alpha'])
        summary.update(documents=docs,vectors=vectors,crossed=crossed,correct=all(r['correct'] for r in selected))
        results[c]=summary
        if c==protocol['primary_id']:vectors_primary=vectors
    primary=results[protocol['primary_id']]
    # A single document cannot identify document-distribution variation.
    gate=bool(primary and primary['correct'] and len(primary['documents'])>1 and primary['ci'][0]>0)
    secondary=holm({c:None if results[c] is None else results[c]['p_two_sided'] for c in protocol['secondary_ids']},gate,protocol['alpha'])
    for c in secondary:
        item=results[c]
        secondary[c].update(**specs[c],effect_us=None if item is None else item['effect'],ci_us=None if item is None else item['ci'],
                            superiority=bool(secondary[c]['reject'] and item and item['correct'] and item['effect']>0))
    descriptive={}
    for c in protocol.get('descriptive_ids',[]):
        item=results[c]
        descriptive[c]={**specs[c],'effect_us':None if item is None else item['effect'],'ci_us':None if item is None else item['ci'],
            'correct':bool(item and item['correct']),'inference_role':'descriptive; excluded from Holm family'}
    n=len({k[1] for k in expected if k[0]==protocol['primary_id']})
    differences=[b-s for b,s in vectors_primary]
    spread=float(np.std(differences,ddof=1)) if len(differences)>1 else None
    tail=bool(spread and max(abs(x-mean(differences)) for x in differences)>3*spread)
    sensitivity=[];names=set();scenarios=protocol.get('tail_scenarios',[])
    if not isinstance(scenarios,(list,tuple)):raise ValueError('invalid declared tail sensitivity scenarios')
    for scenario in scenarios:
        if (not isinstance(scenario,dict) or not isinstance(scenario.get('name'),str)
            or not scenario['name'].strip() or scenario['name'] in names):
            raise ValueError('invalid or duplicate declared tail sensitivity name')
        names.add(scenario['name'])
        weights=scenario.get('state_weights');probabilities=scenario.get('probability_upper');costs=scenario.get('additional_sec_cost_us')
        if any(not isinstance(v,(list,tuple)) or not v or any(type(x) not in (int,float) for x in v)
               for v in (weights,probabilities,costs)):
            raise ValueError('invalid declared tail sensitivity arrays')
        if (len(weights)!=len(probabilities) or len(weights)!=len(costs)
            or not math.isclose(math.fsum(weights),1.) or any(not math.isfinite(w) or w<0 for w in weights)
            or any(not math.isfinite(p) or not 0<=p<=1 for p in probabilities)
            or any(not math.isfinite(c) or c<0 for c in costs)):
            raise ValueError('invalid declared tail sensitivity scenario')
        penalty=math.fsum(w*p*c for w,p,c in zip(weights,probabilities,costs))
        sensitivity.append({'name':scenario['name'],'scenario_sha256':canonical_sha256(scenario),'penalty_us':penalty,
            'effect_us':None if primary is None else primary['effect']-penalty,
            'assumption':'additional SEC tail cost; baseline tail held fixed; scenario not a proved cost bound'})
    return {'tail_sensitivity':sensitivity,'status':'incomplete' if missing or unfinished else 'complete',
        'primary_effect_us':None if primary is None else primary['effect'],
        'primary_ci_us':None if primary is None or n<2 else primary['ci'],
        'aggregate_mean_ratio':None if primary is None else primary['ratio'],
        'ratio_ci':None if primary is None or n<2 else primary['ratio_ci'],
        'change_pct':None if primary is None else 100*(1/primary['ratio']-1),
        'independent_document_count':n,'document_effects_us':{} if primary is None else dict(zip(primary['documents'],differences)),
        'crossed_session_means':{} if primary is None else primary['crossed'],
        'session_weights':{s:1/len(sessions) for s in sessions},'primary_gate_open':gate,'correctness_valid':bool(primary and primary['correct']),'secondary':secondary,'descriptive':descriptive,
        'finite_schedule':{'scheduled_documents':n,'population_documents':protocol['population_documents'],
            'census':n==protocol['population_documents'],'complete':primary is not None,
            'realized_effect_us':None if primary is None else primary['effect'],'design_based_ci':None},
        'censoring':{'missing_cells':len(missing),'unresolved_or_partial_rows':len(unfinished),
            'elapsed_lower_us':math.fsum(r['elapsed_lower_us'] for r in unfinished),
            'policy':'resume original draws; no completed-only mean or finite completion upper bound'},
        'uncertainty':{'inference':'model_based_fixed_sessions','between_document_sd_us':spread,
            'tail_warning':tail,'degenerate_bootstrap':bool(differences and max(differences)==min(differences)),
            'single_document':n<2,'future_sessions':False,'finite_population_correction':False,
            'bootstrap_resamples':protocol['bootstrap_resamples'],'bootstrap_seed':protocol['bootstrap_seed'],
            'convention':'basic error/inverted_cdf; PCG64; float64/fsum; conservative ties/add-one two-sided test'},
        'input_identity_sha256':canonical_sha256([unique[k] for k in sorted(unique)])}
