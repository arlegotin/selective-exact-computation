"""Development-only planning diagnostics; no sign or elapsed-time stop rules."""
from collections import defaultdict
import math
from statistics import variance
import numpy as np
from sec.analysis import bootstrap_summary, zero_event_upper


def _variance(values):
    return variance(values) if len(values)>1 else None


def variance_components(rows):
    """Descriptive nested mean variances, not an unidentified random-effects fit.

    Position/tape variances include residual measurement noise. Shared sessions
    are averaged within the same draw before estimating document dispersion.
    """
    groups=defaultdict(list)
    for r in rows:groups[(r['document_id'],r['session_id'],r['position'],r['tape_id'])].append(r['effect_us'])
    repeats=[variance(v) for v in groups.values() if len(v)>1]
    tapes=defaultdict(list)
    for (d,s,p,t),v in groups.items():tapes[(d,s,p)].append(math.fsum(v)/len(v))
    tapevars=[variance(v) for v in tapes.values() if len(v)>1]
    positions=defaultdict(list)
    for (d,s,p),v in tapes.items():positions[(d,s)].append(math.fsum(v)/len(v))
    posvars=[variance(v) for v in positions.values() if len(v)>1]
    docs=defaultdict(list)
    for (d,s),v in positions.items():docs[d].append(math.fsum(v)/len(v))
    document_means=[math.fsum(v)/len(v) for v in docs.values()]
    avg=lambda xs: math.fsum(xs)/len(xs) if xs else None
    return {'timing_repeat_variance_us2':avg(repeats),'tape_variance_us2':avg(tapevars),
        'position_variance_us2':avg(posvars),'between_document_variance_us2':_variance(document_means),
        'session_diagnostic_variance_us2':avg([variance(v) for v in docs.values() if len(v)>1]),
        'document_count':len(docs),'tape_cell_count':len(groups),
        'interpretation':'nested descriptive variances include residual noise; no identifiable variance component subtraction; sessions fixed'}


def precision_plan(effects, half_widths_us, population):
    if len(effects)<2 or type(population) is not int or population<1:raise ValueError('at least two development documents and positive population required')
    if not half_widths_us or any(not math.isfinite(h) or h<=0 for h in half_widths_us):raise ValueError('absolute positive resolutions required')
    sd=math.sqrt(variance(effects));result=[]
    for h in half_widths_us:
        desired=max(2,math.ceil((1.959963984540054*sd/h)**2))
        n=min(population,desired)
        result.append({'half_width_us':h,'desired_documents':desired,'documents':n,'census':n==population,
            'attainable_normal_half_width_us':1.959963984540054*sd/math.sqrt(n),
            'rule':'normal approximation to fixed-session document mean; no FPC; bootstrap/tail diagnostics accompany'})
    return result


def calibrate_bootstrap(vectors, endpoint_tolerance_us, log_ratio_tolerance, alpha, family_size, seed, tail_probability_tolerance):
    """Pilot-only doubling until two streams and simultaneous DKW brackets settle.

    DKW gives a conservative simultaneous CDF Monte Carlo band; it concerns
    simulation accuracy only, never the number of experimental documents.
    """
    if any(not math.isfinite(x) or x<=0 for x in (endpoint_tolerance_us,log_ratio_tolerance,tail_probability_tolerance)):
        raise ValueError('positive Monte Carlo tolerances required')
    if not 0<alpha<1 or type(family_size) is not int or family_size<0:raise ValueError('invalid family/alpha')
    confidence=.95;threshold=alpha/max(1,family_size)
    # Resolve the two-sided Holm tail even in a zero-event simulated tail.
    b=max(math.ceil(2/threshold), math.ceil(math.log(8/(1-confidence))/(2*tail_probability_tolerance**2)))
    previous=None
    while True:
        epsilon=math.sqrt(math.log(8/(1-confidence))/(2*b))
        streams=[];stable=True
        for stream in (0,1):
            summary=bootstrap_summary(vectors,b,seed+stream,alpha)
            brackets=[]
            for values,tolerance in ((summary['bootstrap_effects'],endpoint_tolerance_us),(summary['bootstrap_log_ratios'],log_ratio_tolerance)):
                for q in (alpha/2,1-alpha/2):
                    lo,hi=np.quantile(values,[max(0,q-epsilon),min(1,q+epsilon)],method='inverted_cdf')
                    brackets.append([float(lo),float(hi)])
                    stable=stable and hi-lo<=tolerance
            streams.append({'seed':seed+stream,'effect_ci':summary['ci'],'log_ratio_ci':np.log(summary['ratio_ci']).tolist(),'quantile_brackets':brackets})
        for name,tolerance in (('effect_ci',endpoint_tolerance_us),('log_ratio_ci',log_ratio_tolerance)):
            stable=stable and max(abs(x-y) for x,y in zip(streams[0][name],streams[1][name]))<=tolerance
            if previous:
                stable=stable and all(max(abs(x-y) for x,y in zip(a[name],p[name]))<=tolerance for a,p in zip(streams,previous))
        if stable and previous is not None:
            return {'stable':True,'resamples':b,'streams':streams,'previous_resamples':b//2,
                'dkw_cdf_epsilon':epsilon,'confidence':confidence,'tail_probability_tolerance':tail_probability_tolerance,
                'smallest_two_sided_p':2/(b+1),'holm_min_threshold':threshold,
                'endpoint_tolerance_us':endpoint_tolerance_us,'log_ratio_tolerance':log_ratio_tolerance,
                'rule':'two independent PCG64 streams, DKW simultaneous endpoint brackets, B versus 2B; pilot only'}
        previous=streams;b*=2


def tail_diagnostics(rows):
    scopes=defaultdict(dict);domain_scopes=defaultdict(set);identities={}
    for r in rows:
        if r['forced']:continue
        identity={k:r[k] for k in ('model_id','format_id','state_id')}
        key='/'.join(identity.values());domain=r['tape_domain']
        if key in identities and identities[key]!=identity:raise ValueError('ambiguous incidence scope identity')
        identities[key]=identity;domain_scopes[domain].add(key)
        previous=scopes[key].setdefault(domain,r['event'])
        if previous!=r['event']:raise ValueError('same logical draw has conflicting slow-path outcome')
    result={}
    for key,domains in sorted(scopes.items()):
        count=sum(domains.values());n=len(domains)
        result[key]={**identities[key],'tape_domains':sorted(domains),
            'fresh_tapes':n,'events':count,'zero_event_upper':zero_event_upper(n) if not count else None,
            'interval_scope':'pointwise statewise 95%; pseudorandom distinct domains treated as independent trials'}
    return {'scopes':result,'independent_domain_count':len(domain_scopes),
        'domain_scopes':{domain:sorted(keys) for domain,keys in sorted(domain_scopes.items())},'pooled_bound':None,
        'pooling':'none; overlapping key/counter domains across models/configurations/states are dependent; no joint statewise claim'}


def repetition_plan(components, resolution_us, positions, tapes):
    """Bound repeat SE contribution by one quarter of the reporting resolution."""
    v=components['timing_repeat_variance_us2']
    if v is None:return {'repeats':None,'reason':'repeat variance unidentified; collect repeated paired blocks'}
    repeats=max(1,math.ceil(v/(positions*tapes*(resolution_us/4)**2)))
    return {'repeats':repeats,'rule':'repeat-noise standard error <= absolute reporting resolution / 4',
            'resolution_us':resolution_us,'position_count':positions,'fresh_tapes_per_position':tapes}


def incidence_count(probability_resolution, alpha=.05):
    """Fixed fresh-tape design for a desired statewise zero-event upper bound."""
    if not 0<probability_resolution<1 or not 0<alpha<1:raise ValueError('interior probability resolution required')
    return math.ceil(math.log(alpha)/math.log1p(-probability_resolution))


def warmup_rule(precision_us):
    if not math.isfinite(precision_us) or precision_us<=0:raise ValueError('positive planned warmup precision required')
    return {'initial_window_repeats':2,'window_growth':2,'successive_stable_comparisons':2,
        'planned_precision_us':precision_us,'allowance_fraction':.25,'confidence':.95,
        'pairing':'sec-warmup-pair-v1',
        'uncertainty':'normal matched-difference SE with alpha/(look*(look+1)*methods) spending; approximate independent paired-residual diagnostic, serial dependence can invalidate coverage'}


def warmup_trend(previous, current, *, precision_us, look):
    """Conditional matched-window diagnostic; never select the smaller SE.

    Approximate normal mean/estimated-variance assumptions apply to paired
    residuals conditional on the fixed matched order. Serial dependence can
    invalidate them. This is not stationarity proof or exact sequential coverage.
    """
    from statistics import NormalDist
    import re
    from sec.artifacts import canonical_sha256
    rule=warmup_rule(precision_us)
    if type(look) is not int or look<1:raise ValueError('positive warmup look required')
    for window in (previous,current):
        if (window.get('format')!='sec-warmup-window-v1' or not isinstance(window.get('methods'),dict)
            or not window['methods'] or not re.fullmatch('[0-9a-f]{64}',str(window.get('run_manifest_sha256','')))):
            raise ValueError('explicit verified warmup window identities required')
    if previous['run_manifest_sha256']!=current['run_manifest_sha256'] or set(previous['methods'])!=set(current['methods']):
        raise ValueError('warmup window manifest/method identity differs')
    def indexed(records,method):
        result={}
        for record in records:
            identity=record.get('identity',{});key=record.get('pair_id')
            if (not identity or identity.get('member',{}).get('method_id')!=method
                or key!=canonical_sha256(identity) or key in result
                or not re.fullmatch('[0-9a-f]{64}',str(record.get('raw_record_sha256','')))):
                raise ValueError('warmup pairing identity/hash duplicated or changed')
            value=record.get('elapsed_us')
            if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
                raise ValueError('finite complete warmup timings required')
            result[key]=value
        if len(result)<2:raise ValueError('two matched complete timings required')
        return result
    tail=.05/(2*look*(look+1)*len(previous['methods']))
    z=-NormalDist().inv_cdf(tail);diagnostics={}
    for method in sorted(previous['methods']):
        first=indexed(previous['methods'][method],method);second=indexed(current['methods'][method],method)
        if set(first)!=set(second):raise ValueError('missing or extra warmup draw/order/hidden identities')
        keys=sorted(first);a=[first[k] for k in keys];b=[second[k] for k in keys];n=len(keys)
        ma=math.fsum(a)/n;mb=math.fsum(b)/n;difference=mb-ma
        differences=[y-x for x,y in zip(a,b)]
        va=variance(a);vb=variance(b);vd=variance(differences)
        covariance=math.fsum((x-ma)*(y-mb) for x,y in zip(a,b))/(n-1)
        se=math.sqrt(vd/n);bound=abs(difference)+z*se
        diagnostics[method]={'difference_us':difference,'estimated_se_us':se,'trend_plus_uncertainty_us':bound,
            'matched_pairs':n,'pairing_sha256':canonical_sha256(keys),'window_variances_us2':[va,vb],
            'window_covariance_us2':covariance,'difference_variance_us2':vd,
            'unpaired_se_us':math.sqrt((va+vb)/n),'stable':bound<=precision_us*.25}
    return {'stable':all(x['stable'] for x in diagnostics.values()),'allowance_us':precision_us*.25,
        'look':look,'normal_critical':z,'methods':diagnostics,'rule':rule}
