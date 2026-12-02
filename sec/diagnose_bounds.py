"""Ideal independent scalar-box diagnostics; these are not latency predictions."""
from fractions import Fraction as F
from sec.contracts import Interval, JsonMap
from sec.intervals_cpu import intersect, _precision
from sec.log_domain import point, add, sub, mul, logsumexp, logaddexp, probability, exclusions


def box_diagnostics(log_lower: tuple[Interval, ...], log_upper: tuple[Interval, ...],
                    precision_bits: int, *, zero_width_rows: tuple[int, ...] = ()) -> JsonMap:
    """Enclose scalar-box quantities over supplied log-input uncertainty.

    Exact point equality is automatic; nonpoint equality requires externally
    established scalar identity in zero_width_rows. Equal rounded intervals
    do not prove equality. Runtime interval fields intentionally retain exact
    Fraction endpoints; use artifact serialization at the JSON boundary.
    """
    p = precision_bits
    _precision(p)
    n = len(log_lower)
    if not n or n != len(log_upper):
        raise ValueError("nonempty matching bounds required")
    if len(set(zero_width_rows)) != len(zero_width_rows) or any(type(i) is not int or not 0 <= i < n for i in zero_width_rows):
        raise ValueError("invalid zero-width row IDs")
    lower, upper = list(log_lower), list(log_upper)
    known = set(zero_width_rows)
    for i, (a, b) in enumerate(zip(lower, upper)):
        if a.lo > b.hi:
            raise ValueError("reversed scalar box")
        if a.lo == a.hi == b.lo == b.hi:
            known.add(i)
        if i in known:
            lower[i] = upper[i] = intersect(a, b)
    L = logsumexp(lower, p)
    others_l, others_u = exclusions(lower, p), exclusions(upper, p)
    Q = LB = QG = alpha = point(0)
    for i, (a, b) in enumerate(zip(lower, upper)):
        low_den = logaddexp(b, others_l[i], p)
        high_den = logaddexp(a, others_u[i], p)
        minimum = probability(a, high_den, p)
        maximum = probability(b, low_den, p)
        alpha = add(alpha, minimum)
        if i in known:
            continue
        q = sub(maximum, probability(a, low_den, p))
        q = Interval(max(F(0), q.lo), min(F(1), q.hi))
        weight = sub(point(1), probability(a, L, p))
        Q = add(Q, q)
        LB = add(LB, mul(q, weight))
        g = sub(maximum, minimum)
        QG = add(QG, Interval(max(F(0), g.lo), min(F(1), g.hi)))
    return {"Q": Q, "LB": LB, "Q_G": QG,
            "alpha": Interval(max(F(0), alpha.lo), min(F(1), alpha.hi)),
            "zero_width_rows": sorted(known),
            "semantics": "scalar log-input uncertainty; explicit identity provenance"}


# Historical formulas intentionally retain their original empirical FP64
# arithmetic and padding. They are never residual-certificate verification.
def historical_symmetric(weights, hidden, bits, group_size):
    import numpy as np
    W,h=np.asarray(weights,dtype=np.float64),np.asarray(hidden,dtype=np.float64)
    g=group_size;wg=W.reshape(len(W),-1,g);hg=h.reshape(len(h),-1,g)
    qmax=2**(bits-1)-1
    scales=np.max(np.abs(wg),axis=-1,keepdims=True)/qmax
    scales=np.where(scales==0,1.,scales).astype(np.float16).astype(np.float64)
    decoded=np.rint(wg/scales).clip(-qmax,qmax)*scales
    residual=np.linalg.norm(wg-decoded,axis=-1)
    stored=residual.astype(np.float16)
    short=stored.astype(np.float64)<residual
    stored[short]=np.nextafter(stored[short],np.float16(np.inf))
    a=decoded.reshape(W.shape)@h.T;z=W@h.T
    eps=(stored.astype(np.float64)@np.linalg.norm(hg,axis=-1).T)*(1+1e-12)+1e-10
    error=np.abs(z-a)
    if not np.all(error<=eps+1e-9):raise ValueError('historical empirical containment failed')
    low,high=a-eps,a+eps
    def lse(x):
        maximum=x.max(axis=0)
        return maximum+np.log(np.exp(x-maximum).sum(axis=0))
    shift=high.max(axis=0);l=np.exp(low-shift);u=np.exp(high-shift);delta=u-l
    L,U=l.sum(axis=0),u.sum(axis=0)
    Q=(delta/(L+delta)).sum(axis=0)
    QG=(u/(L+delta)-l/(U-delta)).sum(axis=0)
    alpha=(l/(U-delta)).sum(axis=0)
    p=np.exp(z-lse(z));pq=np.exp(a-lse(a))
    kl=(p*(np.log(np.maximum(p,1e-300))-np.log(np.maximum(pq,1e-300)))).sum(axis=0)
    return {'bits':bits,'group_size':g,'states':len(h),'guarantee':'historical_empirical_only',
        'mean_abs_logit_error':float(error.mean()),'max_abs_logit_error':float(error.max()),
        'mean_certificate_halfwidth':float(eps.mean()),'max_certificate_halfwidth':float(eps.max()),
        'mean_target_to_coarse_kl':float(kl.mean()),'mean_exact_rows_squeeze':float(Q.mean()),
        'max_exact_rows_squeeze':float(Q.max()),'mean_exact_rows_gumbel':float(QG.mean()),
        'mean_optimal_no_query_probability':float(alpha.mean()),
        'mean_log_envelope_ratio':float((lse(high)-lse(low)).mean()),
        'logical_head_bit_ratio':float((bits+32/g+16*Q.mean()/len(W))/16),
        'per_state_squeeze_rows':Q.tolist()}


def reproduce_historical(bundle, checkpoint_manifest, out):
    import json
    from pathlib import Path
    import time
    import numpy as np
    from sec.audit_sources import audit_sources,SOURCE_HASHES
    from sec.assets import file_sha256,save_json
    from sec.certificates import _read_original,_expand
    bundle,out=Path(bundle),Path(out)
    if file_sha256(bundle)!=SOURCE_HASHES['beyond_quantization_reproducible.zip']:
        raise ValueError('historical bundle identity mismatch')
    root=Path(__file__).resolve().parent.parent
    audit=audit_sources(root,out/'source-audit.json')
    historical=Path(audit['extraction_root'])/'research_real_head'
    expected=json.loads((historical/'head_results.json').read_text())
    before=file_sha256(historical/'hidden_states.npz')
    with np.load(historical/'hidden_states.npz',allow_pickle=False) as archive:
        h=archive['h'];labels=json.loads(str(archive['labels']))
    words,identity=_read_original(Path(checkpoint_manifest))
    checksums=json.loads((historical/'model/checksums.json').read_text())
    if identity['weight_sha256']!=checksums['model.safetensors']['sha256'] or identity['vocabulary_sha256']!=checksums['tokenizer.json']['sha256']:
        raise ValueError('historical checkpoint/tokenizer identity mismatch')
    if identity['V']!=49152 or identity['d']!=576:
        raise ValueError('historical study requires original SmolLM2 head')
    W=_expand(words).astype(np.float64);started=time.perf_counter()
    cell_identity={'bundle_sha256':file_sha256(bundle),'checkpoint':identity,'official_states_sha256':before,
        'implementation_sha256':file_sha256(Path(__file__)),'supplied_results_sha256':file_sha256(historical/'head_results.json')}
    results,comparisons=historical_cells(expected['results'],W,h,cell_identity,out/'cells')
    if file_sha256(historical/'hidden_states.npz')!=before:raise ValueError('official historical states changed')
    report={'status':'reproduced','guarantee':'historical_empirical_only','bundle_sha256':file_sha256(bundle),
        'checkpoint':identity,'supplied_checkpoint_checksums':checksums,'official_states_sha256':before,
        'official_states_shape':list(h.shape),'state_labels':labels,'numpy_version':np.__version__,
        'source_script_sha256':file_sha256(historical/'evaluate_head.py'),
        'implementation_sha256':file_sha256(Path(__file__)),'supplied_results_sha256':file_sha256(historical/'head_results.json'),
        'supplied_reference_validation':json.loads((historical/'reference_validation.json').read_text()),
        'comparison':{'relative_tolerance':1e-8,'absolute_tolerance':1e-9,
            'justification':'empirical FP64/BLAS reduction/platform differences propagated through exponentials and ratios; tolerances compare historical outputs only, never admit new residual inequalities',
            'results':comparisons},'results':results,'elapsed_seconds':time.perf_counter()-started,
        'body_validation':'not rerun; official archived states reused unchanged; no independent body validation claimed',
        'new_affine_study':'separate development diagnostic assets/results; historical symmetric metadata is not a new exact certificate'}
    save_json(out/'reproduction.json',report)
    return report


def empirical_box_diagnostics(lower,upper):
    """Stable exclusion sums; underflow/range loss routes to directed MPFR."""
    import numpy as np
    from sec.intervals_cpu import NumericalRangeError
    a,b=np.asarray(lower,dtype=np.float64),np.asarray(upper,dtype=np.float64)
    if a.ndim!=1 or a.shape!=b.shape or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a>b):raise ValueError('finite ordered boxes required')
    if len(a)==1:return {'status':'empirical_fp64','Q':0.,'LB':0.,'Q_G':0.,'alpha':1.}
    def excluded(x):
        prefix=np.logaddexp.accumulate(x);suffix=np.logaddexp.accumulate(x[::-1])[::-1]
        return np.logaddexp(np.r_[-np.inf,prefix[:-1]],np.r_[suffix[1:],-np.inf])
    try:
        with np.errstate(over='raise',under='raise',invalid='raise',divide='raise'):
            other_l,other_u=excluded(a),excluded(b)
            dl=np.logaddexp(b,other_l);du=np.logaddexp(a,other_u)
            maximum=b-dl;minimum=a-du
            width=b-a
            q=np.exp(maximum)*(-np.expm1(-width))
            gap=minimum-maximum
            if np.any(gap>0):raise FloatingPointError('rounded probability ordering')
            qg=np.exp(maximum)*(-np.expm1(gap))
            alpha=np.exp(minimum).sum()
            logL=np.logaddexp.reduce(a)
            weight=-np.expm1(a-logL)
            answer={'status':'empirical_fp64','Q':float(q.sum()),'LB':float((q*weight).sum()),'Q_G':float(qg.sum()),'alpha':float(alpha)}
            if not 0<=answer['alpha']<=1 or not 0<=answer['LB']<=answer['Q']<=len(a):raise FloatingPointError('rounded aggregate ordering')
            return answer
    except FloatingPointError:
        low=tuple(point(F(float(x))) for x in a);high=tuple(point(F(float(x))) for x in b)
        try:
            values=box_diagnostics(low,high,128)
            return {'status':'directed_mpfr',**{k:{'lower':str(values[k].lo),'upper':str(values[k].hi)} for k in ('Q','LB','Q_G','alpha')}}
        except NumericalRangeError as error:
            return {'status':'mpfr_range_unrepresentable','reason':str(error),'policy':'retain range failure; no clipping or zero substitution'}


def development_states(state_manifest,target,design):
    """Read historical immutable h, validating its target, never its producer age.

    This is intentionally distinct from the strict producer-resume source guard.
    h is a fixed input to the head; no body inference or recollection occurs.
    """
    import json
    from pathlib import Path
    import numpy as np
    from sec.assets import file_sha256
    from sec.artifacts import canonical_sha256
    from sec.collect_states import read_state_shard,source_binding
    collection=json.loads(Path(state_manifest).read_text())
    if collection['status']!='complete' or collection['split']!='development':raise ValueError('complete development states required; protected outcomes sealed')
    matches=[m for m in collection['models'].values() if m['source_identity']['checkpoint_sha256']==target['weight_sha256']]
    if len(matches)!=1:raise ValueError('state target model mismatch')
    model=matches[0];source=model['source_identity'];producer=collection['identity']['source_binding']
    if design.get('collection_sha256',file_sha256(Path(state_manifest)))!=file_sha256(Path(state_manifest)):
        raise ValueError('frozen state collection target changed')
    if producer.get('packages') and producer['packages']!=source_binding()['packages']:
        raise ValueError('body dependency target changed; new states or proved compatibility required')
    if source.get('model_class_source') and file_sha256(Path(source['model_class_source']))!=source['model_class_sha256']:
        raise ValueError('body implementation target changed')
    if model['status']!='complete' or source['tokenizer_sha256']!=target['vocabulary_sha256'] or any(source[k]!='bfloat16' for k in ('body_dtype','hidden_dtype','kv_dtype')) or source['tied_identity'] is not True:
        raise ValueError('state precision/tokenizer/tied target mismatch')
    states=[];references=[]
    for doc in design['documents']:
        item=model['documents'][doc];r=item['shard']
        expected={'model_revision':target['model_revision'],'checkpoint_sha256':target['weight_sha256'],
            'tokenizer_sha256':target['vocabulary_sha256'],'body_source_sha256':source['model_class_sha256'],
            'source_binding_sha256':canonical_sha256(producer),'bos_policy':source['bos_policy'],
            'native_dtype':'bfloat16','storage_dtype':'float32','kv_reset_per_chunk':True,'document_id':doc}
        if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('saved state target/provenance mismatch')
        if doc not in collection['identity']['selected_document_ids'] or len(r['position'])!=r['shape'][0] or len(set(r['position']))!=len(r['position']) or any(not 0<=p<r['token_count'] for p in r['position']):raise ValueError('saved state position target mismatch')
        value=read_state_shard(Path(item['path']),r)
        if value.shape[1]!=target['d'] or np.any(value.view(np.uint32)&0xffff):raise ValueError('saved hidden dtype/dimension target mismatch')
        states.extend(value)
        references.extend({'document_id':doc,'position':position,'sha256':r['sha256'],'dataset':r['dataset'],'source_split':r['source_split']} for position in r['position'])
    return np.stack(states),{'producer_source_commit':collection['source_commit'],'producer_source_binding':producer,
        'collection_sha256':file_sha256(Path(state_manifest)),'references':references,'source_identity':source,
        'consumer_compatibility':'immutable payload plus checkpoint/tokenizer/body/precision/BOS/position target; producer code identity retained, no recollection'}


def diagnostic_design(state_manifest,out):
    import json
    from pathlib import Path
    from sec.assets import save_json,file_sha256
    from sec.data import reservoir_positions
    collection=json.loads(Path(state_manifest).read_text())
    if collection['split']!='development' or collection['status']!='complete':raise ValueError('only complete development collection admitted')
    models=list(collection['models'].values());records=models[0]['documents'];documents=[];strata=[]
    for dataset,split in (('wikitext','train'),('wikitext','validation'),('human_eval','all'),('gsm8k','train')):
        available=sorted(doc for doc,r in records.items() if r['shard']['dataset']==dataset and r['shard']['source_split']==split)
        selected=[available[i] for i in reservoir_positions(len(available),8,1701,f'task7-initial-diagnostics/{dataset}/{split}')]
        documents.extend(selected);strata.append({'dataset':dataset,'source_split':split,'documents':selected})
    if any(any(doc not in m['documents'] for doc in documents) for m in models):raise ValueError('shared diagnostic documents unavailable')
    design={'version':1,'seed':1701,'domain':'task7-initial-diagnostics','documents':documents,'strata':strata,
        'selection':'eight outcome-blind uniformly seeded documents per development stratum; all saved positions; shared documents across heads/formats',
        'collection_sha256':file_sha256(Path(state_manifest)),
        'production_boxes':'first selected state of each stratum, all formats; qualified correctness transport',
        'scope':'initial development diagnostic; no protected outcomes or final primary-format selection'}
    path=Path(out)/'design.json'
    if path.exists() and json.loads(path.read_text())!=design:raise ValueError('frozen diagnostic design conflict')
    save_json(path,design);return design


def diagnose_asset(asset,state_manifest,config):
    import json
    from pathlib import Path
    import time
    import resource
    import numpy as np
    from sec.certificates import verify_certificates,asset_bytes
    from sec.pack import decode_codes
    from sec.assets import save_json,file_sha256
    from sec.artifacts import canonical_sha256
    from sec.collect_states import source_binding
    settings=config['diagnostic'];out=Path(settings['out']);design=json.loads((out/'design.json').read_text())
    target={'model_revision':asset.model_revision,'weight_sha256':asset.weight_sha256,'vocabulary_sha256':asset.vocabulary_sha256,'d':asset.d}
    h,provenance=development_states(state_manifest,target,design)
    proof=verify_certificates(asset);binding=source_binding()
    identity={'asset':asset.certificate_id,'design_sha256':canonical_sha256(design),'states':provenance,
              'consumer_source_binding':binding,'settings':settings}
    path=out/f'{asset.weight_sha256[:12]}-q{asset.bits}-g{asset.group_size}.json'
    if path.exists():
        saved=json.loads(path.read_text())
        if saved['identity']!=identity:raise ValueError('diagnostic identity conflict')
        return saved
    began=time.perf_counter();dp=asset.d_padded;G=asset.group_size
    hp=np.pad(h.astype(np.float64),((0,0),(0,dp-asset.d)))
    hn=np.linalg.norm(hp.reshape(len(h),-1,G),axis=-1)
    centers=np.empty((asset.V,len(h)),dtype=np.float64);eps=np.empty_like(centers)
    for start in range(0,asset.V,256):
        stop=min(start+256,asset.V)
        codes=decode_codes(asset.packed_codes[start:stop],asset.bits,dp).reshape(stop-start,-1,G)
        coefficient=(asset.scales[start:stop].astype(np.float64)[...,None]*codes+asset.affine_biases[start:stop].astype(np.float64)[...,None]).reshape(stop-start,dp)
        centers[start:stop]=coefficient@hp.T
        eps[start:stop]=asset.residual_norm_up[start:stop].astype(np.float64)@hn.T
    empirical_setup=time.perf_counter()-began;states=[];production=[]
    first_by_stratum={}
    for index,ref in enumerate(provenance['references']):first_by_stratum.setdefault((ref['dataset'],ref['source_split']),index)
    for index,ref in enumerate(provenance['references']):
        lower,upper=centers[:,index]-eps[:,index],centers[:,index]+eps[:,index]
        metrics=empirical_box_diagnostics(lower,upper)
        # Explicit finite diagnostic random source; identical across formats and
        # heads for original row indices, not claimed to implement ideal bits.
        rng=np.random.Generator(np.random.Philox(np.random.SeedSequence([1701,index])))
        u=rng.random(asset.V)
        while np.any(u==0):u[u==0]=rng.random(np.count_nonzero(u==0))
        noise=-np.log(-np.log(u))
        observed=int(np.count_nonzero(upper+noise>=np.max(lower+noise)))
        states.append({'state':ref,'analytic':metrics,'observed_ideal_box_contenders':observed,
                       'mean_halfwidth':float(eps[:,index].mean()),'max_halfwidth':float(eps[:,index].max())})
        if index in first_by_stratum.values() and settings.get('qualification_id'):
            from sec.numerics_contract import sketch_dot_intervals,PreservingFallback
            from sec.metal_backend import LAST_DISPATCH
            from sec.oracles import CpuHeadOracle
            started=time.perf_counter()
            try:
                box=sketch_dot_intervals(h[index],asset,asset.support_row_ids,settings['qualification_id'])
                execution={'route':'qualified_metal','dispatch':dict(LAST_DISPATCH)}
            except PreservingFallback as error:
                oracle=CpuHeadOracle(asset,prepare_sketch=True)
                box=oracle.sketch_intervals(h[index],asset)
                execution={'route':'preserving_cpu','reason':str(error)}
            elapsed=time.perf_counter()-started
            # Check actual real-head selected rows against the independent exact
            # original oracle; choose solely by row ID, not favorable values.
            check_rows=(0,asset.V//2,asset.V-1)
            oracle=CpuHeadOracle(asset);exact=oracle.exact_dyadic_rows(h[index],check_rows,asset)
            if any(not F(float(box.lower[i]))<=z<=F(float(box.upper[i])) for i,z in exact.items()):raise ValueError('actual production box lost original logit')
            production.append({'state':ref,'execution':execution,'host_total_seconds':elapsed,
                'observed_frozen_box_contenders':int(np.count_nonzero(box.upper.astype(np.float64)+noise>=np.max(box.lower.astype(np.float64)+noise))),
                'analytic_frozen_box':empirical_box_diagnostics(box.lower,box.upper),
                'exact_original_row_checks':list(check_rows),'max_width':float(np.max(box.upper-box.lower))})
    if source_binding()!=binding:raise ValueError('consumer source changed during diagnosis')
    result={'status':'complete','identity':identity,'proof':proof,'states':states,'production':production,
        'definitions':{'ideal':'empirical FP64 exact-affine center and certified residual Cauchy widths; analytic Q/LB/Q_G/alpha estimates, directed MPFR on exceptional arithmetic',
            'production':'actual qualified frozen boxes; original-row checks only audit three preselected rows, not sampling queries',
            'contenders':'number of rows upper_i+G_i >= max_j(lower_j+G_j); one finite NumPy Philox draw/state, shared across formats; not expected query count or strict sampler result',
            'latency':'correctness transport process/copy/setup included; no steady-state performance claim'},
        'bytes':asset_bytes(asset),'resources':{'empirical_centers_and_widths_bytes':int(centers.nbytes+eps.nbytes),
            'hidden_and_norm_bytes':int(h.nbytes+hp.nbytes+hn.nbytes),'decoded_tile_peak_elements':256*dp,
            'process_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
        'empirical_setup_seconds':empirical_setup,'total_seconds':time.perf_counter()-began,
        'traffic_model':'per production coarse call packed+metadata+hidden+norm+output buffers; actual transport input/output bytes separate; no original row bytes for coarse scan; add 2*d per audited original row',
        'historical_comparison':'new native affine formats and independent development states; not equivalent to archived symmetric official-state study'}
    save_json(path,result);return result


def historical_cells(expected,weights,hidden,identity,out):
    """Retain independently compared completed configurations across interruption."""
    from pathlib import Path
    from time import monotonic_ns
    from uuid import uuid4
    import numpy as np
    from sec.artifacts import canonical_sha256,publish_json,read_verified_json
    from sec.resume import validate_resume,record_failure
    out=Path(out);results=[];comparisons=[]
    for old in expected:
        key={'identity':identity,'bits':old['bits'],'group_size':old['group_size'],'expected_sha256':canonical_sha256(old)}
        path=out/('cell-'+canonical_sha256(key)+'.json')
        if path.exists():
            saved=read_verified_json(path);validate_resume(saved['identity'],key);value=saved['value']
        else:
            invocation=uuid4().hex;started=monotonic_ns()
            publish_json(out/'attempts'/(invocation+'-begin.json'),{'identity':key,'unknown_killed_suffix':True})
            try:value=historical_symmetric(weights,hidden,old['bits'],old['group_size'])
            except BaseException as error:
                record_failure(error,{'identity':key,'invocation_id':invocation,'elapsed_ns':monotonic_ns()-started,'unknown_killed_suffix':True},out)
                raise
            publish_json(path,{'identity':key,'value':value,'invocation_id':invocation,'elapsed_ns':monotonic_ns()-started})
        differences={}
        for name,actual in value.items():
            if name=='guarantee':continue
            if isinstance(actual,(int,float,list)):
                actual=np.asarray(actual);target=np.asarray(old[name])
                if not np.allclose(actual,target,rtol=1e-8,atol=1e-9):raise ValueError(f'historical comparison failed: {old["bits"]}/{old["group_size"]}/{name}')
                differences[name]=float(np.max(np.abs(actual-target)))
        results.append(value);comparisons.append({'bits':old['bits'],'group_size':old['group_size'],'maximum_absolute_differences':differences})
    return results,comparisons
