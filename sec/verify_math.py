"""Reproducible CPU mathematical evidence, separate from measured performance."""
from fractions import Fraction as F
from itertools import product
import hashlib
import math
import importlib.metadata
import platform
import subprocess
import sys
import gmpy2
from pathlib import Path
import numpy as np
from sec.artifacts import canonical_bytes, canonical_sha256, publish_atomic
from sec.contracts import HeadAsset, LogitIntervals, TapeKey, TapeCursor
from sec.diagnose_bounds import box_diagnostics
from sec.intervals_cpu import log_interval, MPFR_CONTRACT
from sec.random_tape import TAPE_MAPPING
from sec.log_domain import point
from sec.mass_tapes import mass_tapes
from sec.math_checks import (check_corner, check_log_target, full_rational_race,
                             full_rational_squeeze, full_real_race, full_real_squeeze)
from sec.samplers_cpu import (dense_gumbel, shortlist_gumbel, adaptive_gumbel,
                              residual_race_rational, squeeze_rational, residual_race, squeeze)


class ExactLogFixture:
    """Analytic exact log-mass fixture, independent of exponent evaluation."""
    def __init__(self, values):
        self.values = values
    def log_mass_interval(self,i,p):
        return point(self.values[i])


class SuppliedBoxFixture:
    """Math-only independent envelope and target, never a packed head stand-in."""
    def __init__(self, lower, upper, values):
        self.lower,self.upper,self.values = lower,upper,values
        self.reads = []
    def sketch_intervals(self,h,asset):
        return LogitIntervals(tuple(range(len(self.lower))), np.array(self.lower,dtype=object),
                              np.array(self.upper,dtype=object),"mathematical-supplied-box-v1",True)
    def exact_dyadic_rows(self,h,ids,asset):
        self.reads.extend(ids)
        return {i:self.values[i] for i in ids}


def _asset(n):
    return HeadAsset("math-fixture","1"*64,"2"*64,n,1,64,"bfloat16",np.zeros((n,12),dtype=np.uint32),
                     np.zeros((n,1),dtype=np.float32),np.zeros((n,1),dtype=np.float32),np.zeros((n,1),dtype=np.float32),
                     64,6,np.zeros((n,1),dtype=np.uint16),None,"mathematical-supplied-box-v1",tuple(range(n)),Path("fixture.json"))


def _gumbel_tapes(seed,sample,n):
    return {i:TapeCursor(TapeKey(seed,sample,i,"gumbel",1),0,b"") for i in range(n)}


def _json(value):
    from sec.contracts import Interval
    if isinstance(value,Interval):
        return {"lo":str(value.lo),"hi":str(value.hi)}
    if isinstance(value,F):
        return str(value)
    if isinstance(value,dict):
        return {str(k):_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):
        return [_json(v) for v in value]
    return value


def _provenance():
    root = Path(__file__).resolve().parent.parent
    # Hash actual executable/schema/fixture bytes, including untracked new
    # modules; a git diff alone omits them. No stale doctor record is reused.
    paths = sorted(set(root.glob('sec/**/*.py')) | set(root.glob('schemas/*.json')) |
                   set(root.glob('tests/**/*.py')) | set(root.glob('tests/fixtures/*.json')) |
                   {root/'pyproject.toml',root/'requirements.lock'})
    files = {str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    commit = subprocess.run(['git','rev-parse','HEAD'],cwd=root,capture_output=True,check=True).stdout.decode().strip()
    diff = subprocess.run(['git','diff','--binary','HEAD','--','sec','schemas','tests','pyproject.toml','requirements.lock'],
                          cwd=root,capture_output=True,check=True).stdout
    status = subprocess.run(['git','status','--porcelain','--untracked-files=all','--','sec','schemas','tests','pyproject.toml','requirements.lock'],
                            cwd=root,capture_output=True,check=True).stdout.decode()
    distributions = list(importlib.metadata.distributions())
    versions = {d.metadata['Name']:d.version for d in distributions}
    records = {d.metadata['Name']:hashlib.sha256(d.read_text('RECORD').encode()).hexdigest() for d in distributions if d.read_text('RECORD') is not None}
    return {'source':{'commit':commit,'file_sha256':files,'snapshot_sha256':canonical_sha256(files),
                      'dirty_patch_sha256':hashlib.sha256(diff).hexdigest(),'git_status':status,
                      'dirty_executable_snapshot':bool(status)},
            'dependency_lock_sha256':files['requirements.lock'],
            'installed_versions':dict(sorted(versions.items())),
            'installed_distribution_RECORD_sha256':dict(sorted(records.items())),
            'python':sys.version,'architecture':platform.machine(),
            'gmp_version':gmpy2.mp_version(),'mpfr_version':gmpy2.mpfr_version(),
            'rng_mapping':TAPE_MAPPING,'rng_mapping_sha256':canonical_sha256(TAPE_MAPPING),
            'cpu_contract':MPFR_CONTRACT,'cpu_contract_sha256':canonical_sha256(MPFR_CONTRACT),
            'gumbel_path':'direct directed MPFR over same-tape dyadic geometry; no lookup payload used',
            'gpu_qualification':'not_performed'}


def verify_math(config, out):
    provenance = _provenance()
    settings = config['math']['verification']
    seed, p = settings['fixture_seed'], config['math']['initial_precision_bits']
    samples = settings['coupled_samples_per_corner']
    counts = dict(corner_checks=0,rational_coupled_checks=0,real_coupled_checks=0,
                  gumbel_coupled_checks=0,diagnostic_exact_identities=0,negative_controls_detected=0)
    assumptions = {
        'ideal_randomness':'Probability-law theorems assume independent infinite fair bits; recorded Philox finite replay is reproducibility evidence, not a proof of that assumption.',
        'box':'Finite positive independent scalar mass box; honest original-row identity and bounds; generic real log oracle has convergent outward enclosures of the intended target.',
        'real_box':'Production freezes exact rational outer log endpoints before drawing. Full/pruned controls use the same box; no rounded exponential is substituted for the target.',
        'squeeze':'Each proposal label/height pair has fixed attempt-indexed independent domains. P(accept label i in an attempt)=f_i/U; first acceptance has probability f_i/sum(f).',
        'residual_race':'Independent baseline Exp(L) labeled l_i/L plus row rates f_i-l_i has total label rate f_i. E_i>=d_i*T implies excluded clock cannot beat T. Actual-zero rates are eliminated against the positive baseline threshold.',
        'gumbel':'Every excluded upper perturbed score is strictly below a valid surviving lower score; equal scores stay live. Positive temperature preserves maximizers.',
        'termination':'Almost sure under continuous nonboundary randomness, valid convergent enclosures and finite positive masses. Generic equality may remain unresolved. No attempt, precision or bit ceiling returns a token.',
        'arithmetic':'Exact Python integers/Fractions plus directed MPFR; tail enclosure t<=-q implies 0<exp(t)<=2^-q; small positive differences use an alternating-series enclosure.',
        'cache':'Original exact rows cached within one draw/refinement/resume only. Generic oracle original-read implementation is trusted; RealHeadLogMassOracle supplies explicit per-draw exact-row sessions.',
        'qualification':'CPU mathematical controls only. Packed sketch, Metal arithmetic, GPU equivalence and performance are unqualified here.'}
    # Every corner of generated positive boxes; includes zero widths and exact
    # ties. Noise values are exact deterministic rationals, so no numerical
    # random decision is shared with this independent inclusion proof check.
    n = settings['corner_dimension']
    for box_index in range(settings['corner_boxes']):
        lower = tuple(F(1+(box_index//(j+1))%3) for j in range(n))
        upper = tuple(a+F((box_index+j*j)%4) for j,a in enumerate(lower))
        noise = tuple(F(((box_index+seed)*(j+3))%13-6,3) for j in range(n))
        for values in product(*zip(lower,upper)):
            check_corner(lower,upper,values,noise)
            counts['corner_checks'] += 1
    boxes = [((F(1),F(1)),(F(2),F(3))),((F(1),F(2)),(F(1),F(4))),
             ((F(1),F(2),F(1)),(F(2),F(3),F(4)))]
    sample_id = 0
    for lower,upper in boxes:
        asset = _asset(len(lower))
        for values in product(*zip(lower,upper)):
            for _ in range(samples):
                for method,full in [(residual_race_rational,full_rational_race),(squeeze_rational,full_rational_squeeze)]:
                    reads = []
                    def query(i):
                        reads.append(i)
                        return values[i]
                    result = method(lower,upper,query,mass_tapes(seed,sample_id))
                    assert result.status == 'certified'
                    assert result.token_id == full(lower,upper,values,mass_tapes(seed,sample_id))
                    assert len(reads) == len(set(reads))
                    assert all(lower[i] != upper[i] for i in reads)
                    counts['rational_coupled_checks'] += 1
                # Different construction: these rationals now denote exact
                # LOGITS of a separately supplied box, not rational masses.
                winners = []
                for method in (dense_gumbel,shortlist_gumbel,adaptive_gumbel):
                    oracle = SuppliedBoxFixture(lower,upper,values)
                    r = method(oracle,np.ones(1),asset,_gumbel_tapes(seed,sample_id,len(lower)),0x3f800000)
                    assert r.status == 'certified'
                    assert len(oracle.reads) == len(set(oracle.reads))
                    winners.append(r.token_id)
                assert len(set(winners)) == 1
                counts['gumbel_coupled_checks'] += 2
                sample_id += 1
    real_cases = [((-1,0),(1,2),(0,1)),((-1,-1),(2,2),(-1,-1)),
                  ((-10**20,-10**20),(-10**20+2,-10**20+3),(-10**20,-10**20+1)),
                  ((-10**20,-1),(0,1),(-10**20,0))]
    for lo,hi,values in real_cases:
        lower,upper = tuple(map(point,lo)),tuple(map(point,hi))
        for sample in range(samples):
            for method,full in [(residual_race,full_real_race),(squeeze,full_real_squeeze)]:
                result = method(lower,upper,ExactLogFixture(values),mass_tapes(seed,sample))
                assert result.status == 'certified'
                assert result.token_id == full(lower,upper,ExactLogFixture(values),mass_tapes(seed,sample))
                counts['real_coupled_checks'] += 1
    diagnostics = []
    for lower in product((F(1),F(2)),repeat=3):
        for widths in product((F(0),F(1),F(3)),repeat=3):
            upper = tuple(a+d for a,d in zip(lower,widths))
            L,U = sum(lower),sum(upper)
            exact = {'Q':sum(d/(L+d) for d in widths),
                     'LB':sum(d/(L+d)*(1-a/L) for a,d in zip(lower,widths)),
                     'alpha':sum(a/(U-b+a) for a,b in zip(lower,upper)),
                     'Q_G':sum(b/(L+b-a)-a/(U-b+a) for a,b in zip(lower,upper) if a != b)}
            actual = box_diagnostics(tuple(log_interval(point(a),p+64) for a in lower),tuple(log_interval(point(b),p+64) for b in upper),p,
                                     zero_width_rows=tuple(i for i,d in enumerate(widths) if d == 0))
            for key,value in exact.items():
                assert actual[key].lo <= value <= actual[key].hi
                counts['diagnostic_exact_identities'] += 1
            assert exact['Q']-exact['LB'] < 1
    a = F(1,10**20)
    for lower,upper,expected in [((F(1),F(1)),(F(1),F(2)),F(1,6)),((a,a),(F(1),2*a),F(4,3)-2*a/(1+a))]:
        d = box_diagnostics(tuple(log_interval(point(x),p+64) for x in lower),tuple(log_interval(point(x),p+64) for x in upper),p)
        assert d['Q_G'].lo <= expected <= d['Q_G'].hi
        diagnostics.append({'lower':lower,'upper':upper,'result':d,'exact_Q_G':expected})
        counts['diagnostic_exact_identities'] += 1
    for lower in (-1000,-10**20):
        d = box_diagnostics((point(lower),)*2,(point(0),)*2,p)
        assert 0 <= d['alpha'].lo < d['alpha'].hi
        diagnostics.append({'log_lower':lower,'result':d})
    counterexamples = []
    for name,operation in [
        ('removed_true_candidate',lambda:check_corner((0,0),(1,2),(1,2),(0,0),candidates=(0,))),
        ('false_bound',lambda:check_corner((0,0),(1,1),(1,2),(0,0)))]:
        try:
            operation()
        except AssertionError as exc:
            counterexamples.append({'control':name,'detected':True,'reason':str(exc)})
            counts['negative_controls_detected'] += 1
        else:
            raise AssertionError('negative control escaped detection')
    class RoundedExp:
        def log_mass_interval(self,i,p):
            return log_interval(point(F(math.exp(1))),p)
    try:
        check_log_target(RoundedExp(),(F(1),),256)
    except AssertionError as exc:
        counterexamples.append({'control':'rounded_exp_is_not_exact_target','detected':True,'reason':str(exc),'exact_logit':'1','rounded_mass':str(F(math.exp(1)))})
        counts['negative_controls_detected'] += 1
    else:
        raise AssertionError('rounded exponential control escaped detection')
    simulation = {'guarantee':'empirical_only','seed':seed,'samples_per_method':settings['simulation_samples'],'methods':{}}
    for method in (residual_race_rational,squeeze_rational):
        reads,ones = [],0
        for sample in range(settings['simulation_samples']):
            r = method((F(1),F(1)),(F(1),F(2)),lambda i:F(i+1),mass_tapes(seed,sample))
            reads.append(r.telemetry['original_row_reads'])
            ones += r.token_id == 1
        N = len(reads)
        mean = sum(reads)/N
        variance = sum((x-mean)**2 for x in reads)/(N-1) if N>1 else 0
        simulation['methods'][method.__name__] = {'token_1_count':ones,'token_1_expected_probability':'2/3',
            'token_1_frequency':ones/N,'token_1_theoretical_SE':math.sqrt((2/3)*(1/3)/N),
            'mean_original_queries':mean,'query_mean_SE':math.sqrt(variance/N)}
    result = {'status':'passed','counts':counts,'fixture_seed':seed,'config_sha256':canonical_sha256(config),
              'coupling':'Gumbels with Gumbels; S0 with same proposals/heights; S1 with same baseline and residual clocks',
              'real_reference_limit':'Full/pruned real controls share arithmetic helpers; exact rational references and independent series/target fixtures supply separate checks.',
              'performance_claim':False}
    if _provenance()['source'] != provenance['source']:
        raise RuntimeError('executable source changed during verification; evidence not published')
    out = Path(out)
    artifacts = {'verification.json':result,'assumptions.json':assumptions,'counterexamples.json':counterexamples,
                 'diagnostics.json':diagnostics,'simulations.json':simulation,'provenance.json':provenance}
    hashes = {}
    for name,value in artifacts.items():
        payload = canonical_bytes(_json(value))
        hashes[name] = hashlib.sha256(payload).hexdigest()
        publish_atomic(out/name,payload,hashes[name])
    manifest = {'format':'sec-math-verification-v1','sha256':hashes,'config_sha256':canonical_sha256(config),'provenance_sha256':hashes['provenance.json']}
    payload = canonical_bytes(manifest)
    publish_atomic(out/'manifest.json',payload,hashlib.sha256(payload).hexdigest())
    return {**result,'out':str(out),'manifest_sha256':hashlib.sha256(payload).hexdigest()}
