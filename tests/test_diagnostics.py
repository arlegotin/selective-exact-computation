from fractions import Fraction as F
import pytest
from sec.contracts import Interval
from sec.intervals_cpu import log_interval


def point(x):
    return Interval(F(x), F(x))


def logs(values):
    return tuple(log_interval(point(x), 192) for x in values)


def test_known_coordinates_and_small_a_regression():
    from sec.diagnose_bounds import box_diagnostics
    q = box_diagnostics(logs((1, 1)), logs((1, 2)), 128)["Q_G"]
    assert q.lo <= F(1, 6) <= q.hi
    assert q.hi-q.lo < F(1, 10**20)
    a = F(1, 10**20)
    q = box_diagnostics(logs((a, a)), logs((1, 2*a)), 128)["Q_G"]
    assert q.lo <= F(4, 3)-2*a/(1+a) <= q.hi
    assert q.hi-q.lo < F(1, 10**20)


def test_diagnostics_stable_under_extreme_log_ranges():
    from sec.diagnose_bounds import box_diagnostics
    for a in (-1000, -10**20):
        d = box_diagnostics((point(a),)*2, (point(0),)*2, 128)
        assert 0 <= d["LB"].lo <= d["Q"].hi <= 2
        assert d["Q"].hi-d["LB"].lo <= 1 + F(1, 2**100)
        assert 0 <= d["alpha"].lo <= d["alpha"].hi < 1
        assert d["alpha"].hi > 0  # a certified positive tail is not clipped to zero


def test_identity_provenance_is_explicit_and_validated():
    from sec.diagnose_bounds import box_diagnostics
    x = Interval(F(-1), F(1))
    ambiguous = box_diagnostics((x, point(0)), (x, point(1)), 64)
    known = box_diagnostics((x, point(0)), (x, point(1)), 64, zero_width_rows=(0,))
    assert ambiguous["zero_width_rows"] == []
    assert known["zero_width_rows"] == [0]
    for ids in ((0, 0), (-1,), (2,), (True,)):
        with pytest.raises(ValueError):
            box_diagnostics((x, point(0)), (x, point(1)), 64, zero_width_rows=ids)
    with pytest.raises(ValueError):
        box_diagnostics((point(0),), (point(1),), 64, zero_width_rows=(0,))


def test_exact_small_box_formulas_and_gap():
    from sec.diagnose_bounds import box_diagnostics
    from itertools import product
    for lower in product((F(1), F(2)), repeat=3):
        for widths in product((F(0), F(1), F(3)), repeat=3):
            upper = tuple(a+d for a, d in zip(lower, widths))
            L, U = sum(lower), sum(upper)
            Q = sum(d/(L+d) for d in widths)
            LB = sum(d/(L+d)*(1-a/L) for a, d in zip(lower, widths))
            alpha = sum(a/(U-b+a) for a, b in zip(lower, upper))
            QG = sum(b/(L+b-a)-a/(U-b+a) for a, b in zip(lower, upper) if a != b)
            result = box_diagnostics(logs(lower), logs(upper), 128,
                                     zero_width_rows=tuple(i for i,d in enumerate(widths) if d == 0))
            for key, expected in zip(("Q", "LB", "alpha", "Q_G"), (Q, LB, alpha, QG)):
                assert result[key].lo <= expected <= result[key].hi
                assert result[key].hi-result[key].lo < F(1, 10**20)
            assert Q-LB < 1


def test_stable_compositions_enclose_series_and_preserve_tails():
    from sec.log_domain import logsumexp, logdiffexp, exp_nonpositive, log_positive
    x = logsumexp((point(-10**20), point(0)), 128)
    assert x.lo <= 0 < x.hi < F(1, 2**100)
    e = exp_nonpositive(point(-10**20), 128)
    assert e.lo == 0 < e.hi <= F(1, 2**128)
    tiny = F(1, 2**2000)
    d = logdiffexp(point(tiny), point(0), 128)
    reference = log_positive(point(tiny), 256)
    assert d.lo <= reference.lo <= reference.hi <= d.hi
    assert d.hi-d.lo < F(1, 2**100)


def test_verify_math_cli_emits_hashed_counts_assumptions_and_negative_controls(tmp_path):
    import hashlib, json, subprocess, sys
    import yaml
    from pathlib import Path
    config = yaml.safe_load(Path('configs/math.yaml').read_text())
    config['math']['verification'] = {'fixture_seed': 1701, 'corner_boxes': 4, 'corner_dimension': 3,
                                      'coupled_samples_per_corner': 2, 'simulation_samples': 20}
    config_path = tmp_path/'math.yaml'
    config_path.write_text(yaml.safe_dump(config))
    out = tmp_path/'out'
    command = subprocess.run([sys.executable,'-m','sec','verify-math','--config',str(config_path),'--out',str(out)],capture_output=True,text=True)
    assert command.returncode == 0, command.stderr
    result = json.loads((out/'verification.json').read_text())
    assert result['status'] == 'passed'
    assert result['counts']['corner_checks'] == 32
    assert result['counts']['negative_controls_detected'] >= 3
    assert result['counts']['rational_coupled_checks'] > 0
    assert result['counts']['real_coupled_checks'] > 0
    assert result['counts']['diagnostic_exact_identities'] > 0
    manifest = json.loads((out/'manifest.json').read_text())
    for name,digest in manifest['sha256'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest() == digest
    assert json.loads((out/'assumptions.json').read_text())['ideal_randomness']
    assert json.loads((out/'simulations.json').read_text())['guarantee'] == 'empirical_only'
    provenance = json.loads((out/'provenance.json').read_text())
    assert provenance['source']['commit']
    assert provenance['source']['file_sha256']['sec/log_domain.py'] == hashlib.sha256(Path('sec/log_domain.py').read_bytes()).hexdigest()
    assert provenance['dependency_lock_sha256'] == hashlib.sha256(Path('requirements.lock').read_bytes()).hexdigest()
    assert provenance['rng_mapping']['format'] == 'philox4x32-10-tape-v1'
    assert provenance['cpu_contract']['contract_id'] == 'cpu-mpfr-directed-rational-v1'
    assert provenance['installed_versions']['gmpy2']
    assert manifest['provenance_sha256'] == manifest['sha256']['provenance.json']



def test_log_compositions_enclose_independent_rational_series():
    import json
    from pathlib import Path
    from sec.log_domain import logsumexp, logdiffexp, log_positive
    fixture = next(c for c in json.loads(Path('tests/fixtures/numeric_cases.json').read_text())['cases']
                   if c['operation'] == 'exp' and c['input'] == '1/3')
    exp_lo,exp_hi = F(fixture['lower']),F(fixture['upper'])
    def logarithm(q):
        t = (q-1)/(q+1)
        total = 2*sum((t**(2*k+1)/F(2*k+1) for k in range(160)),F(0))
        tail = 2*abs(t)**321/(321*(1-t*t))
        return total-tail,total+tail
    for actual,lo,hi in [
        (logsumexp((point(0),point(F(1,3))),96),logarithm(1+exp_lo)[0],logarithm(1+exp_hi)[1]),
        (logdiffexp(point(F(1,3)),point(0),96),logarithm(exp_lo-1)[0],logarithm(exp_hi-1)[1])]:
        assert actual.lo <= lo <= hi <= actual.hi
        assert actual.hi-actual.lo < F(1,2**80)
    tiny = F(1,2**4096)
    result = log_positive(point(tiny),96)
    ln2 = logarithm(F(2))
    assert result.lo <= -4096*ln2[1] <= -4096*ln2[0] <= result.hi
