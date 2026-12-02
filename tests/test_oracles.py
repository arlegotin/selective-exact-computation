from fractions import Fraction as F
from itertools import product
import copy
import numpy as np
import pytest
from sec.contracts import Interval, TapeCursor, TapeKey, LogitIntervals
from sec.intervals_cpu import log_interval
from test_intervals_cpu import asset


def point(x):
    return Interval(F(x), F(x))


class BoxOracle:
    """Independent supplied envelopes; sketch never reads the target rows."""
    def __init__(self, values, lower, upper):
        self.values, self.lower, self.upper = tuple(map(F, values)), lower, upper
        self.reads = []
    def sketch_intervals(self, h, a):
        return LogitIntervals((0, 1), np.array(list(map(F, self.lower)), dtype=object),
                              np.array(list(map(F, self.upper)), dtype=object), "supplied-box", True)
    def exact_dyadic_rows(self, h, ids, a):
        self.reads.extend(ids)
        return {i: self.values[i] for i in ids}


def gumbel_tapes(sample):
    return {i: TapeCursor(TapeKey(17, sample, i, "gumbel", 1), 0, b"") for i in range(2)}


def test_gumbel_all_corners_same_tapes_and_no_duplicate_reads():
    from sec.samplers_cpu import dense_gumbel, shortlist_gumbel, adaptive_gumbel
    a = asset()
    h = np.ones(2)
    for lower, upper in [((-2, -1), (1, 2)), ((0, 0), (0, 1)), ((0, 0), (0, 0))]:
        for values in product(*zip(lower, upper)):
            for sample in range(20):
                winners = []
                for method in (dense_gumbel, shortlist_gumbel, adaptive_gumbel):
                    o = BoxOracle(values, lower, upper)
                    r = method(o, h, a, gumbel_tapes(sample), 0x3f800000)
                    assert r.status == "certified"
                    assert len(o.reads) == len(set(o.reads))
                    if method != dense_gumbel:
                        assert not any(lower[i] == upper[i] for i in o.reads)
                    winners.append(r.token_id)
                assert len(set(winners)) == 1


def test_rational_controls_coupled_to_full_at_all_corners():
    from sec.samplers_cpu import residual_race_rational, squeeze_rational
    from sec.mass_tapes import mass_tapes
    from sec.math_checks import full_rational_race, full_rational_squeeze
    for lower, upper in [((F(1), F(1)), (F(2), F(3))), ((F(1), F(2)), (F(1), F(4)))]:
        for values in product(*zip(lower, upper)):
            for sample in range(30):
                for method, full in [(residual_race_rational, full_rational_race), (squeeze_rational, full_rational_squeeze)]:
                    reads = []
                    def query(i):
                        reads.append(i)
                        return values[i]
                    tapes = mass_tapes(23, sample)
                    r = method(lower, upper, query, copy.deepcopy(tapes))
                    expected = full(lower, upper, values, copy.deepcopy(tapes))
                    assert r.status == "certified" and r.token_id == expected
                    assert len(reads) == len(set(reads))
                    assert not any(lower[i] == upper[i] for i in reads)


def test_singleton_needs_no_original_queries():
    from sec.samplers_cpu import residual_race_rational, squeeze_rational
    from sec.mass_tapes import mass_tapes
    def forbidden(i):
        raise AssertionError("singleton cannot need an original read")
    for method in (residual_race_rational, squeeze_rational):
        r = method((F(1),), (F(100),), forbidden, mass_tapes(2, 0))
        assert r.token_id == 0 and r.telemetry["original_row_reads"] == 0


class RealOracle:
    mass_semantics = "real_log_mass"
    def __init__(self, values, ambiguous=False):
        self.values = tuple(map(F, values))
        self.calls = []
        self.ambiguous = ambiguous
    def log_mass_interval(self, i, p):
        self.calls.append((i, p))
        width = F(10) if self.ambiguous and p <= 128 else F(1, 2**p)
        return Interval(self.values[i]-width, self.values[i]+width)


def test_real_controls_irrational_zero_residual_and_extreme_ranges():
    from sec.samplers_cpu import residual_race, squeeze
    from sec.mass_tapes import mass_tapes
    from sec.math_checks import full_real_race, full_real_squeeze
    for lower, upper, values in [((-1, 0), (1, 2), (0, 1)), ((-1, -1), (2, 2), (-1, -1)),
                                ((-10**20, -10**20), (-10**20+2, -10**20+3), (-10**20, -10**20+1)),
                                ((-10**20, -1), (0, 1), (-10**20, 0))]:
        for sample in range(20):
            for method, full in [(residual_race, full_real_race), (squeeze, full_real_squeeze)]:
                t = mass_tapes(41, sample)
                r = method(tuple(map(point, lower)), tuple(map(point, upper)), RealOracle(values), copy.deepcopy(t))
                expected = full(tuple(map(point, lower)), tuple(map(point, upper)), RealOracle(values), copy.deepcopy(t))
                assert r.status == "certified" and r.token_id == expected


def test_real_oracle_refines_and_rounded_exp_adapter_rejected():
    from sec.samplers_cpu import squeeze
    from sec.mass_tapes import mass_tapes
    o = RealOracle((0, 1), ambiguous=True)
    for sample in range(10):
        squeeze((point(-10),)*2, (point(2),)*2, o, mass_tapes(33, sample))
    assert any(p > 128 for _, p in o.calls)
    o.mass_semantics = "rounded_exp_exact_mass"
    with pytest.raises(ValueError, match="real log"):
        squeeze((point(-1),)*2, (point(2),)*2, o, mass_tapes(33, 0))


def test_known_nonzero_residuals_and_repeated_proposals_are_not_charged():
    from sec.samplers_cpu import residual_race_rational, squeeze_rational
    from sec.mass_tapes import mass_tapes
    from sec.math_checks import full_rational_race
    lower, upper, values = (F(1), F(1)), (F(2), F(100)), (F(2), F(1))
    def query(i):
        assert i == 1
        return values[i]
    query.known_values = {0: F(2)}
    for sample in range(30):
        t = mass_tapes(100, sample)
        r = residual_race_rational(lower, upper, query, copy.deepcopy(t))
        assert r.token_id == full_rational_race(lower,upper,values,copy.deepcopy(t))
        assert 0 not in r.telemetry['distinct_original_rows']
    reads = []
    def repeated(i):
        reads.append(i)
        return F(1)
    r = squeeze_rational((F(1, 100),)*2, (F(100),)*2, repeated, mass_tapes(99,0))
    assert r.telemetry['attempts'] > 2
    assert len(reads) == len(set(reads))


def test_real_head_cache_is_per_draw_and_survives_refinement():
    from sec.samplers_cpu import squeeze
    from sec.mass_tapes import mass_tapes
    from sec.oracles import RealHeadLogMassOracle
    a = asset(rows=np.array([[0,0],[1,0]],dtype=np.float32))
    o = RealHeadLogMassOracle(np.ones(2), a, 0x3f800000)
    calls = []
    original = o.head_oracle.exact_dyadic_rows
    def record(h, ids, a):
        calls.extend(ids)
        return original(h,ids,a)
    o.head_oracle.exact_dyadic_rows = record
    session = o.new_draw()
    for p in (8, 64, 256):
        session.log_mass_interval(1,p)
    assert calls == [1]
    calls.clear()
    t = mass_tapes(12, 1)
    r = squeeze((point(-10),)*2,(point(2),)*2,o,t)
    first = list(calls)
    assert len(first) == len(set(first)) > 0
    squeeze((point(-10),)*2,(point(2),)*2,o,t)
    assert calls == first+first


def test_resource_failure_keeps_mass_draw_cache_and_resumes():
    from sec.samplers_cpu import residual_race_rational
    from sec.mass_tapes import mass_tapes
    from sec.math_checks import full_rational_race
    lower,upper,values = (F(1),)*2,(F(100),)*2,(F(80),F(90))
    reads = []
    interrupted = [False]
    def query(i):
        if reads and not interrupted[0]:
            interrupted[0] = True
            raise MemoryError('injected resource interruption')
        reads.append(i)
        return values[i]
    t = mass_tapes(19,0)
    r = residual_race_rational(lower,upper,query,t)
    assert r.status == 'unresolved' and r.token_id is None
    import json
    saved = json.loads(json.dumps(r.resume_state))
    resumed = residual_race_rational(lower,upper,query,saved)
    assert resumed.token_id == full_rational_race(lower,upper,values,mass_tapes(19,0))
    assert len(reads) == len(set(reads))


def test_false_bounds_and_removed_candidate_are_detected():
    from sec.math_checks import check_corner
    assert check_corner((F(0),F(0)),(F(1),F(2)),(F(1),F(2)),(F(0),F(0))) == (0,1)
    with pytest.raises(AssertionError,match='true maximizer'):
        check_corner((F(0),F(0)),(F(1),F(2)),(F(1),F(2)),(F(0),F(0)), candidates=(0,))
    with pytest.raises(AssertionError,match='false bound'):
        check_corner((F(0),F(0)),(F(1),F(1)),(F(1),F(2)),(F(0),F(0)))


def test_rounded_exp_false_adapter_violates_independent_exact_logit_fixture():
    import math
    # Deliberately dishonest: claims log(float(exp(1))) is exactly the target
    # logit 1. The target fixture's exact point certificate detects that lie.
    class Rounded:
        def log_mass_interval(self,i,p):
            return log_interval(point(F(math.exp(1))),p)
    wrong = Rounded().log_mass_interval(0,256)
    assert not wrong.lo <= 1 <= wrong.hi
    from sec.math_checks import check_log_target
    with pytest.raises(AssertionError, match="target violation"):
        check_log_target(Rounded(), (F(1),), 256)


def test_gumbel_interruption_resume_and_header_prefix_preservation(monkeypatch):
    from sec.samplers_cpu import shortlist_gumbel, resume_gumbel
    from sec.random_tape import AddressExhausted
    import sec.samplers_cpu as sampler
    a,h = asset(), np.ones(2)
    o = BoxOracle((0,0),(-10,-10),(10,10))
    original = sampler.gumbel_interval
    calls, progress = [0], []
    def interrupt(cursor,p):
        calls[0] += 1
        if calls[0] == 3:
            # Represents header work successfully consumed before address failure.
            from sec.random_tape import read_bits
            _, progressed = read_bits(cursor, 3)
            progress.append(progressed.consumed_bits)
            raise AddressExhausted(cursor.key, 2**100, progressed)
        interval, updated = original(cursor,p)
        return Interval(interval.lo-10, interval.hi+10), updated
    monkeypatch.setattr(sampler,'gumbel_interval',interrupt)
    t = gumbel_tapes(3)
    r = shortlist_gumbel(o,h,a,t,0x3f800000)
    assert r.status == 'unresolved'
    saved = r.resume_state['tapes']['0']
    assert saved['consumed_bits'] == t[0].consumed_bits  # API also updates caller cursors
    assert saved['consumed_bits'] == progress[0]
    monkeypatch.setattr(sampler,'gumbel_interval',original)
    resumed = resume_gumbel(r,o,h,a)
    assert resumed.status == 'certified'
    assert len(o.reads) == len(set(o.reads))


def test_real_known_nonzero_residual_still_competes_without_query():
    from sec.samplers_cpu import residual_race
    from sec.mass_tapes import mass_tapes
    from sec.math_checks import full_real_race
    for sample in range(20):
        o = RealOracle((1,0))
        o.known_log_masses = {0:F(1)}
        lower,upper = (point(-1),)*2,(point(2),)*2
        r = residual_race(lower,upper,o,mass_tapes(44,sample))
        assert r.token_id == full_real_race(lower,upper,RealOracle((1,0)),mass_tapes(44,sample))
        assert all(i != 0 for i,p in o.calls)


def test_full_pruned_coupling_survives_extra_random_refinement():
    from sec.samplers_cpu import squeeze_rational, residual_race_rational
    from sec.mass_tapes import mass_tapes, DrawTapes
    from sec.math_checks import full_rational_squeeze, full_rational_race
    lower,upper,values = (F(1),)*2,(F(2),F(3)),(F(1),F(2))
    for sample in range(15):
        for method,full in [(squeeze_rational,full_rational_squeeze),(residual_race_rational,full_rational_race)]:
            state = mass_tapes(21,sample)
            tape = DrawTapes(state)
            for name in ('proposal-label:0','proposal-height:0','proposal-height:1','baseline-clock','residual-clock:0'):
                tape.uniform(name,128)
                tape.uniform(name,384)
            result = method(lower,upper,lambda i: values[i],state)
            assert result.token_id == full(lower,upper,values,mass_tapes(21,sample))


def test_candidate_singleton_shortcut_and_baseline_label_residual_are_live():
    from sec.samplers_cpu import residual_race_rational
    from sec.mass_tapes import mass_tapes, dump_cursor
    def preset(state,name,u):
        from sec.mass_tapes import DrawTapes
        tape = DrawTapes(state)
        side = int(u>F(1,2))
        v = 1-u if side else u
        e = 0
        while v < F(1,2**(e+2)):
            e += 1
        n = int((v*2**(e+2)-1)*2**192)
        bits = str(side)+'0'*e+'1'+format(n,'0192b')
        prefix = (int(bits,2)<<(-len(bits)%8)).to_bytes((len(bits)+7)//8,'big')
        state['cursors'][name] = dump_cursor(TapeCursor(tape.key(name),len(bits),prefix))
    t = mass_tapes(3,0)
    for name,u in [('baseline-clock',F(1,100)),('baseline-label',F(1,10)),
                   ('residual-clock:0',F(9,10)),('residual-clock:1',F(8,10))]:
        preset(t,name,u)
    lower,upper,values = (F(1),)*2,(F(100),)*2,(F(100),)*2
    r = residual_race_rational(lower,upper,lambda i:values[i],t)
    assert r.telemetry['candidate_rows'] == [0,1]
    assert r.token_id == 0  # J's residual beats residual 1, which also beats baseline.
    t = mass_tapes(3,1)
    for name,u in [('baseline-clock',F(9,10)),('baseline-label',F(1,10)),
                   ('residual-clock:0',F(99,100)),('residual-clock:1',F(1,100))]:
        preset(t,name,u)
    def forbidden(i):
        raise AssertionError('candidate {J} needs zero reads')
    r = residual_race_rational((F(1),)*2,(F(2),)*2,forbidden,t)
    assert r.telemetry['candidate_rows'] == [0] and r.token_id == 0


def test_interrupted_real_refinement_reports_already_read_original_row(monkeypatch):
    from sec.samplers_cpu import squeeze
    from sec.mass_tapes import mass_tapes
    from sec.oracles import RealHeadLogMassOracle
    import sec.oracles as module
    o = RealHeadLogMassOracle(np.ones(2),asset(),0x3f800000)
    def unavailable(value,p):
        raise MemoryError('after successful original read, before interval allocation')
    monkeypatch.setattr(module,'rational_interval',unavailable)
    result = squeeze((point(-10),)*2,(point(2),)*2,o,mass_tapes(12,1))
    assert result.status == 'unresolved'
    assert result.telemetry['original_row_reads'] == 1
    assert len(result.resume_state['exact_log_cache']) == 1


@pytest.mark.parametrize('construction', ['gumbel', 'squeeze'])
@pytest.mark.parametrize('continued', [False, True])
def test_memory_failure_preserves_consumed_uniform_progress(monkeypatch, construction, continued):
    import sec.random_tape as random
    from sec.samplers_cpu import shortlist_gumbel, resume_gumbel, squeeze_rational
    from sec.mass_tapes import mass_tapes, load_cursor, dump_cursor
    failure = MemoryError('allocation after consuming random prefix')
    observed = []
    original_uniform = random.uniform_interval
    original_bounds = random.gumbel_bounds
    def observe(cursor):
        observed.append(cursor)
        return original_uniform(cursor)
    def fail(uniform, p):
        raise failure
    monkeypatch.setattr(random, 'uniform_interval', observe)
    if construction == 'gumbel':
        tapes = gumbel_tapes(0)
        if continued:
            _, tapes[0] = random.gumbel_interval(tapes[0],128)
        old = tapes[0]
        monkeypatch.setattr(random, 'gumbel_bounds', fail)
        oracle = BoxOracle((0,1),(-10,-10),(10,10))
        result = shortlist_gumbel(oracle,np.ones(2),asset(),tapes,0x3f800000)
        saved = load_cursor(result.resume_state['tapes']['0'])
    else:
        tapes = mass_tapes(17,0)
        old = load_cursor(tapes['cursors']['proposal-label:0'])
        if continued:
            _, old = random.gumbel_interval(old,128)
            tapes['cursors']['proposal-label:0'] = dump_cursor(old)
        monkeypatch.setattr(random, 'gumbel_bounds', fail)
        result = squeeze_rational((F(1),)*2,(F(2),)*2,lambda i:F(i+1),tapes)
        saved = load_cursor(result.resume_state['cursors']['proposal-label:0'])
    assert result.status == 'unresolved' and result.token_id is None
    assert observed[-1].consumed_bits > old.consumed_bits
    assert saved == observed[-1]
    assert result.telemetry['failure_reason'] == 'MemoryError'
    assert result.telemetry['failure_message'] == str(failure)
    monkeypatch.setattr(random, 'gumbel_bounds', original_bounds)
    if construction == 'gumbel':
        resumed = resume_gumbel(result,oracle,np.ones(2),asset())
        expected = shortlist_gumbel(BoxOracle((0,1),(-10,-10),(10,10)),np.ones(2),asset(),gumbel_tapes(0),0x3f800000)
    else:
        resumed = squeeze_rational((F(1),)*2,(F(2),)*2,lambda i:F(i+1),result.resume_state)
        expected = squeeze_rational((F(1),)*2,(F(2),)*2,lambda i:F(i+1),mass_tapes(17,0))
    assert resumed.status == 'certified' and resumed.token_id == expected.token_id


@pytest.mark.parametrize('method_name', ['dense_gumbel', 'shortlist_gumbel'])
def test_actual_cpu_batch_keeps_completed_rows_on_resource_interruption(monkeypatch, method_name):
    import sec.oracles as module
    import sec.samplers_cpu as samplers
    from sec.oracles import CpuHeadOracle
    a = asset(rows=np.array([[1,0],[0,1]],dtype=np.float32))
    h = np.ones(2)
    batches,completed = [],[]
    class SuppliedBoxCPU(CpuHeadOracle):
        def sketch_intervals(self,h,a):
            return LogitIntervals((0,1),np.array([F(-10)]*2,dtype=object),np.array([F(10)]*2,dtype=object),'supplied-box',True)
        def exact_dyadic_rows(self,h,ids,a):
            batches.append(ids)
            return super().exact_dyadic_rows(h,ids,a)
    oracle = SuppliedBoxCPU(a)
    original = module.exact_dot
    failed = [False]
    failure = MemoryError('second original dot allocation')
    def dot(weights,hidden,bias):
        row_id = 0 if weights[0] == 1 else 1
        if row_id == 1 and not failed[0]:
            failed[0] = True
            raise failure
        value = original(weights,hidden,bias)
        completed.append(row_id)
        return value
    monkeypatch.setattr(module,'exact_dot',dot)
    result = getattr(samplers,method_name)(oracle,h,a,gumbel_tapes(3),0x3f800000)
    assert result.status == 'unresolved' and result.token_id is None
    assert batches == [(0,1)]  # Preserve the one-batch call.
    assert completed == [0]
    assert result.resume_state['exact_rows'] == {'0':'1'}
    assert result.telemetry['original_row_reads'] == 1
    assert result.telemetry['failure_message'] == str(failure)
    resumed = samplers.resume_gumbel(result,oracle,h,a)
    assert resumed.status == 'certified'
    assert batches == [(0,1),(1,)]
    assert completed == [0,1]
    assert resumed.telemetry['original_row_reads'] == 2
    assert resumed.telemetry['query_order'] == [0,1]


@pytest.mark.parametrize('construction',['gumbel','squeeze'])
def test_elapsed_effort_of_unfinished_calls_is_retained_on_resume(monkeypatch,construction):
    import sec.random_tape as random
    import sec.samplers_cpu as samplers
    import sec.mass_controls as mass
    from sec.mass_tapes import mass_tapes
    times = iter((100.0,102.0,200.0,203.0))
    monkeypatch.setattr(samplers if construction == 'gumbel' else mass,'perf_counter',lambda:next(times),raising=False)
    original = random.gumbel_bounds
    def fail(*args):
        raise MemoryError('forced interrupted arithmetic')
    monkeypatch.setattr(random,'gumbel_bounds',fail)
    if construction == 'gumbel':
        a = asset()
        oracle = BoxOracle((0,1),(-10,-10),(10,10))
        result = samplers.shortlist_gumbel(oracle,np.ones(2),a,gumbel_tapes(0),0x3f800000)
    else:
        result = samplers.squeeze_rational((F(1),)*2,(F(2),)*2,lambda i:F(i+1),mass_tapes(17,0))
    assert result.telemetry['elapsed_seconds'] == result.resume_state['elapsed_seconds'] == 2
    monkeypatch.setattr(random,'gumbel_bounds',original)
    if construction == 'gumbel':
        resumed = samplers.resume_gumbel(result,oracle,np.ones(2),a)
    else:
        resumed = samplers.squeeze_rational((F(1),)*2,(F(2),)*2,lambda i:F(i+1),result.resume_state)
    assert resumed.telemetry['elapsed_seconds'] == 5


def test_mass_cursor_serialization_failure_carries_returned_prefix(monkeypatch):
    import sec.mass_tapes as module
    from sec.mass_tapes import DrawTapes, mass_tapes, load_cursor
    from sec.progress import completed_work
    state = mass_tapes(17,0)
    tape = DrawTapes(state)
    original = module.dump_cursor
    failure = MemoryError('after a successful interval, during serialization')
    observed = []
    def fail_once(cursor):
        observed.append(cursor)
        if len(observed) == 1:
            raise failure
        return original(cursor)
    monkeypatch.setattr(module,'dump_cursor',fail_once)
    with pytest.raises(MemoryError) as caught:
        tape.uniform('proposal-label:0',128)
    assert caught.value is failure
    assert load_cursor(state['cursors']['proposal-label:0']) == observed[0]
    assert completed_work(failure).cursors[observed[0].key] == observed[0]
