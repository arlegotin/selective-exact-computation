"""Complete experiments and independent exact corner/target detectors.

Rational full references operate on rational masses and ordinary clock times,
independently of the log-domain pruning/threshold helpers. Real references
share certified arithmetic, but disable pruning. No construction is coupled
token by token to a different construction.
"""
from fractions import Fraction as F
from sec.contracts import Interval
from sec.intervals_cpu import log_interval
from sec.mass_tapes import DrawTapes
from sec.mass_controls import run_real


def _categorical_rational(weights, tape, name, p):
    total, cumulative = sum(weights), F(0)
    while True:
        u = tape.uniform(name,p)
        for i,w in enumerate(weights):
            previous, cumulative = cumulative, cumulative+w
            if previous < total*u.lo and total*u.hi < cumulative:
                return i,p
        p *= 2
        cumulative = F(0)


def full_rational_race(lower, upper, values, tapes):
    tape, p = DrawTapes(tapes), 128
    J,p = _categorical_rational(lower,tape,"baseline-label",p)
    while True:
        clocks = []
        for name,rate,label in [("baseline-clock",sum(lower),J)]+[(f"residual-clock:{i}",x-a,i) for i,(x,a) in enumerate(zip(values,lower)) if x>a]:
            u = tape.uniform(name,p)
            l = log_interval(u,max(p,u.hi.denominator.bit_length()+2))
            clocks.append((Interval(-l.hi/rate,-l.lo/rate),label))
        for c,i in clocks:
            if all(c.hi < d.lo for d,j in clocks if j != i):
                return i
        p *= 2


def full_rational_squeeze(lower, upper, values, tapes):
    tape, p, attempt = DrawTapes(tapes), 128, 0
    while True:
        i,p = _categorical_rational(upper,tape,f"proposal-label:{attempt}",p)
        while True:
            h = tape.uniform(f"proposal-height:{attempt}",p)
            if upper[i]*h.hi < values[i]:
                return i
            if upper[i]*h.lo > values[i]:
                break
            p *= 2
        attempt += 1


def full_real_race(lower, upper, oracle, tapes):
    return run_real("residual_race",lower,upper,oracle,tapes,full=True).token_id


def full_real_squeeze(lower, upper, oracle, tapes):
    return run_real("squeeze",lower,upper,oracle,tapes,full=True).token_id


def check_corner(lower, upper, values, noise, *, candidates=None):
    """Exact deterministic bound/maximizer check, including all exact ties."""
    if not all(a <= x <= b for a,b,x in zip(lower,upper,values)):
        raise AssertionError("false bound: target outside certificate")
    threshold = max(a+g for a,g in zip(lower,noise))
    safe = tuple(i for i,(b,g) in enumerate(zip(upper,noise)) if b+g >= threshold)
    candidates = safe if candidates is None else candidates
    best = max(x+g for x,g in zip(values,noise))
    if not all(i in candidates for i,(x,g) in enumerate(zip(values,noise)) if x+g == best):
        raise AssertionError("removed true maximizer")
    return safe


def check_log_target(oracle, exact_logits, precision_bits):
    for i,x in enumerate(exact_logits):
        enclosure = oracle.log_mass_interval(i,precision_bits)
        if not enclosure.lo <= x <= enclosure.hi:
            raise AssertionError(f"target violation at original row {i}")
