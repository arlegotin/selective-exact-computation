"""Directed finite log compositions, with rational tail bounds outside MPFR range.

None denotes log(0) only for an empty sum. It never denotes a clipped tail.
All arithmetic on saved endpoints is exact Fraction arithmetic.
"""
from fractions import Fraction as F
from sec.contracts import Interval
from sec.intervals_cpu import exp_interval, log_interval, _precision


def point(x):
    return Interval(F(x), F(x))


def add(a, b):
    return Interval(a.lo+b.lo, a.hi+b.hi)


def sub(a, b):
    return Interval(a.lo-b.hi, a.hi-b.lo)


def mul(a, b):
    corners = (a.lo*b.lo, a.lo*b.hi, a.hi*b.lo, a.hi*b.hi)
    return Interval(min(corners), max(corners))


def scale(a, x):
    return mul(a, point(x))


def log_positive(x: Interval, p: int) -> Interval:
    """Normalize rational inputs before MPFR conversion, including tiny gaps."""
    _precision(p)
    if x.lo <= 0:
        raise ValueError("log requires positive endpoints")
    def endpoint(v):
        k = v.numerator.bit_length()-v.denominator.bit_length()
        s = v / F(2)**k
        if s < 1:
            k -= 1
            s *= 2
        return add(scale(log_interval(point(2), p), k), log_interval(point(s), p))
    return Interval(endpoint(x.lo).lo, endpoint(x.hi).hi)


def exp_nonpositive(x: Interval, p: int) -> Interval:
    """For t<=-p, e**t is in [0,2**-p] since e>2; never exact zero."""
    _precision(p)
    if x.hi > 0:
        raise ValueError("nonpositive exponential input required")
    def endpoint(v):
        return Interval(F(0), F(1, 2**p)) if v <= -p else exp_interval(point(v), p)
    return Interval(endpoint(x.lo).lo, endpoint(x.hi).hi)


def logsumexp(values, p: int):
    values = tuple(v for v in values if v is not None)
    if not values:
        return None
    def endpoint(xs):
        shift = max(xs)
        total = point(0)
        for x in xs:
            total = add(total, exp_nonpositive(point(x-shift), p))
        return add(point(shift), log_positive(total, p))
    return Interval(endpoint([v.lo for v in values]).lo,
                    endpoint([v.hi for v in values]).hi)


def logaddexp(a, b, p):
    return logsumexp((a, b), p)


def logdiffexp(x: Interval, a: Interval, p: int) -> Interval:
    """Enclose log(exp(x)-exp(a)) only after strictly positive gap proof.

    For 0<delta<=1, alternating sums of (-delta)**n/(n+1)!
    bracket (1-exp(-delta))/delta without cancellation. For larger
    delta, a directed exp tail is separated safely from one.
    """
    if x.lo <= a.hi:
        raise ValueError("logdiffexp requires a strictly positive certified gap")
    def endpoint(xx, aa):
        delta = xx-aa
        if delta <= 1:
            term, total, n = F(1), F(1), 0
            lo, hi = F(0), F(1)
            while hi-lo > F(1, 2**p):
                n += 1
                term *= -delta/F(n+1)
                total += term
                if n % 2:
                    lo = total
                else:
                    hi = total
            correction = add(log_positive(point(delta), p), log_positive(Interval(lo, hi), p))
        else:
            tail = exp_nonpositive(point(-delta), p)
            correction = log_positive(Interval(1-tail.hi, 1-tail.lo), p)
        return add(point(xx), correction)
    return Interval(endpoint(x.lo, a.hi).lo, endpoint(x.hi, a.lo).hi)


def probability(log_numerator, log_denominator, p):
    """Ratio known mathematically to belong to [0,1]."""
    difference = sub(log_numerator, log_denominator)
    return exp_nonpositive(Interval(min(difference.lo, F(0)), min(difference.hi, F(0))), p)


def exclusions(values, p):
    """Each sum excluding i, without subtraction of nearly equal totals."""
    prefix, suffix = [None], [None]*(len(values)+1)
    for value in values:
        prefix.append(logaddexp(prefix[-1], value, p))
    for i in range(len(values)-1, -1, -1):
        suffix[i] = logaddexp(values[i], suffix[i+1], p)
    return tuple(logaddexp(prefix[i], suffix[i+1], p) for i in range(len(values)))
