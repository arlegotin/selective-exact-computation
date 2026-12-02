"""Exact CPU rationals and monotone, directed MPFR interval composition.

A bound is always a Fraction, never an mpfr converted through binary64.
Hardware-independent precision is caller controlled; no refinement ceiling is set.
"""
from __future__ import annotations

from fractions import Fraction
import numbers
from typing import Iterable

import gmpy2

from sec.contracts import Array, Interval


class NumericalIntegrityError(ValueError):
    """Contradictory enclosures or other invalid numerical evidence."""


class NumericalRangeError(ArithmeticError):
    """A requested finite endpoint exceeds the MPFR exponent range."""


# Endpoint storage is exact; these directions describe how each saved bound arose.
MPFR_CONTRACT = {
    "contract_id": "cpu-mpfr-directed-rational-v1",
    "endpoint_rounding": ["downward", "upward"],
    "input_conversion": "mpq-to-mpfr in the endpoint rounding direction",
    "endpoint_storage": "exact Fraction from mpfr.as_integer_ratio",
    "exponent_range": [-1073741823, 1073741823],
    "subnormalize": False,
}


def exact_fraction(value: object) -> Fraction:
    """Preserve the full scalar value, including NumPy longdouble or rationals."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, numbers.Integral):
        return Fraction(int(value))
    ratio = getattr(value, "as_integer_ratio", None)
    if ratio is None:
        raise TypeError("expected a finite real scalar with an exact integer ratio")
    try:
        numerator, denominator = ratio()
        return Fraction(int(numerator), int(denominator))
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        raise ValueError("nonfinite real scalar") from exc


def exact_vector(value: Array | Iterable[object]) -> tuple[Fraction, ...]:
    """Materialize one CPU vector without coercing its scalar precision."""
    ndim = getattr(value, "ndim", 1)
    if ndim != 1:
        raise ValueError("expected a one-dimensional vector")
    if type(value).__module__.split(".")[0] == "mlx":
        if str(value.dtype).removeprefix("mlx.core.") == "bfloat16":
            import mlx.core as mx
            # An ambient GPU FP32 cast is not a qualified preserving path for
            # BF16 subnormals. View the bits explicitly on CPU, then decode
            # with integers/rationals on the host; no floating cast is used.
            bits = value.view(mx.uint16, stream=mx.cpu).tolist()
            decoded = []
            for word in bits:
                exponent, mantissa = (word >> 7) & 0xFF, word & 0x7F
                if exponent == 0xFF:
                    raise ValueError("nonfinite BF16 scalar")
                significand = mantissa if exponent == 0 else 128 + mantissa
                power = -133 if exponent == 0 else exponent - 134
                sign = -1 if word & 0x8000 else 1
                decoded.append(Fraction(sign * significand) * Fraction(2) ** power)
            return tuple(decoded)
        # Other MLX real scalar formats fit Python binary64 without a device
        # conversion; NumPy inputs retain their own scalar ratio pathways.
        value = value.tolist()
    return tuple(exact_fraction(scalar) for scalar in value)


def exact_dot(weights: Array, h: Array, bias: Fraction = Fraction(0)) -> Fraction:
    """Accumulate original real values and output bias once with zero roundoff."""
    w, hidden = exact_vector(weights), exact_vector(h)
    if len(w) != len(hidden):
        raise ValueError("dot vector lengths differ")
    return sum((x * y for x, y in zip(w, hidden)), exact_fraction(bias))


def intersect(a: Interval, b: Interval) -> Interval:
    lo, hi = max(a.lo, b.lo), min(a.hi, b.hi)
    if lo > hi:
        raise NumericalIntegrityError("empty interval intersection")
    return Interval(lo, hi)


def _precision(precision_bits: int) -> None:
    if type(precision_bits) is not int or precision_bits < 2:
        raise ValueError("MPFR precision must be an integer of at least two bits")


def _directed(value: Fraction, precision_bits: int, rounding: int, operation=None) -> Fraction:
    _precision(precision_bits)
    try:
        # Use fresh explicit contexts, independent of the caller's flags/range.
        with gmpy2.context(precision=precision_bits, round=rounding,
                           emin=-1073741823, emax=1073741823,
                           subnormalize=False, trap_underflow=True,
                           trap_overflow=True, trap_invalid=True,
                           trap_divzero=True, trap_inexact=False):
            point = gmpy2.mpfr(gmpy2.mpq(value.numerator, value.denominator))
            result = point if operation is None else operation(point)
            if not gmpy2.is_finite(result):
                raise NumericalRangeError("nonfinite MPFR endpoint")
            numerator, denominator = result.as_integer_ratio()
            return Fraction(int(numerator), int(denominator))
    except ArithmeticError as exc:
        raise NumericalRangeError("MPFR endpoint exceeded its finite range/domain") from exc


def rational_interval(value: Fraction, precision_bits: int) -> Interval:
    """Refinable directed enclosure of an exact rational, with lossless storage."""
    value = exact_fraction(value)
    return Interval(_directed(value, precision_bits, gmpy2.RoundDown),
                    _directed(value, precision_bits, gmpy2.RoundUp))


def exp_interval(x: Interval, precision_bits: int) -> Interval:
    # exp and log are increasing: directed input conversion then directed
    # evaluation composes an enclosure even when an input is not dyadic.
    return Interval(_directed(x.lo, precision_bits, gmpy2.RoundDown, gmpy2.exp),
                    _directed(x.hi, precision_bits, gmpy2.RoundUp, gmpy2.exp))


def log_interval(x: Interval, precision_bits: int) -> Interval:
    if x.lo <= 0:
        raise ValueError("log requires a strictly positive interval")
    return Interval(_directed(x.lo, precision_bits, gmpy2.RoundDown, gmpy2.log),
                    _directed(x.hi, precision_bits, gmpy2.RoundUp, gmpy2.log))
