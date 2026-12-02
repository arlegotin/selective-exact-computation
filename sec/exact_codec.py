"""Unbounded exact rational JSON strings, independent of Python decimal guards.

Small legacy decimal values stay readable/compatible. Hex components handle
arbitrary finite precision without changing the interpreter's global limits.
"""
from fractions import Fraction


def encode_fraction(value):
    value = Fraction(value)
    if max(value.numerator.bit_length(), value.denominator.bit_length()) <= 1024:
        return str(value)
    return f'qhex:{value.numerator:x}/{value.denominator:x}'


def decode_fraction(value):
    if isinstance(value, str) and value.startswith('qhex:'):
        numerator, denominator = value[5:].split('/')
        return Fraction(int(numerator, 16), int(denominator, 16))
    return Fraction(value)
