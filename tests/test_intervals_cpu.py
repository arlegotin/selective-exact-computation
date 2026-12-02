"""Exact expectations catch truncation, double bias, and inward composition."""
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np
import pytest

from sec.contracts import HeadAsset, Interval
from sec.intervals_cpu import (NumericalIntegrityError, NumericalRangeError, exact_dot,
                               exp_interval, intersect, log_interval)
from sec.oracles import CpuHeadOracle, RealHeadLogMassOracle, SketchDependencyUnavailable


def asset(rows=None, bias=None):
    rows = np.array([[0x3F00, 0xBE80], [0x3F80, 0]], dtype=np.uint16) if rows is None else rows
    return HeadAsset(model_revision="fixture", weight_sha256="1" * 64,
                     vocabulary_sha256="2" * 64, V=2, d=2, d_padded=64,
                     source_dtype="bfloat16", packed_codes=np.zeros((2, 12), dtype=np.uint32),
                     scales=np.zeros((2, 1), dtype=np.float32),
                     affine_biases=np.zeros((2, 1), dtype=np.float32),
                     residual_norm_up=np.zeros((2, 1), dtype=np.float32), group_size=64,
                     bits=6, original_rows=rows, output_bias=bias, certificate_id="fixture",
                     support_row_ids=(1, 0), manifest_path=Path("fixture.json"))


def test_exact_dot_adds_original_bias_once():
    assert exact_dot(np.array([0.5, -0.25], dtype=np.float32),
                     np.array([2, 4], dtype=np.float32), F(1, 8)) == F(1, 8)


def test_exact_dot_preserves_subnormal_signed_zero_and_cancellation():
    tiny = np.nextafter(np.float32(0), np.float32(1))
    assert exact_dot(np.array([tiny, -0.0], dtype=np.float32),
                     np.array([tiny, 1], dtype=np.float32)) == F(1, 2**298)
    assert exact_dot(np.array([2**100, 1, -2**100], dtype=np.float64), np.ones(3)) == 1


def test_exact_dot_keeps_extra_precision_and_fraction_inputs():
    assert exact_dot([F(2**100 + 1, 2**100)], [F(3)]) == F(3 * (2**100 + 1), 2**100)
    x = np.longdouble(1) + np.finfo(np.longdouble).eps
    expected = F(*x.as_integer_ratio())
    assert exact_dot(np.array([x]), np.array([np.longdouble(1)])) == expected


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_exact_dot_rejects_nonfinite(bad):
    with pytest.raises(ValueError):
        exact_dot(np.array([bad]), np.ones(1))


def test_exact_dot_rejects_mismatched_shapes_and_complex():
    for weights, h in [(np.ones(2), np.ones(3)), (np.ones((1, 2)), np.ones(2)), ([1j], [1])]:
        with pytest.raises((TypeError, ValueError)):
            exact_dot(weights, h)


def test_intersection_retains_equality_and_fails_closed():
    assert intersect(Interval(F(0), F(1)), Interval(F(1), F(2))) == Interval(F(1), F(1))
    with pytest.raises(NumericalIntegrityError):
        intersect(Interval(F(0), F(1)), Interval(F(2), F(3)))


def test_directed_bounds_enclose_independent_rational_series_fixtures():
    fixtures = json.loads(Path("tests/fixtures/numeric_cases.json").read_text())
    for case in fixtures["cases"]:
        x = F(case["input"])
        operation = exp_interval if case["operation"] == "exp" else log_interval
        coarse = operation(Interval(x, x), 24)
        fine = operation(Interval(x, x), 80)
        assert coarse.lo <= fine.lo <= F(case["lower"]) <= F(case["upper"]) <= fine.hi <= coarse.hi
        if x != 0 and not (case["operation"] == "log" and x == 1):
            assert fine.hi - fine.lo < coarse.hi - coarse.lo


def test_directed_primitives_monotone_intervals_and_exact_special_values():
    assert exp_interval(Interval(F(0), F(0)), 8) == Interval(F(1), F(1))
    assert log_interval(Interval(F(1), F(1)), 8) == Interval(F(0), F(0))
    a = exp_interval(Interval(F(-1, 3), F(1, 3)), 24)
    assert a.lo < 1 < a.hi
    b = log_interval(Interval(F(2, 3), F(3, 2)), 24)
    assert b.lo < 0 < b.hi


def test_directed_functions_reject_domains_precision_and_mpfr_range():
    for x in [Interval(F(0), F(1)), Interval(F(-2), F(-1))]:
        with pytest.raises(ValueError):
            log_interval(x, 32)
    for p in [0, 1, True, 3.5]:
        with pytest.raises((TypeError, ValueError)):
            exp_interval(Interval(F(1), F(1)), p)
    with pytest.raises(NumericalRangeError):
        exp_interval(Interval(F(2**40), F(2**40)), 32)
    with pytest.raises(NumericalRangeError):
        exp_interval(Interval(F(-2**40), F(-2**40)), 32)


def test_original_oracle_decodes_bf16_and_adds_bias_once():
    a = asset(bias=np.array([0.125, 0.25], dtype=np.float32))
    h = np.array([2, 4], dtype=np.float32)
    oracle = CpuHeadOracle(a)
    assert oracle.exact_dyadic_rows(h, (0, 1), a) == {0: F(1, 8), 1: F(9, 4)}
    intervals = oracle.original_intervals(h, (1, 0), a)
    assert intervals.row_ids == (1, 0)
    assert list(intervals.lower) == list(intervals.upper) == [2.25, 0.125]
    with pytest.raises(SketchDependencyUnavailable):
        oracle.sketch_intervals(h, a)


def test_original_float32_store_and_lossless_rational_endpoints():
    a = asset(rows=np.array([[1, 0], [0, 1]], dtype=np.float32))
    h = np.array([np.nextafter(0.0, 1.0), 1], dtype=np.float64)
    assert CpuHeadOracle(a).exact_dyadic_rows(h, (0,), a)[0] == F(1, 2**1074)
    h = np.array([1, 2**-100], dtype=np.float64)
    a = asset(rows=np.ones((2, 2), dtype=np.float32))
    v = CpuHeadOracle(a).original_intervals(h, (0,), a)
    assert v.lower.dtype == v.upper.dtype == np.dtype(object)
    assert v.lower[0] == v.upper[0] == 1 + F(1, 2**100)
    huge = np.array([np.finfo(np.float64).max, 1.0])
    a = asset(rows=np.array([[2, 0], [0, 1]], dtype=np.float32))
    v = CpuHeadOracle(a).original_intervals(huge, (0,), a)
    assert v.lower[0] == v.upper[0] == 2 * F(*huge[0].as_integer_ratio())


@pytest.mark.parametrize("ids", [(0, 0), (-1,), (2,), (True,)])
def test_oracle_rejects_invalid_row_ids(ids):
    a = asset()
    with pytest.raises(ValueError):
        CpuHeadOracle(a).exact_dyadic_rows(np.ones(2), ids, a)


def test_oracle_rejects_nonfinite_bf16_and_unsupported_store():
    a = asset(rows=np.array([[0x7F80, 0], [0, 0]], dtype=np.uint16))
    with pytest.raises(ValueError):
        CpuHeadOracle(a).exact_dyadic_rows(np.ones(2), (0,), a)
    a = asset(rows=np.zeros((2, 2), dtype=np.int32))
    with pytest.raises(TypeError):
        CpuHeadOracle(a)


def test_real_log_mass_uses_exact_temperature_and_recorded_shift():
    a = asset(bias=np.array([0.125, 0.25], dtype=np.float32))
    shift = F(2**200) + F(1, 7)
    oracle = RealHeadLogMassOracle(np.array([2., 4.]), a, 0x3FC00000, shift)
    expected = F(1, 12) - shift
    coarse = oracle.log_mass_interval(0, 32)
    fine = oracle.log_mass_interval(0, 256)
    assert coarse.lo <= fine.lo <= expected <= fine.hi <= coarse.hi
    assert fine.hi - fine.lo < coarse.hi - coarse.lo
    assert oracle.shared_shift == shift
    assert oracle.numerical_contract["endpoint_rounding"] == ["downward", "upward"]
    tiny = RealHeadLogMassOracle(np.array([2., 4.]), a, 1)
    assert tiny.log_mass_interval(0, 256) == Interval(F(2**146), F(2**146))


@pytest.mark.parametrize("bits", [0, 0x80000000, 0xBF800000, 0x7F800000, 0x7FC00000, -1, 2**32, True])
def test_real_log_mass_rejects_invalid_temperature_bits(bits):
    with pytest.raises(ValueError):
        RealHeadLogMassOracle(np.ones(2), asset(), bits)


def test_logit_intervals_accept_only_exact_fraction_cpu_objects():
    from sec.contracts import LogitIntervals, validate_array
    exact = np.array([F(1, 3)], dtype=object)
    value = LogitIntervals((0,), exact, exact, "cpu-rational-v1", True)
    assert value.lower[0] == F(1, 3)
    for bad in [object(), 1.0, "1/3", 1]:
        with pytest.raises(TypeError):
            LogitIntervals((0,), np.array([bad], dtype=object), exact, "cpu-rational-v1", True)
    with pytest.raises(TypeError):
        validate_array(exact)  # General native/GPU array admission stays unchanged.


def test_bf16_subnormals_and_fraction_hidden_values_remain_exact():
    a = asset(rows=np.array([[1, 0x8000], [0, 0]], dtype=np.uint16))
    h = np.array([F(1, 3), F(7)], dtype=object)
    result = CpuHeadOracle(a).original_intervals(h, (0,), a)
    assert result.lower[0] == result.upper[0] == F(1, 3 * 2**133)


def test_log_near_one_and_exp_non_dyadic_input_enclose_at_low_precision():
    x = 1 + F(1, 2**100)
    value = log_interval(Interval(x, x), 8)
    # For t>0, t/(1+t) < log(1+t) < t, from integration of 1/(1+s).
    assert value.lo <= F(1, 2**100 + 1) < F(1, 2**100) <= value.hi
    fixtures = json.loads(Path("tests/fixtures/numeric_cases.json").read_text())
    case = fixtures["cases"][0]
    value = exp_interval(Interval(F(1, 3), F(1, 3)), 8)
    assert value.lo <= F(case["lower"]) <= F(case["upper"]) <= value.hi


def test_mpfr_context_is_scoped_and_independent_of_ambient_settings():
    import gmpy2
    point = Interval(F(1, 3), F(1, 3))
    expected = exp_interval(point, 64)
    with gmpy2.context(precision=3, round=gmpy2.RoundToZero, emin=-10, emax=10):
        assert exp_interval(point, 64) == expected
        assert gmpy2.get_context().precision == 3
        assert gmpy2.get_context().round == gmpy2.RoundToZero


def test_original_oracle_rejects_nonfinite_hidden_bias_and_bad_dimension():
    h = np.ones(2)
    for hidden in [np.array([np.inf, 0]), np.ones(3)]:
        a = asset()
        with pytest.raises(ValueError):
            CpuHeadOracle(a).original_intervals(hidden, (0,), a)
    a = asset(bias=np.array([np.nan, 0], dtype=np.float32))
    with pytest.raises(ValueError):
        CpuHeadOracle(a).original_intervals(h, (0,), a)


def test_native_bf16_host_decode_never_uses_floating_conversion(monkeypatch):
    """A GPU/default caller must reach integer host data before FP operations.

    The sandbox cannot import MLX; this transfer-boundary double rejects a
    floating cast. Actual native GPU/default invocation is checked separately
    on authorized hardware and recorded in the Task 2 report.
    """
    import sys
    from types import SimpleNamespace

    cpu, uint16 = object(), object()
    mx = SimpleNamespace(cpu=cpu, uint16=uint16, float32=object())
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)

    class NativeBF16Buffer:
        __module__ = "mlx.core"
        ndim = 1
        dtype = "mlx.core.bfloat16"

        def astype(self, *args, **kwargs):
            raise AssertionError("native BF16 preserving path must not cast floating values")

        def view(self, dtype, *, stream):
            if dtype is not uint16 or stream is not cpu:
                raise AssertionError("BF16 bits must transfer through an explicit CPU view")
            return np.array([0x0001, 0x8001, 0x007F, 0x0080, 0x8000], dtype=np.uint16)

    # Independent BF16 bit identities, including both subnormal signs and the
    # subnormal/normal boundary, distinguish bit decoding from flushing.
    assert exact_dot(NativeBF16Buffer(), [1, -1, 1, 1, 1]) == F(257, 2**133)


def check_native_bf16_from_gpu_context():
    """Required opt-in native regression: run this file with hardware access.

    PYTHONPATH=. .venv/bin/python tests/test_intervals_cpu.py

    This is executed separately from the sandbox-compatible pytest suite; a
    device/import failure is an error, never a silent pytest skip.
    """
    from dataclasses import replace
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    assert mx.default_device() == mx.gpu
    expected = {0: F(1, 2**133) + F(1, 2**265),
                1: -F(1, 2**133) - F(1, 2**266)}
    contexts = []

    def check(context):
        # Integer bit views construct the test inputs without GPU floating
        # arithmetic that could round or flush the source values beforehand.
        h = mx.array([0x0001, 0x8001], dtype=mx.uint16).view(mx.bfloat16)
        rows = mx.array([[0x0001, 0x8001], [0x007F, 0x0080]], dtype=mx.uint16).view(mx.bfloat16)
        bias = mx.array([0x0001, 0x8001], dtype=mx.uint16).view(mx.bfloat16)
        mx.eval(h, rows, bias)
        a = replace(asset(), original_rows=rows, output_bias=bias)
        assert exact_dot(rows[0], h) == F(1, 2**265)
        oracle = CpuHeadOracle(a)
        assert oracle.exact_dyadic_rows(h, (0, 1), a) == expected
        intervals = oracle.original_intervals(h, (0, 1), a)
        assert list(intervals.lower) == list(intervals.upper) == list(expected.values())
        mass = RealHeadLogMassOracle(h, a, 0x3F800000)
        for i in (0, 1):
            assert mass.log_mass_interval(i, 384) == Interval(expected[i], expected[i])
        for word in (0x7F80, 0x7FC1, 0xFF80):
            nonfinite = mx.array([word], dtype=mx.uint16).view(mx.bfloat16)
            with pytest.raises(ValueError):
                exact_dot(nonfinite, [1])
        contexts.append(context)

    check("default_gpu")
    with mx.stream(mx.gpu):
        check("explicit_gpu_stream")
    mx.synchronize(mx.gpu)
    mx.synchronize(mx.cpu)
    print(json.dumps({"status": "passed", "contexts": contexts,
                      "dtype": "native_bfloat16",
                      "input_bit_patterns": ["0001", "8001", "007f", "0080"],
                      "checks": ["exact_dot", "original_exact_rows", "original_intervals",
                                 "BF16_output_bias", "real_log_mass", "nonfinite_rejection"],
                      "conversion": "explicit_CPU_uint16_view_then_host_integer_Fraction_decode"}))


if __name__ == "__main__":
    check_native_bf16_from_gpu_context()


@pytest.mark.parametrize('stage', ['row_fetch', 'dot'])
def test_cpu_batch_exception_carries_completed_rows_without_wrapping(monkeypatch, stage):
    import sec.oracles as module
    from sec.progress import completed_work
    a = asset(rows=np.array([[1,0],[0,1]],dtype=np.float32))
    oracle = CpuHeadOracle(a)
    original_row, original_dot = oracle._row, module.exact_dot
    failure = MemoryError('resource failure at '+stage)
    def row(i):
        if stage == 'row_fetch' and i == 1:
            raise failure
        return original_row(i)
    def dot(weights,h,bias):
        if stage == 'dot' and weights[1] == 1:
            raise failure
        return original_dot(weights,h,bias)
    monkeypatch.setattr(oracle,'_row',row)
    monkeypatch.setattr(module,'exact_dot',dot)
    with pytest.raises(MemoryError) as caught:
        oracle.exact_dyadic_rows(np.ones(2),(0,1),a)
    assert caught.value is failure
    assert completed_work(failure).exact_rows == {0:F(1)}
