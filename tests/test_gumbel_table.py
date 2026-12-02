"""Exact bin geometry, outward storage and independent exhaustive validation."""
from fractions import Fraction
from decimal import Decimal, localcontext
import hashlib
import json
import struct

import pytest

from sec.build_gumbel_table import (bin_uniform, build_table, build_uniform_prefix_table,
                                    tail_mass, verify_table, _fp32_outward)
from sec.random_tape import gumbel_bounds


def test_geometry_extrema_boundary_and_analytical_tail():
    assert bin_uniform(0, 0, 0).lo == Fraction(1, 4)
    assert bin_uniform(0, 0, 4095).hi == Fraction(1, 2)
    assert bin_uniform(1, 63, 0).hi == 1 - Fraction(1, 1 << 65)
    assert bin_uniform(0, 64, 4095).hi == Fraction(1, 1 << 65)
    assert tail_mass(64) == Fraction(1, 1 << 64)
    assert sum((Fraction(1, 1 << (e+1)) for e in range(64)), tail_mass(64)) == 1


def test_deep_reflection_increases_precision_without_cancellation():
    bounds = bin_uniform(1, 180, 4095)
    wide = gumbel_bounds(bounds, 16)
    narrow = gumbel_bounds(bounds, 512)
    assert wide.lo <= narrow.lo <= narrow.hi <= wide.hi
    assert 120 < narrow.lo < narrow.hi < 130


@pytest.mark.parametrize("numerator,denominator", [(1, 4), (1, 2), (3, 4), ((1 << 94)-4097, 1 << 94)])
def test_gumbel_composition_contains_independent_decimal_reference(numerator, denominator):
    with localcontext() as context:
        context.prec = 110
        value = Decimal(numerator) / Decimal(denominator)
        reference = Fraction(-(-value.ln()).ln())
    uniform = Fraction(numerator, denominator)
    from sec.contracts import Interval
    enclosed = gumbel_bounds(Interval(uniform, uniform), 128)
    assert enclosed.lo < reference < enclosed.hi


def test_build_verify_all_entries_and_detect_false_endpoints(tmp_path):
    manifest = build_table(tmp_path, mantissa_bits=3, table_exponents=4)
    assert manifest["entries"] == 64
    assert manifest["payload_bytes"] == 512
    result = verify_table(tmp_path / "manifest.json")
    assert result["verified_entries"] == 64
    assert result["validation_precision_min"] > manifest["generation_precision_bits"]
    path = tmp_path / "endpoints.f32le"
    data = bytearray(path.read_bytes())
    data[:4] = struct.pack("<f", 1000)
    path.write_bytes(data)
    saved = json.loads((tmp_path / "manifest.json").read_text())
    saved["payload_sha256"] = hashlib.sha256(data).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="endpoint|enclosure"):
        verify_table(tmp_path / "manifest.json")


def test_uniform_diagnostic_preserves_infinite_tail_bins(tmp_path):
    manifest = build_uniform_prefix_table(tmp_path, prefix_bits=4)
    assert manifest["format"] == "uniform-prefix-gumbel-f32le-v1"
    data = (tmp_path / "endpoints.f32le").read_bytes()
    assert struct.unpack_from("<f", data)[0] == float("-inf")
    assert struct.unpack_from("<f", data, len(data)-4)[0] == float("inf")
    assert verify_table(tmp_path / "manifest.json")["verified_entries"] == 16


def test_binary32_storage_corrects_double_rounding_in_both_directions():
    # These exact rationals straddle binary32 halfway points by less than a
    # binary64 ulp. A cast through binary64 alone loses the needed direction.
    for value in (Fraction(1) + Fraction(1, 1 << 24) + Fraction(1, 1 << 80),
                  Fraction(1) + Fraction(3, 1 << 24) - Fraction(1, 1 << 80)):
        assert Fraction(_fp32_outward(value, False)) <= value
        assert Fraction(_fp32_outward(value, True)) >= value


def test_generation_checkpoint_resumes_and_refuses_corruption(tmp_path):
    first = build_table(tmp_path, mantissa_bits=2, table_exponents=2)
    assert build_table(tmp_path, mantissa_bits=2, table_exponents=2)["payload_sha256"] == first["payload_sha256"]
    chunk = next((tmp_path / "chunks").glob("*.f32le"))
    chunk.write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint chunk hash"):
        build_table(tmp_path, mantissa_bits=2, table_exponents=2)
    checkpoint = json.loads((tmp_path / "build-checkpoint.json").read_text())
    assert checkpoint["status"] == "unresolved"
    assert "hash mismatch" in checkpoint["failure"]


@pytest.mark.parametrize("damage", ["hash", "inward", "shape", "metadata", "malformed-json"])
def test_failed_reverification_invalidates_manifest_and_checkpoint(tmp_path, damage):
    build_table(tmp_path, mantissa_bits=1, table_exponents=1)
    manifest_path = tmp_path / "manifest.json"
    assert verify_table(manifest_path)["verified_entries"] == 4
    saved = json.loads(manifest_path.read_text())
    payload_path = tmp_path / "endpoints.f32le"
    payload = bytearray(payload_path.read_bytes())
    if damage == "hash":
        payload[:4] = struct.pack("<f", 1000)
        payload_path.write_bytes(payload)
    elif damage == "inward":
        # Keep ordering valid while placing the lower endpoint strictly above
        # the first bin's true lower Gumbel value, then update the byte hash.
        payload[:4] = payload[4:8]
        payload_path.write_bytes(payload)
        saved["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    elif damage == "shape":
        saved["entries"] += 1
    elif damage == "metadata":
        saved["format"] = "unknown-format"
    manifest_path.write_text("{" if damage == "malformed-json" else json.dumps(saved))

    with pytest.raises(ValueError):
        verify_table(manifest_path)

    manifest = json.loads(manifest_path.read_text())
    checkpoint = json.loads((tmp_path / "verification-checkpoint.json").read_text())
    for artifact in (manifest, checkpoint):
        assert artifact["status"] == "unresolved"
        assert artifact["verified_entries"] == 0
        assert artifact["failure"]
    assert manifest["verification_attempt"] == checkpoint["verification_attempt"]
    if damage != "malformed-json":
        assert manifest["previous_certification"]["historical"] is True
        assert manifest["previous_certification"]["verified_entries"] == 4


def test_reverification_recovers_after_payload_repair(tmp_path):
    build_table(tmp_path, mantissa_bits=1, table_exponents=1)
    manifest_path = tmp_path / "manifest.json"
    first = verify_table(manifest_path)
    payload_path = tmp_path / "endpoints.f32le"
    original = payload_path.read_bytes()
    payload_path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        verify_table(manifest_path)
    payload_path.write_bytes(original)
    recovered = verify_table(manifest_path)
    assert recovered["status"] == "verified"
    assert recovered["verified_entries"] == 4
    assert recovered["payload_sha256"] == first["payload_sha256"]
    assert "failure" not in recovered


def test_checkpoint_io_failure_preserves_manifest_and_allows_recovery(tmp_path):
    build_table(tmp_path, mantissa_bits=1, table_exponents=1)
    manifest_path = tmp_path / "manifest.json"
    original = verify_table(manifest_path)
    checkpoint = tmp_path / "verification-checkpoint.json"
    checkpoint.unlink()
    checkpoint.mkdir()
    with pytest.raises(IsADirectoryError) as error:
        verify_table(manifest_path)
    failed = json.loads(manifest_path.read_text())
    for field in ("format", "mantissa_bits", "table_exponents", "entries",
                  "payload_file", "payload_sha256", "generation_precision_bits"):
        assert failed[field] == original[field]
    assert failed["status"] == "unresolved"
    assert failed["verified_entries"] == 0
    assert failed["failure"] == f"IsADirectoryError: {error.value}"
    checkpoint.rmdir()
    recovered = verify_table(manifest_path)
    assert recovered["status"] == "verified"
    assert recovered["verified_entries"] == 4
    assert recovered["payload_sha256"] == original["payload_sha256"]


def test_checkpoint_failure_reporting_preserves_initiating_exception(tmp_path):
    build_table(tmp_path, mantissa_bits=1, table_exponents=1)
    manifest_path = tmp_path / "manifest.json"
    verify_table(manifest_path)
    checkpoint = tmp_path / "verification-checkpoint.json"
    checkpoint.unlink()
    checkpoint.mkdir()
    with pytest.raises(IsADirectoryError) as error:
        verify_table(manifest_path)
    # A second reporting error must not replace the initiating I/O exception.
    assert error.value.__context__ is None
    assert any(str(checkpoint) in note and "IsADirectoryError" in note
               for note in error.value.__notes__)
