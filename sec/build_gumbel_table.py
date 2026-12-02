"""Checkpointed generation and exhaustive independent Gumbel certification.

Payload order is (side, exponent, mantissa, [lower, upper]), little-endian
IEEE binary32. The diagnostic uniform-prefix format includes infinite edge
bounds explicitly and is never substituted for the primary dyadic format.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import uuid

import gmpy2
import numpy as np

from sec.artifacts import canonical_bytes, publish_atomic
from sec.contracts import Interval, JsonMap
from sec.random_tape import RANDOM123_SOURCE, TAPE_MAPPING, gumbel_bounds


DYADIC_FORMAT = "dyadic-side-exponent-mantissa-gumbel-f32le-v1"
UNIFORM_FORMAT = "uniform-prefix-gumbel-f32le-v1"
GENERATION_PRECISION = 128
CHUNK_ENTRIES = 4096


def _publish(path: Path, data: bytes) -> None:
    publish_atomic(path, data, hashlib.sha256(data).hexdigest())


def _json(path: Path, value: JsonMap) -> None:
    _publish(path, canonical_bytes(value) + b"\n")


def tail_mass(table_exponents: int) -> Fraction:
    if type(table_exponents) is not int or table_exponents < 1:
        raise ValueError("table exponent count must be positive")
    return Fraction(1, 1 << table_exponents)


def bin_uniform(side: int, exponent: int, mantissa: int, mantissa_bits: int = 12) -> Interval:
    if side not in (0, 1) or type(exponent) is not int or exponent < 0 or type(mantissa_bits) is not int or mantissa_bits < 1 or not 0 <= mantissa < 1 << mantissa_bits:
        raise ValueError("invalid dyadic bin")
    denominator = 1 << (exponent + mantissa_bits + 2)
    lo = Fraction((1 << mantissa_bits) + mantissa, denominator)
    hi = Fraction((1 << mantissa_bits) + mantissa + 1, denominator)
    return Interval(lo, hi) if side == 0 else Interval(1-hi, 1-lo)


def _uniform_at(index: int, config: JsonMap) -> Interval:
    if config["format"] == UNIFORM_FORMAT:
        denominator = 1 << config["prefix_bits"]
        return Interval(Fraction(index, denominator), Fraction(index+1, denominator))
    side, rem = divmod(index, config["table_exponents"] * (1 << config["mantissa_bits"]))
    exponent, mantissa = divmod(rem, 1 << config["mantissa_bits"])
    return bin_uniform(side, exponent, mantissa, config["mantissa_bits"])


def _fp32_outward(value: Fraction, upper: bool) -> float:
    # Ordinary conversion only proposes a candidate; exact rational comparison
    # after binary32 storage corrects any double rounding in either direction.
    proposed = np.float32(float(value))
    direction = np.float32(math.inf if upper else -math.inf)
    while (Fraction(float(proposed)) < value if upper else Fraction(float(proposed)) > value):
        proposed = np.nextafter(proposed, direction, dtype=np.float32)
    return float(proposed)


def _generate_endpoint(uniform: Fraction, upper: bool) -> float:
    if uniform == 0:
        return -math.inf
    if uniform == 1:
        return math.inf
    bound = gumbel_bounds(Interval(uniform, uniform), GENERATION_PRECISION)
    return _fp32_outward(bound.hi if upper else bound.lo, upper)


def _build_chunks(out: Path, config: JsonMap) -> JsonMap:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "build-checkpoint.json"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state["config"] != config:
            raise ValueError("table checkpoint configuration differs")
    else:
        state = {"status": "building", "config": config, "completed_chunks": [], "generation_seconds": 0.0}
    state["status"] = "building"
    state.pop("failure", None)
    _json(checkpoint, state)
    started = time.monotonic()
    chunks = []
    for first in range(0, config["entries"], CHUNK_ENTRIES):
        count = min(CHUNK_ENTRIES, config["entries"]-first)
        path = out / "chunks" / f"{first:09d}.f32le"
        chunk_index = first // CHUNK_ENTRIES
        if chunk_index < len(state["completed_chunks"]):
            saved = state["completed_chunks"][chunk_index]
            data = path.read_bytes()
            if len(data) != count*8 or hashlib.sha256(data).hexdigest() != saved["sha256"]:
                raise ValueError("generation checkpoint chunk hash mismatch")
        else:
            data = bytearray()
            for index in range(first, first+count):
                uniform = _uniform_at(index, config)
                data.extend(struct.pack("<ff", _generate_endpoint(uniform.lo, False), _generate_endpoint(uniform.hi, True)))
            data = bytes(data)
            _publish(path, data)
            state["completed_chunks"].append({"first": first, "count": count, "sha256": hashlib.sha256(data).hexdigest()})
            state["generation_seconds"] += time.monotonic()-started
            started = time.monotonic()
            _json(checkpoint, state)
        chunks.append(data)
    payload = b"".join(chunks)
    _publish(out / "endpoints.f32le", payload)
    manifest = {**config, "status": "generated", "payload_file": "endpoints.f32le",
                "payload_bytes": len(payload), "payload_sha256": hashlib.sha256(payload).hexdigest(),
                "layout": "side,exponent,mantissa,lower-upper; little-endian binary32" if config["format"] == DYADIC_FORMAT else "prefix,lower-upper; little-endian binary32",
                "generation_precision_bits": GENERATION_PRECISION,
                "generation_rounding": "directed MPFR rational enclosure; binary32 proposal corrected by exact outward comparison",
                "generation_working_precision": "max(128, rational endpoint denominator bit length + 2); no upper ceiling",
                "generation_seconds": state["generation_seconds"], "construction_cost_scope": "offline; excluded from inference timings",
                "gmpy2_version": gmpy2.version(), "mpfr_version": gmpy2.mpfr_version(),
                "tape_mapping": TAPE_MAPPING, "random123_source": RANDOM123_SOURCE, "verified_entries": 0,
                "gpu_numerical_qualification": "not established"}
    _json(out / "manifest.json", manifest)
    state["status"] = "generated"
    _json(checkpoint, state)
    return manifest


def _build(out: Path, config: JsonMap) -> JsonMap:
    try:
        return _build_chunks(out, config)
    except BaseException as exc:
        checkpoint = Path(out) / "build-checkpoint.json"
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if state["config"] == config:
                state.update(status="unresolved", failure=f"{type(exc).__name__}: {exc}")
                _json(checkpoint, state)
        raise


def build_table(out: Path, mantissa_bits: int = 12, table_exponents: int = 64) -> JsonMap:
    if type(mantissa_bits) is not int or mantissa_bits < 1:
        raise ValueError("mantissa bits must be positive")
    tail = tail_mass(table_exponents)
    return _build(out, {"format": DYADIC_FORMAT, "mantissa_bits": mantissa_bits,
                        "table_exponents": table_exponents, "entries": 2*table_exponents*(1 << mantissa_bits),
                        "analytical_cpu_tail_mass": {"numerator": tail.numerator, "denominator": tail.denominator},
                        "tail_policy": "exponent >= table_exponents continues the original tape on CPU; never rejected or clamped"})


def build_uniform_prefix_table(out: Path, prefix_bits: int = 16) -> JsonMap:
    if type(prefix_bits) is not int or prefix_bits < 1:
        raise ValueError("uniform prefix bits must be positive")
    return _build(out, {"format": UNIFORM_FORMAT, "prefix_bits": prefix_bits,
                        "entries": 1 << prefix_bits, "role": "diagnostic; infinite edge bins require same-tape refinement"})


def _independent_point(uniform: Fraction, precision: int) -> tuple[Fraction, Fraction]:
    """Independent endpoint proof, separate from generation's interval helpers.

    Exact input conversion and log1p near 1 avoid cancellation. The lower
    outer bound uses the upper -log(U), and conversely for the upper bound.
    """
    precision = max(precision, uniform.denominator.bit_length()+2)
    results = []
    for inner_round, outer_round in ((gmpy2.RoundDown, gmpy2.RoundUp),
                                      (gmpy2.RoundUp, gmpy2.RoundDown)):
        with gmpy2.context(precision=precision, round=inner_round,
                           emin=-1073741823, emax=1073741823, subnormalize=False,
                           trap_underflow=True, trap_overflow=True, trap_invalid=True, trap_divzero=True, trap_inexact=False):
            if uniform > Fraction(1, 2):
                delta = uniform - 1
                exact = gmpy2.mpfr(gmpy2.mpq(delta.numerator, delta.denominator))
                inner = -gmpy2.log1p(exact)
            else:
                exact = gmpy2.mpfr(gmpy2.mpq(uniform.numerator, uniform.denominator))
                inner = -gmpy2.log(exact)
        with gmpy2.context(precision=precision, round=outer_round,
                           emin=-1073741823, emax=1073741823, subnormalize=False,
                           trap_underflow=True, trap_overflow=True, trap_invalid=True, trap_divzero=True, trap_inexact=False):
            value = -gmpy2.log(inner)
            numerator, denominator = value.as_integer_ratio()
            results.append(Fraction(int(numerator), int(denominator)))
    return results[0], results[1]


def verify_table(manifest: Path, *, resume: bool = False) -> JsonMap:
    manifest = Path(manifest)
    checkpoint = manifest.parent / "verification-checkpoint.json"
    # Each explicit verification is a fresh exhaustive pass. Interrupted passes
    # leave evidence but never turn a previous count into a fresh assertion.
    saved = {}
    original = None
    result = {"status": "verifying", "verification_attempt": uuid.uuid4().hex,
              "verified_entries": 0, "validation_precision_min": None,
              "validation_precision_max": 0, "validation_precision_increases": 0,
              "validation_method": "independent exact-input MPFR log/log1p endpoint composition; directed sign-aware logs; adaptive precision",
              "verification_seconds": 0.0}
    started = time.monotonic()
    try:
        # Load recovery metadata before the first publication can fail. If the
        # input cannot be read, the handler must leave that input untouched.
        original = manifest.read_bytes()
        result["input_manifest_sha256"] = hashlib.sha256(original).hexdigest()
        decoded = json.loads(original)
        if not isinstance(decoded, dict):
            raise ValueError("table manifest must be a JSON object")
        saved = decoded
        geometry={key:saved[key] for key in ('format','mantissa_bits','table_exponents','prefix_bits','entries','payload_file','payload_sha256','payload_bytes','generation_precision_bits','analytical_cpu_tail_mass') if key in saved}
        geometry['verifier_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        from sec.artifacts import canonical_sha256
        result['geometry_sha256']=canonical_sha256(geometry)
        result['retained_verified_prefix']=0
        if resume and checkpoint.exists():
            previous=json.loads(checkpoint.read_text())
            if previous.get('geometry_sha256')!=result['geometry_sha256']:
                raise ValueError('verification resume target/source geometry changed')
            if previous.get('observed_payload_sha256')!=saved['payload_sha256']:
                raise ValueError('verification resume payload identity changed')
            prefix=previous['verified_entries']
            if type(prefix) is not int or not 0<=prefix<=saved['entries']:raise ValueError('invalid verified prefix')
            result.update({key:previous[key] for key in ('verified_entries','validation_precision_min','validation_precision_max','validation_precision_increases','verification_attempt')})
            result['retained_verified_prefix']=prefix
            result['prior_verification_seconds']=previous['verification_seconds']
        if saved.get("status") == "verified":
            saved["previous_certification"] = {
                "historical": True, "status": "verified",
                "verified_entries": saved.get("verified_entries"),
                "payload_sha256": saved.get("payload_sha256"),
                "verification_attempt": saved.get("verification_attempt"),
                "validation_precision_min": saved.get("validation_precision_min"),
                "validation_precision_max": saved.get("validation_precision_max"),
            }
        saved.pop("failure", None)
        result["expected_payload_sha256"] = saved.get("payload_sha256")
        # Revoke current certification before metadata/payload checks. These
        # per-file atomic records share an attempt ID, so old checkpoints can
        # never be mistaken for evidence from the current manifest attempt.
        saved.update(result)
        _json(manifest, saved)
        _json(checkpoint, result)
        if saved.get("format") not in (DYADIC_FORMAT, UNIFORM_FORMAT):
            raise ValueError("unknown Gumbel table format")
        if saved["format"] == DYADIC_FORMAT:
            expected = 2 * saved["table_exponents"] * (1 << saved["mantissa_bits"])
            tail = tail_mass(saved["table_exponents"])
            if saved["analytical_cpu_tail_mass"] != {"numerator": tail.numerator, "denominator": tail.denominator}:
                raise ValueError("incorrect analytical tail mass")
        else:
            expected = 1 << saved["prefix_bits"]
        payload = (manifest.parent / saved["payload_file"]).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        result["observed_payload_sha256"] = digest
        if saved["entries"] != expected or len(payload) != expected*8 or saved["payload_bytes"] != len(payload) or digest != saved["payload_sha256"]:
            raise ValueError("table payload shape/hash mismatch")
        result["validation_precision_min"] = max(256, saved["generation_precision_bits"]*2)
        for index in range(result["retained_verified_prefix"],expected):
            lower, upper = struct.unpack_from("<ff", payload, index*8)
            uniform = _uniform_at(index, saved)
            if math.isnan(lower) or math.isnan(upper) or lower > upper:
                raise ValueError(f"invalid endpoint ordering at entry {index}")
            for point, candidate, is_upper in ((uniform.lo, lower, False), (uniform.hi, upper, True)):
                if point == 0 or point == 1:
                    if candidate != (-math.inf if point == 0 else math.inf):
                        raise ValueError(f"incorrect infinite endpoint at entry {index}")
                    continue
                if not math.isfinite(candidate):
                    raise ValueError(f"nonfinite interior endpoint at entry {index}")
                precision = max(result["validation_precision_min"], point.denominator.bit_length()+32)
                stored = Fraction(candidate)
                while True:
                    lo, hi = _independent_point(point, precision)
                    if stored >= hi if is_upper else stored <= lo:
                        break
                    if stored < lo if is_upper else stored > hi:
                        raise ValueError(f"false endpoint enclosure at entry {index}")
                    precision *= 2
                    result["validation_precision_increases"] += 1
                result["validation_precision_max"] = max(result["validation_precision_max"], precision)
            result["verified_entries"] = index+1
            if (index+1) % CHUNK_ENTRIES == 0:
                result["verification_seconds"] = time.monotonic()-started+result.get("prior_verification_seconds",0.)
                _json(checkpoint, result)
    except BaseException as exc:
        result["status"] = "unresolved"
        result["failure"] = f"{type(exc).__name__}: {exc}"
        result["verification_seconds"] = time.monotonic()-started+result.get("prior_verification_seconds",0.)
        saved.update(result)
        publications = [(checkpoint, result)]
        if original is not None:
            publications.insert(0, (manifest, saved))
        for path, evidence in publications:
            try:
                _json(path, evidence)
            except BaseException as reporting_error:
                exc.add_note(f"Could not publish verification failure to {path}: "
                             f"{type(reporting_error).__name__}: {reporting_error}")
        raise
    result["status"] = "verified"
    result["verification_seconds"] = time.monotonic()-started+result.get("prior_verification_seconds",0.)
    _json(checkpoint, result)
    saved.update(result)
    _json(manifest, saved)
    return saved
