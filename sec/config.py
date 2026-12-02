"""Strict versioned configuration and manifest validation."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sysconfig

from jsonschema import Draft202012Validator
import yaml

from sec.artifacts import canonical_bytes, canonical_sha256, publish_atomic
from sec.contracts import JsonMap


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str) or key in result:
            raise ValueError("YAML mapping keys must be unique strings")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def _dyadic(bits: int) -> Fraction:
    if bits == 0:
        return Fraction(0)
    exponent = (bits >> 23) & 255
    mantissa = bits & 0x7FFFFF
    return Fraction(mantissa if exponent == 0 else mantissa + (1 << 23)) * Fraction(2) ** (-149 if exponent == 0 else exponent - 150)


def temperature_from_text(text: str) -> int:
    """Round an exact decimal once to nearest-even binary32, without binary64."""
    if not isinstance(text, str):
        raise ValueError("temperature must preserve original decimal text")
    try:
        decimal = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal temperature") from exc
    if not decimal.is_finite() or decimal <= 0:
        raise ValueError("temperature must be positive and finite")
    value = Fraction(decimal)
    # IEEE overflow midpoint between largest finite number and 2**128.
    if value >= Fraction(2) ** 128 - Fraction(2) ** 103:
        raise ValueError("temperature rounds to infinity")
    lo, hi = 0, 0x7F7FFFFF
    while lo < hi:
        middle = (lo + hi + 1) // 2
        if _dyadic(middle) <= value:
            lo = middle
        else:
            hi = middle - 1
    if lo < 0x7F7FFFFF:
        midpoint = (_dyadic(lo) + _dyadic(lo + 1)) / 2
        if value > midpoint or (value == midpoint and lo & 1):
            lo += 1
    if lo == 0:
        raise ValueError("temperature rounds to zero")
    return lo


def temperature_route(bits: int) -> str:
    if type(bits) is not int or not 0 < bits < 0x7F800000:
        raise ValueError("temperature bits must encode positive finite FP32")
    return "cpu" if bits < 0x00800000 else "gpu"


def _schema(name: str) -> dict:
    if name not in {"config", "run", "observation", "run-index", "protocol", "token-plan", "replication"}:
        raise ValueError("unknown schema")
    roots = [Path(__file__).resolve().parent.parent / "schemas", Path(sysconfig.get_path("data")) / "schemas"]
    path = next((root / f"{name}.schema.json" for root in roots if (root / f"{name}.schema.json").exists()), None)
    if path is None:
        raise ValueError("schema files unavailable; install the complete distribution")
    return json.loads(path.read_text())


def _null_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "missing_fields":
                continue
            path = f"{prefix}.{key}" if prefix else key
            yield from _null_paths(item, path)
    elif isinstance(value, list):
        for n, item in enumerate(value):
            yield from _null_paths(item, f"{prefix}.{n}")
    elif value is None:
        yield prefix


def validate_record(kind: str, value: JsonMap) -> None:
    try:
        # Reject non-JSON values/nonfinite values even where schemas allow numbers.
        canonical_bytes(value)
        errors = sorted(Draft202012Validator(_schema(kind)).iter_errors(value), key=lambda e: str(list(e.path)))
        if errors:
            raise ValueError(f"{kind}: {'.'.join(map(str, errors[0].path))}: {errors[0].message}")
        if kind in {"run", "observation", "config"}:
            missing = value["missing_fields"]
            # These explicit nulls define full-softmax/no-mask policy, not unavailable evidence.
            policy_nulls = {"reference.top_k", "reference.top_p", "reference.min_p", "reference.fixed_mask"}
            if kind == "config":
                policy_nulls |= {"math." + path for path in policy_nulls}
            nulls = set(_null_paths(value)) - (policy_nulls if kind == "config" else set())
            if nulls - missing.keys():
                raise ValueError(f"null fields require explicit reasons: {sorted(nulls - missing.keys())}")
            if missing.keys() - nulls:
                raise ValueError(f"missing_fields reasons must refer to null fields: {sorted(missing.keys() - nulls)}")
            if kind == "config" and value["experiment_phase"] == "confirmatory":
                if nulls:
                    raise ValueError("confirmatory configuration requires concrete settings; unresolved fields remain exploratory")
                if value.get("method", {}).get("arithmetic") == "qualified_center_or_interval":
                    raise ValueError("confirmation requires a concrete qualification ID")
        reference = value.get("reference", value.get("math", {}).get("reference")) if kind == "config" else None
        if reference is not None:
            bits = int(reference["temperature_f32_bits"], 16)
            temperature_route(bits)
            if temperature_from_text(reference["temperature_requested_text"]) != bits:
                raise ValueError("temperature text does not round to normative bits")
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"record is not valid JSON: {exc}") from exc


def load_config(path: Path) -> JsonMap:
    path = Path(path)
    try:
        value = yaml.load(path.read_text(), Loader=_UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc
    validate_record("config", value)
    payload = canonical_bytes(value)
    digest = canonical_sha256(value)
    publish_atomic(path.with_suffix(".canonical.json"), payload, digest)
    hash_payload = (digest + "\n").encode()
    publish_atomic(path.with_suffix(".sha256"), hash_payload, hashlib.sha256(hash_payload).hexdigest())
    return value
