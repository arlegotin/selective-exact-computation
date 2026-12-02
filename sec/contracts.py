"""Shared immutable interfaces; runtime domain checks stay in sample operations."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, TypeAlias, runtime_checkable
import re

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
JsonMap: TypeAlias = dict[str, JsonValue]


@runtime_checkable
class ArrayProtocol(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> Any: ...
    @property
    def ndim(self) -> int: ...


Array: TypeAlias = ArrayProtocol


@dataclass(frozen=True)
class ArrayLayout:
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...] | None
    backend: str


def validate_array(value: Array) -> ArrayLayout:
    """Check a native array handle without copying or evaluating its contents.

    MLX does not expose physical strides; None explicitly records that absence.
    NumPy byte strides are preserved, including noncontiguous/negative layouts.
    Consumers must enforce their own admitted static layout before timing.
    """
    module = type(value).__module__.split(".")[0]
    if module not in {"numpy", "mlx"} or not isinstance(value, ArrayProtocol):
        raise TypeError("expected a native NumPy or MLX array")
    dtype = str(value.dtype).removeprefix("mlx.core.")
    if dtype == "object" or dtype.startswith(("str", "bytes", "<U", "|S")):
        raise TypeError("numeric array required")
    strides = getattr(value, "strides", None)
    return ArrayLayout(tuple(value.shape), dtype, None if strides is None else tuple(strides), module)


@dataclass(frozen=True)
class Interval:
    lo: Fraction
    hi: Fraction

    def __post_init__(self) -> None:
        if not isinstance(self.lo, Fraction) or not isinstance(self.hi, Fraction):
            raise TypeError("interval endpoints must be exact Fractions")
        if self.lo > self.hi:
            raise ValueError("reversed interval")


@dataclass(frozen=True)
class HeadAsset:
    model_revision: str
    weight_sha256: str
    vocabulary_sha256: str
    V: int
    d: int
    d_padded: int
    source_dtype: str
    packed_codes: Array
    scales: Array
    affine_biases: Array
    residual_norm_up: Array
    group_size: int
    bits: int
    original_rows: Array
    output_bias: Array | None
    certificate_id: str
    support_row_ids: tuple[int, ...]
    manifest_path: Path
    residual_representation: str = "fp32_norm"

    def __post_init__(self) -> None:
        if self.V <= 0 or self.d <= 0 or self.d_padded < self.d or self.group_size <= 0 or self.d_padded % self.group_size:
            raise ValueError("invalid head dimensions/group size")
        if self.bits not in {2, 3, 4, 5, 6, 8}:
            raise ValueError("unsupported packed width")
        if not self.support_row_ids or len(set(self.support_row_ids)) != len(self.support_row_ids) or any(i < 0 or i >= self.V for i in self.support_row_ids):
            raise ValueError("support must contain unique original row IDs")
        for array in (self.packed_codes, self.scales, self.affine_biases, self.residual_norm_up, self.original_rows):
            validate_array(array)
        if self.output_bias is not None:
            validate_array(self.output_bias)
            if self.output_bias.shape != (self.V,):
                raise ValueError("output_bias shape must be [V]")
        if not self.model_revision or not self.certificate_id or not isinstance(self.manifest_path, Path):
            raise ValueError("source revision, certificate ID, and manifest Path required")
        if any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in (self.weight_sha256, self.vocabulary_sha256)):
            raise ValueError("original weight and vocabulary SHA-256 hashes required")
        if self.source_dtype != "bfloat16":
            raise ValueError("original source dtype must be bfloat16")
        if any(validate_array(array).dtype != "float32" for array in (self.scales, self.affine_biases)):
            raise ValueError("affine metadata must be float32")
        residual_types = {"fp32_norm": "float32", "cpu_norm_f64": "float64"}
        if self.residual_representation not in residual_types or validate_array(self.residual_norm_up).dtype != residual_types[self.residual_representation]:
            raise ValueError("residual metadata dtype must match its explicit representation tag")
        if self.original_rows.shape != (self.V, self.d):
            raise ValueError("original row store must have shape [V, d]")
        expected = (self.V, self.d_padded // self.group_size)
        if any(array.shape != expected for array in (self.scales, self.affine_biases, self.residual_norm_up)):
            raise ValueError("affine metadata must have shape [V, d_padded/group_size]")


@dataclass(frozen=True)
class LogitIntervals:
    row_ids: tuple[int, ...]
    lower: Array
    upper: Array
    contract_id: str
    valid: bool

    def __post_init__(self) -> None:
        # CPU exact references may carry Fractions beyond native float range.
        # This exception is local to interval endpoints; GPU/general arrays
        # retain validate_array's numeric-native admission checks.
        for endpoints in (self.lower, self.upper):
            if type(endpoints).__module__.split(".")[0] == "numpy" and str(endpoints.dtype) == "object":
                if any(not isinstance(value, Fraction) for value in endpoints.flat):
                    raise TypeError("CPU object interval endpoints must be exact Fractions")
            else:
                validate_array(endpoints)
        if len(set(self.row_ids)) != len(self.row_ids) or any(i < 0 for i in self.row_ids):
            raise ValueError("row IDs must be unique and nonnegative")
        if self.lower.shape != (len(self.row_ids),) or self.upper.shape != self.lower.shape:
            raise ValueError("interval arrays must match row IDs")
        if not self.contract_id:
            raise ValueError("arithmetic contract ID required")


@dataclass(frozen=True)
class TapeKey:
    seed: int
    sample_id: int
    row_id: int
    purpose: str
    mapping_version: int

    def __post_init__(self) -> None:
        if any(type(n) is not int or n < 0 for n in (self.seed, self.sample_id, self.row_id)) or self.mapping_version < 1 or not self.purpose:
            raise ValueError("invalid random tape key")


@dataclass(frozen=True)
class TapeCursor:
    key: TapeKey
    consumed_bits: int
    prefix: bytes

    def __post_init__(self) -> None:
        if type(self.consumed_bits) is not int or self.consumed_bits < 0 or not isinstance(self.prefix, bytes) or len(self.prefix) != (self.consumed_bits + 7) // 8:
            raise ValueError("prefix length must match consumed bits")
        if self.consumed_bits % 8 and self.prefix[-1] & ((1 << (8 - self.consumed_bits % 8)) - 1):
            raise ValueError("unused low prefix bits must be zero")


@dataclass(frozen=True)
class SampleResult:
    token_id: int | None
    status: str
    guarantee: str
    certificate_id: str | None
    telemetry: JsonMap
    resume_state: JsonMap | None

    def __post_init__(self) -> None:
        if self.status not in {"certified", "native_finite", "unresolved", "invalid"}:
            raise ValueError("unknown result status")
        if self.guarantee not in {"ideal_theorem", "certified_real_head", "finite_reference_replay", "empirical_only"}:
            raise ValueError("unknown guarantee")
        if self.token_id is not None and (type(self.token_id) is not int or self.token_id < 0):
            raise ValueError("token must be a nonnegative original row ID")
        if self.status == "certified" and (self.token_id is None or not self.certificate_id):
            raise ValueError("certified result requires token and qualified certificate ID")
        if self.status == "native_finite" and (self.token_id is None or self.guarantee == "certified_real_head"):
            raise ValueError("native finite result requires token and a finite guarantee")
        if self.status in {"unresolved", "invalid"}:
            if self.token_id is not None:
                raise ValueError("unfinished result cannot expose a token")
            if not self.resume_state and not self.telemetry.get("failure_reason"):
                raise ValueError("unfinished result requires recovery/failure evidence")


class LogMassOracle(Protocol):
    def log_mass_interval(self, row_id: int, precision_bits: int) -> Interval: ...


class HeadOracle(Protocol):
    """Original batch resource errors expose partial exact rows via sec.progress.

    A completed exact row belongs to this call's target and original row ID.
    Consumers validate and cache that evidence before checkpointing; they must
    not split a successful requested batch merely to obtain interruption safety.
    """
    def sketch_intervals(self, h: Array, asset: HeadAsset) -> LogitIntervals: ...
    def original_intervals(self, h: Array, row_ids: tuple[int, ...], asset: HeadAsset) -> LogitIntervals: ...
    def exact_dyadic_rows(self, h: Array, row_ids: tuple[int, ...], asset: HeadAsset) -> dict[int, Fraction]: ...


class PreparedMethod(Protocol):
    method_id: str
    guarantee: str
    def sample(self, h: Array, sample_id: int, rng_seed: int, temperature_f32_bits: int) -> SampleResult: ...
    def resume(self, result: SampleResult, h: Array) -> SampleResult: ...
    def synchronize(self) -> None: ...


class MethodFactory(Protocol):
    def __call__(self, method_id: str, asset: HeadAsset, config: JsonMap, oracle: HeadOracle) -> PreparedMethod: ...


# Concrete factory implementation belongs in sec.methods when methods are qualified.
prepare_method: TypeAlias = MethodFactory
