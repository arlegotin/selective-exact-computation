"""Read-only local discovery. Smoke checks never qualify numerical GPU kernels."""
from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

from sec.artifacts import canonical_bytes, publish_atomic
from sec.contracts import JsonMap


def _redact(text: str) -> str:
    text = re.sub(r"(?im)^.*(?:serial number|hardware uuid|provisioning udid).*?$", "[redacted device identifier]", text)
    return text.replace(str(Path.home()), "~")


def _command(arguments: list[str]) -> JsonMap:
    try:
        result = subprocess.run(arguments, capture_output=True, text=True, check=False)
        output = _redact(result.stdout)
        error = _redact(result.stderr)
        status = "passed" if result.returncode == 0 else ("permission_denied" if any(x in error.lower() for x in ["not permitted", "permission denied", "sandbox", "access denied"]) else "failed")
        return {"status": status, "returncode": result.returncode, "stdout": output, "stderr": error}
    except OSError as exc:
        return {"status": "unavailable", "returncode": None, "stdout": "", "stderr": _redact(str(exc))}


def mpfr_smoke() -> JsonMap:
    try:
        import gmpy2
        with gmpy2.context(precision=128, round=gmpy2.RoundDown):
            lower = gmpy2.mpfr(1) / gmpy2.mpfr(3)
        with gmpy2.context(precision=128, round=gmpy2.RoundUp):
            upper = gmpy2.mpfr(1) / gmpy2.mpfr(3)
        ln, ld = map(int, lower.as_integer_ratio())
        un, ud = map(int, upper.as_integer_ratio())
        enclosed = Fraction(ln, ld) < Fraction(1, 3) < Fraction(un, ud)
        return {"status": "passed" if enclosed else "failed", "gmpy2_version": gmpy2.version(), "mpfr_version": gmpy2.mpfr_version(), "gmp_version": gmpy2.mp_version(), "precision_bits": 128, "lower_numerator": ln, "lower_denominator": ld, "upper_numerator": un, "upper_denominator": ud, "rounding": ["downward", "upward"]}
    except (ImportError, ValueError, RuntimeError) as exc:
        return {"status": "unavailable", "reason": str(exc)}


_MLX_PROBE = r'''
import json
import mlx.core as mx
import mlx_lm
result = {"metal_available": bool(mx.metal.is_available()), "selected_cpu_device": str(mx.cpu), "selected_gpu_device": str(mx.gpu), "device_info": None, "cpu_smoke": None, "gpu_smoke": None}
with mx.stream(mx.cpu):
    x = mx.array([1, 2, 3], dtype=mx.float32)
    y = mx.sum(x)
    mx.eval(y)
    result["cpu_smoke"] = float(y.item()) == 6.0
if result["metal_available"]:
    result["device_info"] = mx.device_info(mx.gpu)
    with mx.stream(mx.gpu):
        x = mx.array([1, 2, 3], dtype=mx.float32)
        y = mx.sum(x)
        mx.eval(y)
        mx.synchronize(mx.gpu)
        result["gpu_smoke"] = float(y.item()) == 6.0
print(json.dumps(result))
'''


def _mlx_probe() -> JsonMap:
    # MLX may abort during device initialization if the process cannot see Metal.
    # Isolate it so CPU discovery and MPFR evidence still publish.
    probe = _command([sys.executable, "-c", _MLX_PROBE])
    if probe["status"] == "passed":
        try:
            value = json.loads(probe["stdout"])
            value["status"] = "passed" if value["cpu_smoke"] and value["gpu_smoke"] else "unavailable"
            value["qualification"] = "smoke_only"
            return value
        except (ValueError, KeyError) as exc:
            return {"status": "probe_failed", "reason": str(exc), "probe": probe}
    # A failed process is evidence about this process, not proof of absent GPU hardware.
    return {"status": "permission_denied" if probe["status"] == "permission_denied" else "probe_failed", "hardware_absence_established": False, "reason": "MLX device initialization failed in this execution context; retry with authorized hardware access", "probe": probe}


def _hash_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_tree_sha256() -> str | None:
    result = _command(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"])
    if result["status"] != "passed":
        return None
    records = []
    for filename in sorted(set(result["stdout"].split("\0")) - {""}):
        path = Path(filename)
        if path.is_file():
            records.append([filename, _hash_file(path)])
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def doctor(out: Path) -> JsonMap:
    commands = {
        "uname": ["uname", "-m"], "sw_vers": ["sw_vers"],
        "memory_bytes": ["sysctl", "-n", "hw.memsize"],
        "cpu_brand": ["sysctl", "-n", "machdep.cpu.brand_string"],
        "disk": ["df", "-k", "."], "vm_stat": ["vm_stat"],
        "swap": ["sysctl", "vm.swapusage"], "memory_pressure": ["memory_pressure", "-Q"],
        "sdk": ["xcrun", "--show-sdk-version"], "compiler": ["xcrun", "clang", "--version"],
        "numpy_config": [sys.executable, "-c", "import numpy as np; np.show_config()"],
    }
    collected = {name: _command(args) for name, args in commands.items()}
    disk = shutil.disk_usage(Path.cwd())
    distributions = list(importlib.metadata.distributions())
    versions = {distribution.metadata["Name"]: distribution.version for distribution in distributions}
    installed_records = {distribution.metadata["Name"]: hashlib.sha256((distribution.read_text("RECORD") or "").encode()).hexdigest() for distribution in distributions if distribution.read_text("RECORD") is not None}
    commit = _command(["git", "rev-parse", "HEAD"])
    branch = _command(["git", "branch", "--show-current"])
    # Preserve exact bytes for the dirty-patch identifier, independently of redacted display.
    diff = subprocess.run(["git", "diff", "--binary", "HEAD"], capture_output=True, check=False)
    lock = _hash_file(Path("requirements.lock"))
    memory_output = collected["memory_bytes"]["stdout"].strip()
    memory_bytes = int(memory_output) if memory_output.isdigit() else None
    vm = collected["vm_stat"]["stdout"]
    page_match = re.search(r"page size of (\d+) bytes", vm)
    available_estimate = None
    if page_match:
        # Reclaimable estimate, not a safe allocation budget. Cache/wired pressure may change.
        pages = [re.search(rf"^{name}:\s+(\d+)\.", vm, re.M) for name in ["Pages free", "Pages inactive", "Pages speculative"]]
        if all(pages):
            available_estimate = int(page_match.group(1)) * sum(int(match.group(1)) for match in pages)
    value = {
        "schema_version": 1, "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "python": {"version": platform.python_version(), "architecture": platform.machine(), "executable": _redact(sys.executable), "native_arm64_python312": platform.machine() == "arm64" and sys.version_info[:2] == (3, 12)},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "commands": collected, "packages": dict(sorted(versions.items())),
        "installed_distribution_record_sha256": dict(sorted(installed_records.items())),
        "memory": {"installed_bytes": memory_bytes, "available_reclaimable_estimate_bytes": available_estimate, "allocation_budget_bytes": None, "budget_reason": "requires observed background consumption, explicit safety allowance, and workload peak/paging calibration"},
        "disk": {"total_bytes": disk.total, "used_bytes": disk.used, "free_bytes": disk.free},
        "mpfr": mpfr_smoke(), "mlx": _mlx_probe(), "gpu_numerical_qualification": "not_performed",
        "source": {"commit": commit["stdout"].strip() if commit["status"] == "passed" else None, "branch": branch["stdout"].strip() if branch["status"] == "passed" else None, "dirty_patch_sha256": hashlib.sha256(diff.stdout).hexdigest() if diff.returncode == 0 else None, "tree_sha256": _source_tree_sha256()},
        "dependency_lock_sha256": lock,
        "missing_fields": {"memory.allocation_budget_bytes": "not_reached"} | ({"dependency_lock_sha256": "not_reached"} if lock is None else {}),
    }
    if memory_bytes is None:
        value["missing_fields"]["memory.installed_bytes"] = "hardware_query_unavailable_in_this_execution_context"
    if available_estimate is None:
        value["missing_fields"]["memory.available_reclaimable_estimate_bytes"] = "hardware_query_unavailable_in_this_execution_context"
    payload = canonical_bytes(value)
    publish_atomic(Path(out), payload, hashlib.sha256(payload).hexdigest())
    return value
