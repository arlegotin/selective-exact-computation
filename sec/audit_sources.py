"""Verify immutable supplied bytes and safely derive an isolated source tree.

Nothing in the supplied archive is executed. Existing extracted evidence is
verified, never silently repaired. Publication uses the shared atomic API.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

from sec.artifacts import canonical_bytes, publish_atomic
from sec.contracts import JsonMap


SOURCE_HASHES = {
    "beyond_quantization_research.pdf": "b9b848ccc0a1e5a24b53274a2b0f7f30abe251df0a268fea2a2fa71e47573730",
    "beyond_quantization_reproducible.zip": "0f56badf29ad418aff9eef27403a58b635ecd64bb030ada572a13ba5f79692f9",
}


class SourceAuditError(ValueError):
    """Source identity, manifest integrity, or safe extraction check failed."""


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _safe_name(name: str) -> str:
    path = PurePosixPath(name)
    if not name or "\\" in name or path.is_absolute() or any(part in {".", ".."} for part in name.split("/")) or path.as_posix() != name or ":" in name or "\x00" in name:
        raise SourceAuditError(f"unsafe archive path: {name!r}")
    return name


def _no_symlinks(path: Path) -> None:
    if any(candidate.is_symlink() for candidate in (path, *path.parents)):
        raise SourceAuditError(f"symlink in derived evidence path: {path}")


def audit_sources(root: Path, out: Path) -> JsonMap:
    """Audit both pinned sources and all 38 manifest members, then publish JSON.

    The extraction tree is out.parent/source_extraction. A caller should place
    out under an ignored artifacts/workspace directory. Source destinations,
    symlinks, unexpected extracted files, and altered prior members fail closed.
    """
    root = Path(root).resolve()
    out = Path(out).absolute()
    source_root = (root / "docs/math").resolve()
    extraction = out.parent / "source_extraction"
    if out.resolve().is_relative_to(source_root) or extraction.resolve().is_relative_to(source_root):
        raise SourceAuditError("derived evidence must be outside immutable docs/math")
    _no_symlinks(out)
    _no_symlinks(extraction)

    sources = {}
    for name, expected in SOURCE_HASHES.items():
        payload = (source_root / name).read_bytes()
        if _digest(payload) != expected:
            raise SourceAuditError(f"source SHA-256 mismatch: {name}")
        sources[name] = expected

    archive_path = source_root / "beyond_quantization_reproducible.zip"
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise SourceAuditError("duplicate archive paths")
        for info in archive.infolist():
            _safe_name(info.filename)
            file_type = stat.S_IFMT(info.external_attr >> 16)
            if info.is_dir() or file_type not in {0, stat.S_IFREG}:
                raise SourceAuditError("archive contains a nonregular member")
        manifest = json.loads(archive.read("MANIFEST.json"))
        files = manifest["files"]
        listed = [_safe_name(entry["path"]) for entry in files]
        if len(files) != 38 or len(set(listed)) != 38 or set(names) != set(listed) | {"MANIFEST.json"}:
            raise SourceAuditError("archive inventory does not match all 38 manifest entries")
        payloads = {"MANIFEST.json": archive.read("MANIFEST.json")}
        entries = []
        for entry in files:
            name = entry["path"]
            payload = archive.read(name)  # Also checks ZIP CRC.
            if len(payload) != entry["bytes"] or _digest(payload) != entry["sha256"]:
                raise SourceAuditError(f"archive member differs from manifest: {name}")
            payloads[name] = payload
            entries.append({"path": name, "bytes": len(payload), "sha256": _digest(payload), "verified": True})

    # Validate all preexisting files before publishing even one missing member.
    if extraction.exists():
        if not extraction.is_dir():
            raise SourceAuditError("extraction root is not a directory")
        for existing in extraction.rglob("*"):
            _no_symlinks(existing)
            if existing.is_dir():
                continue
            name = existing.relative_to(extraction).as_posix()
            if not existing.is_file() or name not in payloads or existing.read_bytes() != payloads[name]:
                raise SourceAuditError(f"modified/unexpected extracted member: {name}")
    for name, payload in payloads.items():
        destination = extraction / name
        _no_symlinks(destination)
        if not destination.exists():
            publish_atomic(destination, payload, _digest(payload))
        if destination.read_bytes() != payload:
            raise SourceAuditError(f"derived member verification failed: {name}")

    result = {
        "schema_version": 1,
        "status": "verified",
        "source_sha256": sources,
        "archive_manifest_sha256": _digest(payloads["MANIFEST.json"]),
        "verified_entry_count": len(entries),
        "entries": entries,
        "extraction_root": str(extraction),
        "source_license": "No explicit license grant found in supplied archive; no new license applied.",
        "execution": "none; byte audit and derived extraction only",
        "historical_measurements_guarantee": "empirical_only",
    }
    # Recheck source bytes at publication, so the manifest is not stale.
    for name, expected in sources.items():
        if _digest((source_root / name).read_bytes()) != expected:
            raise SourceAuditError(f"source changed during audit: {name}")
    payload = canonical_bytes(result)
    publish_atomic(out, payload, _digest(payload))
    return result
