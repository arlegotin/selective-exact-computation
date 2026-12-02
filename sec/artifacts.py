"""Canonical JSON and validated same-filesystem atomic publication."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from sec.contracts import JsonMap


def canonical_bytes(value: JsonMap) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def canonical_sha256(value: JsonMap) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def publish_atomic(path: Path, payload: bytes, expected_sha256: str) -> None:
    """Publish only verified bytes; retain any previous valid destination on failure."""
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("expected_sha256 must be a lowercase SHA-256 digest")
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("payload hash mismatch")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected_sha256:
            raise ValueError("temporary file hash mismatch")
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def publish_json(path: Path, value: JsonMap) -> None:
    """One atomic envelope binds metadata and payload; no sidecar race."""
    envelope = {'format': 'sec-verified-json-v1', 'sha256': canonical_sha256(value), 'payload': value}
    payload = canonical_bytes(envelope)
    publish_atomic(path, payload, hashlib.sha256(payload).hexdigest())


def read_verified_json(path: Path) -> JsonMap:
    try:
        envelope = json.loads(Path(path).read_bytes())
        if envelope['format'] != 'sec-verified-json-v1' or canonical_sha256(envelope['payload']) != envelope['sha256']:
            raise ValueError('artifact hash/format mismatch')
        return envelope['payload']
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError('invalid verified JSON artifact') from error
