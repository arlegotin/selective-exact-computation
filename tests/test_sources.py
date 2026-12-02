"""Audits must reject corrupted sources and existing derived evidence."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from sec.audit_sources import SourceAuditError, audit_sources

ROOT = Path(__file__).resolve().parents[1]
PDF = "b9b848ccc0a1e5a24b53274a2b0f7f30abe251df0a268fea2a2fa71e47573730"
ZIP = "0f56badf29ad418aff9eef27403a58b635ecd64bb030ada572a13ba5f79692f9"


def test_source_manifest(tmp_path):
    out = tmp_path / "artifacts" / "source_audit.json"
    value = audit_sources(ROOT, out)
    assert value["source_sha256"] == {"beyond_quantization_research.pdf": PDF, "beyond_quantization_reproducible.zip": ZIP}
    assert value["verified_entry_count"] == len(value["entries"]) == 38
    assert len({entry["path"] for entry in value["entries"]}) == 38
    assert all(entry["verified"] for entry in value["entries"])
    assert json.loads(out.read_text()) == value
    assert audit_sources(ROOT, out) == value
    for name, digest in value["source_sha256"].items():
        assert hashlib.sha256((ROOT / "docs/math" / name).read_bytes()).hexdigest() == digest


def test_modified_extracted_member_fails_without_overwrite(tmp_path):
    out = tmp_path / "artifacts" / "source_audit.json"
    value = audit_sources(ROOT, out)
    member = Path(value["extraction_root"]) / "README.txt"
    member.write_bytes(b"corrupt")
    previous = out.read_bytes()
    with pytest.raises(SourceAuditError):
        audit_sources(ROOT, out)
    assert member.read_bytes() == b"corrupt"
    assert out.read_bytes() == previous


def test_modified_original_source_fails_before_publication(tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(ROOT / "docs/math", root / "docs/math")
    (root / "docs/math/beyond_quantization_research.pdf").write_bytes(b"corrupt")
    out = root / "artifacts/source_audit.json"
    with pytest.raises(SourceAuditError):
        audit_sources(root, out)
    assert not out.exists()


def test_audit_rejects_source_destination_and_extraction_symlink(tmp_path):
    with pytest.raises(SourceAuditError):
        audit_sources(ROOT, ROOT / "docs/math/forbidden.json")
    out = tmp_path / "artifacts/source_audit.json"
    out.parent.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (out.parent / "source_extraction").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SourceAuditError):
        audit_sources(ROOT, out)
    assert list(outside.iterdir()) == []


def test_audit_sources_cli(tmp_path):
    out = tmp_path / "artifacts/source_audit.json"
    result = subprocess.run([sys.executable, "-m", "sec", "audit-sources", "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["verified_entry_count"] == 38
    assert out.exists()
