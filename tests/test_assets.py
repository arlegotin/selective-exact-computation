"""Pinned payload integrity and restart behavior, independent of downloaded models."""
import hashlib
import json
from pathlib import Path
import pytest


def test_verified_download_and_existing_corruption(tmp_path):
    from sec.assets import download_verified_file
    source = tmp_path / 'source'; source.write_bytes(b'abcdefghijk')
    target = tmp_path / 'target'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    download_verified_file(source.as_uri(), target, digest, 11)
    assert target.read_bytes() == source.read_bytes()
    target.write_bytes(b'abcdefghijX')
    with pytest.raises(ValueError, match='hash'):
        download_verified_file(source.as_uri(), target, digest, 11)
    assert target.read_bytes() == b'abcdefghijX'


def test_truncated_download_is_not_published(tmp_path):
    from sec.assets import download_verified_file
    source = tmp_path / 'source'; source.write_bytes(b'short')
    target = tmp_path / 'target'
    with pytest.raises(ValueError, match='size|truncated'):
        download_verified_file(source.as_uri(), target, '0'*64, 20)
    assert not target.exists()


def test_resume_only_pinned_validated_chunks(tmp_path):
    from sec.assets import validated_prefix
    part = tmp_path / 'file.part'; part.write_bytes(b'abcdEFGHjunk')
    hashes = tuple(hashlib.sha256(x).hexdigest() for x in (b'abcd', b'efgh', b'ijkl'))
    assert validated_prefix(part, hashes, 4) == 4
    assert part.read_bytes() == b'abcd'
    assert validated_prefix(part, (), 4) == 0
    assert part.read_bytes() == b''


def test_manifest_revalidation_rejects_changed_file(tmp_path):
    from sec.assets import verify_manifest
    payload = tmp_path / 'config.json'; payload.write_bytes(b'{}')
    manifest = {'directory': str(tmp_path), 'files': {'config.json': {'bytes': 2, 'sha256': hashlib.sha256(b'{}').hexdigest()}}}
    verify_manifest(manifest)
    payload.write_bytes(b'{')
    with pytest.raises(ValueError, match='size'):
        verify_manifest(manifest)


def test_manifest_rejects_traversal(tmp_path):
    from sec.assets import verify_manifest
    with pytest.raises(ValueError, match='path'):
        verify_manifest({'directory': str(tmp_path), 'files': {'../escape': {'bytes': 1, 'sha256': '0'*64}}})


def test_http_resume_discards_corrupt_suffix_and_requests_validated_prefix(tmp_path):
    """An interrupted payload resumes from independently pinned complete chunks."""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading
    from sec.assets import download_verified_file
    payload = b'abcdefghijkl'
    requested = []
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int(self.headers.get('Range', 'bytes=0-').split('=')[1].split('-')[0])
            requested.append(start)
            self.send_response(206 if start else 200)
            self.send_header('Content-Range', f'bytes {start}-{len(payload)-1}/{len(payload)}')
            self.end_headers(); self.wfile.write(payload[start:])
        def log_message(self, *args):
            pass
    server = HTTPServer(('127.0.0.1', 0), Handler)
    worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
    target = tmp_path/'target'; target.with_name('target.part').write_bytes(b'abcdEFGHjunk')
    hashes = tuple(hashlib.sha256(payload[i:i+4]).hexdigest() for i in range(0,12,4))
    try:
        download_verified_file(f'http://127.0.0.1:{server.server_port}/payload', target,
                               hashlib.sha256(payload).hexdigest(), len(payload), hashes, 4)
    finally:
        server.shutdown(); server.server_close(); worker.join()
    assert requested == [4]
    assert target.read_bytes() == payload
