"""Pinned byte acquisition. Existing originals are verified, never silently repaired."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import urllib.request
from sec.artifacts import canonical_bytes, canonical_sha256, publish_atomic
from sec.contracts import JsonMap


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path: Path, value: JsonMap) -> None:
    payload = canonical_bytes(value)
    publish_atomic(path, payload, hashlib.sha256(payload).hexdigest())


def verify_file(path: Path, digest: str, size: int) -> None:
    if not re.fullmatch('[0-9a-f]{64}', digest) or type(size) is not int or size < 1:
        raise ValueError('invalid pinned size/hash')
    if path.stat().st_size != size:
        raise ValueError(f'payload size mismatch: {path}')
    if file_sha256(path) != digest:
        raise ValueError(f'payload hash mismatch: {path}')


def validated_prefix(part: Path, chunk_sha256: tuple[str, ...], chunk_size: int) -> int:
    """Retain only consecutive complete chunks matching independently pinned hashes."""
    if chunk_size < 1:
        raise ValueError('positive chunk size required')
    length = 0
    if part.exists():
        with part.open('rb') as source:
            for expected in chunk_sha256:
                chunk = source.read(chunk_size)
                if len(chunk) != chunk_size or hashlib.sha256(chunk).hexdigest() != expected:
                    break
                length += chunk_size
        with part.open('r+b') as source:
            source.truncate(length)
    return length


def download_verified_file(url: str, destination: Path, sha256: str, size: int,
                           chunk_sha256: tuple[str, ...] = (), chunk_size: int = 8 << 20) -> None:
    destination = Path(destination)
    if destination.exists():
        verify_file(destination, sha256, size)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + '.part')
    offset = validated_prefix(part, chunk_sha256, chunk_size)
    request = urllib.request.Request(url, headers={'Range': f'bytes={offset}-'} if offset else {})
    with urllib.request.urlopen(request) as response:
        if offset and response.status != 206:
            # Servers ignoring Range must never append an entire file to a prefix.
            offset = 0
        if offset and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
            raise ValueError('invalid resume range')
        with part.open('ab' if offset else 'wb') as target:
            for block in iter(lambda: response.read(8 << 20), b''):
                target.write(block)
                if target.tell() > size:
                    raise ValueError('download exceeds pinned size')
            target.flush(); os.fsync(target.fileno())
    verify_file(part, sha256, size)
    os.replace(part, destination)
    directory_fd = os.open(destination.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def verify_manifest(manifest: JsonMap) -> None:
    if not manifest.get('directory') or not manifest.get('files'):
        raise ValueError('verified manifest requires directory and pinned files')
    root = Path(manifest['directory']).resolve()
    for name, metadata in manifest['files'].items():
        relative = PurePosixPath(name)
        path = root / name
        if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(root):
            raise ValueError('unsafe manifest path')
        verify_file(path, metadata['sha256'], metadata['bytes'])


def acquire_assets(config: JsonMap) -> JsonMap:
    settings = config['assets']
    if settings['allow_remote_code'] is not False:
        raise ValueError('remote model code is forbidden')
    inventory_path = Path(settings['pinned_inventory'])
    inventory = json.loads(inventory_path.read_text())
    if canonical_sha256(inventory) != settings['pinned_inventory_sha256']:
        raise ValueError('pinned inventory hash mismatch')
    out = Path(settings['manifest_root'])
    records = {}
    for group, selected in (('models', settings['models']), ('datasets', settings['datasets'])):
        by_repository = {v['repository']: (k, v) for k, v in inventory[group].items()}
        for selection in selected:
            key, entry = by_repository[selection['repository']]
            if entry['revision'] != selection['revision']:
                raise ValueError('configured revision differs from pinned inventory')
            if group == 'models':
                weight = entry['files']['model.safetensors']
                if weight['sha256'] != selection['weight_sha256'] or weight['bytes'] != selection['weight_size_bytes']:
                    raise ValueError('configured checkpoint differs from pinned inventory')
            directory = Path(entry['directory'])
            for name, metadata in entry['files'].items():
                # Download only individually pinned names, never repository code.
                download_verified_file(metadata['url'], directory/name, metadata['sha256'], metadata['bytes'],
                                       tuple(metadata.get('chunk_sha256', ())), metadata.get('chunk_size', 8 << 20))
            verify_manifest(entry)
            manifest = {**entry, 'status': 'verified', 'inventory_sha256': settings['pinned_inventory_sha256']}
            if group == 'models':
                manifest.update({field: selection[field] for field in ('V', 'd', 'source_dtype', 'weight_sha256', 'role')})
            save_json(out / f'{key}.json', manifest)
            records[key] = {'manifest': str(out/f'{key}.json'), 'sha256': canonical_sha256(manifest), 'files': len(entry['files'])}
    result = {'status': 'verified', 'inventory_sha256': canonical_sha256(inventory), 'sources': records}
    save_json(out/'acquisition.json', result)
    return result
