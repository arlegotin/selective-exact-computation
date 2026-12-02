"""Portable sample recovery and commit-last balanced-block journal.

All paths refer to ordinary verified bytes. No object/pointer/pickle is saved.
A block identity freezes its order; attempts retain independent raw evidence.
Readers never turn partial blocks or unknown killed-call suffixes into means.
"""
from dataclasses import asdict, replace
import hashlib
import io
import math
from pathlib import Path
import re
import uuid
import numpy as np
from sec.artifacts import canonical_sha256, publish_atomic, publish_json, read_verified_json
from sec.contracts import JsonMap, PreparedMethod, SampleResult


INPUT_REFERENCE_POLICY = 'immutable_parent_reference_v1'


def used_input_entries(manifest):
    """Materialize only the inventory representation, never waive byte checks."""
    value = manifest.get('used_inputs', {})
    from sec.evidence_refs import FORMAT, resolve
    if isinstance(value, dict) and value.get('format') == FORMAT:
        value = resolve(value)
    if not isinstance(value, dict):
        raise ValueError('used input inventory must be a mapping')
    return value


def phase_input_binding(manifest, path):
    """New phases store the full map once; old phase block IDs stay unchanged."""
    policy = manifest.get('input_inventory_storage')
    if policy is None:
        return manifest['used_inputs']
    if policy != INPUT_REFERENCE_POLICY:
        raise ValueError('unknown input inventory representation')
    from sec.evidence_refs import reference
    binding = reference(path, ['used_inputs'])
    if binding['value_sha256'] != canonical_sha256(manifest['used_inputs']):
        raise ValueError('immutable phase input inventory changed')
    return binding


def validate_resume(manifest: JsonMap, expected: JsonMap) -> None:
    """Every originally bound field must still match; extra consumer metadata is OK.

    Used-input entries always carry a non-null digest, even if a caller adds a
    missing-field explanation. Unreached entries live separately, with reasons.
    """
    for value in (manifest, expected):
        for name, entry in used_input_entries(value).items():
            if not isinstance(entry, dict) or not re.fullmatch(r'[0-9a-f]{64}', str(entry.get('sha256', ''))):
                raise ValueError(f'used input {name} requires SHA-256')
        for name, entry in value.get('unreached_inputs', {}).items():
            if not isinstance(entry, dict) or entry.get('sha256') is not None or not entry.get('reason'):
                raise ValueError(f'unreached input {name} requires null with reason')
    for key, value in manifest.items():
        if key.endswith('sha256') and not re.fullmatch(r'[0-9a-f]{64}', str(value)):
            raise ValueError(f'bound input {key} requires SHA-256')
        if key not in expected or expected[key] != value:
            raise ValueError(f'resume binding changed: {key}; new parent-linked lineage required')


def file_binding(path: Path, **provenance) -> JsonMap:
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(), **provenance}


def distribution_binding(name):
    """Hash installed file contents, never trust version or RECORD digests.

    RECORD supplies inventory only. Every inventoried source, bytecode, native
    library and metadata file is opened and hashed; missing files fail closed.
    Absolute resolved paths also bind symlink/installation target changes.
    """
    import importlib.metadata
    distribution = importlib.metadata.distribution(name)
    entries = distribution.files
    if not entries:
        raise ValueError(f'installed distribution content inventory missing: {name}')
    files = []
    for entry in sorted(entries, key=str):
        path = Path(distribution.locate_file(entry)).resolve()
        try:
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        except OSError as error:
            raise ValueError(f'installed distribution content unavailable: {name}/{entry}') from error
        files.append({'entry': str(entry), 'path': str(path), 'sha256': digest})
    identity = {'format': 'sec-installed-content-v1', 'distribution': name,
                'version': distribution.version, 'files': files}
    return {**identity, 'sha256': canonical_sha256(identity)}


def dependency_bindings(names):
    """Include required installed native/transitive distributions and extras.

    In particular MLX's executable Metal library is shipped in mlx-metal, not
    in the wrapper distribution. Unselected optional/test extras are excluded.
    """
    import importlib.metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    pending = [(canonicalize_name(name), frozenset()) for name in names]
    visited, identities = set(), {}
    while pending:
        name, extras = pending.pop()
        if (name, extras) in visited:
            continue
        visited.add((name, extras))
        distribution = importlib.metadata.distribution(name)
        identities.setdefault(name, None)
        for text in distribution.requires or ():
            requirement = Requirement(text)
            if requirement.marker is None or any(requirement.marker.evaluate({'extra': extra}) for extra in extras | {''}):
                pending.append((canonicalize_name(requirement.name), frozenset(requirement.extras)))
    return {'dependency:'+name: distribution_binding(name) for name in sorted(identities)}


def verify_used_inputs(manifest):
    validate_resume(manifest, manifest)
    for name, item in used_input_entries(manifest).items():
        if 'distribution' in item:
            if item.get('format') != 'sec-installed-content-v1':
                raise ValueError('used dependency lacks installed content identity; new lineage required')
            validate_resume(item, distribution_binding(item['distribution']))
        if 'path' in item and file_binding(Path(item['path']))['sha256'] != item['sha256']:
            raise ValueError(f'used input bytes changed: {name}')


def hidden_reference(h, out: Path, provenance: JsonMap) -> JsonMap:
    """Lossless numeric NPY, including explicit dtype/endian, shape, producer."""
    values = np.asarray(h)
    if values.dtype.hasobject or values.dtype.kind not in 'fiu':
        raise ValueError('portable numeric hidden state required')
    buffer = io.BytesIO(); np.save(buffer, values, allow_pickle=False)
    payload = buffer.getvalue(); digest = hashlib.sha256(payload).hexdigest()
    name = f'hidden-{digest}.npy'
    publish_atomic(Path(out)/name, payload, digest)
    return {'path': name, 'sha256': digest, 'dtype': values.dtype.str,
            'shape': list(values.shape), 'producer_provenance': provenance}


def resolve_hidden(reference, root):
    path = Path(reference['path'])
    path = path if path.is_absolute() else Path(root)/path
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != reference['sha256']:
        raise ValueError('hidden state hash mismatch')
    values = np.load(io.BytesIO(payload), allow_pickle=False)
    if values.dtype.str != reference['dtype'] or list(values.shape) != reference['shape']:
        raise ValueError('hidden state dtype/shape mismatch')
    values.flags.writeable = False
    return values


def method_binding(method) -> JsonMap:
    """Bind the actual prepared target once at the recovery setup boundary.

    Called outside measured draws. Does not create or bypass packed proofs.
    Runtime/CPU selective IDs already bind their owned immutable snapshots.
    """
    result = {'method_id': method.method_id, 'config': getattr(method, 'config', {})}
    runtime = getattr(method, 'runtime', None)
    owned = getattr(runtime, 'method_binding_id', None) or getattr(method, 'binding_id', None)
    if owned:
        result['owned_target'] = owned
    elif hasattr(method, 'asset'):
        from sec.oracles import prepared_target_fingerprint
        result['owned_target'] = prepared_target_fingerprint(method.asset)
    else:
        result.update(source_identity=method.adapter.source_identity,
                      logits_dtype=method.logits_dtype, compiled=method.compiled)
    packed = getattr(getattr(method, 'oracle', None), '_packed_asset', None)
    if packed is not None:
        result['packed_snapshot'] = [{'dtype': np.asarray(array).dtype.str, 'shape': list(array.shape),
            'sha256': hashlib.sha256(np.ascontiguousarray(array)).hexdigest()} for array in
            (packed.packed_codes, packed.scales, packed.affine_biases, packed.residual_norm_up)]
    return result


def new_lineage(parent, used_inputs, reason):
    """Explicit source/asset repair lineage; never relabel the original producer."""
    import copy
    if not reason or not parent.get('run_id'): raise ValueError('parent run and amendment reason required')
    child = copy.deepcopy(parent)
    changed = sorted(name for name in set(parent.get('used_inputs', {})) | set(used_inputs)
                     if parent.get('used_inputs', {}).get(name) != used_inputs.get(name))
    if not changed: raise ValueError('lineage amendment requires changed used inputs')
    child.update(parent_run_id=parent['run_id'], used_inputs=used_inputs,
        amendment={'reason': reason, 'parent_manifest_sha256': canonical_sha256(parent),
                   'requalification_required': changed, 'status': 'pending_requalification'})
    child.pop('run_id')
    child['run_id'] = canonical_sha256(child)
    validate_resume(child, child)
    return child


def initial_sample_result(method, identity):
    """Durable pre-call identity, never an invented native or CPU cursor."""
    return SampleResult(None, 'unresolved', method.guarantee,
        getattr(getattr(method, 'asset', None), 'certificate_id', None),
        {'elapsed_seconds': 0., 'failure_reason': 'not_entered', 'active_work_scope': 'before sample call'},
        {'phase': 'not_entered', 'identity': identity, 'unacknowledged_work_seconds': None})


def validate_sample_identity(result, identity):
    state = result.resume_state
    if not state: raise ValueError('sample identity requires portable state')
    if state.get('phase') == 'not_entered':
        validate_resume(state['identity'], identity)
        return
    if state.get('phase') == 'decode_request_v1':
        from sec.decode_runtime import validate_request_checkpoint
        validate_request_checkpoint(result, identity)
        return
    cursors = state.get('tapes', state.get('cursors', {}))
    if not cursors: raise ValueError('missing original tape identity')
    from sec.mass_tapes import load_cursor
    for value in cursors.values():
        key = load_cursor(value).key
        if key.sample_id != identity['sample_id'] or key.seed != identity['rng_seed']:
            raise ValueError('checkpoint sample/tape identity mismatch')
    bits = state.get('temperature_f32_bits', state.get('baseline_context', {}).get('temperature_f32_bits'))
    if bits is not None and bits != identity['temperature_f32_bits']:
        raise ValueError('checkpoint temperature identity mismatch')


def save_sample_checkpoint(result: SampleResult, manifest: JsonMap, out: Path) -> Path:
    verify_used_inputs(manifest)
    return _write_sample_checkpoint(result, manifest, out)


def _write_sample_checkpoint(result, manifest, out, publish=publish_json, digest=canonical_sha256):
    """Internal writer; public entry points verify real used bytes first."""
    if result.status != 'unresolved' or not result.resume_state:
        raise ValueError('checkpoint requires an unfinished portable sample')
    for key in ('identity', 'method_binding', 'hidden_state', 'restart_command'):
        if not manifest.get(key): raise ValueError(f'checkpoint missing {key}')
    validate_sample_identity(result, manifest['identity'])
    resolve_hidden(manifest['hidden_state'], out)
    value = {'format': 'sec-sample-checkpoint-v1', 'manifest': manifest, 'result': asdict(result)}
    path = Path(out)/f'sample-{digest(value)}.json'
    publish(path, value)
    return path


def resume_sample(checkpoint: Path, method: PreparedMethod) -> SampleResult:
    saved = read_verified_json(checkpoint)
    if saved['format'] != 'sec-sample-checkpoint-v1': raise ValueError('unknown checkpoint format')
    manifest = saved['manifest']; verify_used_inputs(manifest)
    validate_resume(manifest['method_binding'], method_binding(method))
    h = resolve_hidden(manifest['hidden_state'], Path(checkpoint).parent)
    result = SampleResult(**saved['result'])
    validate_sample_identity(result, manifest['identity'])
    if result.resume_state.get('phase') == 'not_entered':
        identity = manifest['identity']
        resumed = method.sample(h, identity['sample_id'], identity['rng_seed'], identity['temperature_f32_bits'])
        return replace(resumed, telemetry={**resumed.telemetry, 'recovery': {
            'policy': 'replay original pre-call identity; unknown killed-call suffix retained',
            'known_prior_active_seconds': result.telemetry['elapsed_seconds'],
            'unacknowledged_work_seconds': None}})
    return method.resume(result, h)


def _block_path(block_id, out):
    if not re.fullmatch(r'[0-9a-f]{64}', block_id): raise ValueError('invalid block ID')
    return Path(out)/'blocks'/block_id


def begin_block(manifest: JsonMap, out: Path) -> str:
    verify_used_inputs(manifest)
    return _write_block(manifest, out)


def _write_block(manifest, out, publish=publish_json, digest=canonical_sha256):
    if not manifest.get('schedule') or not manifest.get('timing_policy'):
        raise ValueError('complete ordered schedule and timing policy required')
    block_id = digest(manifest); root = _block_path(block_id, out)
    path = root/'schedule.json'
    if path.exists(): validate_resume(manifest, read_verified_json(path))
    else: publish(path, manifest)
    return block_id


def begin_block_attempt(block_id, out):
    root = _block_path(block_id, out)
    manifest = read_verified_json(root/'schedule.json'); verify_used_inputs(manifest)
    if canonical_sha256(manifest) != block_id: raise ValueError('block schedule hash mismatch')
    return _write_attempt(block_id, manifest['schedule'], out)


def _write_attempt(block_id, schedule, out):
    root = _block_path(block_id, out)
    attempt = uuid.uuid4().hex
    publish_json(root/'attempts'/attempt/'begin.json', {'block_id': block_id, 'attempt_id': attempt,
        'schedule_sha256': canonical_sha256(schedule), 'status': 'running',
        'unknown_unacknowledged_suffix': True})
    return attempt, schedule


def record_observation(block_id, attempt_id, index, observation, out):
    root = _block_path(block_id, out)
    schedule = read_verified_json(root/'schedule.json')['schedule']
    return _write_observation(block_id, attempt_id, index, observation, schedule, out)


def _write_observation(block_id, attempt_id, index, observation, schedule, out):
    root = _block_path(block_id, out)
    if not re.fullmatch(r'[0-9a-f]{32}', attempt_id): raise ValueError('invalid attempt ID')
    read_verified_json(root/'attempts'/attempt_id/'begin.json')
    if type(index) is not int or not 0 <= index < len(schedule): raise ValueError('invalid schedule index')
    validate_resume(schedule[index], {k: observation[k] for k in schedule[index] if k in observation})
    path = root/'attempts'/attempt_id/f'row-{index:08d}.json'
    value = {**observation, 'attempt_id': attempt_id, 'schedule_index': index}
    if path.exists(): validate_resume(read_verified_json(path), value)
    else: publish_json(path, value)


def _validate_observations(schedule, observations):
    if len(observations) != len(schedule): raise ValueError('partial block cannot commit')
    attempts = {item.get('attempt_id') for item in observations}
    if len(attempts) != 1 or None in attempts: raise ValueError('one complete execution attempt required')
    for member, item in zip(schedule, observations):
        validate_resume(member, {k: item[k] for k in member if k in item})
        elapsed = item.get('active_seconds')
        if (item.get('status') not in ('certified', 'native_finite') or item.get('synchronized') is not True
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0
            or item.get('unknown_suffix', False)):
            raise ValueError('incomplete/unsynchronized/censored observation cannot commit')


def commit_block(block_id: str, observations: tuple[JsonMap, ...], out: Path) -> None:
    root = _block_path(block_id, out)
    manifest = read_verified_json(root/'schedule.json'); verify_used_inputs(manifest)
    if canonical_sha256(manifest) != block_id: raise ValueError('block schedule hash mismatch')
    _validate_observations(manifest['schedule'], observations)
    attempt = observations[0]['attempt_id']
    read_verified_json(root/'attempts'/attempt/'begin.json')
    payload = {'observations': list(observations)}; digest = canonical_sha256(payload)
    commit = {'block_id': block_id, 'attempt_id': attempt, 'payload': f'observations-{digest}.json', 'sha256': digest}
    path = root/'commit.json'
    if path.exists():
        validate_resume(read_verified_json(path), commit)
        if canonical_sha256(read_verified_json(root/commit['payload'])) != digest:
            raise ValueError('committed payload hash mismatch')
        return
    publish_json(root/commit['payload'], payload)
    publish_json(path, commit)


def committed_block(block_id, out):
    """Return only verified committed observations; never infer from progress."""
    root = _block_path(block_id, out)
    if not (root/'commit.json').exists():
        return None
    schedule = read_verified_json(root/'schedule.json')
    used_input_entries(schedule)  # Verify any referenced immutable parent bytes.
    commit = read_verified_json(root/'commit.json')
    if commit['block_id'] != block_id or canonical_sha256(schedule) != block_id:
        raise ValueError('commit block identity mismatch')
    if commit['payload'] != f"observations-{commit['sha256']}.json":
        raise ValueError('invalid committed payload reference')
    payload = read_verified_json(root/commit['payload'])
    if canonical_sha256(payload) != commit['sha256']:
        raise ValueError('commit payload mismatch')
    observations = payload['observations']
    _validate_observations(schedule['schedule'], observations)
    if any(row['attempt_id'] != commit['attempt_id'] for row in observations):
        raise ValueError('committed attempt mismatch')
    attempt = read_verified_json(root/'attempts'/commit['attempt_id']/'begin.json')
    if attempt['block_id'] != block_id or attempt['schedule_sha256'] != canonical_sha256(schedule['schedule']):
        raise ValueError('committed attempt schedule mismatch')
    return observations


def statistical_input(out, *, compact=False) -> JsonMap:
    observations, unfinished, partial = [], [], []
    for root in sorted((Path(out)/'blocks').glob('*')):
        schedule = read_verified_json(root/'schedule.json')
        committed_attempt = None
        committed = committed_block(root.name, out)
        if committed is not None:
            observations.extend(committed)
            committed_attempt = committed[0]['attempt_id']
        for path in sorted((root/'attempts').glob('*/begin.json')):
            attempt = read_verified_json(path)
            rows = []
            for row_path in sorted(path.parent.glob('row-*.json')):
                row = read_verified_json(row_path)
                if compact:
                    from sec.evidence_refs import compact_row
                    row = compact_row(row, row_path)
                rows.append(row)
            unfinished.extend(row for row in rows if row['status'] not in ('certified', 'native_finite'))
            if attempt['attempt_id'] != committed_attempt:
                partial.append({**attempt, 'retained_observations': rows})
    return {'observations': observations, 'unfinished_work': unfinished, 'partial_attempts': partial,
            'complete_latency_mean_eligible': not unfinished and not partial}


def record_failure(error: BaseException, evidence: JsonMap, out: Path) -> Path | None:
    from sec.failures import describe_failure
    try:
        value = {**describe_failure(error), 'evidence': evidence}
        path = Path(out)/'failures'/f'{uuid.uuid4().hex}.json'
        publish_json(path, value)
        return path
    except BaseException as publication_error:
        error.add_note(f'Failure publication also failed: {publication_error!r}')
        return None
