"""Lossless references into immutable verified JSON recovery journals.

Only summary copies use this representation. Raw attempts and checkpoints keep
original bytes. Resolution always verifies the file, envelope and subtree; no
caller-controlled verified flag or replacement producer identity exists.
"""
from pathlib import Path
from sec.artifacts import canonical_sha256, read_verified_json
from sec.resume import file_binding

FORMAT = 'sec-json-subtree-reference-v1'


def reference(path, pointer):
    path = Path(path).resolve()
    binding = file_binding(path)
    value = read_verified_json(path)
    for key in pointer:
        value = value[key]
    result = {'format': FORMAT, 'file': binding, 'pointer': list(pointer),
              'value_sha256': canonical_sha256(value)}
    # Close read/hash races without trusting a public "verified" argument.
    if file_binding(path) != binding:
        raise ValueError('reference source changed during read')
    return result


def resolve(value):
    """Resolve references recursively; historical inline values remain readable."""
    if isinstance(value, list):
        return [resolve(v) for v in value]
    if not isinstance(value, dict):
        return value
    if value.get('format') == FORMAT:
        try:
            if set(value) != {'format', 'file', 'pointer', 'value_sha256'}:
                raise ValueError('unexpected reference fields')
            path = Path(value['file']['path'])
            if file_binding(path) != value['file']:
                raise ValueError('reference file bytes changed')
            subtree = read_verified_json(path)
            for key in value['pointer']:
                subtree = subtree[key]
            if canonical_sha256(subtree) != value['value_sha256']:
                raise ValueError('reference subtree changed')
            # References point at raw states, never at other references.
            if isinstance(subtree, dict) and subtree.get('format') == FORMAT:
                raise ValueError('nested reference target is not raw state')
            if file_binding(path) != value['file']:
                raise ValueError('reference source changed during read')
            return subtree
        except (OSError, KeyError, TypeError, IndexError) as error:
            raise ValueError('invalid or missing reference target') from error
    return {key: resolve(item) for key, item in value.items()}


def compact_row(row, path):
    """Retain complete observation/effort metadata and its original raw digest."""
    if not row.get('result', {}).get('resume_state'):
        return row
    result = {**row['result'], 'resume_state': reference(path, ['result', 'resume_state'])}
    if 'telemetry' in result:
        result['telemetry'] = reference(path, ['result', 'telemetry'])
    compact = {**row, 'result': result}
    if 'missing_fields' in row:
        compact['missing_fields'] = reference(path, ['missing_fields'])
    return compact
