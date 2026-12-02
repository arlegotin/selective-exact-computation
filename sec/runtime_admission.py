"""Read-only retained qualification admission shared by every consuming surface."""
import ctypes
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from sec.artifacts import canonical_sha256
from sec.backend_qualification import environment_identity
from sec.numerics_contract import NumericsContract
from sec.runtime_build import read_existing_runtime_build,source_hashes


def current_device(cache):
    """Query the verified build without allocating a target or issuing a draw."""
    library=ctypes.CDLL(str(cache/'runtime.dylib'))
    library.sec_current_device_name.argtypes=[]
    library.sec_current_device_name.restype=ctypes.c_char_p
    value=library.sec_current_device_name()
    if not value:raise ValueError('retained device unavailable')
    return value.decode()


def verified_table(manifest):
    manifest=Path(manifest)
    try:
        table=json.loads(manifest.read_text())
        payload=(manifest.parent/table['payload_file']).read_bytes()
        valid=(table.get('status')=='verified' and table.get('format')=='dyadic-side-exponent-mantissa-gumbel-f32le-v1'
            and table.get('table_exponents')==64 and table.get('mantissa_bits')==12
            and len(payload)==4194304 and hashlib.sha256(payload).hexdigest()==table['payload_sha256'])
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as error:
        raise ValueError('verified complete primary Gumbel table required') from error
    if not valid:raise ValueError('verified complete primary Gumbel table required')
    return table,payload


def validate_admission(manifest,*,table_manifest='assets/gumbel_tables/dyadic-v1/manifest.json',qualification_id=None,rows_per_group=4):
    """Fail closed on actual current bytes; never build, prepare or requalify."""
    try:
        record=json.loads(Path(manifest).read_text())
    except (OSError,json.JSONDecodeError) as error:
        raise ValueError('retained qualification missing or malformed') from error
    if not isinstance(record,dict):raise ValueError('retained qualification must be an object')
    identity=record.get('identity',{})
    required={'source_hashes','build_id','build_artifacts','environment','device','table_sha256','rows_per_group','contract','checks_sha256'}
    if (record.get('status')!='qualified' or not isinstance(identity,dict) or set(identity)!=required
        or any(record.get(field)!=value for field,value in identity.items())
        or record.get('qualification_id')!='retained-'+canonical_sha256(identity)
        or qualification_id is not None and qualification_id!=record.get('qualification_id')
        or canonical_sha256(record.get('checks',{}))!=identity['checks_sha256']):
        raise ValueError('retained qualification canonical identity/coherence mismatch')
    cache,build=read_existing_runtime_build()
    table,_=verified_table(table_manifest)
    if (identity['source_hashes']!=source_hashes() or identity['build_id']!=build['build_id']
        or identity['build_artifacts']!=build['artifacts'] or identity['environment']!=environment_identity()
        or identity['table_sha256']!=table['payload_sha256'] or type(rows_per_group) is not int
        or rows_per_group not in (1,2,4,8) or not isinstance(identity['rows_per_group'],list)
        or rows_per_group not in identity['rows_per_group']):
        raise ValueError('retained runtime source/environment/artifact identity mismatch')
    if canonical_sha256(identity['contract'])!=canonical_sha256(asdict(NumericsContract.for_dimension(576))):
        raise ValueError('retained qualification numerical contract mismatch')
    saved=record.get('build',{})
    if not isinstance(saved,dict):raise ValueError('retained qualification build must be an object')
    if any(saved.get(field)!=build[field] for field in ('build_id','identity','artifacts','audit')):
        raise ValueError('retained qualification build artifact identity mismatch')
    if identity['device']!=current_device(cache):raise ValueError('retained device mismatch')
    return cache,build,record
