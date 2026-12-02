"""Static payload and durable completion checks for benchmark reconciliation."""
import json
from pathlib import Path
from sec.artifacts import canonical_sha256,read_verified_json
from sec.assets import verify_file
from sec.resume import file_binding,verify_used_inputs,resolve_hidden,committed_block,statistical_input


def benchmark_payloads(model,settings,identity,asset):
    """Freeze actual loader inputs without constructing a second model/body.

    Manifest digests are already checked by the loaders. Rechecking their bytes
    before publication also closes setup-to-publication mutation windows.
    """
    bindings={}
    def add(path,metadata=None):
        path=Path(path).resolve()
        value=({'path':str(path),'sha256':metadata['sha256'],'bytes':metadata['bytes']}
               if metadata is not None else {**file_binding(path),'bytes':path.stat().st_size})
        if str(path) in bindings and bindings[str(path)]!=value:raise ValueError('payload identity disagrees')
        bindings[str(path)]=value
    sketch_path=Path(asset.manifest_path);add(sketch_path)
    sketch=json.loads(sketch_path.read_text())
    for manifest_path in {Path(sketch['model_manifest']),Path(settings['asset_manifest_root'])/f'{model}.json'}:
        add(manifest_path);manifest=json.loads(manifest_path.read_text())
        for name,metadata in manifest['files'].items():add(Path(manifest['directory'])/name,metadata)
    for tile in sketch['tiles']:add(sketch_path.parent/tile['path'],tile)
    collection_path=Path(settings['state_manifest']);add(collection_path)
    collection=json.loads(collection_path.read_text())
    for document in identity['documents']:
        item=collection['models'][model]['documents'][document];add(item['path'],item['shard'])
    table_path=Path(settings['table_manifest']);add(table_path);table=json.loads(table_path.read_text())
    add(table_path.parent/table['payload_file'],{'sha256':table['payload_sha256'],'bytes':table['payload_bytes']})
    add(Path('configs/pinned_sources.json'))
    verify_payloads(bindings)
    return bindings


def verify_payloads(bindings):
    for item in bindings.values():verify_file(Path(item['path']),item['sha256'],item['bytes'])


def completed_phase(out):
    """Verify every expected commit, portable input and saved result; no draws."""
    out=Path(out);manifest=read_verified_json(out/'resume.json');verify_used_inputs(manifest)
    for reference in manifest['hidden_states'].values():resolve_hidden(reference,out)
    from sec.resume import phase_input_binding
    phase_inputs=phase_input_binding(manifest,out/'resume.json')
    digest=canonical_sha256(manifest);expected=set()
    for members in manifest['blocks']:
        block=canonical_sha256({'schedule':members,'timing_policy':'complete-serial-monotonic-ns-v1',
            'run_manifest_sha256':digest,'used_inputs':phase_inputs})
        expected.add(block)
        if committed_block(block,out) is None:raise ValueError('completed phase lacks expected committed child')
    actual={path.name for path in (out/'blocks').iterdir() if path.is_dir()}
    if not expected or actual!=expected:raise ValueError('completed phase block coverage changed')
    result=read_verified_json(out/'result.json');progress=read_verified_json(out/'progress.json')
    from sec.evidence_refs import resolve
    if (result['status']!='complete' or result['run_manifest_sha256']!=digest
        or Path(result['resume_manifest']).resolve()!=(out/'resume.json').resolve()
        or resolve(result['statistical_input'])!=statistical_input(out) or progress['pending'] is not None
        or resolve(result['continuations'])!=resolve(progress['continuations'])):
        raise ValueError('completed phase result/progress disagrees with durable journal')
    return result


def completed_model(model,entry,binding,out):
    if entry.get('status')!='complete':raise ValueError('completed model flag missing')
    if file_binding(Path(binding['path']))!=binding or read_verified_json(binding['path'])!=entry:
        raise ValueError('model report snapshot changed')
    verify_payloads(entry['payload_bindings'])
    for phase,field in (('warmup','warmup'),('measured','result')):
        if entry[field]!=completed_phase(Path(out)/model/phase):raise ValueError('model report child result changed')
