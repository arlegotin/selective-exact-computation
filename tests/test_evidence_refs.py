"""Exact recovery state stays recoverable without repeated summary payloads."""
import copy
import pytest
from sec.artifacts import publish_json, canonical_sha256


def test_nested_reference_is_lossless_and_rejects_changed_original(tmp_path):
    from sec.evidence_refs import reference, resolve
    state={'phase':'decode_request_v1','head_result':{'resume_state':{'precision':20000,'cursor':[0,9],'operand':'a'*10000}},'request':{'accepted_token_ids':[279]},'unknown_suffix_seconds':None}
    original=tmp_path/'unfinished.json';publish_json(original,{'result':{'resume_state':state}})
    before=original.read_bytes();ref=reference(original,['result','resume_state'])
    assert len(str(ref))<1000 and resolve(ref)==state
    assert original.read_bytes()==before
    publish_json(original,{'result':{'resume_state':{**state,'request':{'accepted_token_ids':[330]}}}})
    with pytest.raises(ValueError,match='reference'):resolve(ref)


def test_reference_preserves_raw_statistical_hash_and_effort(tmp_path):
    from sec.evidence_refs import compact_row, resolve
    row={'status':'unresolved','attempt_id':'original','elapsed_ns':41,'unknown_suffix':True,'result':{'resume_state':{'phase':'decode_request_v1','head_result':{'resume_state':{'bits':[1]*5000}}}}}
    row['raw_record_sha256']=canonical_sha256(row)
    path=tmp_path/'row.json';publish_json(path,row)
    compact=compact_row(row,path)
    assert compact['raw_record_sha256']==row['raw_record_sha256']
    assert resolve(compact)==row and compact['elapsed_ns']==41 and compact['unknown_suffix']
    assert len(str(compact))<len(str(row))//2
    assert compact_row({'result':{'resume_state':None}},path)=={'result':{'resume_state':None}}


def test_reference_rejects_missing_wrong_pointer_and_subtree_hash(tmp_path):
    from sec.evidence_refs import reference, resolve
    path=tmp_path/'raw.json';publish_json(path,{'state':[1,2]})
    ref=reference(path,['state'])
    for field,value in [('pointer',['absent']),('value_sha256','0'*64)]:
        bad=copy.deepcopy(ref);bad[field]=value
        with pytest.raises(ValueError,match='reference'):resolve(bad)
    path.unlink()
    with pytest.raises(ValueError,match='reference'):resolve(ref)


@pytest.mark.parametrize('legacy', [False, True])
def test_actual_interrupted_balanced_result_compacts_then_reconciles(tmp_path, monkeypatch, legacy):
    from test_baselines import certified_tiny_asset, cpu_oracle
    from sec.methods import prepare_method
    from sec.benchmark import run_balanced_blocks
    from sec.benchmark_reports import completed_phase
    from sec.resume import statistical_input
    from sec.evidence_refs import FORMAT, resolve
    a,h,c=certified_tiny_asset.__wrapped__();base=cpu_oracle.__wrapped__((a,h,c))
    class InterruptOnce(type(base)):
        once=True
        def exact_dyadic_rows(self,*args):
            if self.once:self.once=False;raise MemoryError('retained reference test')
            return super().exact_dyadic_rows(*args)
    method=prepare_method('dense_certified',a,c,InterruptOnce(a))
    states={'s':{'h':h,'provenance':{}}}
    schedule={'blocks':[[{'method_index':0,'method_id':method.method_id,'state_id':'s','sample_id':3,'rng_seed':5}]],'used_inputs':{},'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    if legacy:
        from sec.resume import method_binding, hidden_reference
        publish_json(tmp_path/'resume.json',{**schedule,'method_bindings':[method_binding(method)],
            'hidden_states':{'s':hidden_reference(h,tmp_path,{})}})
    first=run_balanced_blocks((method,),states,schedule,tmp_path)
    assert first['statistical_input']['unfinished_work'][0]['result']['resume_state']['format']==FORMAT
    second=run_balanced_blocks((method,),states,schedule,tmp_path)
    assert resolve(second['statistical_input'])==statistical_input(tmp_path)
    assert completed_phase(tmp_path)==second
    before={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    monkeypatch.setattr(method,'sample',lambda *a:pytest.fail('completed reconciliation sampled'))
    monkeypatch.setattr(method,'resume',lambda *a:pytest.fail('completed reconciliation resumed'))
    third=run_balanced_blocks((method,),states,schedule,tmp_path)
    assert third==second
    assert before=={str(p):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


def test_derived_missing_field_and_telemetry_maps_do_not_reembed_recovery_payload(tmp_path):
    from sec.evidence_refs import compact_row, resolve, FORMAT
    row={'status':'unresolved','elapsed_ns':17,'attempt_id':'original','result':{
        'resume_state':{'phase':'pending','words':[None]*1000},'telemetry':{'nested_state':[None]*1000}},
        'missing_fields':{f'result.resume_state.words.{i}':'not_applicable' for i in range(1000)}}
    path=tmp_path/'row.json';publish_json(path,row)
    compact=compact_row(row,path)
    assert compact['missing_fields']['format']==FORMAT
    assert compact['result']['telemetry']['format']==FORMAT
    assert resolve(compact)==row and len(str(compact))<len(str(row))//10


def test_phase_inventory_is_referenced_by_blocks_and_checkpoints_with_actual_byte_checks(tmp_path,monkeypatch):
    from test_baselines import certified_tiny_asset
    from sec.oracles import CpuHeadOracle
    from sec.methods import prepare_method
    from sec.benchmark import run_balanced_blocks
    from sec.benchmark_reports import completed_phase
    from sec.resume import file_binding,verify_used_inputs
    from sec.artifacts import read_verified_json
    from sec.evidence_refs import FORMAT,resolve
    asset,h,config=certified_tiny_asset.__wrapped__()
    method=prepare_method('dense_certified',asset,config,CpuHeadOracle(asset))
    source=tmp_path/'input';source.write_text('original')
    used={'source':file_binding(source,inventory_note='x'*100000)}
    members=[{'method_index':0,'method_id':method.method_id,'state_id':'s','sample_id':7,'rng_seed':8}]
    schedule={'blocks':[members],'used_inputs':used,'temperature_f32_bits':0x3f800000,'restart_command':'test'}
    out=tmp_path/'run';states={'s':{'h':h,'provenance':{}}}
    run_balanced_blocks((method,),states,schedule,out)
    block=next(out.glob('blocks/*/schedule.json'));checkpoint=next(out.glob('sample-*.json'))
    for value in (read_verified_json(block),read_verified_json(checkpoint)['manifest']):
        assert value['used_inputs']['format']==FORMAT
        assert resolve(value['used_inputs'])==used
        verify_used_inputs(value)
    assert checkpoint.stat().st_size<5000 and block.stat().st_size<5000
    before={str(p):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    monkeypatch.setattr(method,'sample',lambda *a:pytest.fail('completed sample executed'))
    run_balanced_blocks((method,),states,schedule,out)
    assert before=={str(p):p.read_bytes() for p in out.rglob('*') if p.is_file()}
    source.write_text('changed actual child')
    with pytest.raises(ValueError,match='changed'):verify_used_inputs(read_verified_json(checkpoint)['manifest'])
    source.write_text('original')
    parent=read_verified_json(out/'resume.json');parent['used_inputs']['source']['inventory_note']='changed parent'
    publish_json(out/'resume.json',parent)
    with pytest.raises(ValueError,match='reference'):verify_used_inputs(read_verified_json(checkpoint)['manifest'])


def test_referenced_installed_inventory_rehashes_actual_distribution_child(tmp_path,monkeypatch):
    from sec.resume import distribution_binding,verify_used_inputs
    from sec.evidence_refs import reference
    from pathlib import Path
    import importlib.metadata
    module=tmp_path/'module.py';module.write_text('original installed bytes')
    class Distribution:
        version='1.0';files=[Path('module.py')]
        def locate_file(self,path):return tmp_path/path
    monkeypatch.setattr(importlib.metadata,'distribution',lambda name:Distribution())
    entry=distribution_binding('synthetic-installed-boundary')
    parent=tmp_path/'immutable-parent.json';publish_json(parent,{'used_inputs':{'dependency:fixture':entry}})
    manifest={'used_inputs':reference(parent,['used_inputs'])}
    verify_used_inputs(manifest)
    module.write_text('changed installed bytes under same version')
    with pytest.raises(ValueError,match='changed'):verify_used_inputs(manifest)
