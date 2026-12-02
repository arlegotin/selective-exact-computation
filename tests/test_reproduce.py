"""Executable reproduction compares deterministic evidence, never wall clocks."""
import pytest
from sec.artifacts import publish_json
from sec.resume import file_binding


def test_reproduction_comparison_ignores_timing_but_rejects_tokens_and_hashes():
    from sec.reproduce import compare_reproduction
    before={'tokens':[279,330],'certificate_sha256':'a'*64,'state_sha256':'b'*64,'seconds':1}
    assert compare_reproduction(before,{**before,'seconds':9})['matches']
    for key,value in [('tokens',[279,5]),('state_sha256','c'*64),('certificate_sha256','d'*64)]:
        assert not compare_reproduction(before,{**before,key:value})['matches']


def test_reproduction_requires_actual_operations_not_a_cached_pass(tmp_path):
    from sec.reproduce import reproduce
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','status':'passed','operations':[]})
    with pytest.raises(ValueError,match='operations'):reproduce(manifest,tmp_path/'out')


def test_numerical_and_certificate_reproduction_rebuilds_bytes(tmp_path):
    from sec.reproduce import reproduce
    manifest=tmp_path/'manifest.json'
    publish_json(manifest,{'format':'sec-reproduce-v1','operations':[{'kind':'numerical'},{'kind':'certificate_state'}],'scope':'development'})
    result=reproduce(manifest,tmp_path/'out')
    assert result['status']=='passed' and result['final_delivery_proof'] is False
    assert result['deterministic']['tokens']
    assert (tmp_path/'out'/'certificate_state'/'states.npz').is_file()
    before=result['deterministic'];again=reproduce(manifest,tmp_path/'again')
    assert again['deterministic']==before


def test_consumer_plan_preserves_producer_and_rejects_implicit_path_rebasing(tmp_path):
    from sec.reproduction_setup import consumer_lineage
    producer=tmp_path/'original.yaml';producer.write_text('original')
    source=file_binding(producer)
    record=consumer_lineage(source,tmp_path/'consumer',{'qualification_id':'new','admission':source})
    assert record['original_protocol']==source
    assert record['output_root']==str((tmp_path/'consumer').resolve())
    assert record['policy']=='explicit_new_consumer_no_retagging'
    producer.write_text('changed')
    with pytest.raises(ValueError,match='evidence'):consumer_lineage(source,tmp_path/'consumer',{})


def test_rebuilt_child_corruption_invalidates_reproduction_proof(tmp_path):
    from sec.reproduce import reproduce, verify_reproduction_proof
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','operations':[{'kind':'numerical'},{'kind':'certificate_state'}],'scope':'development'})
    reproduce(manifest,tmp_path/'out')
    (tmp_path/'out'/'certificate_state'/'states.npz').write_bytes(b'corrupted child')
    with pytest.raises(ValueError,match='changed'):verify_reproduction_proof(tmp_path/'out'/'reproduction.json')


def test_operation_flags_and_hashless_outputs_cannot_forge_fresh_proof(tmp_path):
    from sec.reproduce import consumer_identity, verify_reproduction_proof, REQUIRED
    record={'status':'passed','scope':'final','final_delivery_proof':True,'outputs':{},'inputs':{},
            'consumer':consumer_identity(),'producer':{'project_root':str(tmp_path/'elsewhere'),'prefix':str(tmp_path/'another-env')},
            'operations':{kind:{'qualification_id':'invented'} for kind in REQUIRED},
            'expected':{'tokens':[0]},'comparison':{'matches':True},'deterministic':{'tokens':[0]}}
    path=tmp_path/'proof.json';publish_json(path,record)
    with pytest.raises(ValueError,match='operation|output|raw'):verify_reproduction_proof(path,final=True)


@pytest.fixture
def representative_raw_fixture(tmp_path,monkeypatch):
    """Real balanced journal; integrated physical boundary is explicitly synthetic."""
    import numpy as np
    from sec.benchmark import run_balanced_blocks
    from sec.contracts import SampleResult
    from pathlib import Path
    class Method:
        guarantee='certified_real_head';binding_id='synthetic-target';config={}
        def __init__(self,name):self.method_id=name
        def synchronize(self):pass
        def sample(self,*args):return SampleResult(1,'certified',self.guarantee,'test-cert',{'trajectory':{'token_ids':[1]}},None)
    methods=tuple(Method(name) for name in ('dense_certified','selective_gumbel'))
    members=[{'method_index':i,'method_id':method.method_id,'state_id':'state','sample_id':17,'rng_seed':9} for i,method in enumerate(methods)]
    schedule={'blocks':[members],'temperature_f32_bits':0x3f800000,'used_inputs':{},'restart_command':'fixture'}
    result=run_balanced_blocks(methods,{'state':{'h':np.array([1.],np.float32),'provenance':{}}},schedule,tmp_path/'balanced')
    protocol=tmp_path/'protocol.yaml';protocol.write_text('fixture: synthetic\n')
    collection=tmp_path/'integrated'/'collection.json'
    publish_json(collection,{'protocol':file_binding(protocol),'phase_reports':{'0':{'directory':str(tmp_path/'balanced')}}})
    monkeypatch.setattr('sec.decode.normalize_collection',lambda *a:result['statistical_input']['observations'])
    state=tmp_path/'original-model-states.npz';state.write_bytes(b'synthetic-state')
    certificate=tmp_path/'original-certificate-tile.npz';certificate.write_bytes(b'synthetic-certificate')
    lineage=tmp_path/'consumer.json';publish_json(lineage,{'output_root':str(tmp_path),'consumer':{'project_root':str(Path.cwd())}})
    return {'collection':file_binding(collection),'normalized_rows':2,'tokens':[[1],[1]],'balanced_tokens':[1,1],
            'balanced_result':file_binding(tmp_path/'balanced'/'result.json'),
            'state_sha256':file_binding(state)['sha256'],'certificate_sha256':file_binding(certificate)['sha256'],
            'original_state':file_binding(state),'original_tile':file_binding(certificate),'consumer_lineage':file_binding(lineage)}


def test_raw_representative_reader_checks_tokens_child_bytes_and_output_lineage(representative_raw_fixture,tmp_path):
    from sec.reproduction_setup import validate_representative
    import copy
    result=representative_raw_fixture
    assert validate_representative(result)['pending'] is None
    changed=copy.deepcopy(result);changed['tokens'][0]=[2]
    with pytest.raises(ValueError,match='tokens'):validate_representative(changed)
    wrong=tmp_path/'wrong-lineage.json';publish_json(wrong,{'output_root':'/wrong','consumer':{'project_root':'/wrong'}})
    with pytest.raises(ValueError,match='lineage'):validate_representative({**result,'consumer_lineage':file_binding(wrong)})
    child=next((tmp_path/'balanced').rglob('observations-*.json'));child.write_bytes(b'corrupt raw journal')
    with pytest.raises(ValueError):validate_representative(result)


def test_local_proof_reader_runs_real_admission_validation(tmp_path):
    from sec.reproduce import _verify_local_execution, consumer_identity
    import json
    admission=tmp_path/'admission.json';admission.write_text(json.dumps({'status':'qualified','qualification_id':'invented'}))
    record={'consumer':consumer_identity(),'operations':{'qualification':{'elapsed_seconds':1,'admission':file_binding(admission),
            'qualification_id':'invented','build_id':'invented'}},'expected':None,'deterministic':{}}
    from sec.artifacts import canonical_sha256
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','operations':[{'kind':'qualification'}]})
    record['inputs']={'manifest':file_binding(manifest)};record['output_root']=str(tmp_path)
    operation=tmp_path/'qualification-operation.json'
    publish_json(operation,{'format':'sec-reproduction-operation-v1','kind':'qualification','request':{'kind':'qualification'},
        'manifest':file_binding(manifest),'output_root':str(tmp_path),'consumer_sha256':canonical_sha256(record['consumer']),'result':record['operations']['qualification']})
    record['operation_evidence']={'qualification':file_binding(operation)};record['outputs']={'operation':file_binding(operation)}
    with pytest.raises(ValueError,match='canonical identity'): _verify_local_execution(record)


def test_populated_numerical_proof_cannot_override_raw_tokens(tmp_path):
    from sec.reproduce import reproduce, verify_reproduction_proof
    from sec.artifacts import read_verified_json
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','operations':[{'kind':'numerical'},{'kind':'certificate_state'}],'scope':'development'})
    reproduce(manifest,tmp_path/'out')
    path=tmp_path/'out/reproduction.json';record=read_verified_json(path)
    record['operations']['numerical']['tokens']=[999]*4
    record['deterministic']['tokens']['numerical']=[999]*4
    publish_json(path,record)
    with pytest.raises(ValueError,match='operation|numerical|raw'):verify_reproduction_proof(path)


def test_elapsed_only_study_operation_is_not_evidence(tmp_path):
    from sec.reproduce import reproduce,verify_reproduction_proof
    from sec.artifacts import read_verified_json
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','operations':[{'kind':'numerical'}],'scope':'development'})
    reproduce(manifest,tmp_path/'out')
    path=tmp_path/'out/reproduction.json';record=read_verified_json(path)
    record['operations']['study_verification']={'elapsed_seconds':1};publish_json(path,record)
    with pytest.raises(ValueError,match='operation|study'):verify_reproduction_proof(path)


def test_study_operation_is_recomputed_and_bound_to_exact_delivered_study(tmp_path,monkeypatch):
    from sec.reproduce import reproduce,verify_reproduction_proof
    from sec.artifacts import read_verified_json
    study={'protocol':{'path':'synthetic-first','sha256':'a'*64}}
    # Physical study boundary only; operation serialization/identity checks real.
    monkeypatch.setattr('sec.report.audit_study',lambda s,*a:{'analysis':{'status':'complete'},'study':s})
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','scope':'development',
      'operations':[{'kind':'numerical'},{'kind':'study_verification','study':study}]})
    reproduce(manifest,tmp_path/'out');path=tmp_path/'out/reproduction.json'
    verify_reproduction_proof(path,study=study)
    with pytest.raises(ValueError,match='different delivered study'):
        verify_reproduction_proof(path,study={'protocol':{'path':'different','sha256':'b'*64}})
    monkeypatch.setattr('sec.report.audit_study',lambda s,*a:{'analysis':{'status':'incomplete'},'study':s})
    with pytest.raises(ValueError,match='locked raw reanalysis'):verify_reproduction_proof(path)


def test_final_reader_verifies_parent_operations_not_only_expected_labels(tmp_path):
    from sec.reproduce import reproduce,verify_reproduction_proof,REQUIRED
    from sec.artifacts import read_verified_json
    import copy
    from pathlib import Path
    manifest=tmp_path/'manifest.json';publish_json(manifest,{'format':'sec-reproduce-v1','scope':'development','operations':[{'kind':'numerical'},{'kind':'certificate_state'}]})
    reproduce(manifest,tmp_path/'original');parent=tmp_path/'original/reproduction.json'
    original=read_verified_json(parent);original['operations']['numerical']['tokens']=[999]*4;original['deterministic']['tokens']['numerical']=[999]*4;publish_json(parent,original)
    fake=copy.deepcopy(original);fake.update(scope='final',final_delivery_proof=True,expected=original['deterministic'],producer=original['consumer'])
    fake['consumer']={**original['consumer'],'project_root':str(tmp_path/'fresh'),'prefix':str(tmp_path/'fresh-env'),'import_path':str(tmp_path/'fresh/sec/__init__.py')}
    fake['inputs']['producer_proof']=file_binding(parent)
    fake['operations'].update({kind:{'elapsed_seconds':1} for kind in REQUIRED-set(fake['operations'])})
    fake['output_root']=str(tmp_path/'fake-final');path=Path(fake['output_root'])/'reproduction.json';publish_json(path,fake)
    with pytest.raises(ValueError,match='operation differs'):verify_reproduction_proof(path,final=True)


def test_original_proof_cycles_fail_before_recursion(tmp_path):
    from sec.reproduce import verify_reproduction_proof
    path=tmp_path/'cycle.json';publish_json(path,{'status':'passed'})
    with pytest.raises(ValueError,match='cyclic'):verify_reproduction_proof(path,_ancestors=(str(path.resolve()),))
