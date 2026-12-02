"""Historical empirical arithmetic stays separate from new certificate claims."""
import importlib
from pathlib import Path
import numpy as np


def test_historical_api_and_symmetric_formula():
    from sec import diagnose_bounds
    assert hasattr(diagnose_bounds,'reproduce_historical'), 'historical reproduction API missing'
    assert hasattr(diagnose_bounds,'historical_symmetric'), 'historical symmetric diagnostic missing'
    w=np.array([[.25,.5],[-1,.125]],dtype=np.float64)
    h=np.array([[1.,2.],[-.5,1.]])
    r=diagnose_bounds.historical_symmetric(w,h,4,2)
    assert r['states']==2 and r['group_size']==2
    assert 0<=r['mean_exact_rows_squeeze']<=2
    assert r['guarantee']=='historical_empirical_only'


def test_development_diagnostic_api_is_separate():
    from sec import diagnose_bounds
    assert hasattr(diagnose_bounds,'diagnose_asset'), 'development asset diagnostic API missing'


def test_stable_exclusion_diagnostics_survive_dominant_and_underflow_rows():
    from sec import diagnose_bounds as d
    assert hasattr(d,'empirical_box_diagnostics'),'stable empirical diagnostics missing'
    r=d.empirical_box_diagnostics(np.array([0.,-1000.]),np.array([0.,-999.]))
    assert r['status']=='directed_mpfr'
    assert r['Q']['upper']!='0' # Tiny positive mass is retained, never clipped.
    equal=d.empirical_box_diagnostics(np.array([0.,0.]),np.array([0.,0.]))
    assert equal['Q']==0 and equal['Q_G']==0 and equal['alpha']==1


def test_consumer_compatibility_preserves_producer_but_rejects_target_drift(tmp_path,monkeypatch):
    from sec import diagnose_bounds as d
    assert hasattr(d,'development_states'),'immutable state consumer missing'
    from sec.collect_states import publish_state_shard
    from sec.artifacts import canonical_sha256
    import json
    binding={'source_hashes':{'sec/collect_states.py':'old'},'packages':{}}
    source={'checkpoint_sha256':'1'*64,'tokenizer_sha256':'2'*64,'model_class_sha256':'3'*64,
            'body_dtype':'bfloat16','hidden_dtype':'bfloat16','kv_dtype':'bfloat16','tied_identity':True,'bos_policy':'fixture'}
    shard=publish_state_shard(tmp_path/'s.npz',np.ones((1,2),dtype=np.float32),{
       'document_id':'doc','dataset':'wikitext','source_split':'train','model_revision':'rev',
       'checkpoint_sha256':'1'*64,'tokenizer_sha256':'2'*64,'body_source_sha256':'3'*64,
       'source_binding_sha256':canonical_sha256(binding),'text_sha256':'4'*64,'token_ids_sha256':'5'*64,
       'position':[0],'token_count':1,'bos_policy':'fixture','chunk_tokens':2048,'kv_reset_per_chunk':True})
    collection={'status':'complete','split':'development','source_commit':'old-producer',
        'identity':{'source_binding':binding,'selected_document_ids':['doc']},
        'models':{'smol':{'status':'complete','source_identity':source,'documents':{'doc':{'path':str(tmp_path/'s.npz'),'shard':shard}}}}}
    path=tmp_path/'collection.json';path.write_text(json.dumps(collection))
    target={'model_revision':'rev','weight_sha256':'1'*64,'vocabulary_sha256':'2'*64,'d':2}
    states,provenance=d.development_states(path,target,{'documents':['doc']})
    assert states.shape==(1,2) and provenance['producer_source_commit']=='old-producer'
    collection['models']['smol']['documents']['doc']['shard']['body_source_sha256']='0'*64
    path.write_text(json.dumps(collection))
    import pytest
    with pytest.raises(ValueError,match='target'):d.development_states(path,target,{'documents':['doc']})


def test_historical_configuration_resume_preserves_completed_arithmetic(tmp_path,monkeypatch):
    import pytest
    import sec.diagnose_bounds as d
    w=np.array([[.25,.5],[-1.,.125]]);h=np.array([[1.,2.],[-.5,1.]])
    expected=[d.historical_symmetric(w,h,bits,2) for bits in (4,6)]
    original=d.historical_symmetric;calls=[]
    def draw(*args):
        calls.append(args[2])
        if calls==[4,6]:raise KeyboardInterrupt('second configuration interrupted')
        return original(*args)
    monkeypatch.setattr(d,'historical_symmetric',draw)
    with pytest.raises(KeyboardInterrupt):d.historical_cells(expected,w,h,{'source':'locked'},tmp_path)
    snapshots={str(p):p.read_bytes() for p in tmp_path.glob('cell-*.json')}
    result,comparison=d.historical_cells(expected,w,h,{'source':'locked'},tmp_path)
    assert calls==[4,6,6] and len(result)==len(comparison)==2
    assert all(Path(path).read_bytes()==payload for path,payload in snapshots.items())
