"""Synthetic pinned source bytes establish partition, text and token windows."""
import copy
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from sec.artifacts import canonical_sha256
from sec.resume import file_binding


@pytest.fixture
def token_case(tmp_path,monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    import sec.token_plan as plans
    from sec.data import load_documents,partition_documents,human_eval_bucket
    from sec.collect_states import _partition_manifest
    root=tmp_path/'manifests';root.mkdir();inventory={'datasets':{}}
    for dataset in ('wikitext','human_eval','gsm8k'):
        directory=tmp_path/dataset;directory.mkdir()
        if dataset=='wikitext':
            (directory/'wikitext-2-raw-v1').mkdir()
            for split in ('train','validation','test'):
                pq.write_table(pa.table({'text':['= '+split+' =\n','unique '+split+' article\n']}),directory/f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet')
        elif dataset=='human_eval':
            (directory/'data').mkdir()
            with gzip.open(directory/'data/HumanEval.jsonl.gz','wt') as stream:
                for index in range(8):stream.write(json.dumps({'task_id':f'HumanEval/{index}','prompt':f'def task_{index}():\n    pass\n'})+'\n')
        else:
            (directory/'grade_school_math/data').mkdir(parents=True)
            for split in ('train','test'):(directory/f'grade_school_math/data/{split}.jsonl').write_text(json.dumps({'question':f'Unique {split} arithmetic question?'})+'\n')
        inventory['datasets'][dataset]={'directory':str(directory),'files':{str(p.relative_to(directory)):{'sha256':file_binding(p)['sha256'],'bytes':p.stat().st_size} for p in directory.rglob('*') if p.is_file()},'repository':'fixture/'+dataset,'revision':'f'*40}
    inventory_path=tmp_path/'pinned.json';inventory_path.write_text(json.dumps(inventory));monkeypatch.setattr(plans,'SOURCE_INVENTORY',inventory_path)
    for name,value in inventory['datasets'].items():(root/(name+'.json')).write_text(json.dumps({**value,'status':'verified','inventory_sha256':canonical_sha256(inventory)}))
    documents=load_documents(root);parts=partition_documents(documents,{'deduplicate':True})
    partition=tmp_path/'partition.json';partition.write_text(json.dumps(_partition_manifest(parts,documents)))
    selected=next(d for d in parts['protected'] if d['dataset']=='human_eval')
    encode=lambda text:list(text.encode())
    tokens=encode(selected['text'])
    plan={'format':'sec-frozen-token-states-v2','split':'protected','source_identity':{'model_class_source':'fixture.py','model_class_sha256':'b'*64,'checkpoint_sha256':'a'*64,'tokenizer_sha256':'c'*64,'head':'model.model.embed_tokens.as_linear','tied_identity':True,'body_dtype':'bfloat16','hidden_dtype':'bfloat16','kv_dtype':'bfloat16','bos_policy':'encode(add_special_tokens=False); prepend tokenizer.bos_token_id once when non-null; no chat template'},
        'partition_manifest':file_binding(partition),'source_inventory':file_binding(inventory_path),
        'source_manifest_root':str(root),'source_manifests':{d:file_binding(root/(d+'.json')) for d in inventory['datasets']},
        'window_policy':'fresh_prefix_ending_at_position',
        'documents':[{'document_id':selected['id'],'dataset':'human_eval','source_split':'all','text_sha256':hashlib.sha256(selected['text'].encode()).hexdigest(),
            'token_ids_sha256':hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest(),'token_count':len(tokens)}],
        'states':[{'document_id':selected['id'],'position':'3','window_start':0,'input_ids':tokens[:4],'selected_index':3}]}
    definition={'dataset':'humaneval','context_tokens':4}
    required={(selected['id'],'3')}
    return plans,plan,definition,required,encode,parts,root


def test_positive_humaneval_all_split_has_actual_protected_membership(token_case):
    plans,plan,definition,required,encode,*_=token_case
    verified=plans.validate_token_plan(plan,definition,required,encode=encode,vocabulary_size=256)
    assert verified[0]['provenance']['partition']=='protected'
    assert verified[0]['provenance']['source_split']=='all'
    assert verified[0]['provenance']['dataset']=='human_eval'


@pytest.mark.parametrize('mutation',['development','wrong_dataset','text','tokens','position','prefix','partition_forgery','source_bytes','inventory','selected_first_128','selected_first_512'])
def test_bad_plan_rejected_before_body_boundary(token_case,mutation):
    plans,plan,definition,required,encode,parts,root=token_case
    plan=copy.deepcopy(plan);definition=dict(definition)
    if mutation=='development':
        doc=next(d for d in parts['development'] if d['dataset']=='human_eval')
        plan['documents'][0]['document_id']=doc['id'];plan['states'][0]['document_id']=doc['id'];required={(doc['id'],'3')}
    elif mutation=='wrong_dataset':definition['dataset']='gsm8k'
    elif mutation=='text':plan['documents'][0]['text_sha256']='0'*64
    elif mutation=='tokens':plan['documents'][0]['token_ids_sha256']='0'*64
    elif mutation=='position':plan['states'][0]['window_start']=1
    elif mutation=='prefix':plan['states'][0]['input_ids'][0]^=1
    elif mutation=='partition_forgery':
        path=Path(plan['partition_manifest']['path']);value=json.loads(path.read_text());value['partitions']['protected'][0]['dataset']='gsm8k';path.write_text(json.dumps(value));plan['partition_manifest']=file_binding(path)
    elif mutation=='source_bytes':
        manifest=json.loads((root/'human_eval.json').read_text());Path(manifest['directory'],'data/HumanEval.jsonl.gz').write_bytes(b'changed pinned source')
    elif mutation=='inventory':plan['source_inventory']['sha256']='0'*64
    else:
        n=int(mutation.rsplit('_',1)[1]);definition['context_tokens']=n
        plan['states'][0].update(input_ids=[1]*n,selected_index=0)
    with pytest.raises(ValueError):plans.validate_token_plan(plan,definition,required,encode=encode,vocabulary_size=256)


def test_all_metadata_and_all_token_windows_checked_before_body(token_case):
    plans,plan,definition,required,encode,*_=token_case
    bad=copy.deepcopy(plan['states'][0]);bad.update(position='4',selected_index=0)
    plan['states'].append(bad);required=required|{(bad['document_id'],'4')}
    calls=[]
    with pytest.raises(ValueError):
        verified=plans.validate_token_plan(plan,definition,required,encode=encode,vocabulary_size=256)
        for state in verified:calls.append(state)
    assert calls==[]


@pytest.mark.parametrize('mutation',['second_state','development','wrong_dataset'])
def test_actual_prepare_validates_complete_plan_before_any_body(token_case,tmp_path,monkeypatch,mutation):
    from types import SimpleNamespace
    import sec.confirm as runner
    plans,plan,definition,required,encode,parts,_=token_case
    plan=copy.deepcopy(plan);definition={**definition,'model':'qwen'}
    if mutation=='second_state':
        bad=copy.deepcopy(plan['states'][0]);bad.update(position='4',selected_index=0)
        plan['states'].append(bad);required=required|{(bad['document_id'],'4')}
    elif mutation=='development':
        doc=next(d for d in parts['development'] if d['dataset']=='human_eval')
        plan['documents'][0]['document_id']=doc['id'];plan['states'][0]['document_id']=doc['id'];required={(doc['id'],'3')}
    else:definition['dataset']='gsm8k'
    state=tmp_path/'plan.json';state.write_text(json.dumps(plan))
    warm=tmp_path/'warm.json';warm.write_text(json.dumps({'identity':{'selected_document_ids':['warm-doc']}}))
    asset=SimpleNamespace(model_revision='fixture',weight_sha256='a'*64,vocabulary_sha256='c'*64,d=2,V=256)
    adapter=SimpleNamespace(source_identity=plan['source_identity'],encode=encode,
        final_hidden=lambda *args:pytest.fail('protected body evaluated before full validation'))
    monkeypatch.setattr('sec.collect_states.clean_source_commit',lambda:'a'*40)
    monkeypatch.setattr(runner,'preflight_contrast',lambda *args:(asset,{'qualification_id':'fixture'}))
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load',lambda *args:adapter)
    monkeypatch.setattr('sec.pilot_measurement.development_guard',lambda *args:{'models':{'qwen':{'documents':{'warm-doc':{'shard':{'chunk_tokens':4}}}}}})
    monkeypatch.setattr('sec.diagnose_bounds.development_states',lambda *args:([np.ones(2,np.float32)],{'producer_source_commit':'a'*40,'references':[{'document_id':'warm-doc','position':0,'source_split':'validation'}]}))
    protocol={'runner':{'mode':'protected','contrasts':{'test':{'state_manifest':str(state),'warmup_state_manifest':str(warm),'model_manifest':'unused'}}},
        'contrasts':{'test':definition},'analysis':{'schedule':[{'contrast_id':'test','document_id':doc,'position':position} for doc,position in required]}}
    with pytest.raises(ValueError):runner.prepare_contrast(protocol,'test',tmp_path/'out')


def test_development_plan_uses_positive_membership_without_protected_document_loader(token_case,monkeypatch):
    plans,plan,definition,required,encode,parts,_=token_case
    doc=next(d for d in parts['development'] if d['dataset']=='human_eval')
    tokens=encode(doc['text']);plan=copy.deepcopy(plan);plan['split']='development'
    plan['documents']=[{'document_id':doc['id'],'dataset':'human_eval','source_split':'all',
        'text_sha256':hashlib.sha256(doc['text'].encode()).hexdigest(),
        'token_ids_sha256':hashlib.sha256(np.asarray(tokens,dtype='<i4').tobytes()).hexdigest(),'token_count':len(tokens)}]
    plan['states']=[{'document_id':doc['id'],'position':'3','window_start':0,'input_ids':tokens[:4],'selected_index':3}]
    monkeypatch.setattr('sec.data.load_documents',lambda *a:pytest.fail('whole protected census opened'))
    with pytest.raises(ValueError,match='protected'):plans.validate_token_plan(plan,definition,{(doc['id'],'3')},encode=encode)
    actual=plans.validate_token_plan(plan,definition,{(doc['id'],'3')},encode=encode,vocabulary_size=256,partition='development')
    assert actual[0]['provenance']['partition']=='development'
    assert actual[0]['provenance']['source_split']=='all'
    plan['documents'][0]['document_id']=next(d['id'] for d in parts['protected'] if d['dataset']=='human_eval')
    plan['states'][0]['document_id']=plan['documents'][0]['document_id']
    with pytest.raises(ValueError,match='development'):plans.validate_token_plan(plan,definition,{(plan['documents'][0]['document_id'],'3')},partition='development')
