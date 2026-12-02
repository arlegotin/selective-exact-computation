"""Source-backed held-out token windows; validation never evaluates a model body."""
import hashlib
import json
from pathlib import Path
import numpy as np
from jsonschema import Draft202012Validator
from sec.artifacts import canonical_sha256
from sec.config import _schema
from sec.resume import verify_used_inputs

SOURCE_INVENTORY=Path('configs/pinned_sources.json')
DATASETS=('wikitext','human_eval','gsm8k')


def validate_plan_shape(plan):
    errors=sorted(Draft202012Validator(_schema('token-plan')).iter_errors(plan),key=lambda e:str(e.path))
    if errors:raise ValueError('invalid frozen token plan: '+errors[0].message)


def validate_token_plan(plan,definition,required,*,encode=None,vocabulary_size=None,source_identity=None,partition='protected'):
    """Validate the whole scheduled plan before returning any executable window.

    Metadata validation is possible before model loading. Passing the actual
    adapter encoder additionally verifies every full document and input window
    before the caller evaluates even the first body state.
    """
    from sec.data import load_documents,partition_documents
    from sec.collect_states import _partition_manifest
    validate_plan_shape(plan)
    if partition not in ('protected','development') or plan['split']!=partition:
        raise ValueError('explicit '+partition+' token plan required')
    if source_identity is not None and plan['source_identity']!=source_identity:
        raise ValueError('protected token/state plan target mismatch')
    bindings={k:plan[k] for k in ('partition_manifest','source_inventory')}
    bindings.update(plan['source_manifests']);verify_used_inputs({'used_inputs':bindings})
    if Path(plan['source_inventory']['path']).resolve()!=SOURCE_INVENTORY.resolve():
        raise ValueError('token plan must use the pinned source inventory')
    inventory=json.loads(SOURCE_INVENTORY.read_text())
    root=Path(plan['source_manifest_root'])
    for dataset in DATASETS:
        path=root/(dataset+'.json')
        if Path(plan['source_manifests'][dataset]['path']).resolve()!=path.resolve():
            raise ValueError('source manifest locator mismatch')
        manifest=json.loads(path.read_text());pinned=inventory['datasets'][dataset]
        if (manifest.get('status')!='verified' or manifest.get('inventory_sha256')!=canonical_sha256(inventory)
            or any(manifest.get(k)!=pinned[k] for k in ('directory','files','repository','revision'))):
            raise ValueError('source manifest differs from actual pinned inventory')
    if partition=='protected':
        actual=load_documents(root)
        partitions=partition_documents(actual,{'deduplicate':True})
        frozen=json.loads(Path(plan['partition_manifest']['path']).read_text())
        if frozen!=_partition_manifest(partitions,actual):
            raise ValueError('frozen partition differs from actual pinned sources')
        protected={d['id']:d for d in partitions['protected']}
    else:
        protected=load_development_documents(root,Path(plan['partition_manifest']['path']),
            {d['document_id'] for d in plan['documents']})
    documents={d['document_id']:d for d in plan['documents']}
    if len(documents)!=len(plan['documents']):raise ValueError('duplicate token-plan document')
    if set(documents)!={d for d,p in required}:raise ValueError('token-plan document coverage mismatch')
    dataset={'humaneval':'human_eval'}.get(definition['dataset'],definition['dataset'])
    for identity,metadata in documents.items():
        doc=protected.get(identity)
        if doc is None:raise ValueError('document lacks '+partition+' partition membership')
        if doc['dataset']!=dataset or metadata['dataset']!=doc['dataset']:
            raise ValueError('document dataset differs from frozen contrast')
        if metadata['source_split']!=doc['source_split'] or metadata['text_sha256']!=hashlib.sha256(doc['text'].encode()).hexdigest():
            raise ValueError('document source/text provenance mismatch')
    states=[];seen=set()
    for item in plan['states']:
        key=(item['document_id'],item['position'])
        if key in seen or key not in required:raise ValueError('duplicate or unscheduled token state')
        seen.add(key);ids=item['input_ids'];index=item['selected_index'];start=item['window_start']
        if (index!=len(ids)-1 or start+index!=int(item['position'])
            or isinstance(definition['context_tokens'],int) and index+1!=definition['context_tokens']):
            raise ValueError('frozen effective context/position mismatch')
        if vocabulary_size is not None and any(i>=vocabulary_size for i in ids):raise ValueError('token outside original support')
        provenance={**documents[key[0]],'document_id':key[0],'position':key[1],'partition':partition,
            'partition_manifest':plan['partition_manifest'],'source_inventory':plan['source_inventory'],
            'source_manifest':plan['source_manifests'][dataset],'window_policy':plan['window_policy'],
            'window_start':start,'selected_index':index,'input_ids_sha256':canonical_sha256(ids),
            'model_source_identity':plan['source_identity']}
        states.append({**item,'provenance':provenance})
    if seen!=required:raise ValueError('scheduled token state coverage mismatch')
    if encode is not None:
        tokens={}
        for identity,metadata in documents.items():
            values=list(encode(protected[identity]['text']))
            if (not values or any(type(i) is not int or i<0 or vocabulary_size is not None and i>=vocabulary_size for i in values)
                or len(values)!=metadata['token_count']
                or hashlib.sha256(np.asarray(values,dtype='<i4').tobytes()).hexdigest()!=metadata['token_ids_sha256']):
                raise ValueError('actual tokenizer/full document identity mismatch')
            tokens[identity]=values
        for item in states:
            start=item['window_start'];ids=item['input_ids']
            if tokens[item['document_id']][start:start+len(ids)]!=ids:
                raise ValueError('input window differs from actual document tokens')
    return states


def load_development_documents(root, partition_path, required):
    """Read only development splits/prompts, positively checking pinned membership.

    HumanEval has one physical split: inspect task ID before admitting its prompt.
    Protected WikiText/GSM8K splits are never opened by this loader.
    """
    import gzip
    from sec.assets import verify_manifest
    from sec.data import parse_wikitext_articles,prompt_document,document_split
    frozen=json.loads(Path(partition_path).read_text())
    admitted={d['id']:d for d in frozen['partitions']['development']}
    if not required <= set(admitted):
        raise ValueError('document lacks development partition membership')
    excluded={d['id'] for d in frozen['exclusions']}
    if required & excluded:raise ValueError('excluded development document')
    result={}
    for dataset in sorted({admitted[d]['dataset'] for d in required}):
        manifest=json.loads((Path(root)/(dataset+'.json')).read_text());verify_manifest(manifest)
        directory=Path(manifest['directory'])
        if dataset=='wikitext':
            import pyarrow.parquet as pq
            docs=[]
            for split in ('train','validation'):
                if not any(admitted[d]['source_split']==split and admitted[d]['dataset']==dataset for d in required):continue
                lines=tuple(pq.read_table(directory/f'wikitext-2-raw-v1/{split}-00000-of-00001.parquet',columns=['text'])['text'].to_pylist())
                docs.extend({**d,'id':d['id'].replace('wikitext/',f'wikitext/{split}/'),'dataset':dataset,'source_split':split} for d in parse_wikitext_articles(lines))
        elif dataset=='human_eval':
            docs=[]
            with gzip.open(directory/'data/HumanEval.jsonl.gz','rt') as stream:
                for index,line in enumerate(stream):
                    row=json.loads(line)
                    if row['task_id'] in required:docs.append(prompt_document(row,dataset,'all',index))
        elif dataset=='gsm8k':
            with (directory/'grade_school_math/data/train.jsonl').open() as stream:
                docs=[prompt_document(json.loads(line),dataset,'train',index) for index,line in enumerate(stream) if f'gsm8k/train/{index}' in required]
        else:raise ValueError('unknown development dataset')
        for doc in docs:
            if doc['id'] not in required:continue
            metadata={k:doc[k] for k in ('id','dataset','source_split')}
            metadata['text_sha256']=hashlib.sha256(doc['text'].encode()).hexdigest()
            if document_split(doc)!='development' or metadata!=admitted[doc['id']]:
                raise ValueError('actual development source/partition/text mismatch')
            result[doc['id']]=doc
    if set(result)!=required:raise ValueError('missing development documents')
    return result
