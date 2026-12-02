"""Document identities, prompt-only loaders and deterministic outcome-blind sampling."""
import hashlib
import pytest


def test_humaneval_partition_is_stable():
    from sec.data import human_eval_bucket
    for task_id in ('HumanEval/0', 'HumanEval/163'):
        assert human_eval_bucket(task_id) == int(hashlib.sha256(('sec-v1|' + task_id).encode()).hexdigest(), 16) % 5


def test_article_boundaries_nested_headings_and_empty_lines():
    from sec.data import parse_wikitext_articles
    docs = parse_wikitext_articles(('', ' = Article One = \n', '\n', 'body\n', ' = = Subsection = = \n', 'sub body\n', '\n', ' = Article Two = \n', 'last\n'))
    assert len(docs) == 2
    assert docs[0]['title'] == 'Article One'
    assert '\n\nbody' in docs[0]['text'] and 'Subsection' in docs[0]['text']
    assert docs[1]['text'].endswith('last\n')
    assert parse_wikitext_articles(('', '\n')) == ()


def test_duplicate_ids_and_normalized_leakage_rejected():
    from sec.data import partition_documents
    a = {'id': 'a', 'text': 'Same  TEXT', 'dataset': 'wikitext', 'source_split': 'train'}
    for b in ({**a}, {**a, 'id': 'b', 'source_split': 'test', 'text': 'same\ntext'}):
        with pytest.raises(ValueError, match='duplicate|leakage'):
            partition_documents((a, b), {})


def test_chunks_inherit_parent_split_and_protected_has_no_outcomes():
    from sec.data import partition_documents
    docs = tuple({'id': str(i), 'text': f'text {i}', 'dataset': 'wikitext', 'source_split': s, 'chunks': [0, 1, 2]} for i, s in enumerate(('train', 'validation', 'test')))
    result = partition_documents(docs, {})
    assert set(result) >= {'development', 'protected'}
    assert sum(len(result[s]) for s in ('development', 'protected')) == 3
    assert all(len(d['chunks']) == 3 for s in ('development', 'protected') for d in result[s])


def test_prompt_only_fields():
    from sec.data import prompt_document
    he = prompt_document({'task_id': 'HumanEval/0', 'prompt': 'def f():\n', 'canonical_solution': 'SECRET', 'test': 'SECRET'}, 'human_eval', 'all', 0)
    gsm = prompt_document({'question': 'How many?', 'answer': 'SECRET'}, 'gsm8k', 'train', 0)
    assert he['text'] == 'def f():\n' and gsm['text'] == 'How many?'
    assert 'SECRET' not in str((he, gsm))
    assert set(he) == {'id', 'text', 'dataset', 'source_split'}


def test_reservoir_reproducible_uniform_distinct_and_position_only():
    from sec.data import reservoir_positions
    assert reservoir_positions(10000, 8, 1701, 'doc') == reservoir_positions(10000, 8, 1701, 'doc')
    assert len(set(reservoir_positions(10000, 8, 1701, 'doc'))) == 8
    assert reservoir_positions(3, 8, 1701, 'doc') == (0, 1, 2)
    assert reservoir_positions(10000, 8, 1701, 'doc') != reservoir_positions(10000, 8, 1701, 'other')


def test_protected_state_collection_refused_before_loading_assets():
    from sec.collect_states import collect_states
    with pytest.raises(ValueError, match='protected|development'):
        collect_states({}, 'protected')


def test_selection_census_and_seeded_document_reservoir():
    from sec.collect_states import select_development_documents
    docs = [{'id': f'w{i}', 'dataset': 'wikitext', 'source_split': 'train'} for i in range(100)]
    docs += [{'id': f'v{i}', 'dataset': 'wikitext', 'source_split': 'validation'} for i in range(3)]
    docs += [{'id': f'HumanEval/{i}', 'dataset': 'human_eval', 'source_split': 'all'} for i in range(2)]
    docs += [{'id': f'g{i}', 'dataset': 'gsm8k', 'source_split': 'train'} for i in range(100)]
    settings = {'selection_seed': 1701, 'document_allocation': {'wikitext_train': 64, 'gsm8k_train': 64}}
    selected = select_development_documents(docs, settings)
    assert len(selected) == 133
    assert all(d in selected for d in docs if d['source_split'] == 'validation' or d['dataset'] == 'human_eval')
    assert [d['id'] for d in selected] == [d['id'] for d in select_development_documents(list(reversed(docs)), settings)]


def test_state_shard_immutable_and_corruption_refused(tmp_path):
    import numpy as np
    from sec.collect_states import publish_state_shard, read_state_shard
    path = tmp_path/'doc.npz'
    states = np.array([[1.5, -2]], dtype=np.float32)
    record = publish_state_shard(path, states, {'document_id': 'a', 'position': [1]})
    assert np.array_equal(read_state_shard(path, record), states)
    publish_state_shard(path, states, {'document_id': 'a', 'position': [1]})
    with pytest.raises(ValueError, match='immutable'):
        publish_state_shard(path, states+1, {'document_id': 'a', 'position': [1]})
    path.write_bytes(b'truncated')
    with pytest.raises(ValueError, match='size|hash'):
        read_state_shard(path, record)


def test_nested_heading_with_extra_spaces_does_not_split_article():
    from sec.data import parse_wikitext_articles
    documents = parse_wikitext_articles((' = First =\n', 'body\n', ' =  = Nested =  =\n', 'tail\n'))
    assert len(documents) == 1
    assert 'Nested' in documents[0]['text'] and 'tail' in documents[0]['text']


@pytest.mark.parametrize('capacity', [-1, 1.5, True, '1073741824'])
def test_invalid_preprocessing_cache_capacity_rejected_before_loading_models(capacity):
    from sec.collect_states import collect_states
    with pytest.raises(ValueError, match='cache.*capacity|capacity.*cache'):
        collect_states({'workload': {'allocator_cache_limit_bytes': capacity}}, 'development')


def test_policy_comparison_preserves_state_bits_and_token_position_target(tmp_path):
    import json
    import numpy as np
    from sec.collect_states import compare_state_collections, publish_state_shard
    metadata = {'document_id':'doc','checkpoint_sha256':'checkpoint','tokenizer_sha256':'tokenizer',
                'body_source_sha256':'body','text_sha256':'text','token_ids_sha256':'tokens',
                'position':[0],'token_count':1,'bos_policy':'plain','chunk_tokens':2048,'kv_reset_per_chunk':True}
    collections = []
    for name in ('reference','candidate'):
        root = tmp_path/name; root.mkdir()
        path=root/'doc.npz'
        shard=publish_state_shard(path,np.array([[0.0,-0.0]],dtype=np.float32),metadata)
        value={'status':'complete','split':'development','identity':{'partition_sha256':'partition'},
               'models':{'fixture':{'documents':{'doc':{'path':str(path),'shard':shard}}}}}
        profile=root/'collection.json';profile.write_text(json.dumps(value));collections.append(profile)
    assert compare_state_collections(*collections)['bitwise_state_payloads_equal']
    value=json.loads(collections[1].read_text());value['models']['fixture']['documents']['doc']['shard']['token_ids_sha256']='other'
    collections[1].write_text(json.dumps(value))
    with pytest.raises(ValueError,match='token|target'):
        compare_state_collections(*collections)
    # Signed zero is numerically equal, but is not an identical hidden payload.
    root=tmp_path/'changed';root.mkdir();path=root/'doc.npz'
    shard=publish_state_shard(path,np.array([[-0.0,-0.0]],dtype=np.float32),metadata)
    value['models']['fixture']['documents']['doc']={'path':str(path),'shard':shard}
    collections[1].write_text(json.dumps(value))
    with pytest.raises(ValueError,match='bitwise'):
        compare_state_collections(*collections)
