"""Outcome-blind document construction and stable source-level partitions."""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from sec.contracts import JsonMap


def human_eval_bucket(task_id: str) -> int:
    return int.from_bytes(hashlib.sha256(('sec-v1|' + task_id).encode()).digest(), 'big') % 5


def normalized_content(text: str) -> str:
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def parse_wikitext_articles(lines: tuple[str, ...]) -> tuple[JsonMap, ...]:
    documents = []
    current = []
    title = None
    def finish():
        if title is not None:
            text = ''.join(current)
            documents.append({'id': f'wikitext/{len(documents)}', 'title': title, 'text': text})
    for line in lines:
        heading = re.fullmatch(r'=\s+(.+?)\s+=', line.strip())
        # WikiText spaces each '=' token. Strip after matching so regex
        # backtracking cannot turn extra whitespace into a top-level heading.
        if heading and (heading.group(1).strip().startswith('=') or heading.group(1).strip().endswith('=')):
            heading = None
        if heading:
            finish(); title = heading.group(1).strip(); current = []
        elif title is None and line.strip():
            raise ValueError('nonempty WikiText content before first article heading')
        if title is not None:
            current.append(line if line.endswith('\n') else line + '\n')
    finish()
    return tuple(documents)


def prompt_document(row: JsonMap, dataset: str, source_split: str, index: int) -> JsonMap:
    if dataset == 'human_eval':
        identity, text = row['task_id'], row['prompt']
    elif dataset == 'gsm8k':
        identity, text = f'gsm8k/{source_split}/{index}', row['question']
    else:
        raise ValueError('unsupported prompt dataset')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('empty or invalid prompt')
    return {'id': identity, 'text': text, 'dataset': dataset, 'source_split': source_split}


def document_split(document: JsonMap) -> str:
    if document['dataset'] == 'human_eval':
        return 'development' if human_eval_bucket(document['id']) == 0 else 'protected'
    return 'development' if document['source_split'] == 'train' or (document['dataset'] == 'wikitext' and document['source_split'] == 'validation') else 'protected'


def partition_documents(documents: tuple[JsonMap, ...], config: JsonMap) -> JsonMap:
    result = {'development': [], 'protected': [], 'exclusions': []}
    ids, content = set(), {}
    # Protect the full protected population when deduplicating development.
    ordered = sorted(documents, key=lambda d: (document_split(d) != 'protected', d['id']))
    for document in ordered:
        identity = document['id']
        if identity in ids:
            raise ValueError(f'duplicate document ID: {identity}')
        ids.add(identity)
        normalized = normalized_content(document['text'])
        if not normalized:
            raise ValueError(f'empty document: {identity}')
        digest = hashlib.sha256(normalized.encode()).hexdigest()
        if digest in content:
            if config.get('deduplicate'):
                result['exclusions'].append({'id': identity, 'duplicate_of': content[digest], 'reason': 'normalized_content_duplicate'})
                continue
            raise ValueError(f'normalized-content leakage/duplicate: {identity}')
        content[digest] = identity
        result[document_split(document)].append(document)
    return result


def reservoir_positions(length: int, count: int, seed: int, document_id: str) -> tuple[int, ...]:
    if length < 0 or count < 1:
        raise ValueError('invalid reservoir dimensions')
    random_seed = int.from_bytes(hashlib.sha256(f'sec-v1|{seed}|{document_id}'.encode()).digest(), 'big')
    rng = random.Random(random_seed)
    reservoir = list(range(min(count, length)))
    for index in range(count, length):
        replacement = rng.randrange(index + 1)
        if replacement < count:
            reservoir[replacement] = index
    return tuple(sorted(reservoir))


def load_documents(manifest_root: Path) -> tuple[JsonMap, ...]:
    """Read source prompts only. No solution/answer is emitted or executed."""
    from sec.assets import verify_manifest
    documents = []
    for dataset in ('wikitext', 'human_eval', 'gsm8k'):
        manifest = json.loads((manifest_root/f'{dataset}.json').read_text())
        verify_manifest(manifest)
        root = Path(manifest['directory'])
        if dataset == 'wikitext':
            import pyarrow.parquet as pq
            for source_split in ('train', 'validation', 'test'):
                lines = tuple(pq.read_table(root/f'wikitext-2-raw-v1/{source_split}-00000-of-00001.parquet', columns=['text'])['text'].to_pylist())
                for article in parse_wikitext_articles(lines):
                    documents.append({**article, 'id': article['id'].replace('wikitext/', f'wikitext/{source_split}/'), 'dataset': dataset, 'source_split': source_split})
        elif dataset == 'human_eval':
            with gzip.open(root/'data/HumanEval.jsonl.gz', 'rt') as source:
                for i, line in enumerate(source):
                    documents.append(prompt_document(json.loads(line), dataset, 'all', i))
        else:
            for source_split in ('train', 'test'):
                with (root/f'grade_school_math/data/{source_split}.jsonl').open() as source:
                    for i, line in enumerate(source):
                        documents.append(prompt_document(json.loads(line), dataset, source_split, i))
    return tuple(documents)
