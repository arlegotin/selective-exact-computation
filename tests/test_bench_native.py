"""Benchmark resume contracts using real config/atomic I/O and no native inference."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import types

import pytest
import yaml

from sec.artifacts import canonical_sha256
from sec.assets import save_json
import sec.bench_native as benchmark


class NativeWorkForbidden(RuntimeError):
    """The fixture stops precisely at the real model-loading boundary."""


@pytest.fixture
def benchmark_progress(tmp_path, monkeypatch):
    """Persist a real initial benchmark identity, then supplied measured metadata.

    Only device import/model loading and environment/Git identities are replaced.
    Production config validation, resume selection, decisions and file publication
    remain real, including atomic inode replacement on publication.
    """
    repository = Path(__file__).resolve().parents[1]
    pilot = yaml.safe_load((repository/'configs/pilot.yaml').read_text())
    workload = yaml.safe_load((repository/'configs/workloads.yaml').read_text())
    assets = yaml.safe_load((repository/'configs/assets.yaml').read_text())
    monkeypatch.chdir(tmp_path)
    mlx = types.ModuleType('mlx')
    mlx.core = types.ModuleType('mlx.core')
    monkeypatch.setitem(sys.modules, 'mlx', mlx)
    monkeypatch.setitem(sys.modules, 'mlx.core', mlx.core)
    monkeypatch.setattr(benchmark, 'clean_source_commit', lambda: 'a'*40)
    binding = {'fixture_source_identity': 'unchanged'}
    monkeypatch.setattr(benchmark, 'source_binding', lambda: binding)
    from sec.model_adapter import ModelAdapter
    def forbid_native_work(*args, **kwargs):
        raise NativeWorkForbidden('native model work is forbidden in resume tests')
    monkeypatch.setattr(ModelAdapter, 'load', forbid_native_work)

    state_root = tmp_path/'states'
    results_root = tmp_path/'results'
    workload_path = tmp_path/'workloads.yaml'
    assets_path = tmp_path/'assets.yaml'
    assets['assets']['manifest_root'] = str(tmp_path/'manifests')
    assets_path.write_text(yaml.safe_dump(assets))
    workload['workload'].update(state_root=str(state_root), assets_config=str(assets_path))
    workload_path.write_text(yaml.safe_dump(workload))
    pilot['pilot'].update(workload_config=str(workload_path), native_results_root=str(results_root))
    collection = {'status': 'complete', 'split': 'development',
                  'identity': {'source_binding': binding, 'config_sha256': canonical_sha256(workload)},
                  'models': {'smol': {'documents': {'smol-doc': {}}},
                             'qwen': {'documents': {'qwen-doc-1': {}, 'qwen-doc-2': {}}}}}
    save_json(state_root/'collection.json', collection)
    # Obtain the initial identity from the real command; do not mirror its formula.
    with pytest.raises(NativeWorkForbidden):
        benchmark.bench_native(pilot)
    output = results_root/'benchmark.json'
    progress = json.loads(output.read_text())
    for name, labels in (('smol', [{'document_id': 'smol-doc', 'position': 1}]),
                         ('qwen', [{'document_id': 'qwen-doc-1', 'position': 2},
                                   {'document_id': 'qwen-doc-2', 'position': 3}])):
        progress['models'][name] = {
            'status': 'complete', 'selected_config': 'bfloat16/compiled',
            'configs': {'bfloat16/compiled': {'mean_ns': 1234, 'samples': []}},
            'native_head_projection_mean_ns': 1000, 'state_labels': labels,
            'source_equivalence': {'bitwise_equal': True},
            'resources': {'mlx_peak_bytes': 10000},
        }
    progress['status'] = 'complete'
    save_json(output, progress)
    return types.SimpleNamespace(pilot=pilot, workload=workload, workload_path=workload_path,
                                 assets_path=assets_path, output=output, progress=progress,
                                 decisions=results_root/'native-decisions.json')


def test_completed_two_model_progress_resumes_without_native_work_and_stable_decisions(benchmark_progress):
    fixture = benchmark_progress
    first = benchmark.bench_native(fixture.pilot)
    decisions = fixture.decisions.read_bytes()
    second = benchmark.bench_native(fixture.pilot)
    assert first == second
    assert fixture.decisions.read_bytes() == decisions
    assert first['status'] == 'complete'
    assert {name: data['documents'] for name, data in first['decisions']['models'].items()} == {'smol': 1, 'qwen': 2}
    assert {name: data['states'] for name, data in first['decisions']['models'].items()} == {'smol': 1, 'qwen': 2}
    assert json.loads(fixture.output.read_text())['models'] == fixture.progress['models']


@pytest.mark.parametrize('completed', [False, True], ids=['partial', 'completed'])
@pytest.mark.parametrize('change', ['selection_seed', 'assets_config'])
def test_changed_workload_rejected_before_native_work_or_benchmark_publication(benchmark_progress, completed, change):
    fixture = benchmark_progress
    progress = deepcopy(fixture.progress)
    if not completed:
        progress['status'] = 'running'
        progress['models']['qwen']['status'] = 'running'
        progress['models']['qwen']['configs']['bfloat16/compiled'].update(
            status='running', completed_repeats=1,
            samples=[{'state_index': 0, 'repeat': 0, 'elapsed_ns': 1234, 'status': 'native_finite'}])
    save_json(fixture.output, progress)
    previous_bytes = fixture.output.read_bytes()
    previous_stat = fixture.output.stat()
    changed = deepcopy(fixture.workload)
    if change == 'selection_seed':
        changed['workload']['selection_seed'] = 1702
    else:
        alternative_assets = fixture.assets_path.with_name('alternative-assets.yaml')
        alternative_assets.write_bytes(fixture.assets_path.read_bytes())
        changed['workload']['assets_config'] = str(alternative_assets)
    fixture.workload_path.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match='immutable benchmark configuration/source changed'):
        benchmark.bench_native(fixture.pilot)
    assert fixture.output.read_bytes() == previous_bytes
    assert fixture.output.stat().st_ino == previous_stat.st_ino
    assert fixture.output.stat().st_mtime_ns == previous_stat.st_mtime_ns
    assert not fixture.decisions.exists()


def test_new_consumer_can_use_verified_historical_development_collection(benchmark_progress):
    fixture=benchmark_progress
    fixture.output.unlink()
    collection_path=Path(fixture.workload['workload']['state_root'])/'collection.json'
    collection=json.loads(collection_path.read_text())
    collection['identity']['source_binding']={'historical_producer':'retained'}
    save_json(collection_path,collection)
    with pytest.raises(NativeWorkForbidden):benchmark.bench_native(fixture.pilot)
    assert json.loads(collection_path.read_text())['identity']['source_binding']=={'historical_producer':'retained'}


def test_new_native_decisions_preserve_historical_producer(benchmark_progress):
    fixture=benchmark_progress
    historical=Path('assets/manifests/native_decisions.json');save_json(historical,{'producer':'historical'})
    before=historical.read_bytes()
    result=benchmark.bench_native(fixture.pilot)
    assert historical.read_bytes()==before
    assert (fixture.output.parent/'native-decisions.json').exists()
