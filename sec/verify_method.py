"""Source-bound development verification of complete selective execution."""
from dataclasses import asdict
import cProfile
import gc
import json
from pathlib import Path
import pstats
import resource
import statistics
import subprocess
import sys
from time import perf_counter
import numpy as np
from sec.artifacts import canonical_sha256
from sec.assets import save_json, file_sha256
from sec.baseline_tuning import measure_draw
from sec.contracts import JsonMap


def verify_method(method_id: str, config: JsonMap, split: str, *, resume_manifest=None) -> JsonMap:
    if method_id not in ('selective_gumbel', 'dispatched_selective_gumbel'):
        raise ValueError('unknown selective method')
    if split != 'development':
        raise ValueError('Task 9 verification is development-only; protected outcomes sealed')
    settings = config['sec']['verification']
    if settings['partition'] != 'development_only' or settings['dispatch_enabled']:
        raise ValueError('development-only execution with dispatch disabled required')
    from sec.collect_states import clean_source_commit
    from sec.qualify_baselines import admission_or_qualify
    from sec.operation_recovery import operation_binding,check_operation_binding,operation_invocation
    invocation_source=clean_source_commit()
    out = Path(settings['out'])
    out.mkdir(parents=True, exist_ok=True)
    binding=operation_binding(resume_manifest,'verify-method',config,out,method=method_id,split=split)
    source=binding['producer_source_commit'] if binding else invocation_source
    identity = {'source_commit': source, 'config_sha256': canonical_sha256(config), 'method_id': method_id}
    path = out / 'development.json'
    if path.exists():
        report = json.loads(path.read_text())
        check_operation_binding(report.get('recovery_binding'),binding)
        if binding is None and report['identity']['source_commit']!=invocation_source:raise ValueError('legacy partial journal lacks original used-byte evidence across HEAD; new lineage required')
        if binding is not None and report.get('runtime_manifest_sha256'):
            if file_sha256(out/'runtime-qualification.json')!=report['runtime_manifest_sha256']:raise ValueError('original admission bytes changed')
            admission_or_qualify(out)
        if report['identity'] != identity:
            raise ValueError('development checkpoint source/config changed; choose a new output path')
        if report['status'] == 'complete':
            return report
    else:
        report = {'status': 'running', 'identity': identity, 'models': {}, 'protected_outcomes': 'sealed',
                  'policy': {'primary_format_selected': False, 'format': 'Q6G64 initial development only',
                             'dispatch_enabled': False, 'support': 'all original token IDs',
                             'temperature_f32_bits': 0x3f800000, 'batch_size': 1,
                             'timing_boundary': 'host h through domain/norm/transfer/RNG/scan/refine/fallback and all synchronization to host scalar status',
                             'native_boundary': 'already device-resident BF16 h; projection, native categorical, scalar and stream completion',
                             'recovery': 'existing per-method JSON checkpoints; Task 10 durable disk/block recovery not claimed'}}
    report.setdefault('recovery_binding',binding)
    report.setdefault('invocations',[]).append(operation_invocation(invocation_source,source,binding))
    save_json(path, report)
    # These execute all forced/adversarial paths and K=0/1/V memory cases on
    # actual Metal, including source-domain and JSON continuation evidence.
    checks = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_selective_gumbel.py',
                             'tests/test_fallbacks.py', '-q'], capture_output=True, text=True)
    (out / 'coupling-tests.log').write_text(checks.stdout + checks.stderr)
    if checks.returncode:
        raise RuntimeError('selective verification tests failed; see coupling-tests.log')
    report['coupling_tests'] = checks.stdout.strip()
    admission = admission_or_qualify(out)
    report['runtime_qualification_id'] = admission['qualification_id']
    report['build_id'] = admission['build_id']
    report['runtime_manifest_sha256'] = file_sha256(out / 'runtime-qualification.json')
    cfg = {'qualification_manifest': str(out / 'runtime-qualification.json'),
           'qualification_id': admission['qualification_id'], 'rows_per_group': settings['rows_per_group'],
           'table_manifest': settings['table_manifest']}
    collection_path = Path(settings['state_manifest'])
    collection = json.loads(collection_path.read_text())
    documents = sorted(collection['identity']['selected_document_ids'],
                       key=lambda d: canonical_sha256([settings['seed'], d]))[:settings['documents']]
    design = {'documents': documents, 'collection_sha256': file_sha256(collection_path)}
    report['design'] = design
    save_json(path, report)
    for model in ('smol', 'qwen'):
        if report['models'].get(model, {}).get('status') == 'complete':
            continue
        _verify_model(model, settings, cfg, design, report, path, out)
    if binding is None:
        if clean_source_commit()!=invocation_source:raise ValueError('legacy source HEAD changed during development execution')
    else:
        clean_source_commit()
        if operation_binding(resume_manifest,'verify-method',config,out,method=method_id,split=split)!=binding:raise ValueError('used bytes changed during development execution')
        admission_or_qualify(out)
    report['status'] = 'complete'
    report['construction_matched_token_failures'] = 0
    report['enclosure_failures'] = 0
    save_json(path, report)
    return report


def _verify_model(model, settings, cfg, design, report, path, out):
    from sec.certificates import load_sketch, asset_bytes
    from sec.diagnose_bounds import development_states
    from sec.methods import prepare_method
    from sec.oracles import CpuHeadOracle
    from sec.model_adapter import ModelAdapter
    import mlx.core as mx
    started = perf_counter()
    asset = load_sketch(Path(settings['sketch_root']) / f'{model}-q6-g64' / 'manifest.json')
    target = {'model_revision': asset.model_revision, 'weight_sha256': asset.weight_sha256,
              'vocabulary_sha256': asset.vocabulary_sha256, 'd': asset.d}
    states, provenance = development_states(Path(settings['state_manifest']), target, design)
    oracle = CpuHeadOracle(asset, prepare_sketch=True)
    prepare_seconds = perf_counter() - started
    record = report['models'].setdefault(model, {'status': 'running', 'samples': {}, 'forced_paths': {},
        'certificate_id': asset.certificate_id, 'asset_manifest_sha256': file_sha256(asset.manifest_path),
        'asset_bytes': asset_bytes(asset), 'state_provenance': provenance, 'static_asset_prepare_seconds': prepare_seconds})
    # Retain the native original tied head while the strict runtime owns its
    # explicitly charged BF16 replica. D1/D2 share that same owned snapshot.
    started = perf_counter()
    adapter = ModelAdapter.load(Path(settings['asset_manifest_root']) / f'{model}.json')
    if adapter.source_identity != provenance['source_identity']:
        raise ValueError('native body differs from immutable state producer')
    oracle.adapter = adapter
    record['native_load_seconds'] = perf_counter() - started
    started = perf_counter()
    selective = prepare_method('selective_gumbel', asset, cfg, oracle)
    methods = {'selective_gumbel': selective}
    for name in ('dispatched_selective_gumbel', 'dense_certified', 'dense_fused'):
        methods[name] = prepare_method(name, asset, cfg, oracle)
        if methods[name].runtime is not selective.runtime:
            raise ValueError('matched methods must share the same owned target')
    runtime = selective.runtime
    record.update(method_prepare_seconds=perf_counter() - started, runtime_memory=runtime.memory,
                  method_binding_id=runtime.method_binding_id, asset_binding=runtime.asset_binding,
                  native_original_head_bytes=asset.V * asset.d * 2,
                  cpu_packed_snapshot_bytes=sum(x.nbytes for x in (asset.packed_codes, asset.scales, asset.affine_biases, asset.residual_norm_up)))
    try:
        for name, method in methods.items():
            samples = record['samples'].setdefault(name, [])
            warm = perf_counter()
            for i, hidden in enumerate(states):
                result = method.sample(hidden, i, settings['seed'], 0x3f800000)
                if result.status != 'certified':
                    save_json(out / f'{model}-{name}-warmup-failure.json', asdict(result))
                    raise RuntimeError('incomplete warmup saved')
            record.setdefault('warmup_seconds', {})[name] = perf_counter() - warm
            for index in range(len(samples), len(states) * settings['repeats']):
                state_index = index % len(states)
                pending = record.get('pending')
                if pending is not None and pending['method'] != name:
                    raise ValueError('unfinished method identity mismatch')
                item = measure_draw(method, states[state_index], index, settings['seed'], pending)
                if item['result']['status'] != 'certified':
                    record['pending'] = {**item, 'method': name, 'state_index': state_index}
                    save_json(path, report)
                    raise RuntimeError('unfinished draw retained with actual method checkpoint')
                record.pop('pending', None)
                samples.append({**item, 'state_index': state_index})
                save_json(path, report)
            record.setdefault('mean_seconds', {})[name] = statistics.mean(x['seconds'] for x in samples)
            print(json.dumps({'model': model, 'method': name, 'mean_seconds': record['mean_seconds'][name]}), flush=True)
        reference = record['samples']['dense_certified']
        for name, samples in record['samples'].items():
            if [x['result']['token_id'] for x in samples] != [x['result']['token_id'] for x in reference]:
                raise AssertionError(f'{model} {name} same-tape coupling failure')
        # Exact evaluation-only queries occur after the measured methods.
        record['exact_enclosure_checks'] = 0
        from fractions import Fraction as F
        for index, hidden in enumerate(states):
            scan = runtime.packed_scan(hidden, index, settings['seed'], 0x3f800000, debug=True)
            ids = tuple(sorted({0, asset.V - 1, reference[index]['result']['token_id']}))
            exact = runtime.cpu_oracle.exact_dyadic_rows(hidden, ids, runtime.asset)
            for row in ids:
                if not F(float(scan['logits'][row, 0])) <= exact[row] <= F(float(scan['logits'][row, 1])):
                    raise AssertionError('development original logit enclosure failed')
                record['exact_enclosure_checks'] += 1
        slow = max(record['samples']['selective_gumbel'], key=lambda item: item['seconds'])
        profile = cProfile.Profile()
        start = perf_counter()
        result = profile.runcall(selective.sample, states[slow['state_index']], slow['sample_id'], settings['seed'], 0x3f800000)
        selective.synchronize()
        if result.status != 'certified' or result.token_id != slow['result']['token_id']:
            raise AssertionError('profiled replay changed the strict draw')
        record['profile'] = {'sample_id': slow['sample_id'], 'state_index': slow['state_index'],
                             'seconds_including_profile_overhead': perf_counter() - start, 'telemetry': result.telemetry}
        profile.dump_stats(str(out / f'{model}-slow.prof'))
        with (out / f'{model}-slow-profile.txt').open('w') as stream:
            pstats.Stats(profile, stream=stream).sort_stats('cumulative').print_stats(25)
        native = prepare_method('native_dense', asset, {'compiled': True, 'logits_dtype': 'bfloat16'}, oracle)
        native_h = mx.array(states).astype(mx.bfloat16)
        mx.eval(native_h)
        native.sample(native_h[:1], 0, settings['seed'], 0x3f800000)
        native_samples = []
        for index in range(len(states) * settings['repeats']):
            start = perf_counter()
            item = native.sample(native_h[index % len(states):index % len(states) + 1], index, settings['seed'], 0x3f800000)
            native.synchronize()
            native_samples.append({'seconds': perf_counter() - start, 'status': item.status})
        record['native_samples'] = native_samples
        record['mean_seconds']['native_dense'] = statistics.mean(x['seconds'] for x in native_samples)
    finally:
        runtime.close()
    # Actual-model CPU/domain/dense transitions all reuse sample zero's fixed
    # draw; adversarial extra-precision/subnormal/overflow are also run above
    # by the mandatory device fixture suite, with full exact dense controls.
    for name, options, hidden in (
        ('cpu', {'force_path': 'cpu'}, states[0]),
        ('dense', {'force_path': 'dense'}, states[0]),
        ('masked_dense', {'forced_dense_threshold': 0}, states[0]),
        ('source_domain', {}, states[0].astype(np.float64)),
    ):
        if name in record['forced_paths']:
            continue
        begin = perf_counter()
        method = prepare_method('dispatched_selective_gumbel', asset, {**cfg, 'test_mode': True, **options}, oracle)
        setup = perf_counter() - begin
        try:
            item = measure_draw(method, hidden, 0, settings['seed'], record.get('pending_forced'))
            if item['result']['status'] != 'certified':
                record['pending_forced'] = {**item, 'path': name}
                save_json(path, report)
                raise RuntimeError('unfinished forced transition retained')
            if item['result']['token_id'] != reference[0]['result']['token_id']:
                raise AssertionError('forced actual-model transition changed draw')
            record.pop('pending_forced', None)
            record['forced_paths'][name] = {**item, 'method_prepare_seconds': setup}
            save_json(path, report)
            print(json.dumps({'model': model, 'forced_path': name, 'seconds': item['seconds']}), flush=True)
        finally:
            method.runtime.close()
    record['resources'] = {'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'mlx_active_bytes': mx.get_active_memory(), 'mlx_peak_bytes': mx.get_peak_memory(),
        'hardware_counters': None, 'hardware_counters_reason': 'no MTLCounterSampleBuffer instrumentation',
        'allocation_scope': 'owned Metal buffers and reported CPU snapshots; driver heaps and mapping resident pages unavailable'}
    record['status'] = 'complete'
    save_json(path, report)
    del methods, selective, runtime, oracle, asset, adapter, states, native, native_h, method
    gc.collect()
    mx.clear_cache()
