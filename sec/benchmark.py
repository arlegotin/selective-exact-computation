"""Complete serial sampling boundary and shared durable balanced transactions."""
from dataclasses import asdict
from pathlib import Path
from time import monotonic_ns
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.resume import (begin_block, begin_block_attempt, commit_block, committed_block,
    record_observation, statistical_input, hidden_reference, method_binding,
    initial_sample_result, save_sample_checkpoint, resume_sample, validate_resume,
    verify_used_inputs, record_failure, phase_input_binding, INPUT_REFERENCE_POLICY)
from sec.failures import result_failure, secondary_write
from sec.recovery_control import cooperative_interrupts, stop_requested


def _materialize(h):
    if type(h).__module__.split('.')[0] == 'mlx':
        import mlx.core as mx
        mx.eval(h)
        mx.synchronize()


def measure_sample(method, h, sample_id, rng_seed, temperature_f32_bits, context):
    """Time from ready source h to host scalar status and every owned queue.

    Per-h device conversion belongs to the method. synchronize() must complete
    ALL of that method's owned streams. No clock/sync hooks exist in run config;
    tests patch this module's clock and supply a fake PreparedMethod.
    """
    _materialize(h)
    start = monotonic_ns()
    try:
        result = method.sample(h, sample_id, rng_seed, temperature_f32_bits)
        token = result.token_id
        token = None if token is None else int(token)
        status = str(result.status)
        method.synchronize()
    except BaseException as error:
        try:
            method.synchronize()
        except BaseException as secondary:
            error.add_note(f'Owned stream completion failed: {secondary!r}')
        error.sample_elapsed_ns = monotonic_ns() - start
        raise
    elapsed = monotonic_ns() - start
    # JSON serialization, diagnostics and filesystem work are outside the clock.
    saved = {'token_id': token, 'status': status, 'guarantee': result.guarantee,
             'certificate_id': result.certificate_id, 'telemetry': result.telemetry,
             'resume_state': result.resume_state}
    observation = {**context, 'schema_version': 2, 'record_kind': getattr(method, 'record_kind', 'complete_serial_sample'), 'method_id': method.method_id, 'sample_id': sample_id,
            'rng_seed': rng_seed, 'temperature_f32_bits': temperature_f32_bits,
            'started_monotonic_ns': start, 'ended_monotonic_ns': start+elapsed,
            'elapsed_ns': elapsed, 'active_seconds': elapsed / 1e9,
            'complete_boundary': True, 'synchronized': True, 'status': status,
            'token_id': token, 'guarantee': result.guarantee, 'result': saved,
            'clock': 'monotonic_ns', 'timing_scope': getattr(method, 'timing_scope', 'complete serial sample; host source h to scalar token/status and all owned streams'),
            'stage_ns': None, 'stage_ns_reason': 'profiles collected separately'}
    from sec.config import _null_paths
    observation['missing_fields'] = {name: 'not_applicable' for name in _null_paths(observation)}
    observation['raw_record_sha256'] = canonical_sha256(observation)
    return observation


def block_eligibility(outcome, declared_external_failures):
    permitted = {'external_power_loss', 'external_process_termination', 'operator_interrupt'}
    if set(declared_external_failures) - permitted:
        raise ValueError('only declared genuine external failures may exclude a block')
    cause = outcome.get('failure_cause')
    return {'eligible': cause not in declared_external_failures,
            'exclusion_reason': cause if cause in declared_external_failures else None,
            'thermal_policy': 'thermal drift remains an outcome'}


def run_balanced_blocks(methods, states, schedule, out):
    """Immutable schedule, portable checkpoints, linked continuations, commit last.

    Every replay repeats a whole block with its original logical tape keys.
    Unfinished history remains in statistical_input; no completed-only mean is
    manufactured. Existing commits reconcile without executing another sample.
    """
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    bindings = [method_binding(method) for method in methods]
    hidden = {key: hidden_reference(value['h'], out, value['provenance']) for key,value in states.items()}
    manifest = {**schedule, 'method_bindings': bindings, 'hidden_states': hidden}
    manifest_path = out/'resume.json'
    if manifest_path.exists():
        original_manifest = read_verified_json(manifest_path)
        if 'input_inventory_storage' in original_manifest:
            manifest['input_inventory_storage'] = original_manifest['input_inventory_storage']
        validate_resume(original_manifest, manifest)
    else:
        manifest['input_inventory_storage'] = INPUT_REFERENCE_POLICY
        publish_json(manifest_path, manifest)
    verify_used_inputs(manifest)
    phase_inputs = phase_input_binding(manifest, manifest_path)
    progress_path = out/'progress.json'
    progress = read_verified_json(progress_path) if progress_path.exists() else {'pending': None, 'continuations': []}
    bits = schedule['temperature_f32_bits']
    def checkpoint_manifest(member):
        return {'identity': {'sample_id': member['sample_id'], 'rng_seed': member['rng_seed'], 'temperature_f32_bits': bits},
                'method_binding': bindings[member['method_index']], 'hidden_state': hidden[member['state_id']],
                'restart_command': schedule['restart_command'], 'used_inputs': phase_inputs}
    # A resumed diagnostic continuation still owes its original whole-block
    # replay. A request must not stop on an earlier reconciled commit instead.
    replay_pending = progress['pending'] is not None
    with cooperative_interrupts():
        if progress['pending'] is not None:
            pending = progress['pending']; member = pending['member']; method = methods[member['method_index']]
            start = monotonic_ns()
            try:
                result = resume_sample(out/pending['checkpoint'], method)
                method.synchronize()
            except BaseException as error:
                try:
                    method.synchronize()
                except BaseException as secondary:
                    error.add_note(f'Owned stream completion failed: {secondary!r}')
                record_failure(error, {**member, 'prior_attempt': pending['attempt_id'],
                    'unknown_suffix': True, 'invocation_elapsed_ns': monotonic_ns()-start,
                    'scope': 'diagnostic continuation; pending checkpoint retained'}, out)
                raise
            continued = {**member, 'result': asdict(result), 'status': result.status,
                'invocation_ns': monotonic_ns()-start, 'prior_attempt': pending['attempt_id'],
                'unknown_suffix': pending['unknown_suffix'], 'scope': 'diagnostic continuation; never a complete latency substitute'}
            cause = result_failure(result) if result.status not in ('certified','native_finite') else None
            if cause is not None:
                record_failure(cause, continued, out)
                if not secondary_write(cause, lambda: publish_json(out/f'continuation-{canonical_sha256(continued)}.json', continued)):
                    raise cause
            else:
                publish_json(out/f'continuation-{canonical_sha256(continued)}.json', continued)
            from sec.evidence_refs import compact_row
            progress['continuations'].append(compact_row(continued, out/f'continuation-{canonical_sha256(continued)}.json'))
            if result.status == 'unresolved':
                def publish_continuation_checkpoint():
                    saved = save_sample_checkpoint(result, checkpoint_manifest(member), out)
                    progress['pending']['checkpoint'] = saved.name
                    publish_json(progress_path, progress)
                if not secondary_write(cause, publish_continuation_checkpoint):
                    raise cause
                return {'status': 'interrupted', 'statistical_input': statistical_input(out, compact=True)}
            if result.status not in ('certified','native_finite'):
                raise cause
            progress['pending'] = None; publish_json(progress_path, progress)
        from sec.verified_block import _VerifiedBlock
        manifest_hash=canonical_sha256(manifest)
        for number, members in enumerate(schedule['blocks']):
            block_manifest = {'schedule': members, 'timing_policy': 'complete-serial-monotonic-ns-v1',
                'run_manifest_sha256': manifest_hash, 'used_inputs': phase_inputs}
            context = None
            try:
                context = _VerifiedBlock.create(methods,states,block_manifest,bindings,hidden,schedule['restart_command'],bits,out)
                block = context.begin() if context else begin_block(block_manifest,out)
                if committed_block(block, out) is not None:
                    if stop_requested() and not replay_pending:
                        return {'status': 'interrupted', 'statistical_input': statistical_input(out, compact=True)}
                    continue
                attempt, order = context.begin_attempt() if context else begin_block_attempt(block, out)
                rows = []
                for index, member in enumerate(order):
                    method = methods[member['method_index']]
                    binding = checkpoint_manifest(member)
                    initial = initial_sample_result(method,binding['identity'])
                    checkpoint = context.checkpoint(index,member,initial) if context else save_sample_checkpoint(initial,binding,out)
                    progress['pending'] = {'member': member, 'checkpoint': checkpoint.name, 'attempt_id': attempt, 'unknown_suffix': True}
                    publish_json(progress_path, progress)
                    try:
                        if hasattr(method, 'condition_input'):
                            method.condition_input()
                        h = context.hidden(member['state_id']) if context else states[member['state_id']]['h']
                        row = measure_sample(method, h, member['sample_id'],
                            member['rng_seed'], bits, {**member, 'block_id': block, 'block_number': number, 'attempt_id': attempt})
                        if context: context.record(index,row)
                        else: record_observation(block,attempt,index,row,out)
                        if row['status'] not in ('certified','native_finite'):
                            from sec.contracts import SampleResult
                            result = SampleResult(**row['result']); cause = result_failure(result)
                            record_failure(cause, row, out)
                            try:
                                saved = save_sample_checkpoint(result, binding, out)
                                progress['pending'].update(checkpoint=saved.name, unknown_suffix=False)
                                publish_json(progress_path, progress)
                            except BaseException as secondary:
                                cause.add_note(f'Secondary checkpoint publication failed: {secondary!r}')
                                raise cause from None
                            return {'status': 'interrupted', 'statistical_input': statistical_input(out, compact=True)}
                        rows.append(row)
                        progress['pending'] = None; publish_json(progress_path, progress)
                    except BaseException as error:
                        record_failure(error, {**member, 'attempt_id': attempt, 'unknown_suffix': True,
                            'invocation_elapsed_ns': getattr(error,'sample_elapsed_ns',None)}, out)
                        raise
                if context: context.commit(rows)
                else: commit_block(block,tuple(rows),out)
                replay_pending = False
                if stop_requested():
                    return {'status': 'interrupted', 'statistical_input': statistical_input(out, compact=True)}
            except BaseException as error:
                record_failure(error, {'scope':'balanced block admission/publication; raw work retained',
                    'block_number':number,'unknown_suffix':True},out)
                raise
            finally:
                if context: context.close()
    result = {'status': 'complete', 'statistical_input': statistical_input(out, compact=True), 'continuations': progress['continuations'],
              'resume_manifest': str(manifest_path), 'run_manifest_sha256': canonical_sha256(manifest)}
    publish_json(out/'result.json', result)
    return result
