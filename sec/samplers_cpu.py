"""Certified CPU controls with per-draw original-row caches.

Correctness is conditional on valid envelopes and convergent, honest oracle
bounds. Continuous boundary equalities remain unresolved; no tie-breaking or
precision/attempt ceiling substitutes for proof. Practical Philox replay is
separate from the ideal independent-random-bits probability theorem.
"""
from fractions import Fraction as F
import struct
from time import perf_counter
from typing import Callable
from sec.exact_codec import encode_fraction, decode_fraction
from sec.contracts import (Array, HeadAsset, HeadOracle, Interval, JsonMap,
                           LogMassOracle, SampleResult, TapeCursor)
from sec.intervals_cpu import exact_fraction, exact_vector, intersect, NumericalIntegrityError
from sec.random_tape import gumbel_interval, resume_gumbel_interval, gumbel_step, AddressExhausted
from sec.log_domain import point, add, sub, scale
from sec.mass_tapes import dump_cursor, load_cursor
from sec.failures import describe_failure
from sec.progress import completed_work, preserve_completed_work
from sec.recovery_control import safe_point, InterruptedSample


def _temperature(bits):
    if type(bits) is not int or not 0 < bits < 0x7f800000:
        raise ValueError("positive finite FP32 temperature required")
    return exact_fraction(struct.unpack("!f", struct.pack("!I", bits))[0])


def _gumbel(method, oracle, h, asset, tapes, bits, resume=None):
    started = perf_counter()
    prior_elapsed = 0 if resume is None else resume.get("elapsed_seconds", 0)
    tau = _temperature(bits)
    ids = tuple(sorted(asset.support_row_ids))
    if set(tapes) != set(ids):
        raise ValueError("one Gumbel tape per supported original row required")
    first = tapes[ids[0]].key
    for i, cursor in tapes.items():
        if (cursor.key.row_id != i or cursor.key.purpose != "gumbel" or
            cursor.key.sample_id != first.sample_id or cursor.key.seed != first.seed or cursor.key.mapping_version != first.mapping_version):
            raise ValueError("mismatched Gumbel tape identity")
    cache = {} if resume is None else {int(i): decode_fraction(x) for i,x in resume["exact_rows"].items()}
    packed = {} if resume is None else {int(i): decode_fraction(x) for i,x in resume.get("packed_rows",{}).items()}
    query_order = list(cache)
    live = set(ids if resume is None else resume["live_rows"])
    p = 128 if resume is None else resume["precision_bits"]
    bounds, noise = {}, {}
    phase = 'bounds' if resume is None else resume.get('phase', 'noise')
    noise_done = set() if resume is None else set(resume.get('noise_done', []))
    pending_query = [] if resume is None else resume.get('pending_query', [])
    pending_noise = {} if resume is None else dict(resume.get('pending_noise', {}))
    if resume is not None:
        if resume["binding"] != [asset.weight_sha256, asset.certificate_id, list(map(str,exact_vector(h))), list(ids)]:
            raise ValueError("resume target/asset differs from unfinished draw")
        bounds = {int(i): Interval(decode_fraction(v[0]),decode_fraction(v[1])) for i,v in resume["bounds"].items()}
        noise = {int(i): Interval(decode_fraction(v[0]),decode_fraction(v[1])) for i,v in resume["noise"].items()}
    def finish(token, status="certified", reason=None):
        elapsed = prior_elapsed + perf_counter() - started
        telemetry = {"elapsed_seconds": elapsed, "method": method, "original_row_reads": len(cache), "distinct_original_rows": sorted(cache),
                     "packed_refinement_rows": sorted(packed), "query_order": query_order, "precision_bits": p, "live_rows": sorted(live), "phase": phase,
                     "tapes": {str(i): dump_cursor(c) for i,c in tapes.items()}}
        state = None
        if reason:
            telemetry.update(failure_reason=type(reason).__name__, failure_message=str(reason), failure=describe_failure(reason))
            state = {"elapsed_seconds": elapsed, "method": method, "tapes": {str(i): dump_cursor(c) for i,c in tapes.items()},
                     "exact_rows": {str(i): encode_fraction(x) for i,x in cache.items()},
                     "packed_rows": {str(i): encode_fraction(x) for i,x in packed.items()}, "temperature_f32_bits": bits,
                     "live_rows": sorted(live), "precision_bits": p,
                     "phase": phase, "noise_done": sorted(noise_done), "pending_query": pending_query,
                     "pending_noise": pending_noise, "arithmetic_retry_policy": "evaluate saved returned prefix; no repeated reads; active arithmetic replay charged",
                     "bounds": {str(i): [encode_fraction(v.lo),encode_fraction(v.hi)] for i,v in bounds.items()},
                     "noise": {str(i): [encode_fraction(v.lo),encode_fraction(v.hi)] for i,v in noise.items()},
                     "binding": [asset.weight_sha256,asset.certificate_id,list(map(str,exact_vector(h))),list(ids)]}
        if resume is not None and 'native_handoff' in resume:
            telemetry['native_handoff'] = resume['native_handoff']
            if state is not None: state['native_handoff'] = resume['native_handoff']
        return SampleResult(token, status, "certified_real_head", asset.certificate_id, telemetry, state)
    def query(rows):
        rows = tuple(i for i in rows if i not in cache and i not in packed)
        if not rows:
            return
        def save_completed(values, destination=cache):
            if not set(values).issubset(rows):
                raise NumericalIntegrityError("original oracle returned unrequested rows")
            for i in rows:
                if i not in values:
                    continue
                x = exact_fraction(values[i])
                if i in bounds and not bounds[i].lo <= x <= bounds[i].hi:
                    raise NumericalIntegrityError("original value violates sketch certificate")
                destination[i] = x
                if destination is cache:query_order.append(i)
        if method != "dense_gumbel" and hasattr(oracle,"packed_exact_rows"):
            try:
                values=oracle.packed_exact_rows(h,rows,asset)
            except (AddressExhausted,MemoryError,InterruptedSample) as error:
                save_completed(completed_work(error).exact_rows,packed)
                raise
            save_completed(values,packed)
            rows=tuple(i for i in rows if i not in packed)
            if not rows:return
        try:
            values = oracle.exact_dyadic_rows(h, rows, asset)
        except (AddressExhausted, MemoryError, InterruptedSample) as error:
            save_completed(completed_work(error).exact_rows)
            raise
        if set(values) != set(rows):
            raise NumericalIntegrityError("original oracle omitted requested rows")
        save_completed(values)
    try:
        if len(ids) == 1:
            return finish(ids[0])
        if resume is not None and bounds:
            pass
        elif method == "dense_gumbel":
            query(ids)
            bounds = {i: point(cache[i]) for i in ids}
        else:
            box = oracle.sketch_intervals(h, asset)
            if not box.valid or set(box.row_ids) != set(ids):
                raise NumericalIntegrityError("invalid/incomplete sketch certificate")
            bounds = {i: Interval(exact_fraction(lo), exact_fraction(hi)) for i,lo,hi in zip(box.row_ids, box.lower, box.upper)}
            for i,x in cache.items():
                intersect(bounds[i], point(x))
        if phase == 'bounds':
            phase = 'noise'
        while True:
            safe_point()
            if phase == 'noise':
                for i in sorted(live - noise_done):
                    try:
                        if str(i) in pending_noise:
                            value, cursor = resume_gumbel_interval(tapes[i], p, pending_noise[str(i)])
                        else:
                            pending_noise[str(i)] = gumbel_step(tapes[i], p)
                            value, cursor = gumbel_interval(tapes[i], p)
                    except (AddressExhausted, MemoryError, InterruptedSample) as exc:
                        preserve_completed_work(exc, cursor=tapes[i])
                        work = completed_work(exc)
                        if tapes[i].key in work.gumbel_pending:
                            pending_noise[str(i)] = work.gumbel_pending[tapes[i].key]
                        progressed = work.cursors.get(tapes[i].key)
                        if progressed is not None:
                            tapes[i] = progressed
                        raise
                    tapes[i] = cursor
                    pending_noise[str(i)].update(phase='bounds', target_bits=cursor.consumed_bits)
                    noise[i] = intersect(noise[i], value) if i in noise else value
                    noise_done.add(i)
                    pending_noise.pop(str(i), None)
                    safe_point()
                phase = 'preselect'
            def scores():
                return {i: add(point(cache[i]) if i in cache else point(packed[i]) if i in packed else bounds[i], scale(noise[i], tau)) for i in live}
            if phase == 'preselect':
                scores_now = scores()
                maximum_lower = max(v.lo for v in scores_now.values())
                live = {i for i in live if scores_now[i].hi >= maximum_lower}
                if len(live) == 1:
                    return finish(next(iter(live)))
                pending_query = [i for i in live if i not in cache and i not in packed and bounds[i].lo != bounds[i].hi]
                if method == "adaptive_gumbel":
                    pending_query = sorted(pending_query, key=lambda i: (-scores_now[i].hi, i))[:1]
                else:
                    pending_query.sort()
                phase = 'query'
                safe_point()
            if phase == 'query':
                query(pending_query)
                phase = 'postselect'
                safe_point()
            scores_now = scores()
            maximum_lower = max(v.lo for v in scores_now.values())
            live = {i for i in live if scores_now[i].hi >= maximum_lower}
            if len(live) == 1:
                return finish(next(iter(live)))
            if not pending_query:
                p *= 2
            noise_done.clear()
            phase = 'noise'
    except (AddressExhausted, MemoryError, InterruptedSample) as exc:
        return finish(None, "unresolved", exc)


def dense_gumbel(oracle: HeadOracle, h: Array, asset: HeadAsset,
                   tapes: dict[int, TapeCursor], temperature_f32_bits: int) -> SampleResult:
    return _gumbel("dense_gumbel", oracle, h, asset, tapes, temperature_f32_bits)


def shortlist_gumbel(oracle: HeadOracle, h: Array, asset: HeadAsset,
                   tapes: dict[int, TapeCursor], temperature_f32_bits: int) -> SampleResult:
    return _gumbel("shortlist_gumbel", oracle, h, asset, tapes, temperature_f32_bits)


def adaptive_gumbel(oracle: HeadOracle, h: Array, asset: HeadAsset,
                   tapes: dict[int, TapeCursor], temperature_f32_bits: int) -> SampleResult:
    return _gumbel("adaptive_gumbel", oracle, h, asset, tapes, temperature_f32_bits)


def resume_gumbel(result, oracle, h, asset):
    """Continue an interrupted draw with its exact original-row cache."""
    state = result.resume_state
    if result.status != "unresolved" or not state:
        raise ValueError("an unfinished Gumbel result is required")
    tapes = {int(i): load_cursor(c) for i,c in state["tapes"].items()}
    return _gumbel(state["method"], oracle, h, asset, tapes, state["temperature_f32_bits"], state)


def residual_race_rational(lower: tuple[F, ...], upper: tuple[F, ...],
                           query: Callable[[int], F], tapes: JsonMap) -> SampleResult:
    from sec.mass_controls import run_rational
    return run_rational("residual_race", lower, upper, query, tapes)


def squeeze_rational(lower: tuple[F, ...], upper: tuple[F, ...],
                           query: Callable[[int], F], tapes: JsonMap) -> SampleResult:
    from sec.mass_controls import run_rational
    return run_rational("squeeze", lower, upper, query, tapes)


def residual_race(log_lower: tuple[Interval, ...], log_upper: tuple[Interval, ...],
                  oracle: LogMassOracle, tapes: JsonMap) -> SampleResult:
    from sec.mass_controls import run_real
    return run_real("residual_race", log_lower, log_upper, oracle, tapes)


def squeeze(log_lower: tuple[Interval, ...], log_upper: tuple[Interval, ...],
                  oracle: LogMassOracle, tapes: JsonMap) -> SampleResult:
    from sec.mass_controls import run_real
    return run_real("squeeze", log_lower, log_upper, oracle, tapes)
