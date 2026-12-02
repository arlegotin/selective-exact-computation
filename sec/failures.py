"""Portable initiating failure causes and best-effort secondary diagnostics."""
import copy
import traceback


class UnresolvedSampleFailure(Exception):
    """An already-returned sample failure, not a new control interruption."""
    def __init__(self, failure):
        self.failure = copy.deepcopy(failure)
        super().__init__(f"{failure['error_type']}: {failure['message']}")


def describe_failure(error, _seen=None):
    if isinstance(error, UnresolvedSampleFailure):
        result = copy.deepcopy(error.failure)
        result['publication_notes'] = list(dict.fromkeys([*result.get('publication_notes', ()),
                                                       *getattr(error, '__notes__', ())]))
        return result
    from sec.random_tape import AddressExhausted
    from sec.recovery_control import InterruptedSample
    if isinstance(error, InterruptedSample): reason = 'controlled_interrupt'
    elif isinstance(error, KeyboardInterrupt): reason = 'external_interrupt'
    elif isinstance(error, AddressExhausted): reason = 'counter_failure'
    elif isinstance(error, MemoryError): reason = 'allocator_failure'
    elif isinstance(error, OSError): reason = 'disk_failure'
    elif isinstance(error, ArithmeticError): reason = 'numerical_failure'
    elif isinstance(error, (ValueError, TypeError)): reason = 'asset_or_input_failure'
    else: reason = 'execution_failure'
    seen = set() if _seen is None else _seen
    seen.add(id(error))
    cause = error.__cause__
    context = None if error.__suppress_context__ else error.__context__
    result = {'reason': reason, 'error_type': type(error).__name__, 'error_module': type(error).__module__,
              'message': str(error), 'traceback': ''.join(traceback.format_exception(error)),
              'publication_notes': list(getattr(error, '__notes__', ()))}
    for name, nested in (('cause', cause), ('context', context)):
        if nested is not None and id(nested) not in seen:
            result[name] = describe_failure(nested, seen)
    return result


def result_failure(result):
    telemetry = result.telemetry
    while 'failure' not in telemetry and isinstance(telemetry.get('refinement'), dict):
        telemetry = telemetry['refinement']
    if 'failure' in telemetry:
        return UnresolvedSampleFailure(telemetry['failure'])
    # Legacy unfinished records are not retroactively declared SIGINT events.
    return UnresolvedSampleFailure({'reason': 'execution_failure',
        'error_type': telemetry.get('failure_reason', 'UnclassifiedUnresolved'),
        'message': telemetry.get('failure_message', 'legacy failure without structured cause'),
        'traceback': None, 'cause_capture': 'not_available_in_legacy_record'})


def secondary_write(error, operation):
    """Return success; preserve the initiating exception object on failure."""
    try:
        operation()
        return True
    except BaseException as secondary:
        error.add_note(f'Secondary recovery publication failed: {secondary!r}')
        return False
