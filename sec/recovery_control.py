"""Owned-process cooperative interruption, polled only after completed merges.

The handler never raises: in particular a returned native packet must be
assigned/validated before any safe point. No native generation is inferred.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import signal


class InterruptedSample(Exception):
    pass


class StopRequest:
    def __init__(self):
        self.reason = None
    def request(self, reason='controlled_interrupt'):
        self.reason = reason


_current = ContextVar('sec_stop_request', default=None)


@contextmanager
def cooperative_interrupts():
    control = StopRequest()
    token = _current.set(control)
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda signum, frame: control.request('SIGINT'))
    try:
        yield control
    finally:
        signal.signal(signal.SIGINT, previous)
        _current.reset(token)


def stop_requested():
    control = _current.get()
    return control is not None and control.reason is not None


def safe_point():
    control = _current.get()
    if control is not None and control.reason is not None:
        raise InterruptedSample(control.reason)
