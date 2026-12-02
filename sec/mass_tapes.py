"""Serializable domain-separated cursor states for each S0/S1 draw.

Attempts are indexed semantically, never allocated after consumed bits. A
checkpoint contains actual keys/prefixes and per-draw caches, not a new seed.
"""
from dataclasses import asdict
from fractions import Fraction as F
import json
from sec.contracts import TapeKey, TapeCursor
from sec.random_tape import gumbel_interval, resume_gumbel_interval, gumbel_step, uniform_interval, AddressExhausted
from sec.recovery_control import InterruptedSample
from sec.progress import completed_work, preserve_completed_work


def dump_cursor(cursor):
    return {"key": asdict(cursor.key), "consumed_bits": cursor.consumed_bits,
            "prefix_hex": cursor.prefix.hex()}


def load_cursor(value):
    return TapeCursor(TapeKey(**value["key"]), value["consumed_bits"], bytes.fromhex(value["prefix_hex"]))


def purpose(kind, attempt):
    return json.dumps(["sec-draw-v1", kind, attempt], separators=(",", ":"))


def mass_tapes(seed: int, sample_id: int):
    """Create cursor state; seed is stored only inside each original tape key."""
    cursors = {}
    for name, domain in (("baseline-clock", "residual-baseline-clock"),
                         ("baseline-label", "residual-baseline-label"),
                         ("proposal-label:0", purpose("proposal-label", 0)),
                         ("proposal-height:0", purpose("proposal-height", 0))):
        cursors[name] = dump_cursor(TapeCursor(TapeKey(seed, sample_id, 0, domain, 1), 0, b""))
    return {"format": "sec-mass-tapes-v1", "cursors": cursors}


class DrawTapes:
    def __init__(self, state):
        if state.get("format") != "sec-mass-tapes-v1":
            raise ValueError("serialized mass tape cursors required")
        self.state = state
        self.cursors = state["cursors"]
        template = load_cursor(self.cursors["baseline-clock"]).key
        self.template = template
        for name, saved in self.cursors.items():
            c = load_cursor(saved)
            if c.key != self.key(name):
                raise ValueError("invalid or reused semantic tape domain")

    def key(self, name):
        if name in ("baseline-clock", "baseline-label"):
            domain, row = "residual-"+name, 0
        else:
            kind, index = name.split(":")
            index = int(index)
            if index < 0:
                raise ValueError("negative draw index")
            if kind == "residual-clock":
                domain, row = "residual-row-clock", index
            elif kind in ("proposal-label", "proposal-height"):
                domain, row = purpose(kind, index), 0
            else:
                raise ValueError("unknown draw domain")
        t = self.template
        return TapeKey(t.seed, t.sample_id, row, domain, t.mapping_version)

    def uniform_into(self, name, p, slot):
        """Publish returned geometry before releasing its pending read state."""
        from sec import exact_codec
        previous = getattr(self, '_result_slot', None)
        self._result_slot = slot
        try:
            value = self.uniform(name, p)
            if 'value' not in slot:
                slot['value'] = [exact_codec.encode_fraction(value.lo), exact_codec.encode_fraction(value.hi)]
            return value
        finally:
            self._result_slot = previous

    def uniform(self, name, p):
        if name not in self.cursors:
            self.cursors[name] = dump_cursor(TapeCursor(self.key(name), 0, b""))
        cursor = load_cursor(self.cursors[name])
        pending = self.state.setdefault('pending_uniform', {})
        def publish(interval):
            from sec import exact_codec
            slot = getattr(self, '_result_slot', None)
            if slot is not None:
                slot['value'] = [exact_codec.encode_fraction(interval.lo), exact_codec.encode_fraction(interval.hi)]
            pending.pop(name, None)
            return interval
        try:
            if name in pending:
                _, cursor = resume_gumbel_interval(cursor, p, pending[name])
                self.cursors[name] = dump_cursor(cursor)
                interval = uniform_interval(cursor)
                return publish(interval)
            try:
                interval = uniform_interval(cursor)
            except ValueError:
                interval = None
            if interval is None or interval.hi-interval.lo > F(1, 2**p):
                pending[name] = gumbel_step(cursor, p)
                _, cursor = gumbel_interval(cursor, p)
                pending[name].update(phase='bounds', target_bits=cursor.consumed_bits)
                self.cursors[name] = dump_cursor(cursor)
                interval = uniform_interval(cursor)
            return publish(interval)
        except (AddressExhausted, MemoryError, InterruptedSample) as exc:
            preserve_completed_work(exc, cursor=cursor)
            work = completed_work(exc)
            if cursor.key in work.gumbel_pending:
                pending[name] = work.gumbel_pending[cursor.key]
            progressed = work.cursors.get(cursor.key)
            if progressed is not None:
                self.cursors[name] = dump_cursor(progressed)
            raise
