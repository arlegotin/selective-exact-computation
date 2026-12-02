"""Completed operation evidence carried by the original resource exception.

Producers publish only completed cursor prefixes/exact rows, then re-raise the
same exception. Consumers merge that evidence into the unfinished draw before
serializing it. Nested producers must never rewind a deeper producer's cursor
or discard its rows. This is in-process recovery, not process-crash durability;
serializing a checkpoint still requires sufficient recovery memory.
"""
from dataclasses import dataclass, field
from fractions import Fraction
from sec.contracts import TapeCursor, TapeKey


@dataclass
class CompletedWork:
    cursors: dict[TapeKey, TapeCursor] = field(default_factory=dict)
    exact_rows: dict[int, Fraction] = field(default_factory=dict)
    gumbel_pending: dict[TapeKey, dict] = field(default_factory=dict)


def completed_work(error: BaseException) -> CompletedWork:
    """Read evidence without replacing or modifying the initiating exception."""
    value = getattr(error, '_sec_completed_work', None)
    return CompletedWork() if value is None else value


def preserve_completed_work(error: BaseException, *, cursor: TapeCursor | None = None,
                            exact_rows: dict[int, Fraction] | None = None) -> None:
    """Merge trusted producer evidence monotonically on this same exception.

    For the same draw identity, producers promise consistent prefixes/values.
    The newest completed prefix wins; disjoint row batches are retained. Values
    already published for a row cannot be replaced by an outer handler.
    """
    value = getattr(error, '_sec_completed_work', None)
    if value is None:
        value = CompletedWork()
        error._sec_completed_work = value
    if cursor is not None:
        previous = value.cursors.get(cursor.key)
        if previous is None or cursor.consumed_bits > previous.consumed_bits:
            value.cursors[cursor.key] = cursor
    if exact_rows is not None:
        for row_id, exact in exact_rows.items():
            value.exact_rows.setdefault(row_id, exact)
