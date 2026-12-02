"""Finite-prefix identities and pinned upstream integer known answers."""
from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path

import pytest

from sec.contracts import TapeCursor, TapeKey
from sec.random_tape import (AddressExhausted, address_for_block, gumbel_interval,
                             philox4x32_10, read_bits, tape_words, uniform_interval)


KEY = TapeKey(seed=1, sample_id=2, row_id=3, purpose="gumbel", mapping_version=1)


def cursor(bits=""):
    return TapeCursor(KEY, len(bits), (int(bits or "0", 2) << (-len(bits) % 8)).to_bytes((len(bits)+7)//8, "big"))


def test_upstream_philox_known_answers():
    fixture = json.loads((Path(__file__).parent / "fixtures/philox_vectors.json").read_text())
    for case in fixture["vectors"]:
        assert philox4x32_10(tuple(case["counter"]), tuple(case["key"])) == tuple(case["output"])


def test_word_chunking_preserves_the_original_tape():
    whole = tape_words(KEY, 0, 8)
    assert whole == tape_words(KEY, 0, 3) + tape_words(KEY, 3, 5)


def test_initial_mapping_preserves_sample_high_words_and_pinned_key_derivation():
    version, counter, key = address_for_block(replace(KEY, sample_id=(7 << 32)+11), 13)
    assert (version, counter, key) == (1, (11, 7, 3, 13), (0x85775286, 0xED17DED1))


def test_msb_bits_resume_and_row_order():
    whole, end = read_bits(cursor(), 193)
    a, partial = read_bits(cursor(), 29)
    b, resumed = read_bits(partial, 164)
    assert (a << 164) | b == whole
    assert resumed == end
    assert whole >> 161 == tape_words(KEY, 0, 1)[0]
    keys = [replace(KEY, row_id=i) for i in (2, 99, 1)]
    forward = {k.row_id: tape_words(k, 0, 8) for k in keys}
    assert forward == {k.row_id: tape_words(k, 0, 8) for k in reversed(keys)}
    assert len(set(forward.values())) == 3
    assert tape_words(replace(KEY, purpose="proposal-height"), 0, 8) != tape_words(KEY, 0, 8)


def test_address_extension_never_wraps_and_preserves_prefix(monkeypatch):
    import sec.random_tape as tape
    monkeypatch.setattr(tape, "BLOCK_INDEX_BITS", 2)
    before = tape_words(KEY, 0, 16)
    assert tape_words(KEY, 0, 20)[:16] == before
    a = address_for_block(KEY, 3)
    b = address_for_block(KEY, 4)
    assert a[0] == 1 and b[0] == 2
    assert a[1][-1] == 3 and b[1][-1] == 0
    assert a[2] != b[2]
    _, partial = read_bits(cursor(), 503)
    _, resumed = read_bits(partial, 141)
    assert resumed == read_bits(cursor(), 644)[1]
    with pytest.raises(AddressExhausted) as exc:
        address_for_block(KEY, (1 << 64) * 4)
    assert exc.value.resume_state["key"]["row_id"] == 3


def test_continuation_domains_separate_purposes_and_fail_on_detected_collision(monkeypatch):
    import sec.random_tape as tape
    monkeypatch.setattr(tape, "BLOCK_INDEX_BITS", 2)
    a = address_for_block(KEY, 4)
    b = address_for_block(replace(KEY, purpose="proposal-height"), 4)
    assert a[2] != b[2]
    monkeypatch.setattr(tape, "_DOMAIN_REGISTRY", {})
    monkeypatch.setattr(tape, "KEY_BITS", 1)
    with pytest.raises(AddressExhausted, match="collision") as exc:
        # Three domains cannot fit into the reduced two-key adapter.
        address_for_block(KEY, 8)
    assert exc.value.resume_state["reason"] == "tape_domain_collision"


def test_reflected_deep_tail_keeps_exact_bounds_and_same_prefix():
    initial = cursor("1" + "0" * 80 + "1" + "0" * 12)
    u = uniform_interval(initial)
    assert u.lo == 1 - Fraction(4097, 1 << 94)
    assert u.hi == 1 - Fraction(1, 1 << 82)
    assert u.hi < 1 and float(u.hi) == 1
    first, resumed = gumbel_interval(initial, 128)
    second, end = gumbel_interval(resumed, 256)
    assert first.lo <= second.lo <= second.hi <= first.hi
    assert read_bits(initial, end.consumed_bits-initial.consumed_bits)[1] == end


def test_empty_and_partial_headers_reach_the_same_original_prefix():
    first, complete = gumbel_interval(cursor(), 128)
    _, partial = read_bits(cursor(), 1)
    assert gumbel_interval(partial, 128) == (first, complete)
    assert read_bits(cursor(), complete.consumed_bits)[1] == complete


def test_invalid_tape_addresses_and_bit_counts():
    for key in (replace(KEY, sample_id=1 << 64), replace(KEY, row_id=1 << 32), replace(KEY, mapping_version=2)):
        with pytest.raises(ValueError):
            tape_words(key, 0, 1)
    with pytest.raises(ValueError):
        read_bits(cursor(), -1)


@pytest.mark.parametrize('stage', ['header_read', 'uniform', 'bounds'])
def test_resource_error_retains_completed_cursor_and_original_error(monkeypatch, stage):
    import sec.random_tape as module
    from sec.progress import completed_work
    from sec.contracts import TapeCursor, TapeKey
    initial = TapeCursor(TapeKey(17,0,0,'gumbel',1),0,b'')
    failure = MemoryError('resource failure at '+stage)
    completed = []
    original_read = module.read_bits
    def read(cursor,count):
        if stage == 'header_read' and completed:
            raise failure
        result = original_read(cursor,count)
        completed.append(result[1])
        return result
    def fail(*args):
        raise failure
    monkeypatch.setattr(module,'read_bits',read)
    if stage == 'uniform':
        monkeypatch.setattr(module,'uniform_interval',fail)
    elif stage == 'bounds':
        monkeypatch.setattr(module,'gumbel_bounds',fail)
    with pytest.raises(MemoryError) as caught:
        module.gumbel_interval(initial,128)
    assert caught.value is failure
    assert completed_work(failure).cursors[initial.key] == completed[-1]
    assert completed[-1].consumed_bits > 0


def test_nested_completed_work_never_rewinds_cursors_or_drops_rows():
    from fractions import Fraction
    from sec.progress import completed_work, preserve_completed_work
    from sec.contracts import TapeCursor, TapeKey
    from sec.random_tape import read_bits
    error = MemoryError('initiating allocation failure')
    start = TapeCursor(TapeKey(31,0,0,'gumbel',1),0,b'')
    _,short = read_bits(start,5)
    _,long = read_bits(short,12)
    preserve_completed_work(error,cursor=long,exact_rows={0:Fraction(1)})
    preserve_completed_work(error,cursor=short,exact_rows={1:Fraction(2)})
    assert completed_work(error).cursors[start.key] == long
    assert completed_work(error).exact_rows == {0:Fraction(1),1:Fraction(2)}
    assert str(error) == 'initiating allocation failure'


@pytest.mark.parametrize('later',[False,True])
def test_mass_uniform_retries_saved_bounds_subphase_without_advancing(later,monkeypatch):
    import copy,json
    import sec.random_tape as tape
    from sec.mass_tapes import DrawTapes,mass_tapes
    state=mass_tapes(23,4); draw=DrawTapes(state)
    if later:draw.uniform('proposal-height:0',128)
    expected_state=copy.deepcopy(state)
    expected=DrawTapes(expected_state).uniform('proposal-height:0',128)
    def fail(*args):raise MemoryError('mass uniform bounds after read')
    with monkeypatch.context() as patch:
        patch.setattr(tape,'gumbel_bounds',fail)
        with pytest.raises(MemoryError):draw.uniform('proposal-height:0',128)
    saved=json.loads(json.dumps(state))
    actual=DrawTapes(saved).uniform('proposal-height:0',128)
    assert actual==expected
    assert saved['cursors']==expected_state['cursors']


def test_mass_uniform_keeps_read_subphase_until_geometry_is_published(monkeypatch):
    import copy,json
    import sec.mass_tapes as mass
    state=mass.mass_tapes(23,4); expected_state=copy.deepcopy(state)
    expected=mass.DrawTapes(expected_state).uniform('proposal-height:0',128)
    original=mass.uniform_interval
    def fail_after_completed_read(cursor):
        if cursor.consumed_bits:raise MemoryError('uniform geometry after returned Gumbel bounds')
        return original(cursor)
    with monkeypatch.context() as patch:
        patch.setattr(mass,'uniform_interval',fail_after_completed_read)
        with pytest.raises(MemoryError):mass.DrawTapes(state).uniform('proposal-height:0',128)
    saved=json.loads(json.dumps(state))
    assert mass.DrawTapes(saved).uniform('proposal-height:0',128)==expected
    assert saved['cursors']==expected_state['cursors']
