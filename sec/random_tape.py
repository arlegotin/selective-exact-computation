"""Versioned lazy Philox tapes and exact dyadic Gumbel geometry.

Philox integer operations adapted from Random123, copyright 2010-2012
D. E. Shaw Research; see licenses/Random123.txt and the pinned source manifest
in tests/fixtures/philox_vectors.json. This is a finite pseudorandom mapping,
not a claim of infinitely many independent mathematical random bits.
"""
from __future__ import annotations

from dataclasses import asdict
from fractions import Fraction
import hashlib
import json

from sec.contracts import Interval, TapeCursor, TapeKey
from sec.intervals_cpu import log_interval
from sec.recovery_control import safe_point, InterruptedSample
from sec.progress import preserve_completed_work, completed_work


BLOCK_INDEX_BITS = 32
KEY_BITS = 64
_DOMAIN_REGISTRY: dict[int, bytes] = {}
WORD_MASK = (1 << 32) - 1
TAPE_MAPPING = {
    "format": "philox4x32-10-tape-v1",
    "counter": ["sample_id_low32", "sample_id_high32", "row_id_u32", "block_index_u32"],
    "key_derivation": "SHA256(canonical JSON [sec-philox-key-v1,seed,purpose]) first 8 bytes big-endian; low32,high32",
    "word_order": "counter result words 0,1,2,3; bits MSB first",
    "extension": "address-v2: epoch=block>>32; block=block mod 2^32; SHA256(canonical JSON [sec-philox-continuation-v2,seed,purpose,epoch]) first 8 bytes big-endian",
    "collision_policy": "detect observed distinct logical domains sharing key64; checkpoint unresolved; finite cryptographic collision assumption remains",
    "exhaustion": "epoch>=2^64 raises AddressExhausted with serializable unresolved state; never wraps",
    "semantic_draw_domains": "gumbel uses original row_id; attempt-indexed labels/heights use canonical compact JSON [sec-draw-v1,proposal-label|proposal-height,attempt_index] as purpose; attempts fixed by algorithm, never by refinement bits/cache/branch",
}
RANDOM123_SOURCE = {
    "revision": "9545ff6413f258be2f04c1d319d99aaef7521150",
    "repository": "https://github.com/DEShawResearch/random123",
    "philox_sha256": "6c2ef219a855885499a73b338d5f41dafe079618b2dae2f60ea86ee785d771e2",
    "kat_sha256": "aab5ebabf40003f63d6d87b24cbd2c8a02652e00cf8bad64226fd50586929183",
    "license_sha256": "5fd0885ab205878bd90c19144677286252eb9b988c1545a3a910edfe1e27b6df",
    "source_urls_and_byte_counts": "tests/fixtures/philox_vectors.json",
    "notice": "licenses/Random123.txt",
}


class AddressExhausted(ArithmeticError):
    """Finite address space exhausted; caller must checkpoint unfinished work."""

    def __init__(self, key: TapeKey, block: int, cursor: TapeCursor | None = None):
        self.resume_state = {"status": "unresolved", "reason": "tape_address_exhausted",
                             "mapping": TAPE_MAPPING, "key": asdict(key), "block": block}
        if cursor is not None:
            preserve_completed_work(self, cursor=cursor)
            self.resume_state.update(consumed_bits=cursor.consumed_bits, prefix_hex=cursor.prefix.hex())
        super().__init__("random tape address space exhausted; preserve unresolved prefix")


def philox4x32_10(counter: tuple[int, ...], key: tuple[int, ...]) -> tuple[int, ...]:
    """The upstream Philox4x32-10 integer permutation, with uint32 inputs."""
    if len(counter) != 4 or len(key) != 2 or any(type(x) is not int or not 0 <= x <= WORD_MASK for x in (*counter, *key)):
        raise ValueError("Philox requires four counter and two key uint32 words")
    c0, c1, c2, c3 = counter
    k0, k1 = key
    for _ in range(10):
        p0, p1 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0, p1 & WORD_MASK,
                          (p0 >> 32) ^ c3 ^ k1, p0 & WORD_MASK)
        k0, k1 = (k0 + 0x9E3779B9) & WORD_MASK, (k1 + 0xBB67AE85) & WORD_MASK
    return c0, c1, c2, c3


def address_for_block(key: TapeKey, block: int) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Resolve initial/extension domains without wrapping a consumed address.

    Continuation epochs use versioned cryptographic key derivation. Observed
    key collisions fail closed; the finite collision risk is explicit.
    BLOCK_INDEX_BITS is reduced only by tests to exercise faithful extension.
    """
    if key.mapping_version != 1 or key.sample_id >= 1 << 64 or key.row_id >= 1 << 32:
        raise ValueError("mapping v1 requires uint64 sample IDs and uint32 row IDs")
    if type(block) is not int or block < 0:
        raise ValueError("block index must be nonnegative")
    epoch, index = divmod(block, 1 << BLOCK_INDEX_BITS)
    if epoch >= 1 << 64:
        raise AddressExhausted(key, block)
    for prior in range(epoch+1):
        domain = (["sec-philox-key-v1", key.seed, key.purpose] if prior == 0 else
                  ["sec-philox-continuation-v2", key.seed, key.purpose, prior])
        material = json.dumps(domain, ensure_ascii=False, separators=(",", ":")).encode()
        derived = int.from_bytes(hashlib.sha256(material).digest()[:8], "big") & ((1 << KEY_BITS)-1)
        registered = _DOMAIN_REGISTRY.setdefault(derived, material)
        if registered != material:
            error = AddressExhausted(key, block)
            error.resume_state["reason"] = "tape_domain_collision"
            error.args = ("random tape key domain collision; preserve unresolved prefix",)
            raise error
    return (1 if epoch == 0 else 2,
            (key.sample_id & WORD_MASK, key.sample_id >> 32, key.row_id, index),
            (derived & WORD_MASK, derived >> 32))


def tape_words(key: TapeKey, first_word: int, count: int) -> tuple[int, ...]:
    if any(type(n) is not int or n < 0 for n in (first_word, count)):
        raise ValueError("word offset and count must be nonnegative integers")
    address_for_block(key, first_word // 4)
    result = []
    position = first_word
    while position < first_word + count:
        _, counter, philox_key = address_for_block(key, position // 4)
        block = philox4x32_10(counter, philox_key)
        offset = position % 4
        take = min(4-offset, first_word+count-position)
        result.extend(block[offset:offset+take])
        position += take
    return tuple(result)


def read_bits(cursor: TapeCursor, count: int) -> tuple[int, TapeCursor]:
    if type(count) is not int or count < 0:
        raise ValueError("bit count must be a nonnegative integer")
    if count == 0:
        return 0, cursor
    first, offset = divmod(cursor.consumed_bits, 32)
    word_count = (offset + count + 31) // 32
    try:
        words = tape_words(cursor.key, first, word_count)
    except AddressExhausted as exc:
        exc.resume_state.update(consumed_bits=cursor.consumed_bits, prefix_hex=cursor.prefix.hex())
        raise
    bits = 0
    for word in words:
        bits = (bits << 32) | word
    bits = (bits >> (word_count*32-offset-count)) & ((1 << count)-1)
    previous = int.from_bytes(cursor.prefix, "big") >> (-cursor.consumed_bits % 8)
    total = cursor.consumed_bits + count
    prefix = (((previous << count) | bits) << (-total % 8)).to_bytes((total+7)//8, "big")
    return bits, TapeCursor(cursor.key, total, prefix)


def _prefix_bits(cursor: TapeCursor) -> str:
    return format(int.from_bytes(cursor.prefix, "big"), f"0{len(cursor.prefix)*8}b")[:cursor.consumed_bits] if cursor.prefix else ""


def uniform_interval(cursor: TapeCursor) -> Interval:
    """Interpret a complete side/zero-run/mantissa prefix exactly."""
    bits = _prefix_bits(cursor)
    stop = bits.find("1", 1)
    if len(bits) < 2 or stop < 0 or len(bits)-stop-1 < 12:
        raise ValueError("incomplete side/exponent/mantissa prefix")
    exponent = stop - 1
    suffix = bits[stop+1:]
    n, width = int(suffix, 2), len(suffix)
    denominator = 1 << (exponent+2+width)
    lo, hi = Fraction((1 << width)+n, denominator), Fraction((1 << width)+n+1, denominator)
    return Interval(lo, hi) if bits[0] == "0" else Interval(1-hi, 1-lo)


def gumbel_bounds(uniform: Interval, precision_bits: int) -> Interval:
    """Sign-aware monotone -log(-log U), using shared directed primitives.

    Working precision grows to preserve reflected rational endpoints below 1.
    The requested precision controls arithmetic, never a stopping ceiling.
    """
    if type(precision_bits) is not int or precision_bits < 2 or not 0 < uniform.lo <= uniform.hi < 1:
        raise ValueError("finite Gumbel bounds require 0<U<1 and precision>=2")
    working = max(precision_bits, uniform.lo.denominator.bit_length()+2, uniform.hi.denominator.bit_length()+2)
    inner = log_interval(uniform, working)
    outer = log_interval(Interval(-inner.hi, -inner.lo), working)
    return Interval(-outer.hi, -outer.lo)


def gumbel_step(cursor, precision_bits):
    """Prepare portable read intent before any random bits can be consumed."""
    if type(precision_bits) is not int or precision_bits < 2:
        raise ValueError("precision must be an integer >=2")
    bits = _prefix_bits(cursor)
    complete = len(bits) >= 2 and (stop := bits.find("1", 1)) >= 0 and len(bits)-stop-1 >= 12
    return {'phase': 'refinement_read' if complete else 'header',
            'target_bits': cursor.consumed_bits + precision_bits if complete else None,
            'precision_bits': precision_bits}


def gumbel_interval(cursor: TapeCursor, precision_bits: int) -> tuple[Interval, TapeCursor]:
    """Begin one refinement; failures retain its read/evaluation subphase."""
    return resume_gumbel_interval(cursor, precision_bits, gumbel_step(cursor, precision_bits))


def resume_gumbel_interval(cursor, precision_bits, pending):
    """Evaluate a returned prefix before any next refinement, with no replayed reads.

    Target length also handles a producer publishing completed read evidence
    before raising. Interrupted bounds arithmetic is recomputed and timed by
    the enclosing engine; it never requests extra random bits.
    """
    if type(precision_bits) is not int or precision_bits < 2:
        raise ValueError("precision must be an integer >=2")
    pending = dict(pending)
    if pending['precision_bits'] != precision_bits or pending['phase'] not in ('header', 'refinement_read', 'bounds'):
        raise ValueError('invalid pending Gumbel refinement')
    try:
        if pending['phase'] == 'refinement_read':
            count = pending['target_bits'] - cursor.consumed_bits
            if count < 0: raise ValueError('cursor exceeds pending refinement target')
            if count:
                _, cursor = read_bits(cursor, count)
            pending['phase'] = 'bounds'
        elif pending['phase'] == 'header':
            if not cursor.consumed_bits:
                _, cursor = read_bits(cursor, 1)
            while True:
                safe_point()
                bits = _prefix_bits(cursor)
                stop = bits.find("1", 1)
                if stop >= 0:
                    missing = 12 - (len(bits)-stop-1)
                    if missing > 0:
                        _, cursor = read_bits(cursor, missing)
                    break
                _, cursor = read_bits(cursor, 1)
            pending.update(phase='bounds', target_bits=cursor.consumed_bits)
        if pending['target_bits'] != cursor.consumed_bits:
            raise ValueError('pending bounds cursor differs from completed read')
        return gumbel_bounds(uniform_interval(cursor), precision_bits), cursor
    except (AddressExhausted, MemoryError, InterruptedSample) as error:
        preserve_completed_work(error, cursor=cursor)
        completed_work(error).gumbel_pending[cursor.key] = pending
        raise
