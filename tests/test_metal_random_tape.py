import importlib.util
import numpy as np
from sec.contracts import TapeKey
from sec.random_tape import address_for_block, philox4x32_10


def test_metal_words_match_cpu_boundaries_and_continuation_domains():
    assert importlib.util.find_spec('sec.metal_backend') is not None, 'Metal integer implementation is missing'
    from sec.metal_backend import metal_philox
    cases = [((0,0,0,0),(0,0)), ((0xffffffff,)*4,(0xffffffff,)*2)]
    for seed in [0, 1, 2**80+17]:
        for purpose in ['gumbel', '["sec-draw-v1","proposal-height",7]']:
            key = TapeKey(seed, 2**64-1, 2**32-1, purpose, 1)
            for block in [0, 1, 2**32-1, 2**32, 2**32+1]:
                _, counter, words = address_for_block(key, block)
                cases.append((counter, words))
    actual = metal_philox(np.array([c+k for c,k in cases], dtype=np.uint32))
    assert actual.tolist() == [list(philox4x32_10(c,k)) for c,k in cases]
