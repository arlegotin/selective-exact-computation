"""Packing identities use integer bit extraction, never rounded dequantization."""
import importlib.util
import numpy as np
import pytest


def decoder():
    assert importlib.util.find_spec('sec.pack') is not None, 'native packed decoder is missing'
    from sec.pack import decode_codes
    return decode_codes


def pack_reference(codes, bits):
    rows = []
    for row in codes:
        n = sum(int(q) << (bits*j) for j, q in enumerate(row))
        rows.append([(n >> k) & 0xffffffff for k in range(0, len(row)*bits, 32)])
    return np.array(rows, dtype=np.uint32)


def test_every_six_bit_code_decodes_at_a_packing_boundary():
    packed = np.array([[0x00FFE040]], dtype=np.uint32)
    assert decoder()(packed, bits=6, d_padded=4).tolist() == [[0, 1, 62, 63]]


@pytest.mark.parametrize('bits', [4, 6, 8])
def test_all_codes_across_words_groups_rows_and_strides(bits):
    codes = np.array([[(j+i) % (1 << bits) for j in range(576)] for i in range(1 << bits)], dtype=np.uint8)
    packed = pack_reference(codes, bits)
    storage = np.zeros((len(codes), packed.shape[1]*2), dtype=np.uint32)
    storage[:, ::2] = packed
    np.testing.assert_array_equal(decoder()(storage[::-1, ::2], bits, 576), codes[::-1])


@pytest.mark.parametrize('bits', [4, 6, 8])
def test_native_mlx_quantize_layout_and_affine_identity(bits):
    import mlx.core as mx
    decode = decoder()
    # Native emitted constant, ascending/descending, signed and awkward groups.
    x = np.array([np.arange(128), -np.arange(128), np.full(128, -3),
                  np.sin(np.arange(128))*7], dtype=np.float32)
    packed, scales, biases = mx.quantize(mx.array(x), group_size=64, bits=bits)
    mx.eval(packed, scales, biases)
    codes = decode(packed, bits, 128)
    native = np.array(mx.dequantize(packed, scales, biases, group_size=64, bits=bits))
    # Integer codes inferred independently from well-separated native outputs.
    s, b = np.array(scales), np.array(biases)
    for row in range(4):
        for j in range(128):
            g = j//64
            if s[row, g] != 0:
                assert int(np.rint((native[row,j]-b[row,g])/s[row,g])) == codes[row,j]
    from sec.metal_backend import metal_decode
    np.testing.assert_array_equal(metal_decode(packed, bits, 128), codes)


def test_decoder_rejects_lossy_types_and_short_storage():
    decode = decoder()
    with pytest.raises((ValueError, TypeError)):
        decode(np.zeros((1, 3), dtype=np.float32), 6, 16)
    with pytest.raises(ValueError):
        decode(np.zeros((1, 2), dtype=np.uint32), 6, 16)
