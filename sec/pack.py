"""Exact MLX affine Q4/Q6/Q8 little-endian bitstream decoders."""
from __future__ import annotations
import numpy as np
from sec.contracts import Array, validate_array


def decode_codes(packed: Array, bits: int, d_padded: int) -> np.ndarray:
    layout = validate_array(packed)
    if layout.dtype != 'uint32' or len(layout.shape) != 2:
        raise TypeError('packed codes require a two-dimensional uint32 array')
    if bits not in (4, 6, 8) or type(d_padded) is not int or d_padded <= 0:
        raise ValueError('only independently verified Q4/Q6/Q8 layouts are admitted')
    if layout.shape[1] != (d_padded*bits+31)//32:
        raise ValueError('packed row must have exactly the requested bitstream word count')
    words = np.asarray(packed)
    remainder = d_padded*bits % 32
    if remainder and np.any(words[:, -1] >> np.uint32(remainder)):
        raise ValueError('unused packed high bits must be zero')
    result = np.empty((layout.shape[0], d_padded), dtype=np.uint8)
    for j in range(d_padded):
        word, shift = divmod(j*bits, 32)
        q = words[:, word] >> np.uint32(shift)
        if shift+bits > 32:
            q = q | (words[:, word+1] << np.uint32(32-shift))
        result[:, j] = q & ((1 << bits)-1)
    return result
