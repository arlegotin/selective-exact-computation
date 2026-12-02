// MLX affine integer bitstream. q6 crosses uint32 at j=5,10,...; Q4/Q8 do not.
inline uint code_at(device const uint* words, uint j, uint bits) {
    uint k = j*bits, word = k/32u, shift = k%32u;
    uint value = words[word] >> shift;
    if (shift+bits > 32u) value |= words[word+1u] << (32u-shift);
    return value & ((1u << bits)-1u);
}
kernel void decode_codes(device const uint* p [[buffer(0)]],
                         device const uint* words [[buffer(1)]],
                         device uint* result [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p[0]*p[1]) return;
    result[tid] = code_at(words+(tid/p[1])*p[2],tid%p[1],p[3]);
}
