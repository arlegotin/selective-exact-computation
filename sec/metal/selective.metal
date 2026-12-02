// Shared retained buffers plus immutable packed coefficients and O(V) masks.
#define SELECTIVE_ARGS DENSE_ARGS, device const uint* packed [[buffer(13)]], device const float* scales [[buffer(14)]], device const float* affine [[buffer(15)]], device const float* rho [[buffer(16)]], device float* norms2 [[buffer(17)]], device uint* reads [[buffer(18)]], device const uint* zero_rho [[buffer(19)]]

inline uint selective_code(device const uint* words, uint j, uint bits) {
    uint offset = j * bits;
    uint shift = offset % 32;
    uint value = words[offset / 32] >> shift;
    if (shift + bits > 32) value |= words[offset / 32 + 1] << (32 - shift);
    return value & ((1u << bits) - 1u);
}

kernel void selective_norms(SELECTIVE_ARGS, uint g [[thread_position_in_grid]]) {
    uint groups = p[2] / p[3];
    if (g >= groups) return;
    uint bad = 0;
    float l1 = 0, squares = 0;
    for (uint j = g * p[3]; j < (g + 1) * p[3] && j < p[1]; ++j) {
        float x = abs(h[j]);
        l1 = upadd(l1, x, bad);
        squares = upfma(x, x, squares, bad);
    }
    norms[g] = l1;
    norms2[g] = squares == 0 ? 0 : outward(metal::precise::sqrt(squares), bad).hi;
    status[p[0] + g] = bad;
}

template<bool Shift>
inline Bounds selective_dot(device const uint* p, device const uint* packed,
    device const float* scales, device const float* affine, device const float* rho,
    device const float* h, device const float* bias, device const float* norms,
    device const float* norms2, uint row, uint lane, thread uint& bad) {
    uint groups = p[2] / p[3];
    float center = 0;
    for (uint j = lane; j < p[2]; j += 32) {
        float x = j < p[1] ? h[j] : 0;
        float coefficient = 0;
        if (j < p[1]) {
            uint g = row * groups + (Shift ? (j >> p[14]) : (j / p[3]));
            float q = float(selective_code(packed + ulong(row) * p[13], j, p[12]));
            coefficient = checked(metal::fma(scales[g], q, affine[g]), bad);
        }
        center = checked(metal::fma(coefficient, x, center), bad);
    }
    for (uint stride = 16; stride > 0; stride /= 2) {
        float other = simd_shuffle_down(center, stride);
        if (lane < stride) center = checked(center + other, bad);
    }
    bad = simd_or(bad);
    Bounds z = {0, 0};
    if (lane == 0) {
        float A = 0, H1 = 0, delta = 0;
        for (uint g = 0; g < groups; ++g) {
            uint index = row * groups + g;
            float magnitude = upfma(float((1u << p[12]) - 1), abs(scales[index]), abs(affine[index]), bad);
            H1 = upadd(H1, norms[g], bad);
            A = upadd(A, upmul(magnitude, norms[g], bad), bad);
            if (rho[index] != 0) delta = upadd(delta, upmul(rho[index], norms2[g], bad), bad);
        }
        float tail = upmul(SEC_ETA, upadd(H1, float(p[2] + 31), bad), bad);
        float radius = upadd(upmul(as_type<float>(p[5]), A, bad), upmul(as_type<float>(p[6]), tail, bad), bad);
        z = {outward(center - radius, bad).lo, outward(center + radius, bad).hi};
        z = iadd(z, {-delta, delta}, bad);
        z = iadd(z, {bias[row], bias[row]}, bad);
    }
    return z;
}

// Both entries instantiate the identical floating graph; only integer indexing differs.
#define DEFINE_SELECTIVE_PACKED(NAME, SHIFT) \
kernel void NAME(SELECTIVE_ARGS, uint lane [[thread_index_in_simdgroup]], \
    uint local [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) { \
    threadgroup float lower[8]; \
    uint row = group * p[4] + local; \
    uint bad = 0; \
    Bounds score = {-INFINITY, -INFINITY}; \
    if (row < p[0]) { \
        Bounds z = selective_dot<SHIFT>(p, packed, scales, affine, rho, h, bias, norms, norms2, row, lane, bad); \
        if (lane == 0) { \
            logits[row] = float2(z.lo, z.hi); \
            Bounds noise = dense_noise(p, lut, row, bad); \
            score = ifma(noise, as_type<float>(p[7]), z, bad); \
            scores[row] = float2(score.lo, score.hi); \
            status[row] = bad; \
            reads[row] = 0; \
        } \
    } \
    if (lane == 0) lower[local] = score.lo; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (lane == 0) { \
        float maximum = -INFINITY; \
        for (uint j = 0; j < p[4]; ++j) maximum = max(maximum, lower[j]); \
        if (local == 0) tiles[group] = maximum; \
        if (row < p[0]) live[row] = uint(score.hi >= maximum); \
    } \
}

DEFINE_SELECTIVE_PACKED(selective_packed, false)
DEFINE_SELECTIVE_PACKED(selective_packed_shift, true)
#undef DEFINE_SELECTIVE_PACKED

kernel void selective_refine(SELECTIVE_ARGS, uint lane [[thread_index_in_simdgroup]],
    uint local [[simdgroup_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    threadgroup float lower[8];
    uint row = group * p[4] + local;
    bool active = row < p[0] && live[row] != 0;
    bool load_original = row < p[0] && (p[15] != 0 || (active && zero_rho[row] == 0));
    uint bad = 0;
    Bounds z = {0, 0};
    Bounds score = {-INFINITY, -INFINITY};
    // Uniform across each SIMD group. Inactive/padded groups still reach the barrier.
    if (load_original) z = dense_dot(p, w, mag, h, bias, norms, row, lane, bad);
    if (lane == 0 && row < p[0]) {
        if (load_original) reads[row] += 1;
        if (active) {
            float2 prior = logits[row];
            if (load_original) {
                z.lo = max(z.lo, prior.x);
                z.hi = min(z.hi, prior.y);
                bad |= 8u * uint(z.lo > z.hi);
            } else z = {prior.x, prior.y};
            logits[row] = float2(z.lo, z.hi);
            Bounds noise = dense_noise(p, lut, row, bad);
            score = ifma(noise, as_type<float>(p[7]), z, bad);
            float2 old_score = scores[row];
            score.lo = max(score.lo, old_score.x);
            score.hi = min(score.hi, old_score.y);
            bad |= 8u * uint(score.lo > score.hi);
            scores[row] = float2(score.lo, score.hi);
        }
        status[row] |= bad;
    }
    if (lane == 0) lower[local] = score.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        float maximum = -INFINITY;
        for (uint j = 0; j < p[4]; ++j) maximum = max(maximum, lower[j]);
        if (local == 0) tiles[group] = maximum;
        if (row < p[0]) live[row] = uint(active && score.hi >= maximum);
    }
}
