// All endpoints are finite normal-or-zero, or the sticky status rejects the row.
#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
constant float SEC_ETA = 0x1p-126f;
struct Bounds { float lo; float hi; };
inline float checked(float x, thread uint& bad) {
    uint bits = as_type<uint>(x), mag = bits & 0x7fffffffu;
    bad |= uint(mag >= 0x7f7fffffu); // Includes RTZ saturation, NaN and infinity.
    return mag < 0x00800000u ? as_type<float>(bits & 0x80000000u) : x;
}
inline Bounds outward(float raw, thread uint& bad) {
    uint bits = as_type<uint>(raw), mag = bits & 0x7fffffffu;
    bad |= 2u*uint(mag >= 0x7f7fffffu); // Bound-operation failure, distinct from center bit 1.
    if (mag < 0x00800000u) return {-SEC_ETA, SEC_ETA};
    uint lo = bits & 0x80000000u ? bits+1u : bits-1u;
    uint hi = bits & 0x80000000u ? bits-1u : bits+1u;
    if ((lo & 0x7fffffffu) < 0x00800000u)
        lo = lo & 0x80000000u ? 0x80800000u : 0u;
    if ((hi & 0x7fffffffu) < 0x00800000u)
        hi = hi & 0x80000000u ? 0x80000000u : 0x00800000u;
    return {as_type<float>(lo), as_type<float>(hi)};
}
inline float upadd(float a, float b, thread uint& bad) {
    if (a == 0.0f && b == 0.0f) return 0.0f;
    return outward(a+b, bad).hi;
}
inline float upmul(float a, float b, thread uint& bad) {
    if (a == 0.0f || b == 0.0f) return 0.0f;
    return outward(a*b, bad).hi;
}
inline float upfma(float a, float b, float c, thread uint& bad) {
    if ((a == 0.0f || b == 0.0f) && c == 0.0f) return 0.0f;
    return outward(metal::fma(a,b,c), bad).hi;
}
inline Bounds iadd(Bounds a, Bounds b, thread uint& bad) {
    return {outward(a.lo+b.lo,bad).lo, outward(a.hi+b.hi,bad).hi};
}
inline Bounds ifma(Bounds a, float b, Bounds c, thread uint& bad) {
    float low = b < 0.0f ? a.hi : a.lo;
    float high = b < 0.0f ? a.lo : a.hi;
    return {outward(metal::fma(low,b,c.lo),bad).lo,
            outward(metal::fma(high,b,c.hi),bad).hi};
}
