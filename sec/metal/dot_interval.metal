// T=32 logical lanes, implemented explicitly within one physical GPU thread.
// No simd_sum, native QMM, matrix instruction, implicit conversion or FP64.
inline void dot_body(device const uint* p, device const uint* packed,
                     device const float* scales, device const float* biases,
                     device const float* rho, device const float* original,
                     device const float* h, device const float* output_bias,
                     device float* result, device uint* status, uint row, bool scalar) {
    if (row >= p[0]) return;
    uint d=p[1], dp=p[2], gs=p[3], bits=p[4], fine=p[5], groups=dp/gs;
    uint bad=0u;
    float a[32]; Bounds v[32];
    for (uint t=0; t<32; ++t) { a[t]=0.0f; v[t]={0.0f,0.0f}; }
    for (uint t=0; t<32; ++t) {
        for (uint j=t; j<dp; j+=32) {
            // Masked padded terms execute FMA(0,0,a); padding codes are never interpreted.
            float x=j<d ? h[j] : 0.0f;
            float w=0.0f; Bounds coefficient={0.0f,0.0f};
            if (j<d) {
                if (fine) { w=original[row*d+j]; coefficient={w,w}; }
                else {
                    uint g=row*groups+j/gs;
                    float q=float(code_at(packed+row*p[10],j,bits));
                    float raw=metal::fma(scales[g],q,biases[g]);
                    w=checked(raw,bad); coefficient=outward(raw,bad);
                }
            }
            a[t]=checked(metal::fma(w,x,a[t]),bad);
            if (!scalar) v[t]=ifma(coefficient,x,v[t],bad);
        }
    }
    for (uint stride=16; stride>0; stride/=2) {
        for (uint t=0; t<stride; ++t) {
            a[t]=checked(a[t]+a[t+stride],bad);
            if (!scalar) v[t]=iadd(v[t],v[t+stride],bad);
        }
    }
    float A=0.0f, H1=0.0f, delta=0.0f;
    for (uint g=0; g<groups; ++g) {
        float l1=0.0f, squares=0.0f, magnitude=0.0f;
        for (uint j=g*gs; j<(g+1)*gs && j<d; ++j) {
            float x=abs(h[j]); l1=upadd(l1,x,bad); squares=upfma(x,x,squares,bad);
            if (fine) magnitude=max(magnitude,abs(original[row*d+j]));
        }
        if (!fine) magnitude=upfma(float((1u<<bits)-1u),abs(scales[row*groups+g]),abs(biases[row*groups+g]),bad);
        H1=upadd(H1,l1,bad); A=upadd(A,upmul(magnitude,l1,bad),bad);
        if (!fine && rho[row*groups+g] != 0.0f) {
            float norm=squares==0.0f ? 0.0f : outward(metal::precise::sqrt(squares),bad).hi;
            delta=upadd(delta,upmul(rho[row*groups+g],norm,bad),bad);
        }
    }
    float radius=0.0f;
    if (scalar) {
        float alpha=as_type<float>(p[8]), beta=as_type<float>(p[9]);
        float count=float(p[7]); // Host rejects Ndot >= 2^24.
        float tail=upmul(SEC_ETA,upadd(H1,count,bad),bad);
        radius=upadd(upmul(alpha,A,bad),upmul(beta,tail,bad),bad);
        v[0]={outward(a[0]-radius,bad).lo,outward(a[0]+radius,bad).hi};
    }
    v[0]=iadd(v[0],{-delta,delta},bad);
    float bias=output_bias[row];
    v[0]=iadd(v[0],{bias,bias},bad);
    result[row*4]=v[0].lo; result[row*4+1]=v[0].hi;
    result[row*4+2]=a[0]; result[row*4+3]=radius;
    status[row]=bad;
}
kernel void dot_interval(device const uint* p [[buffer(0)]], device const uint* q [[buffer(1)]],
 device const float* s [[buffer(2)]], device const float* b [[buffer(3)]],
 device const float* r [[buffer(4)]], device const float* w [[buffer(5)]],
 device const float* h [[buffer(6)]], device const float* bias [[buffer(7)]],
 device float* out [[buffer(8)]], device uint* status [[buffer(9)]], uint row [[thread_position_in_grid]]) {
 dot_body(p,q,s,b,r,w,h,bias,out,status,row,false);
}
