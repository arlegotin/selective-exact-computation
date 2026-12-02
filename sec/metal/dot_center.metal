kernel void dot_center(device const uint* p [[buffer(0)]], device const uint* q [[buffer(1)]],
 device const float* s [[buffer(2)]], device const float* b [[buffer(3)]],
 device const float* r [[buffer(4)]], device const float* w [[buffer(5)]],
 device const float* h [[buffer(6)]], device const float* bias [[buffer(7)]],
 device float* out [[buffer(8)]], device uint* status [[buffer(9)]], uint row [[thread_position_in_grid]]) {
 dot_body(p,q,s,b,r,w,h,bias,out,status,row,true);
}
// z + tau*G, original bias already included in z. All input endpoints validated.
kernel void score_intervals(device const uint* p [[buffer(0)]], device const float* z [[buffer(1)]],
 device const float* noise [[buffer(2)]], device const float* tau [[buffer(3)]],
 device float* out [[buffer(4)]], device uint* status [[buffer(5)]], uint row [[thread_position_in_grid]]) {
 if (row>=p[0]) return;
 uint bad=0u;
 Bounds r=ifma({noise[2*row],noise[2*row+1]},tau[0],{z[2*row],z[2*row+1]},bad);
 out[2*row]=r.lo; out[2*row+1]=r.hi; status[row]=bad;
}
