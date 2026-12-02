// Retained BF16 original scan: one physical SIMD group per row.
// Center graph is identical to Task 5; shared norms run once per sample.
inline uint4 dense_words(device const uint* p,uint row) {
 uint4 c=uint4(p[8],p[9],row,0);uint2 k=uint2(p[10],p[11]);
 for(uint round=0;round<10;++round){
  uint a=mulhi(0xD2511F53u,c.x),b=mulhi(0xCD9E8D57u,c.z);
  c=uint4(b^c.y^k.x,0xCD9E8D57u*c.z,a^c.w^k.y,0xD2511F53u*c.x);
  k+=uint2(0x9E3779B9u,0xBB67AE85u);
 }return c;
}
inline uint dense_bit(uint4 words,uint bit){return (words[bit/32]>>(31-bit%32))&1u;}
inline Bounds dense_noise(device const uint* p,device const float2* lut,uint row,thread uint& bad){
 uint4 words=dense_words(p,row);uint side=dense_bit(words,0),e=0;
 while(e<64 && dense_bit(words,e+1)==0)++e;
 if(e==64){bad|=4u;return {0,0};}
 uint m=0;for(uint j=0;j<12;++j)m=(m<<1)|dense_bit(words,e+2+j);
 float2 v=lut[(side*64+e)*4096+m];return {v.x,v.y};
}
#define DENSE_ARGS device const uint* p [[buffer(0)]], device const ushort* w [[buffer(1)]], device const float* mag [[buffer(2)]], device const float* h [[buffer(3)]], device const float* bias [[buffer(4)]], device const float2* lut [[buffer(5)]], device float* norms [[buffer(6)]], device float2* logits [[buffer(7)]], device float2* scores [[buffer(8)]], device uint* status [[buffer(9)]], device uint* live [[buffer(10)]], device float* tiles [[buffer(11)]], device uint* summary [[buffer(12)]]
kernel void dense_norms(DENSE_ARGS,uint g [[thread_position_in_grid]]) {
 uint groups=p[2]/p[3];if(g>=groups)return;uint bad=0;float l1=0;
 for(uint j=g*p[3];j<(g+1)*p[3] && j<p[1];++j)l1=upadd(l1,abs(h[j]),bad);
 norms[g]=l1;status[p[0]+g]=bad;
}
inline Bounds dense_dot(device const uint* p,device const ushort* w,device const float* mag,
 device const float* h,device const float* bias,device const float* norms,uint row,uint lane,thread uint& bad){
 float a=0;uint d=p[1],dp=p[2],groups=dp/p[3];
 for(uint j=lane;j<dp;j+=32){float x=j<d?h[j]:0;float v=j<d?as_type<float>(uint(w[ulong(row)*d+j])<<16):0;
  a=checked(metal::fma(v,x,a),bad);}
 for(uint stride=16;stride>0;stride/=2){float other=simd_shuffle_down(a,stride);if(lane<stride)a=checked(a+other,bad);}
 bad=simd_or(bad);Bounds z={0,0};
 if(lane==0){float A=0,H1=0;
  for(uint g=0;g<groups;++g){float n=norms[g];H1=upadd(H1,n,bad);A=upadd(A,upmul(mag[row*groups+g],n,bad),bad);}
  float tail=upmul(SEC_ETA,upadd(H1,float(dp+31),bad),bad);
  float radius=upadd(upmul(as_type<float>(p[5]),A,bad),upmul(as_type<float>(p[6]),tail,bad),bad);
  z={outward(a-radius,bad).lo,outward(a+radius,bad).hi};z=iadd(z,{0,0},bad);z=iadd(z,{bias[row],bias[row]},bad);
 }return z;
}
kernel void dense_materialized(DENSE_ARGS,uint lane [[thread_index_in_simdgroup]],uint row [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]){
 row+=group*p[4];if(row>=p[0])return;uint bad=0;
 Bounds z=dense_dot(p,w,mag,h,bias,norms,row,lane,bad);
 if(lane==0){logits[row]=float2(z.lo,z.hi);status[row]=bad;}
}
kernel void dense_scores(DENSE_ARGS,uint row [[thread_position_in_grid]]){
 if(row>=p[0])return;uint bad=status[row];float2 v=logits[row];Bounds n=dense_noise(p,lut,row,bad);
 Bounds s=ifma(n,as_type<float>(p[7]),{v.x,v.y},bad);scores[row]=float2(s.lo,s.hi);status[row]=bad;
}
kernel void dense_fused(DENSE_ARGS,uint lane [[thread_index_in_simdgroup]],uint local [[simdgroup_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]){
 threadgroup float lower[8];uint row=group*p[4]+local;uint bad=0;Bounds s={-INFINITY,-INFINITY};
 if(row<p[0]){Bounds z=dense_dot(p,w,mag,h,bias,norms,row,lane,bad);
  if(lane==0){logits[row]=float2(z.lo,z.hi);Bounds n=dense_noise(p,lut,row,bad);s=ifma(n,as_type<float>(p[7]),z,bad);scores[row]=float2(s.lo,s.hi);status[row]=bad;}}
 if(lane==0)lower[local]=s.lo;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 if(lane==0){float maximum=-INFINITY;for(uint j=0;j<p[4];++j)maximum=max(maximum,lower[j]);
  if(local==0)tiles[group]=maximum;if(row<p[0])live[row]=uint(s.hi>=maximum);}
}
kernel void dense_local_filter(DENSE_ARGS,uint group [[thread_position_in_grid]]){
 uint begin=group*p[4];if(begin>=p[0])return;float maximum=-INFINITY;
 for(uint row=begin;row<min(begin+p[4],p[0]);++row)maximum=max(maximum,scores[row].x);
 tiles[group]=maximum;for(uint row=begin;row<min(begin+p[4],p[0]);++row)live[row]=uint(scores[row].y>=maximum);
}
kernel void dense_global_max(DENSE_ARGS,uint tid [[thread_index_in_threadgroup]]){
 threadgroup float maximum[256];threadgroup uint bads[256];float m=-INFINITY;uint bad=0;
 for(uint i=tid;i<(p[0]+p[4]-1)/p[4];i+=256)m=max(m,tiles[i]);
 for(uint i=tid;i<p[0]+p[2]/p[3];i+=256)bad|=status[i];
 maximum[tid]=m;bads[tid]=bad;threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint stride=128;stride>0;stride/=2){if(tid<stride){maximum[tid]=max(maximum[tid],maximum[tid+stride]);bads[tid]|=bads[tid+stride];}threadgroup_barrier(mem_flags::mem_threadgroup);}
 if(tid==0){summary[0]=0;summary[1]=0;summary[2]=bads[0];summary[3]=as_type<uint>(maximum[0]);}
}
kernel void dense_global_filter(DENSE_ARGS,uint row [[thread_position_in_grid]]){
 if(row>=p[0])return;uint keep=live[row] && scores[row].y>=as_type<float>(summary[3]);live[row]=keep;
 if(keep){atomic_fetch_add_explicit((device atomic_uint*)summary,1u,memory_order_relaxed);atomic_store_explicit((device atomic_uint*)(summary+1),row,memory_order_relaxed);}
}
