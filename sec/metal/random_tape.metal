// Philox4x32-10: Random123, D. E. Shaw Research; licenses/Random123.txt.
kernel void philox_words(device const uint* p [[buffer(0)]], device const uint* input [[buffer(1)]],
 device uint* output [[buffer(2)]], uint row [[thread_position_in_grid]]) {
 if (row>=p[0]) return;
 uint4 c=uint4(input[row*6],input[row*6+1],input[row*6+2],input[row*6+3]);
 uint2 k=uint2(input[row*6+4],input[row*6+5]);
 for (uint round=0; round<10; ++round) {
   uint hi0=mulhi(0xD2511F53u,c.x), lo0=0xD2511F53u*c.x;
   uint hi1=mulhi(0xCD9E8D57u,c.z), lo1=0xCD9E8D57u*c.z;
   c=uint4(hi1^c.y^k.x,lo1,hi0^c.w^k.y,lo0);
   k+=uint2(0x9E3779B9u,0xBB67AE85u);
 }
 output[row*4]=c.x; output[row*4+1]=c.y; output[row*4+2]=c.z; output[row*4+3]=c.w;
}
