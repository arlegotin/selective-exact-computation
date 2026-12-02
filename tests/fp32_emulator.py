"""Test-only exact rational IEEE RNE/RTZ and output-FTZ graph emulator.

No host float arithmetic implements the rounded graph. FP32 values are Fractions;
integer quotient/remainder rounding and exact midpoint-square comparisons govern
FMA/add/multiply/sqrt. This deliberately duplicates the audited source schedule.
"""
from fractions import Fraction as F
import struct
import numpy as np

ETA=F(1,2**126)
MAX=F(2**24-1)*2**104


def dyadic(bits):
    e=(bits>>23)&255; m=bits&0x7fffff
    value=F(m if not e else m+(1<<23))*F(2)**(-149 if not e else e-150)
    return -value if bits>>31 else value


def round_bits(x,mode):
    sign=0x80000000 if x<0 else 0; x=abs(x)
    if not x: return sign
    e=x.numerator.bit_length()-x.denominator.bit_length()
    if x<F(2)**e: e-=1
    shift=max(e-23,-149)
    scaled=x/F(2)**shift
    q,r=divmod(scaled.numerator,scaled.denominator)
    if mode.startswith('rne') and (2*r>scaled.denominator or (2*r==scaled.denominator and q&1)):
        q+=1
    if q>=2**24:
        q>>=1; shift+=1
    if shift>104:
        return sign|(0x7f800000 if mode.startswith('rne') else 0x7f7fffff)
    exponent=0 if shift==-149 and q<2**23 else shift+150
    bits=sign|(exponent<<23)|(q if not exponent else q-2**23)
    if mode.endswith('ftz') and bits&0x7fffffff<0x00800000: return sign
    return bits


class Saturation(ArithmeticError): pass


class Arithmetic:
    def __init__(self,mode): self.mode=mode; self.operations=0
    def rounded(self,x):
        self.operations+=1
        bits=round_bits(x,self.mode)
        if bits&0x7fffffff>=0x7f7fffff: raise Saturation('sticky overflow/max finite')
        return bits
    def point(self,x):
        bits=self.rounded(x)
        return F(0) if bits&0x7fffffff<0x00800000 else dyadic(bits)
    def outward(self,x):
        bits=self.rounded(x)
        if bits&0x7fffffff<0x00800000: return -ETA,ETA
        lo=bits+1 if bits>>31 else bits-1
        hi=bits-1 if bits>>31 else bits+1
        if lo&0x7fffffff<0x00800000: lo=0x80800000 if lo>>31 else 0
        if hi&0x7fffffff<0x00800000: hi=0x80000000 if hi>>31 else 0x00800000
        return dyadic(lo),dyadic(hi)
    def add(self,a,b): return F(0) if a==b==0 else self.outward(a+b)[1]
    def mul(self,a,b): return F(0) if not a or not b else self.outward(a*b)[1]
    def fma_up(self,a,b,c): return F(0) if (not a or not b) and not c else self.outward(a*b+c)[1]
    def iadd(self,a,b): return self.outward(a[0]+b[0])[0],self.outward(a[1]+b[1])[1]
    def ifma(self,a,b,c):
        if b<0: a=a[::-1]
        return self.outward(a[0]*b+c[0])[0],self.outward(a[1]*b+c[1])[1]
    def sqrt_up(self,x):
        if not x:return F(0)
        lo,hi=0,0x7f7fffff
        while lo<hi:
            mid=(lo+hi+1)//2
            if dyadic(mid)**2<=x:lo=mid
            else:hi=mid-1
        if self.mode.startswith('rne'):
            midpoint=(dyadic(lo)+dyadic(lo+1))/2
            if midpoint**2<x or (midpoint**2==x and lo&1):lo+=1
        return self.outward(dyadic(lo))[1] # Rounding an already FP32 sqrt is exact.


def emulate(asset,h,mode,variant,original=False):
    from sec.pack import decode_codes
    q=decode_codes(asset.packed_codes,asset.bits,asset.d_padded)
    arithmetic=Arithmetic(mode)
    op=arithmetic
    k=(asset.d_padded+31)//32+6; ndot=asset.d_padded+31; u=F(1,2**23)
    def upward(value):
        bits=round_bits(value,'rtz')
        if dyadic(bits)<value: bits+=1
        return dyadic(bits)
    alpha=upward(k*u/(1-k*u))
    beta=upward(1/(1-k*u))
    hidden=list(map(lambda x:F(float(x)),h))
    outputs=[]
    for row in range(asset.V):
        a=[F(0)]*32; v=[(F(0),F(0))]*32
        for t in range(32):
            for j in range(t,asset.d_padded,32):
                x=hidden[j] if j<asset.d else F(0)
                coefficient=(F(0),F(0)); w=F(0)
                if j<asset.d:
                    if original:
                        w=F(float(asset.original_rows[row,j])); coefficient=(w,w)
                    else:
                        g=j//asset.group_size
                        exact=F(float(asset.scales[row,g]))*int(q[row,j])+F(float(asset.affine_biases[row,g]))
                        w=op.point(exact); coefficient=op.outward(exact)
                a[t]=op.point(w*x+a[t])
                if variant=='operation-wise':v[t]=op.ifma(coefficient,x,v[t])
        for stride in [16,8,4,2,1]:
            for t in range(stride):
                a[t]=op.point(a[t]+a[t+stride])
                if variant=='operation-wise':v[t]=op.iadd(v[t],v[t+stride])
        A=H1=delta=F(0)
        for g in range(asset.d_padded//asset.group_size):
            l1=squares=magnitude=F(0)
            for j in range(g*asset.group_size,min((g+1)*asset.group_size,asset.d)):
                x=abs(hidden[j]); l1=op.add(l1,x); squares=op.fma_up(x,x,squares)
                if original:magnitude=max(magnitude,abs(F(float(asset.original_rows[row,j]))))
            if not original:
                magnitude=op.fma_up(F((1<<asset.bits)-1),abs(F(float(asset.scales[row,g]))),abs(F(float(asset.affine_biases[row,g]))))
            H1=op.add(H1,l1); A=op.add(A,op.mul(magnitude,l1))
            if not original and asset.residual_norm_up[row,g]!=0:
                delta=op.add(delta,op.mul(F(float(asset.residual_norm_up[row,g])),op.sqrt_up(squares)))
        radius=F(0)
        if variant=='scalar-radius':
            tail=op.mul(ETA,op.add(H1,F(ndot)))
            radius=op.add(op.mul(alpha,A),op.mul(beta,tail))
            v[0]=(op.outward(a[0]-radius)[0],op.outward(a[0]+radius)[1])
        v[0]=op.iadd(v[0],(-delta,delta))
        bias=F(0) if asset.output_bias is None else F(float(asset.output_bias[row]))
        v[0]=op.iadd(v[0],(bias,bias))
        outputs.append((*v[0],a[0],radius))
    return outputs,op.operations


def check_graph_cases(mode):
    from sec.qualification_cases import fixture_cases
    from sec.oracles import CpuHeadOracle
    count=0
    for name,asset,h in fixture_cases():
        exact=CpuHeadOracle(asset).exact_dyadic_rows(h,asset.support_row_ids,asset)
        for variant in ['operation-wise','scalar-radius']:
            for fine in [False,True]:
                output,_=emulate(asset,h,mode,variant,original=fine)
                for row,value in enumerate(output):
                    assert value[0]<=exact[row]<=value[1],(name,mode,variant,row,value,exact[row])
                    score_op=Arithmetic(mode)
                    for tau in [F(1),F(1,8)]:
                        noise=(F(-3,2),F(7,4))
                        bounds=score_op.ifma(noise,tau,value[:2])
                        assert bounds[0]<=exact[row]+tau*noise[0]
                        assert exact[row]+tau*noise[1]<=bounds[1]
                    count+=1
    return count


def check_adversarial_graphs(mode):
    from dataclasses import replace
    from sec.qualification_cases import native_case
    from sec.oracles import CpuHeadOracle
    a,h=native_case(64,6,127)
    a=replace(a,scales=np.zeros_like(a.scales),affine_biases=np.full_like(a.affine_biases,1.25),
              residual_norm_up=np.zeros_like(a.residual_norm_up),original_rows=np.full_like(a.original_rows,1.25),
              output_bias=np.zeros(4,np.float32))
    count=0
    for hidden in [h,np.zeros_like(h),np.full_like(h,2**-126)]:
        exact=CpuHeadOracle(a).exact_dyadic_rows(hidden,a.support_row_ids,a)
        for variant in ['operation-wise','scalar-radius']:
            for fine in [False,True]:
                values,_=emulate(a,hidden,mode,variant,original=fine)
                for row,value in enumerate(values):
                    assert value[0]<=exact[row]<=value[1]
                    count+=1
    a,h=native_case(128,6,131)
    weights=np.zeros_like(a.original_rows)
    large=np.float32(float.fromhex('0x1.fep127'))
    weights[:,[0,32,64,96]]=[large,large,-large,-large]
    a=replace(a,original_rows=weights,output_bias=np.zeros(4,np.float32))
    sticky=0
    for variant in ['operation-wise','scalar-radius']:
        try: emulate(a,np.ones_like(h),mode,variant,original=True)
        except Saturation: sticky+=1
        else: raise AssertionError('intermediate saturation did not reject graph')
    return {'enclosures':count,'sticky':sticky}
