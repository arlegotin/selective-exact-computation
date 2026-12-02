"""Explicitly approximate Q4/Q6/Q8 full-softmax controls on unchanged states."""
import hashlib
import struct
import numpy as np
from fractions import Fraction as F
from sec.contracts import SampleResult
from sec.config import temperature_route
from sec.pack import decode_codes


class ApproximateHead:
    guarantee='empirical_only'
    def __init__(self,method_id,asset,config,oracle):
        if int(method_id.removeprefix('approx_q')) != asset.bits:
            raise ValueError('approximate control packed width mismatch')
        oracle.require_immutable_target()
        if getattr(oracle,'_packed_asset',None) is None: oracle.prepare_sketch()
        self.method_id,self.asset,self.config,self.oracle=method_id,asset,dict(config),oracle
        packed=oracle._packed_asset
        import mlx.core as mx
        self.codes=mx.array(packed.packed_codes);self.scales=mx.array(packed.scales);self.biases=mx.array(packed.affine_biases)
        self.output_bias=None if asset.output_bias is None else mx.array(asset.output_bias)
        mx.eval(self.codes,self.scales,self.biases);mx.synchronize()
        self.compiled=config.get('compiled',True)
        def projection(h):
            return mx.quantized_matmul(h,self.codes,self.scales,self.biases,transpose=True,
                                       group_size=asset.group_size,bits=asset.bits)
        self.projection=mx.compile(projection) if self.compiled else projection
    def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
        temperature_route(temperature_f32_bits)
        if temperature_f32_bits != self.config.get('temperature_f32_bits',0x3f800000): raise ValueError('temperature target mismatch')
        if h.shape!=(self.asset.d,): raise ValueError('hidden shape mismatch')
        import mlx.core as mx
        # Transfer, padding, projection, RNG and scalar evaluation are all timed.
        state=mx.array(h,dtype=mx.float32).reshape(1,-1)
        if self.asset.d_padded!=self.asset.d: state=mx.pad(state,[(0,0),(0,self.asset.d_padded-self.asset.d)])
        logits=self.projection(state).reshape(-1)
        if self.output_bias is not None: logits=logits+self.output_bias
        temperature=struct.unpack('>f',struct.pack('>I',temperature_f32_bits))[0]
        key=mx.array(struct.unpack('>II',hashlib.sha256(f'sec-native-v1|{rng_seed}|{sample_id}'.encode()).digest()[:8]),dtype=mx.uint32)
        token=mx.random.categorical(logits/temperature,key=key)
        mx.eval(token);value=int(token.item())
        return SampleResult(value,'native_finite',self.guarantee,None,
            {'method_id':self.method_id,'target_class':'approximate_quantized_head','target':'finite MLX affine quantized-head categorical; original BF16 body/h/support unchanged',
             'real_head_certificate':False,'bits':self.asset.bits,'group_size':self.asset.group_size,
             'sampling_arithmetic':'MLX FP32 quantized matmul and finite categorical'},None)
    def synchronize(self):
        import mlx.core as mx
        mx.synchronize()
    def resume(self,result,h):
        if not result.resume_state or result.resume_state.get('phase')!='not_entered': raise ValueError('only original pre-call identity can replay')
        identity=result.resume_state['identity']
        return self.sample(h,identity['sample_id'],identity['rng_seed'],identity['temperature_f32_bits'])


def _integer_grid(values):
    """Exact float32 values as Python integers times one shared power of two."""
    values=np.asarray(values,dtype=np.float32);words=values.view(np.uint32)
    exponents=((words>>23)&255).astype(np.int32)
    if np.any(exponents==255): raise ValueError('finite projection inputs required')
    mantissas=(words&0x7fffff).astype(np.int64)
    mantissas=np.where(exponents==0,mantissas,mantissas+(1<<23))
    powers=np.where(exponents==0,-149,exponents-150)
    minimum=int(powers[mantissas!=0].min()) if np.any(mantissas) else 0
    flat=[(-1 if int(word)>>31 else 1)*int(mantissa)*(1<<int(power-minimum)) if mantissa else 0
          for word,mantissa,power in zip(words.flat,mantissas.flat,powers.flat)]
    return np.array(flat,dtype=object).reshape(values.shape),minimum


def exact_projection(asset,h):
    """Evaluation-only tiled integer superaccumulation of both real heads.

    No floating projection error and no full reconstructed head allocation.
    This expensive evaluator is never used as a sampler's hidden preprocessing.
    """
    hidden,hpower=_integer_grid(h)
    padded=np.pad(hidden,(0,asset.d_padded-asset.d))
    original=[];approximate=[]
    for start in range(0,asset.V,128):
        stop=min(start+128,asset.V)
        raw=np.asarray(asset.original_rows[start:stop])
        values=(raw.astype(np.uint32)<<16).view(np.float32) if raw.dtype==np.uint16 else raw
        integers,power=_integer_grid(values)
        logits=integers@hidden
        codes=decode_codes(asset.packed_codes[start:stop],asset.bits,asset.d_padded).astype(object)
        metadata=np.stack([asset.scales[start:stop],asset.affine_biases[start:stop]])
        affine,apower=_integer_grid(metadata)
        reconstruction=codes*np.repeat(affine[0],asset.group_size,axis=1)+np.repeat(affine[1],asset.group_size,axis=1)
        quantized=reconstruction@padded
        for j,(x,y) in enumerate(zip(logits,quantized)):
            bias=F(0) if asset.output_bias is None else F(float(asset.output_bias[start+j]))
            original.append(F(int(x))*F(2)**(power+hpower)+bias)
            approximate.append(F(int(y))*F(2)**(apower+hpower)+bias)
    return original,approximate
