"""FP32 graph contract and original-logit certificates for controlled Metal.

Unsupported input values raise PreservingFallback *before conversion*. Callers
retain the same hidden state, original head and random tape for CPU refinement.
The sketch path never reads original rows; asset residual honesty is a separately
verified preparation precondition, to be bound by the asset certificate.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from fractions import Fraction
import json
import math
from pathlib import Path
import struct
import numpy as np
from sec.contracts import Array, HeadAsset, JsonMap, LogitIntervals, validate_array
from sec.intervals_cpu import exact_vector

U=Fraction(1,2**23)
ETA=Fraction(1,2**126)
FMAX=Fraction(2**24-1)*2**104
_QUALIFICATION_PATHS = {}


class PreservingFallback(ArithmeticError):
    """No certificate produced; caller owns original reads and same-tape fallback."""
    def __init__(self,reason,row_ids=(),status_words=()):
        self.reason=reason
        self.row_ids=tuple(row_ids)
        self.status_words=tuple(int(x) for x in status_words)
        super().__init__(reason)


@dataclass(frozen=True)
class NumericsContract:
    d_padded: int
    lanes: int
    K: int
    Ndot: int
    compiler_id: str = 'unbound-mathematical-contract'
    source_id: str = 'unbound-mathematical-contract'
    u: str = str(U)
    eta: str = str(ETA)
    variants: tuple[str,...] = ('operation-wise','scalar-radius')
    graph: str = 'lane j=t+32*k; masked padding FMA(0,0,a); tree strides 16,8,4,2,1; bias outward after radius'
    domain: str = 'finite FP32 normal-or-zero inputs; stored BF16 originals; sticky abs_bits>=0x7f7fffff; K*u<1; Ndot<2^24'

    @classmethod
    def for_dimension(cls,d_padded,lanes=32,*,build=None):
        if type(d_padded) is not int or d_padded<=0 or lanes!=32:
            raise ValueError('qualified graph requires d_padded>0 and exactly 32 logical lanes')
        k=(d_padded+31)//32+6
        n=d_padded+31
        if k*U>=1 or n>=2**24:
            raise PreservingFallback('graph count/constant domain')
        if build is None:
            return cls(d_padded,lanes,k,n)
        from sec.artifacts import canonical_sha256
        return cls(d_padded,lanes,k,n,canonical_sha256(build['identity']),canonical_sha256(build['identity']['sources']))


def outward_bits(bits):
    """Integer neighbor reference; signed subnormal endpoints widen to normal/zero."""
    mag=bits&0x7fffffff
    if mag>0x7f800000:
        raise PreservingFallback('NaN operation')
    if mag<0x00800000:
        return -float(ETA),float(ETA)
    if mag==0x7f800000:
        return (-math.inf,-math.inf) if bits>>31 else (math.inf,math.inf)
    lo=bits+1 if bits>>31 else bits-1
    hi=bits-1 if bits>>31 else bits+1
    if lo&0x7fffffff<0x00800000:
        lo=0x80800000 if lo>>31 else 0
    if hi&0x7fffffff<0x00800000:
        hi=0x80000000 if hi>>31 else 0x00800000
    return tuple(struct.unpack('<f',struct.pack('<I',n))[0] for n in (lo,hi))


def upward_constant(value):
    """Round a positive rational to stored FP32 with exact post-conversion check."""
    x=np.float32(float(value))
    while Fraction(float(x))<value:
        x=np.nextafter(x,np.float32(np.inf),dtype=np.float32)
    if not np.isfinite(x):
        raise PreservingFallback('constant overflow')
    return x


def _preserved_fp32(value,name,*,bf16_bits=False,bf16_only=False):
    try:
        layout=validate_array(value)
    except (TypeError,ValueError) as error:
        raise PreservingFallback(f'{name}: unsupported source array') from error
    allowed={'float32','bfloat16'} | ({'uint16'} if bf16_bits else set())
    if layout.dtype not in allowed:
        raise PreservingFallback(f'{name}: unsupported source dtype {layout.dtype}')
    if layout.dtype=='uint16':
        raw=np.asarray(value)
        # Integer shift/view before any floating computation preserves BF16 subnormals.
        value=(raw.astype(np.uint32)<<np.uint32(16)).view(np.float32)
    if isinstance(value,np.ndarray) and value.dtype==np.float32:
        words=value.view(np.uint32);magnitude=words&np.uint32(0x7fffffff)
        if np.any(magnitude>=np.uint32(0x7f800000)):
            raise PreservingFallback(f'{name}: nonfinite source')
        if np.any((magnitude>0)&(magnitude<np.uint32(0x00800000))):
            raise PreservingFallback(f'{name}: source subnormal requires preserving CPU arithmetic')
        if bf16_only and np.any(words&np.uint32(0xffff)):
            raise PreservingFallback(f'{name}: original values are not lossless BF16')
        return value
    shape=value.shape
    rows=value.reshape((-1,))
    try:
        exact=exact_vector(rows)
    except (ValueError,TypeError,OverflowError) as error:
        raise PreservingFallback(f'{name}: nonfinite/unpreserved source') from error
    if any(x and abs(x)<ETA for x in exact):
        raise PreservingFallback(f'{name}: source subnormal requires preserving CPU arithmetic')
    if any(abs(x)>FMAX for x in exact):
        raise PreservingFallback(f'{name}: outside FP32 domain')
    a=np.array([float(x) for x in exact],dtype=np.float32).reshape(shape)
    if bf16_only and np.any(a.view(np.uint32)&np.uint32(0xffff)):
        raise PreservingFallback(f'{name}: original values are not lossless BF16')
    return a


def _rows(h,asset,row_ids):
    support=set(asset.support_row_ids)
    if not row_ids or len(set(row_ids))!=len(row_ids) or any(type(i) is not int or i not in support for i in row_ids):
        raise ValueError('nonempty unique supported original row IDs required')
    if h.shape!=(asset.d,):
        raise ValueError('hidden vector must have shape [d]')
    return _preserved_fp32(h,'hidden')


def _dot_intervals(h,asset,row_ids,variant,*,original=False):
    """Unqualified internal evaluator; public admission requires the frozen record."""
    from sec.metal_backend import dispatch
    from sec.pack import decode_codes
    if variant not in ('operation-wise','scalar-radius'):
        raise ValueError('unknown arithmetic variant')
    if not original and asset.residual_representation!='fp32_norm':
        raise PreservingFallback('tagged CPU residual metadata requires preserving CPU arithmetic',row_ids)
    if asset.group_size not in (32,64) or asset.bits not in (4,6,8):
        raise PreservingFallback('unqualified packed layout',row_ids)
    hidden=_rows(h,asset,row_ids)
    c=NumericsContract.for_dimension(asset.d_padded)
    rows=list(row_ids); n=len(rows)
    bias=np.zeros(n,np.float32) if asset.output_bias is None else _preserved_fp32(asset.output_bias[rows],'output_bias')
    groups=asset.d_padded//asset.group_size
    if original:
        weights=_preserved_fp32(asset.original_rows[rows],'original',bf16_bits=True,bf16_only=True)
        packed=np.zeros((n,1),np.uint32)
        scales=affine=residual=np.zeros((n,groups),np.float32)
    else:
        packed=asset.packed_codes[rows]
        decode_codes(packed,asset.bits,asset.d_padded)
        packed=np.asarray(packed)
        scales=_preserved_fp32(asset.scales[rows],'scales')
        affine=_preserved_fp32(asset.affine_biases[rows],'affine_biases')
        residual=_preserved_fp32(asset.residual_norm_up[rows],'residual_norm_up')
        if np.any(residual<0):
            raise PreservingFallback('negative residual norm',row_ids)
        weights=np.zeros(1,np.float32) # No original-store read/copy in sketch path.
    alpha=upward_constant(c.K*U/(1-c.K*U))
    beta=upward_constant(1/(1-c.K*U))
    p=np.array([n,asset.d,asset.d_padded,asset.group_size,asset.bits,int(original),c.K,c.Ndot,
                alpha.view(np.uint32),beta.view(np.uint32),packed.shape[1]],np.uint32)
    kernel='dot_center' if variant=='scalar-radius' else 'dot_interval'
    result,status=dispatch(kernel,[p,packed,scales,affine,residual,weights,hidden,bias],[n*16,n*4],n)
    result=np.frombuffer(result,np.float32).reshape(n,4)
    status=np.frombuffer(status,np.uint32)
    if np.any(status) or not np.all(np.isfinite(result)):
        raise PreservingFallback('sticky intermediate overflow/saturation or invalid bound',tuple(row_ids[i] for i in np.flatnonzero(status)),status)
    if np.any(result[:,0]>result[:,1]):
        raise ArithmeticError('reversed Metal interval')
    return result


def _qualified_variant(qualification_id):
    from sec.metal_backend import ROOT,build_backend
    record_path=_QUALIFICATION_PATHS.get(qualification_id, ROOT/'artifacts'/'qualification'/f'{qualification_id}.json')
    if not record_path.is_file():
        raise PreservingFallback('unknown/unavailable qualification ID')
    manifest=json.loads((record_path.parent/'qualification.json').read_text())
    if manifest.get('status')!='qualified' or qualification_id not in manifest.get('qualification_ids',{}).values():
        raise PreservingFallback('qualification is not currently admitted')
    record=json.loads(record_path.read_text())
    from sec.artifacts import canonical_sha256
    identity=record['identity']
    if qualification_id != 'metal-'+canonical_sha256(identity) or record.get('status')!='qualified':
        raise PreservingFallback('invalid qualification record')
    cache,build=build_backend()
    from sec.backend_qualification import environment_identity,current_device
    if identity['environment']!=environment_identity() or identity['device']!=current_device(cache):
        raise PreservingFallback('qualification dependency/device changed')
    if identity['build_id']!=build['build_id'] or identity['build_artifacts']!=build['artifacts'] or identity['python_sources']!=_source_hashes():
        raise PreservingFallback('qualification source/compiler/environment changed')
    return identity['variant']


def sketch_dot_intervals(h: Array,asset: HeadAsset,row_ids: tuple[int,...],qualification_id: str) -> LogitIntervals:
    """Enclose ORIGINAL real logit: packed arithmetic + residual + original bias once."""
    result=_dot_intervals(h,asset,row_ids,_qualified_variant(qualification_id))
    return LogitIntervals(row_ids,result[:,0].copy(),result[:,1].copy(),qualification_id,True)


def original_dot_intervals(h: Array,asset: HeadAsset,row_ids: tuple[int,...],qualification_id: str) -> LogitIntervals:
    result=_dot_intervals(h,asset,row_ids,_qualified_variant(qualification_id),original=True)
    return LogitIntervals(row_ids,result[:,0].copy(),result[:,1].copy(),qualification_id,True)


def score_intervals(logits,noise,temperature):
    """Internal full-chain primitive, requiring already certified input endpoints."""
    from sec.metal_backend import dispatch
    z=_preserved_fp32(logits,'logit endpoints')
    g=_preserved_fp32(noise,'noise endpoints')
    tau=_preserved_fp32(temperature,'temperature')
    if z.ndim!=2 or z.shape[1]!=2 or z.shape!=g.shape or tau.shape!=(1,) or tau[0]<=0:
        raise ValueError('score requires [n,2] ordered intervals and positive [1] temperature')
    if np.any(z[:,0]>z[:,1]) or np.any(g[:,0]>g[:,1]):
        raise ValueError('reversed score inputs')
    n=len(z)
    result,status=dispatch('score_intervals',[np.array([n],np.uint32),z,g,tau],[n*8,n*4],n)
    if np.any(np.frombuffer(status,np.uint32)):
        raise PreservingFallback('score intermediate overflow/saturation')
    return np.frombuffer(result,np.float32).reshape(n,2)


def _source_hashes():
    import hashlib
    root=Path(__file__).parent
    names=['pack.py','numerics_contract.py','metal_backend.py','qualification_cases.py','intervals_cpu.py','random_tape.py','contracts.py','backend_qualification.py','oracles.py','progress.py','artifacts.py']
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def qualify_backend(config: JsonMap,out: Path) -> JsonMap:
    from sec.backend_qualification import qualify_backend as run
    return run(config,out)
