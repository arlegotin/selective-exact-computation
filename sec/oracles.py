"""Original-row rational CPU references; no rounded exponential is an exact mass."""
from __future__ import annotations

from fractions import Fraction
import struct

import numpy as np

from sec.exact_codec import encode_fraction, decode_fraction
from sec.contracts import Array, HeadAsset, Interval, LogitIntervals, validate_array
from sec.recovery_control import safe_point, InterruptedSample
from sec.progress import preserve_completed_work
from sec.intervals_cpu import (MPFR_CONTRACT, exact_dot, exact_fraction,
                               exact_vector, rational_interval)


def prepared_target_fingerprint(asset):
    """Canonical original BF16 values and exact bias, hashed only at setup.

    A residual proof belongs to these original bytes, not merely the model's
    checkpoint label. Tile conversion avoids an additional full head replica.
    Raw BF16 and losslessly expanded FP32 storage have the same fingerprint.
    """
    import hashlib
    from sec.artifacts import canonical_sha256
    original = hashlib.sha256()
    for start in range(0, asset.V, 256):
        rows = np.asarray(asset.original_rows[start:start + 256])
        if rows.dtype == np.uint16:
            words = rows
        elif rows.dtype == np.float32:
            bits = rows.view(np.uint32)
            if np.any(bits & np.uint32(0xffff)):
                raise ValueError('proof target requires lossless original BF16 values')
            words = (bits >> np.uint32(16)).astype(np.uint16)
        else:
            raise ValueError('proof target requires raw BF16 or lossless FP32 storage')
        original.update(np.ascontiguousarray(words, dtype='<u2'))
    bias_hash = None
    if asset.output_bias is not None:
        bias = hashlib.sha256()
        for start in range(0, asset.V, 256):
            for value in exact_vector(asset.output_bias[start:start + 256]):
                bias.update((str(value) + '\n').encode())
        bias_hash = bias.hexdigest()
    identity = {'original_bf16_sha256': original.hexdigest(), 'output_bias_sha256': bias_hash,
                'V': asset.V, 'd': asset.d, 'd_padded': asset.d_padded,
                'support': list(asset.support_row_ids), 'weight_sha256': asset.weight_sha256,
                'vocabulary_sha256': asset.vocabulary_sha256, 'certificate_id': asset.certificate_id}
    return 'packed-proof-target-' + canonical_sha256(identity)


class SketchDependencyUnavailable(NotImplementedError):
    """A format decoder and qualified residual/sketch evaluator are still required."""


class CpuHeadOracle:
    """Read only requested original rows; accumulate exactly on the CPU.

    uint16 original storage means raw BF16 bits, not integer-valued weights.
    float32 original storage means losslessly expanded checkpoint BF16 values.
    Explicit prepare_sketch() verifies and freezes a packed-only evaluator.
    Default construction reads originals only when a query requests them.
    """

    def __init__(self, asset: HeadAsset, *, prepare_sketch: bool = False):
        self.asset = asset
        self._support = set(asset.support_row_ids)
        self._packed_asset = None
        if prepare_sketch:
            self.prepare_sketch()
        dtype = validate_array(asset.original_rows).dtype
        if dtype not in {"uint16", "float32", "bfloat16"}:
            raise TypeError("original rows require BF16 bits or lossless FP32 expansion")

    def bind_prepared_snapshot(self, asset):
        """Bind dense refinement to its owned snapshot, with explicit adaptation.

        Custom subclasses must override this method and return an oracle bound
        to the supplied asset; silently dropping a custom reader is forbidden.
        """
        if type(self) is not CpuHeadOracle:
            raise TypeError('custom refinement oracle must override bind_prepared_snapshot')
        return CpuHeadOracle(asset)

    def require_immutable_target(self):
        """CPU coarse/fine controls require a stable original and original bias."""
        for value in (self.asset.original_rows,self.asset.output_bias):
            if value is None:continue
            root=value
            while isinstance(root,np.ndarray):
                if root.flags.writeable:
                    raise ValueError('CPU controls require immutable original/bias storage')
                if isinstance(root,np.memmap) and root.mode=='r':break
                root=root.base
            else:
                if not isinstance(root,bytes):
                    raise ValueError('CPU controls require immutable bytes or a read-only checkpoint mapping')

    def _validate(self, h: Array, row_ids: tuple[int, ...], asset: HeadAsset) -> tuple[Fraction, ...]:
        owner=getattr(self,'_prepared_runtime_owner',None)
        if owner is not None and owner.handle is None:
            raise ValueError('prepared snapshot runtime is closed')
        if asset is not self.asset:
            raise ValueError("oracle is bound to a different head asset")
        if len(set(row_ids)) != len(row_ids) or any(type(i) is not int or i < 0 or i >= asset.V or i not in self._support for i in row_ids):
            raise ValueError("expected unique original row IDs in the asset support")
        hidden = exact_vector(h)
        if len(hidden) != asset.d:
            raise ValueError("hidden vector must have shape [d]")
        return hidden

    def _row(self, row_id: int) -> Array:
        row = self.asset.original_rows[row_id]
        if validate_array(self.asset.original_rows).dtype == "uint16":
            # Shift raw BF16 bits into IEEE binary32; conversion is bit-exact,
            # including signed zero and nonzero BF16 subnormals.
            if type(row).__module__.split(".")[0] == "mlx":
                row = np.asarray(row.tolist(), dtype=np.uint16)
            return (np.asarray(row, dtype=np.uint32) << np.uint32(16)).view(np.float32)
        return row

    def exact_dyadic_rows(self, h: Array, row_ids: tuple[int, ...], asset: HeadAsset) -> dict[int, Fraction]:
        hidden = self._validate(h, row_ids, asset)
        result = {}
        try:
            for row_id in row_ids:
                bias = Fraction(0) if asset.output_bias is None else exact_vector(asset.output_bias[row_id:row_id + 1])[0]
                result[row_id] = exact_dot(self._row(row_id), hidden, bias)
                safe_point()
            return result
        except (MemoryError, InterruptedSample) as error:
            # The batch remains one call. Earlier exact rows are complete even
            # if a later bias read, row decode, or dot cannot allocate memory.
            preserve_completed_work(error, exact_rows=result)
            raise

    def original_intervals(self, h: Array, row_ids: tuple[int, ...], asset: HeadAsset) -> LogitIntervals:
        values = self.exact_dyadic_rows(h, row_ids, asset)
        lower = np.array([values[i] for i in row_ids], dtype=object)
        upper = lower.copy()
        return LogitIntervals(row_ids, lower, upper, "cpu-original-rational-v1", True)

    def prepare_sketch(self):
        """Offline/preparation boundary: prove every group once, freeze payloads.

        Verification scans originals here, never in sketch_intervals. Include
        this work and the immutable packed snapshots in setup/byte accounting.
        """
        from dataclasses import replace
        from sec.certificates import verify_certificates, _immutable
        target = prepared_target_fingerprint(self.asset)
        self.certificate_verification = verify_certificates(self.asset)
        packed = replace(self.asset,
            packed_codes=_immutable(self.asset.packed_codes),
            scales=_immutable(self.asset.scales), affine_biases=_immutable(self.asset.affine_biases),
            residual_norm_up=_immutable(self.asset.residual_norm_up))
        self.seal_prepared_sketch(packed, target)

    def seal_prepared_sketch(self, packed_asset, verified_target):
        """Seal a verified context against the target captured BEFORE its proof.

        Custom proof producers must explicitly call this after verification;
        an existing unbound `_packed_asset` is never retroactively trusted.
        """
        if prepared_target_fingerprint(packed_asset) != verified_target:
            raise ValueError('residual proof target changed during preparation')
        self._packed_asset = packed_asset
        self._packed_target_fingerprint = verified_target

    def require_prepared_target(self, asset):
        """Validate reused proof against a source/owned target at setup only."""
        owner = getattr(self, '_prepared_runtime_owner', None)
        if owner is not None:
            owner.require_open()
        expected = getattr(self, '_packed_target_fingerprint', None)
        if self._packed_asset is None or expected is None:
            raise ValueError('prepared residual proof lacks explicit target binding')
        if prepared_target_fingerprint(asset) != expected:
            raise ValueError('prepared residual proof target binding mismatch')
        return expected

    def packed_exact_rows(self, h, row_ids, asset):
        """Exact packed-only refinement, returning only certified zero-rho rows."""
        if self._packed_asset is None:return {}
        hidden=self._validate(h,row_ids,asset)
        from sec.pack import decode_codes
        a=self._packed_asset; result={}
        try:
            for i in row_ids:
                if np.any(a.residual_norm_up[i]!=0):continue
                codes=decode_codes(a.packed_codes[i:i+1],a.bits,a.d_padded)[0]
                scales=exact_vector(a.scales[i]);biases=exact_vector(a.affine_biases[i])
                z=sum((scales[j//a.group_size]*int(codes[j])+biases[j//a.group_size])*hidden[j] for j in range(a.d))
                result[i]=z+(Fraction(0) if a.output_bias is None else exact_vector(a.output_bias[i:i+1])[0])
            return result
        except (MemoryError, InterruptedSample) as error:
            preserve_completed_work(error,exact_rows=result)
            raise

    def sketch_intervals(self, h: Array, asset: HeadAsset) -> LogitIntervals:
        if self._packed_asset is None:
            raise SketchDependencyUnavailable("prepare_sketch must verify and freeze saved residual certificates before sampling")
        hidden=self._validate(h,(),asset)
        # The bounded fast path accepts exact FP32 source values. Higher source
        # precision/range remains preserving via rational/directed MPFR below.
        try:
            with np.errstate(over='ignore',under='ignore'):
                converted=np.array([float(x) for x in hidden],dtype=np.float32)
        except OverflowError:
            return _packed_rational(self._packed_asset,hidden)
        from sec.certificates import qualify_host
        if qualify_host()['qualified'] and all(np.isfinite(x) and Fraction(float(x))==v for x,v in zip(converted,hidden)):
            return _packed_fp64(self._packed_asset,converted)
        return _packed_rational(self._packed_asset,hidden)



class RealHeadLogMassOracle:
    """Refine (exact original dot + output bias)/exact FP32 tau - shared_shift.

    Construction captures the exact hidden vector; construction and all row
    evaluation are state-dependent CPU work and must be included in sampling
    cost. No exponentiation or finite mass substitution occurs here.
    """

    def __init__(self, h: Array, asset: HeadAsset, temperature_f32_bits: int,
                 shared_shift: Fraction = Fraction(0), *, prepare_sketch: bool = False,
                 head_oracle: CpuHeadOracle | None = None):
        if type(temperature_f32_bits) is not int or not 0 < temperature_f32_bits < 0x7F800000:
            raise ValueError("temperature bits must encode a positive finite FP32")
        self.temperature_f32_bits = temperature_f32_bits
        self.temperature = exact_fraction(struct.unpack("!f", struct.pack("!I", temperature_f32_bits))[0])
        self.shared_shift = exact_fraction(shared_shift)
        self.numerical_contract = dict(MPFR_CONTRACT)
        if head_oracle is not None and (head_oracle.asset is not asset or prepare_sketch):
            raise ValueError("prepared head oracle must match asset; preparation is separate")
        self.head_oracle = head_oracle if head_oracle is not None else CpuHeadOracle(asset,prepare_sketch=prepare_sketch)
        self.asset = asset
        self.h = self.head_oracle._validate(h, (), asset)

    def new_draw(self, cache=None):
        """Start a fresh per-sample exact-row cache, or resume a saved one."""
        return _RealHeadDraw(self, {} if cache is None else cache)

    def log_mass_interval(self, row_id: int, precision_bits: int) -> Interval:
        return self.new_draw().log_mass_interval(row_id,precision_bits)


class _RealHeadDraw:
    """Original exact rows cached only within one draw and its checkpoint."""
    def __init__(self, source, cache):
        self.source, self.cache = source, cache

    def log_mass_interval(self, row_id, precision_bits):
        key = str(row_id)
        if key not in self.cache:
            s = self.source
            packed=s.head_oracle.packed_exact_rows(s.h,(row_id,),s.asset)
            try:
                z=packed[row_id] if row_id in packed else s.head_oracle.exact_dyadic_rows(s.h,(row_id,),s.asset)[row_id]
            except (MemoryError, InterruptedSample) as error:
                from sec.progress import completed_work
                values = completed_work(error).exact_rows
                if row_id in values:
                    z = values[row_id]
                    self.cache[key]={'value':encode_fraction(z/s.temperature-s.shared_shift),'source':'original'}
                raise
            self.cache[key]={'value':encode_fraction(z/s.temperature-s.shared_shift),'source':'packed' if row_id in packed else 'original'}
        entry=self.cache[key]
        return rational_interval(decode_fraction(entry['value'] if isinstance(entry,dict) else entry),precision_bits)


def _directed_tree(values, direction):
    values=np.asarray(values,dtype=np.float64)
    width=1<<(values.shape[-1]-1).bit_length()
    if width!=values.shape[-1]:values=np.pad(values,[(0,0)]*(values.ndim-1)+[(0,width-values.shape[-1])])
    while values.shape[-1]>1:
        values=np.nextafter(np.add(values[...,0::2],values[...,1::2]),direction)
    return values[...,0]


def _packed_fp64(asset,h):
    """Separate directed FP64 operations; no BLAS/FMA/reassociation proof gap."""
    from sec.pack import decode_codes
    a=asset;hp=np.pad(h.astype(np.float64),(0,a.d_padded-a.d))
    hg=hp.reshape(-1,a.group_size)
    hn=np.nextafter(np.sqrt(_directed_tree(np.multiply(hg,hg),np.inf)),np.inf)
    hn[np.all(hg==0,axis=1)]=0
    lows=[];highs=[]
    for start in range(0,a.V,256):
        stop=min(start+256,a.V)
        codes=decode_codes(a.packed_codes[start:stop],a.bits,a.d_padded).reshape(stop-start,-1,a.group_size)
        s=a.scales[start:stop].astype(np.float64)[...,None];b=a.affine_biases[start:stop].astype(np.float64)[...,None]
        t=np.multiply(s,codes.astype(np.float64)) # exact FP32 * uint8
        center=np.add(t,b)
        clo=np.nextafter(center,-np.inf);chi=np.nextafter(center,np.inf)
        lo=np.nextafter(np.multiply(np.where(hg>=0,clo,chi),hg),-np.inf)
        hi=np.nextafter(np.multiply(np.where(hg>=0,chi,clo),hg),np.inf)
        lo=_directed_tree(lo.reshape(stop-start,-1),-np.inf)
        hi=_directed_tree(hi.reshape(stop-start,-1),np.inf)
        product=np.nextafter(np.multiply(a.residual_norm_up[start:stop].astype(np.float64),hn),np.inf)
        product[(a.residual_norm_up[start:stop]==0)|(hn[None,:]==0)]=0
        eps=_directed_tree(product,np.inf)
        eps[np.all(product==0,axis=1)]=0
        lo=np.nextafter(np.subtract(lo,eps),-np.inf);hi=np.nextafter(np.add(hi,eps),np.inf)
        if a.output_bias is not None:
            bias=a.output_bias[start:stop].astype(np.float64)
            lo=np.nextafter(np.add(lo,bias),-np.inf);hi=np.nextafter(np.add(hi,bias),np.inf)
        lows.append(lo);highs.append(hi)
    ids=a.support_row_ids
    return LogitIntervals(ids,np.concatenate(lows)[list(ids)],np.concatenate(highs)[list(ids)],'cpu-directed-fp64-packed-v1',True)


def _packed_rational(a,hidden):
    import gmpy2
    from sec.intervals_cpu import _directed
    from sec.pack import decode_codes
    hp=hidden+(Fraction(0),)*(a.d_padded-a.d)
    norms=[_directed(sum(x*x for x in hp[g:g+a.group_size]),128,gmpy2.RoundUp,gmpy2.sqrt)
           for g in range(0,a.d_padded,a.group_size)]
    lo=[];hi=[]
    for i in a.support_row_ids:
        codes=decode_codes(a.packed_codes[i:i+1],a.bits,a.d_padded)[0]
        scales=exact_vector(a.scales[i]);biases=exact_vector(a.affine_biases[i])
        z=sum((scales[j//a.group_size]*int(codes[j])+biases[j//a.group_size])*hp[j] for j in range(a.d_padded))
        eps=sum(r*n for r,n in zip(exact_vector(a.residual_norm_up[i]),norms))
        if a.output_bias is not None:z+=exact_vector(a.output_bias[i:i+1])[0]
        lo.append(z-eps);hi.append(z+eps)
    return LogitIntervals(a.support_row_ids,np.array(lo,dtype=object),np.array(hi,dtype=object),'cpu-packed-rational-mpfr-v1',True)
