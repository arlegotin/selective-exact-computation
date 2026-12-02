"""Every-group proofs for frozen MLX affine bytes and atomic tiled assets.

FP32 coefficients times small integer codes and FP32 bound squares are exact
in binary64. Explicit directed trees enclose the residual sum; ambiguous
comparisons use the common 2**-149 integer lattice. See numerics_contract.md.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import platform
import struct
import time

import numpy as np

from sec.artifacts import canonical_sha256, publish_atomic
from sec.assets import file_sha256, save_json, verify_file, verify_manifest
from sec.contracts import HeadAsset, JsonMap
from sec.pack import decode_codes

ALGORITHM = 'directed-fp64-tree-integer-lattice-v1'


def certify_group(original: tuple[Fraction, ...], decoded: tuple[Fraction, ...],
                  proposed_bound: Fraction) -> bool:
    if len(original) != len(decoded) or not original:
        raise ValueError('nonempty matching groups required')
    return proposed_bound >= 0 and proposed_bound**2 >= sum((w-c)**2 for w,c in zip(original,decoded))


def qualify_host() -> JsonMap:
    """Sanity qualification of the declared IEEE/RNE contract, not its proof."""
    tiny = np.nextafter(np.float64(0), np.float64(1))
    checks = [np.finfo(np.float64).nmant == 52, tiny.view(np.uint64) == 1,
              np.nextafter(np.float64(1), np.inf) == 1+2**-52,
              np.add(np.float64(1), np.float64(2**-53)) == 1,
              np.subtract(np.float64(1), np.float64(2**-53)) == 1-2**-53,
              np.multiply(np.float64(2**-149), np.float64(2**-149)) == 2**-298]
    return {'algorithm':ALGORITHM,'qualified':bool(all(checks)), 'numpy':np.__version__,
            'machine':platform.machine(),'platform':platform.platform(),
            'contract':'IEEE binary64 separate correctly-rounded RNE add/sub/mul; correctly-rounded nextafter; no reassociation',
            'fallback':'exact integer lattice for every group when host qualification fails'}


def _lattice(value) -> int:
    word = int(np.asarray(value,dtype=np.float32).view(np.uint32))
    exponent, fraction = (word >> 23)&255, word&0x7fffff
    if exponent == 255:
        raise ValueError('nonfinite affine input')
    n = fraction if exponent == 0 else ((1<<23)|fraction) << (exponent-1)
    return -n if word>>31 else n


def _squared_integer(w,q,s,b) -> int:
    scale, bias = _lattice(s), _lattice(b)
    return sum((_lattice(x)-scale*int(code)-bias)**2 for x,code in zip(w,q))


def _inputs(original,codes,scales,biases):
    w,q,s,b = map(np.asarray,(original,codes,scales,biases))
    if w.dtype != np.float32 or s.dtype != np.float32 or b.dtype != np.float32 or q.dtype != np.uint8:
        raise TypeError('FP32 originals/affine metadata and uint8 decoded codes required')
    if w.ndim != 2 or q.shape != w.shape or s.ndim != 2 or s.shape != b.shape or s.shape[0] != w.shape[0] or not s.shape[1] or w.shape[1]%s.shape[1]:
        raise ValueError('invalid group shapes')
    g = w.shape[1]//s.shape[1]
    if g not in (32,64) or not all(np.isfinite(a).all() for a in (w,s,b)):
        raise ValueError('finite group32/64 inputs required')
    return w.reshape(*s.shape,g),q.reshape(*s.shape,g),s,b


def _upper_and_zero(w,q,s,b):
    t=np.multiply(s.astype(np.float64)[...,None],q.astype(np.float64))
    w=w.astype(np.float64); b=b.astype(np.float64)[...,None]
    r=np.subtract(w,t)
    lo=np.nextafter(np.subtract(np.nextafter(r,-np.inf),b),-np.inf)
    hi=np.nextafter(np.subtract(np.nextafter(r,np.inf),b),np.inf)
    m=np.maximum(np.abs(lo),np.abs(hi))
    with np.errstate(under='ignore'):
        u=np.nextafter(np.multiply(m,m),np.inf)
    while u.shape[-1]>1:
        u=np.nextafter(np.add(u[...,0::2],u[...,1::2]),np.inf)
    # Knuth TwoSum: exact t+b == c+err, with separate RNE operations.
    c=np.add(t,b); z=np.subtract(c,t)
    err=np.add(np.subtract(t,np.subtract(c,z)),np.subtract(b,z))
    zero=np.all((c==w)&(err==0),axis=-1)
    return u[...,0],zero


def verify_residual_bounds(original,codes,scales,biases,rho) -> JsonMap:
    w,q,s,b=_inputs(original,codes,scales,biases)
    rho=np.asarray(rho)
    if rho.shape != s.shape or rho.dtype not in (np.dtype('float32'),np.dtype('float64')) or not np.isfinite(rho).all() or np.any(rho<0):
        raise ValueError('invalid saved residual norm')
    qualified=qualify_host()['qualified']
    upper,zero=_upper_and_zero(w,q,s,b) if qualified else (np.zeros(s.shape),np.zeros(s.shape,dtype=bool))
    if qualified:
        square=np.multiply(rho.astype(np.float64),rho.astype(np.float64))
        # FP64 rho squares need downward rounding; FP32 rho squares are exact.
        if rho.dtype==np.float64: square=np.nextafter(square,-np.inf)
        accepted=(square>=upper)|zero
    else:
        accepted=np.zeros(s.shape,dtype=bool)
    fallback=0
    for i,j in np.argwhere(~accepted):
        fallback+=1
        n=_squared_integer(w[i,j],q[i,j],s[i,j],b[i,j])
        r=Fraction(float(rho[i,j]))
        if r*r < Fraction(n,1<<298):
            raise ValueError(f'false residual bound at row/group {i}/{j}')
    return {'groups':int(s.size),'interval_passes':int(np.sum(accepted&~zero)),
            'exact_fallbacks':fallback,'zero_witnesses':int(np.sum(zero)),
            'cpu_only_groups':int(rho.size if rho.dtype==np.float64 else np.sum((rho>0)&(rho<np.finfo(np.float32).tiny)))}


def propose_residual_bounds(original,codes,scales,biases):
    w,q,s,b=_inputs(original,codes,scales,biases)
    upper,zero=_upper_and_zero(w,q,s,b)
    candidate=np.sqrt(upper)
    with np.errstate(over='ignore'):
        rho=candidate.astype(np.float32)
    tag='fp32_norm'
    if not np.isfinite(rho).all():
        rho=candidate.astype(np.float64);tag='cpu_norm_f64'
    # A proposal is not a certificate. Raise saved values with exact checks.
    rho[zero]=0
    qualified=qualify_host()['qualified']
    if not qualified:
        zero[:]=False
    if qualified:
        while True:
            squares=np.multiply(rho.astype(np.float64),rho.astype(np.float64))
            if rho.dtype==np.float64: squares=np.nextafter(squares,-np.inf)
            short=(squares<upper)&~zero
            if not np.any(short):break
            rho[short]=np.nextafter(rho[short],rho.dtype.type(np.inf))
    else:
        for i,j in np.argwhere(~zero):
            n=_squared_integer(w[i,j],q[i,j],s[i,j],b[i,j])
            while Fraction(float(rho[i,j]))**2 < Fraction(n,1<<298):
                rho[i,j]=np.nextafter(rho[i,j],rho.dtype.type(np.inf))
            if n==0:rho[i,j]=0
    stats=verify_residual_bounds(original,codes,scales,biases,rho)
    return rho,tag,stats


def _expand(original):
    if original.dtype != np.uint16:
        raise TypeError('raw BF16 checkpoint words required')
    return (original.astype(np.uint32)<<np.uint32(16)).view(np.float32)


def _read_original(model_manifest: Path):
    manifest=json.loads(Path(model_manifest).read_text())
    if manifest.get('status')!='verified': raise ValueError('verified checkpoint manifest required')
    verify_manifest(manifest)
    if manifest['weight_sha256']!=manifest['files']['model.safetensors']['sha256']:
        raise ValueError('checkpoint manifest target hash mismatch')
    checkpoint=Path(manifest['directory'])/'model.safetensors'
    with checkpoint.open('rb') as handle:
        size=struct.unpack('<Q',handle.read(8))[0]; header=json.loads(handle.read(size))
    tensor=header['model.embed_tokens.weight']
    if tensor['dtype']!='BF16' or tensor['shape']!=[manifest['V'],manifest['d']]:
        raise ValueError('original BF16 head shape mismatch')
    config=json.loads((Path(manifest['directory'])/'config.json').read_text())
    if not config.get('tie_word_embeddings') or 'lm_head.weight' in header or 'lm_head.bias' in header:
        raise ValueError('expected pinned tied head without output bias')
    start,stop=tensor['data_offsets']
    if stop-start!=2*manifest['V']*manifest['d']: raise ValueError('invalid BF16 tensor storage')
    rows=np.memmap(checkpoint,mode='r',dtype='<u2',offset=8+size+start,shape=tuple(tensor['shape']))
    identity={'model_revision':manifest['revision'],'weight_sha256':manifest['weight_sha256'],
              'vocabulary_sha256':manifest['files']['tokenizer.json']['sha256'],
              'source_dtype':'bfloat16','V':manifest['V'],'d':manifest['d'],
              'tensor':'model.embed_tokens.weight','tensor_sha256':hashlib.sha256(rows).hexdigest(),
              'original_model_tensor_bytes':sum(v['data_offsets'][1]-v['data_offsets'][0] for k,v in header.items() if k!='__metadata__'),
              'tied_identity':True,'output_bias':None,'checkpoint_manifest_sha256':file_sha256(model_manifest)}
    return rows,identity


def _native_quantize(w,bits,group):
    import mlx.core as mx
    packed,s,b=mx.quantize(mx.array(w),group_size=group,bits=bits)
    mx.eval(packed,s,b);mx.synchronize()
    return np.array(packed),np.array(s),np.array(b),{'implementation':'mlx.core.quantize affine',
            'input_dtype':'float32 exact BF16 expansion','emitted_metadata_dtype':str(s.dtype)}


def _binding():
    packages={}
    for name in ('numpy','mlx'):
        d=importlib.metadata.distribution(name)
        packages[name]={'version':d.version,'RECORD_sha256':hashlib.sha256(d.read_text('RECORD').encode()).hexdigest()}
    return {'sources':{str(p):file_sha256(p) for p in map(Path,('sec/certificates.py','sec/pack.py','sec/contracts.py','sec/artifacts.py'))},'packages':packages,'host':qualify_host()}


def _publish_tile(path,arrays):
    buffer=io.BytesIO();np.savez(buffer,**arrays);payload=buffer.getvalue();digest=hashlib.sha256(payload).hexdigest()
    # Orphan payloads have no completed-work status. Deterministic recomputation
    # must match; a committed corrupt payload is rejected by the resume reader.
    if path.exists(): verify_file(path,digest,len(payload))
    else: publish_atomic(path,payload,digest)
    return {'path':path.name,'sha256':digest,'bytes':len(payload)}


def _read_tile(root,record):
    path=root/record['path']
    if path.parent!=root or path.name!=record['path']: raise ValueError('invalid tile path')
    verify_file(path,record['sha256'],record['bytes'])
    with np.load(path,allow_pickle=False) as archive:
        if set(archive.files)!={'packed','scales','biases','rho'}:raise ValueError('invalid tile members')
        return {key:archive[key] for key in archive.files}


def _coverage(records,V,tile_rows,complete=False):
    seen=set()
    for r in records:
        start,stop=r['start'],r['stop']
        if type(start)!=int or start%tile_rows or stop!=min(start+tile_rows,V) or not 0<=start<stop<=V or start in seen:
            raise ValueError('overlapping/invalid tile row coverage')
        seen.add(start)
    if complete and seen!=set(range(0,V,tile_rows)):raise ValueError('incomplete certificate coverage')
    return seen


def _check_tile(arrays,original,identity,record):
    V,d=original.shape;g=identity['group_size'];dp=identity['d_padded']
    for key in ('scales','biases','rho'):
        if arrays[key].shape!=(V,dp//g):raise ValueError('invalid saved metadata shape')
    if arrays['scales'].dtype!=np.float32 or arrays['biases'].dtype!=np.float32:raise ValueError('invalid saved affine dtype')
    if arrays['rho'].dtype!=np.dtype({'fp32_norm':'float32','cpu_norm_f64':'float64'}[record['residual_representation']]):raise ValueError('residual representation mismatch')
    w=np.pad(_expand(original),((0,0),(0,dp-d)))
    codes=decode_codes(arrays['packed'],identity['bits'],dp)
    if len(codes)!=V:raise ValueError('invalid saved row count')
    return verify_residual_bounds(w,codes,arrays['scales'],arrays['biases'],arrays['rho'])


def build_sketch(model_manifest: Path,config: JsonMap,out: Path) -> HeadAsset:
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    original,target=_read_original(model_manifest)
    bits,group=config['method']['bits'],config['method']['group_size']
    if bits not in (4,6,8) or group not in (32,64):raise ValueError('unsupported affine layout')
    tile_rows=config.get('build',config['method'].get('asset_build',{})).get('tile_rows',256)
    if type(tile_rows)!=int or tile_rows<=0:raise ValueError('positive tile capacity required')
    identity={**target,'bits':bits,'group_size':group,'d_padded':((target['d']+group-1)//group)*group,
              'tile_rows':tile_rows,'config_sha256':canonical_sha256(config),'binding':_binding(),
              'padding':'original exact zero; all padded residual terms certified',
              'storage':'little-endian C order uint32 tight rows; zero unused high bits; FP32 affine metadata',
              'support':'all original vocabulary rows in original order'}
    path=out/'manifest.json';started=time.perf_counter()
    if path.exists():
        record=json.loads(path.read_text())
        if record['identity']!=identity:raise ValueError('immutable sketch source/config identity changed')
        if record.get('status') not in ('building','complete'):
            raise ValueError('invalid saved sketch status')
        if record['status']=='complete':
            expected='residual-'+canonical_sha256({'identity':identity,'tiles':record['tiles']})
            if record.get('certificate_id')!=expected:
                raise ValueError('invalid completed certificate identity')
        elif 'certificate_id' in record:
            raise ValueError('unfinished sketch cannot carry a completed certificate identity')
    else:record={'schema_version':1,'status':'building','identity':identity,'model_manifest':str(model_manifest),'tiles':[]}
    done=_coverage(record['tiles'],target['V'],tile_rows,complete=record['status']=='complete')
    for tile in record['tiles']:
        arrays=_read_tile(out,tile)
        _check_tile(arrays,original[tile['start']:tile['stop']],identity,tile)
    if record['status']=='complete':
        # A completed artifact is immutable, including its serialized JSON.
        return load_sketch(path,original=original)
    for start in range(0,target['V'],tile_rows):
        if start in done:continue
        stop=min(start+tile_rows,target['V']);w=np.pad(_expand(original[start:stop]),((0,0),(0,identity['d_padded']-target['d'])))
        packed,s,b,quantizer=_native_quantize(w,bits,group)
        rho,tag,stats=propose_residual_bounds(w,decode_codes(packed,bits,identity['d_padded']),s,b)
        tile={'start':start,'stop':stop,'residual_representation':tag,'quantizer':quantizer}
        tile.update(_publish_tile(out/f'tile-{start:08d}-{stop:08d}.npz',{'packed':packed,'scales':s,'biases':b,'rho':rho}))
        # Re-read and prove the actual serialized bytes BEFORE committing record.
        tile['proof']=_check_tile(_read_tile(out,tile),original[start:stop],identity,tile)
        record['tiles'].append(tile);record['tiles'].sort(key=lambda x:x['start'])
        save_json(path,record)
    _coverage(record['tiles'],target['V'],tile_rows,True)
    record['status']='complete'
    record['certificate_id']='residual-'+canonical_sha256({'identity':identity,'tiles':record['tiles']})
    record.setdefault('build_elapsed_seconds',time.perf_counter()-started)
    save_json(path,record)
    return load_sketch(path,original=original)


def _immutable(array):
    return np.frombuffer(array.tobytes(order='C'),dtype=array.dtype).reshape(array.shape)


def load_sketch(path: Path,*,original=None) -> HeadAsset:
    path=Path(path);record=json.loads(path.read_text());identity=record['identity']
    if record['status']!='complete' or record['certificate_id']!='residual-'+canonical_sha256({'identity':identity,'tiles':record['tiles']}):raise ValueError('invalid certificate manifest identity')
    _coverage(record['tiles'],identity['V'],identity['tile_rows'],True)
    if original is None:
        original,target=_read_original(Path(record['model_manifest']))
        if any(identity.get(k)!=v for k,v in target.items()):raise ValueError('original target identity mismatch')
    tiles=[_read_tile(path.parent,t) for t in record['tiles']]
    arrays={key:_immutable(np.concatenate([t[key] for t in tiles],axis=0)) for key in ('packed','scales','biases','rho')}
    tag='fp32_norm' if arrays['rho'].dtype==np.float32 else 'cpu_norm_f64'
    return HeadAsset(model_revision=identity['model_revision'],weight_sha256=identity['weight_sha256'],
        vocabulary_sha256=identity['vocabulary_sha256'],V=identity['V'],d=identity['d'],d_padded=identity['d_padded'],
        source_dtype='bfloat16',packed_codes=arrays['packed'],scales=arrays['scales'],affine_biases=arrays['biases'],
        residual_norm_up=arrays['rho'],group_size=identity['group_size'],bits=identity['bits'],original_rows=original,
        output_bias=None,certificate_id=record['certificate_id'],support_row_ids=tuple(range(identity['V'])),
        manifest_path=path,residual_representation=tag)


def verify_certificates(asset: HeadAsset) -> JsonMap:
    record=json.loads(asset.manifest_path.read_text());identity=record['identity']
    expected='residual-'+canonical_sha256({'identity':identity,'tiles':record['tiles']})
    if record['status']!='complete' or record['certificate_id']!=expected or asset.certificate_id!=expected:raise ValueError('certificate hash mismatch')
    if (asset.V,asset.d,asset.d_padded,asset.bits,asset.group_size,asset.weight_sha256,asset.vocabulary_sha256,asset.model_revision)!=(identity['V'],identity['d'],identity['d_padded'],identity['bits'],identity['group_size'],identity['weight_sha256'],identity['vocabulary_sha256'],identity['model_revision']):raise ValueError('asset target identity mismatch')
    if asset.output_bias is not None or asset.support_row_ids!=tuple(range(asset.V)):raise ValueError('asset support/output bias differs from certificate')
    _coverage(record['tiles'],asset.V,identity['tile_rows'],True)
    totals={key:0 for key in ('groups','interval_passes','exact_fallbacks','zero_witnesses','cpu_only_groups')}
    for tile in record['tiles']:
        start,stop=tile['start'],tile['stop'];arrays=_read_tile(asset.manifest_path.parent,tile)
        for key,array in (('packed',asset.packed_codes),('scales',asset.scales),('biases',asset.affine_biases),('rho',asset.residual_norm_up)):
            if array[start:stop].tobytes()!=arrays[key].astype(array.dtype).tobytes():raise ValueError('asset differs from saved tile')
        stats=_check_tile(arrays,asset.original_rows[start:stop],identity,tile)
        for key in totals:totals[key]+=stats[key]
    if 'tensor_sha256' in identity and hashlib.sha256(asset.original_rows).hexdigest()!=identity['tensor_sha256']:raise ValueError('original tensor hash mismatch')
    return {'status':'verified','rows':asset.V,**totals,'certificate_id':expected,'host':qualify_host()}


def asset_bytes(asset: HeadAsset) -> JsonMap:
    packed=int(asset.packed_codes.nbytes);metadata=sum(int(x.nbytes) for x in (asset.scales,asset.affine_biases,asset.residual_norm_up))
    original=2*asset.V*asset.d;bias=0 if asset.output_bias is None else int(asset.output_bias.nbytes)
    identity=json.loads(asset.manifest_path.read_text())['identity']
    model=identity.get('original_model_tensor_bytes',original)
    return {'original_model_tensor_bytes':model,'body_excluding_tied_head_bytes':model-original,
            'model_plus_sketch_bytes':model+packed+metadata+bias,
            'original_tied_head_bytes':original,'packed_bytes':packed,'metadata_bytes':metadata,
            'output_bias_bytes':bias,'head_plus_sketch_bytes':original+packed+metadata+bias,
            'gumbel_table_bytes':4194304,'manifest_disk_bytes':asset.manifest_path.stat().st_size,
            'interpretation':'logical distinct persistent arrays; original tied embedding/head counted once; disk files not RAM; temporary decoded/FP64 copies and body/KV reported separately'}
