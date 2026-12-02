"""Private block-lifetime verification for reviewed immutable prepared targets.

This is an integrity/publication boundary, not a filesystem mutation sandbox.
Native static buffers are owned by the reviewed runtime and never written by its
sample graph. Arbitrary methods, external mappings used by CPU methods, custom
oracles, device states and noncontiguous host states keep the public legacy path.
No verification context is persisted or shared across blocks or invocations.
"""
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from sec import resume
from sec.artifacts import canonical_bytes, publish_atomic, read_verified_json


def _bytes_owned(array):
    if array is None:return True
    root=array
    while isinstance(root,np.ndarray):
        if root.flags.writeable:return False
        root=root.base
    return isinstance(root,bytes)


def _array_guard(array):
    if array is None:return None
    return (id(array),array.dtype.str,array.shape,array.strides,array.flags.writeable)


def _target_guard(method):
    """Exact reviewed types only; no caller-controlled capability or marker."""
    from sec.methods.dense_certified import DenseCertified
    from sec.methods.selective_gumbel import SelectiveGumbel
    from sec.pilot_measurement import ConstantDispatch
    from sec.oracles import CpuHeadOracle
    from sec.retained_runtime import RetainedRuntime
    from sec.selective_runtime import SelectiveRuntime
    wrapper=None
    if type(method) is ConstantDispatch:
        if set(method.__dict__)!={'method','method_id'}:return None
        wrapper=(id(method),method.method_id,ConstantDispatch.sample,id(method.method))
        method=method.method
    if type(method) not in (DenseCertified,SelectiveGumbel):return None
    if hasattr(method,'condition_input'):return None
    if any(k in method.__dict__ for k in ('sample','resume','check','synchronize')):return None
    if type(method.oracle) is not CpuHeadOracle:return None
    runtime=method.runtime
    asset=method.asset if runtime is None else runtime.asset
    oracle=method.oracle if runtime is None else runtime.cpu_oracle
    if type(oracle) is not CpuHeadOracle or oracle.asset is not asset:return None
    if runtime is None:
        if not all(_bytes_owned(a) for a in (asset.original_rows,asset.output_bias)):return None
    elif (type(runtime) not in (RetainedRuntime,SelectiveRuntime) or runtime.handle is None
          or asset.original_rows is not runtime.original or asset.original_rows.flags.writeable
          or getattr(oracle,'_prepared_runtime_owner',None) is not runtime):return None
    packed=getattr(oracle,'_packed_asset',None)
    if type(method) is SelectiveGumbel and packed is None:return None
    arrays=[asset.original_rows,asset.output_bias]
    if packed is not None:
        packed_arrays=[getattr(packed,k) for k in ('packed_codes','scales','affine_biases','residual_norm_up')]
        if runtime is None and not all(_bytes_owned(a) for a in packed_arrays):return None
        if any(a.flags.writeable for a in packed_arrays):return None
        arrays.extend(packed_arrays)
    code=tuple(getattr(type(method),k) for k in ('sample','resume','check','synchronize'))
    native=None
    if runtime is not None:
        if any(k in runtime.__dict__ for k in ('sample','packed_scan','masked_refine','dense_scan','require_open')):return None
        native=(id(runtime),id(runtime.lib),runtime.handle,id(runtime.asset),id(runtime.cpu_oracle),
            runtime.method_binding_id,canonical_bytes(runtime.config),canonical_bytes(runtime.asset_binding),
            tuple(runtime.sizes),runtime.rows_per_group,runtime.admission,runtime.table_sha256,
            tuple(getattr(type(runtime),k,None) for k in ('sample','packed_scan','masked_refine','require_open','synchronize')))
    return (wrapper,id(method),type(method),code,method.method_id,canonical_bytes(method.config),
        id(method.asset),id(method.oracle),id(oracle),id(asset),id(packed),
        tuple(_array_guard(a) for a in arrays),native)


def _freeze_host(value):
    if type(value) is not np.ndarray or value.dtype.kind not in 'fiu' or value.dtype.hasobject:return None
    if not (value.flags.c_contiguous or value.flags.f_contiguous):return None
    order='C' if value.flags.c_contiguous else 'F'
    frozen=np.ndarray(value.shape,dtype=value.dtype,buffer=value.tobytes(order=order),order=order)
    if frozen.strides!=value.strides:return None
    return frozen


class _VerifiedBlock:
    def __reduce__(self):
        raise TypeError('a verified block context cannot be serialized')

    @classmethod
    def create(cls,methods,states,manifest,bindings,hidden,restart,bits,out):
        guards=tuple(_target_guard(m) for m in methods)
        if any(g is None for g in guards):return None
        used_states={member['state_id'] for member in manifest['schedule']}
        frozen={k:_freeze_host(states[k]['h']) for k in used_states}
        if any(v is None for v in frozen.values()):return None
        return cls(methods,frozen,manifest,bindings,hidden,restart,bits,out,guards)

    def __init__(self,methods,states,manifest,bindings,hidden,restart,bits,out,guards):
        if any(guard is None for guard in guards):raise ValueError('reviewed immutable targets required')
        self._closed=False;self._next=0;self._attempt=None;self._block=None
        self._methods=methods;self._guards=guards;self._states=states;self._out=Path(out)
        # Independent canonical snapshots: a caller cannot change the admitted identity.
        self._manifest=json.loads(canonical_bytes(manifest))
        self._bindings=json.loads(canonical_bytes(bindings))
        self._hidden=json.loads(canonical_bytes({key:hidden[key] for key in states}))
        self._bits=bits;self._restart=restart;self._used=self._manifest['used_inputs'];self._used_bytes=canonical_bytes(self._used)
        resume.verify_used_inputs(self._manifest)
        self._check_methods(full=True)
        for key,h in self._states.items():
            reference=self._hidden[key];payload=io.BytesIO();np.save(payload,h,allow_pickle=False)
            if hashlib.sha256(payload.getvalue()).hexdigest()!=reference['sha256']:
                raise ValueError('hidden input changed from admitted payload')
            resume.resolve_hidden(reference,self._out)

    def _open(self):
        if self._closed:raise ValueError('verified block context is closed')

    def _check_methods(self,full=False):
        self._open()
        if tuple(_target_guard(m) for m in self._methods)!=self._guards:
            raise ValueError('prepared method/config/owned target changed within block')
        if full:
            for expected,method in zip(self._bindings,self._methods):
                resume.validate_resume(expected,resume.method_binding(method))

    def _encode(self,value):
        if value is self._used:return self._used_bytes
        if isinstance(value,dict):
            return b'{'+b','.join(canonical_bytes(k)+b':'+self._encode(value[k]) for k in sorted(value))+b'}'
        if isinstance(value,(tuple,list)):return b'['+b','.join(self._encode(v) for v in value)+b']'
        return canonical_bytes(value)

    def _digest(self,value):return hashlib.sha256(self._encode(value)).hexdigest()

    def _publish(self,path,value):
        payload=self._encode(value);digest=hashlib.sha256(payload).hexdigest()
        envelope=b'{"format":"sec-verified-json-v1","payload":'+payload+b',"sha256":'+canonical_bytes(digest)+b'}'
        publish_atomic(path,envelope,hashlib.sha256(envelope).hexdigest())

    def begin(self):
        self._open()
        if self._block is not None:raise ValueError('verified block already begun')
        self._block=resume._write_block(self._manifest,self._out,self._publish,self._digest)
        return self._block

    def begin_attempt(self):
        self._open()
        if self._block is None or self._attempt is not None:raise ValueError('invalid verified block attempt lifetime')
        self._attempt,order=resume._write_attempt(self._block,self._manifest['schedule'],self._out)
        return self._attempt,json.loads(canonical_bytes(order))

    def checkpoint(self,index,member,result):
        self._check_methods()
        order=self._manifest['schedule']
        if self._attempt is None or index!=self._next or not 0<=index<len(order) or member!=order[index]:
            raise ValueError('verified block draw/order identity changed')
        binding={'identity':{'sample_id':member['sample_id'],'rng_seed':member['rng_seed'],
                    'temperature_f32_bits':self._bits},
            'method_binding':self._bindings[member['method_index']], 'hidden_state':self._hidden[member['state_id']],
            'restart_command':self._restart,'used_inputs':self._used}
        return resume._write_sample_checkpoint(result,binding,self._out,self._publish,self._digest)

    def hidden(self,key):
        self._open();return self._states[key]

    def record(self,index,row):
        self._open()
        if index!=self._next:raise ValueError('verified block observation order changed')
        resume._write_observation(self._block,self._attempt,index,row,self._manifest['schedule'],self._out)
        self._next+=1

    def commit(self,rows):
        self._check_methods(full=True)
        if self._next!=len(self._manifest['schedule']):raise ValueError('partial verified block cannot commit')
        for reference in self._hidden.values():resume.resolve_hidden(reference,self._out)
        for index,row in enumerate(rows):
            saved=read_verified_json(resume._block_path(self._block,self._out)/'attempts'/self._attempt/f'row-{index:08d}.json')
            resume.validate_resume(saved,{**row,'schedule_index':index})
        # Public publication path reopens the schedule and hashes real used bytes.
        resume.commit_block(self._block,tuple(rows),self._out)
        self.close()

    def close(self):
        self._closed=True;self._states={};self._used_bytes=b''
