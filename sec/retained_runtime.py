"""Owned BF16 Metal replica, retained pipelines/scratch, and same-tape refinement.

Qualification mode exposes intervals only; issuing a strict token requires a
source/build/table-bound admission. No MLX pointer ABI or aliasing is assumed.
"""
import ctypes as C
from dataclasses import replace
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from sec.contracts import TapeKey,TapeCursor,SampleResult
from sec.random_tape import address_for_block
from sec.numerics_contract import NumericsContract,U,upward_constant,_preserved_fp32,PreservingFallback
from sec.runtime_build import build_runtime,source_hashes


class RetainedRuntime:
    def __init__(self,asset,config,oracle=None):
        started=perf_counter();self.asset=asset;self.handle=None;self.config=dict(config);self.source_oracle=oracle
        self.rows_per_group=config.get('rows_per_group',4)
        if self.rows_per_group not in (1,2,4,8):raise ValueError('rows_per_group must be 1/2/4/8')
        if set(asset.support_row_ids)!=set(range(asset.V)):raise ValueError('full support required')
        if asset.group_size not in (32,64) or asset.V>=2**32:raise ValueError('unsupported static layout')
        from sec.runtime_admission import validate_admission,verified_table
        manifest=Path(config.get('table_manifest','assets/gumbel_tables/dyadic-v1/manifest.json'))
        table,payload=verified_table(manifest)
        self.table_sha256=table['payload_sha256'];self.sources=source_hashes();self.admission=None
        if config.get('qualification_mode',False):
            self.cache,self.build=build_runtime()
        else:
            self.cache,self.build,record=validate_admission(
                config.get('qualification_manifest','artifacts/baselines/runtime-qualification.json'),
                table_manifest=manifest,qualification_id=config.get('qualification_id'),rows_per_group=self.rows_per_group)
            admission_identity=record['identity'];self.admission=record['qualification_id']
        a=asset;groups=a.d_padded//a.group_size
        c=NumericsContract.for_dimension(a.d_padded)
        alpha=upward_constant(c.K*U/(1-c.K*U));beta=upward_constant(1/(1-c.K*U))
        # Validate originals in tiles before any source conversion. M is exact max.
        mag=np.zeros((a.V,groups),np.float32)
        for start in range(0,a.V,256):
            stop=min(start+256,a.V)
            tile=_preserved_fp32(a.original_rows[start:stop],'original',bf16_bits=True,bf16_only=True)
            padded=np.pad(tile,((0,0),(0,a.d_padded-a.d)))
            mag[start:stop]=np.max(np.abs(padded.reshape(stop-start,groups,a.group_size)),axis=2)
        bias=np.zeros(a.V,np.float32) if a.output_bias is None else _preserved_fp32(a.output_bias,'bias')
        self.lib=C.CDLL(str(self.cache/'runtime.dylib'))
        self.lib.sec_create.argtypes=[C.c_char_p,C.POINTER(C.c_uint64),C.c_uint32,C.c_uint32,C.c_uint32,C.c_uint32];self.lib.sec_create.restype=C.c_void_p
        self.lib.sec_buffer.argtypes=[C.c_void_p,C.c_uint32,C.c_uint64];self.lib.sec_buffer.restype=C.c_void_p
        self.lib.sec_scan.argtypes=[C.c_void_p,C.c_uint32];self.lib.sec_scan.restype=C.c_int
        self.lib.sec_allocated.argtypes=[C.c_void_p];self.lib.sec_allocated.restype=C.c_uint64
        self.lib.sec_gpu_seconds.argtypes=[C.c_void_p];self.lib.sec_gpu_seconds.restype=C.c_double
        self.lib.sec_destroy.argtypes=[C.c_void_p]
        self.lib.sec_device_name.argtypes=[C.c_void_p];self.lib.sec_device_name.restype=C.c_char_p
        tile_count = (a.V + self.rows_per_group - 1) // self.rows_per_group
        sizes = [64, a.V * a.d * 2, mag.nbytes, a.d * 4, bias.nbytes, len(payload),
                 groups * 4, a.V * 8, a.V * 8, (a.V + groups) * 4, a.V * 4,
                 tile_count * 4, 16]
        sizes.extend(self.extra_buffer_sizes(a))
        buffer_sizes = (C.c_uint64 * len(sizes))(*sizes)
        library_path = str(self.cache / 'runtime.metallib').encode()
        self.handle = self.lib.sec_create(library_path, buffer_sizes, len(sizes),
                                          a.V, groups, self.rows_per_group)
        if not self.handle:raise RuntimeError('retained Metal initialization failed or SIMD width not 32')
        self.device_name=self.lib.sec_device_name(self.handle).decode()
        if self.admission and admission_identity['device']!=self.device_name:raise ValueError('retained device mismatch')
        self.sizes=sizes
        self.params=self.view(0,np.uint32,(16,));self.params[:]=0
        self.params[:8]=[a.V,a.d,a.d_padded,a.group_size,self.rows_per_group,alpha.view(np.uint32),beta.view(np.uint32),0]
        self.original=self.view(1,np.uint16,(a.V,a.d))
        for start in range(0,a.V,256):
            stop=min(start+256,a.V);raw=np.asarray(a.original_rows[start:stop])
            self.original[start:stop]=raw if raw.dtype==np.uint16 else raw.view(np.uint32)>>16
        self.original.flags.writeable=False
        self.view(2,np.float32,mag.shape)[:]=mag;self.view(4,np.float32,bias.shape)[:]=bias
        C.memmove(self.lib.sec_buffer(self.handle,5,len(payload)),payload,len(payload))
        self.memory={'original_replica_bytes':sizes[1],'extra_magnitude_metadata_bytes':mag.nbytes,'table_bytes':len(payload),
            'requested_buffer_bytes':sum(sizes),'actual_buffer_allocated_bytes':int(self.lib.sec_allocated(self.handle)),
            'scratch_bytes':sum(sizes[6:13]),'preparation_table_host_bytes':len(payload),'preparation_magnitude_host_bytes':mag.nbytes,
            'original_cpu_mapping_bytes':a.V*a.d*2,'physical_tied_head_sharing':False,'runtime_queue_count':1}
        from sec.artifacts import canonical_sha256
        self.asset_binding={'V':a.V,'d':a.d,'d_padded':a.d_padded,'source_dtype':a.source_dtype,'support':'all original rows [0,V)','output_bias_present':a.output_bias is not None,'certificate_id':a.certificate_id,'weight_sha256':a.weight_sha256,'vocabulary_sha256':a.vocabulary_sha256,
            'bf16_snapshot_sha256':hashlib.sha256(self.original).hexdigest(),'magnitude_sha256':hashlib.sha256(mag).hexdigest(),
            'output_bias_sha256':hashlib.sha256(bias).hexdigest(),'table_sha256':self.table_sha256,
            'qualification_id':self.admission,'rows_per_group':self.rows_per_group}
        self.method_binding_id='dense-runtime-'+canonical_sha256(self.asset_binding)
        from sec.oracles import CpuHeadOracle
        frozen_bias=self.view(4,np.float32,(a.V,));frozen_bias.flags.writeable=False
        self.asset=replace(a,original_rows=self.original,output_bias=None if a.output_bias is None else frozen_bias)
        if oracle is None:
            self.cpu_oracle=CpuHeadOracle(self.asset)
        elif hasattr(oracle,'bind_prepared_snapshot'):
            self.cpu_oracle=oracle.bind_prepared_snapshot(self.asset)
            if getattr(self.cpu_oracle,'asset',None) is not self.asset:
                raise ValueError('custom refinement adapter must bind the supplied prepared snapshot')
        else:
            raise TypeError('custom refinement oracle requires explicit bind_prepared_snapshot adapter')
        self.cpu_oracle._prepared_runtime_owner=self
        self.memory['cpu_refinement_original_alias_bytes']=a.V*a.d*2
        self.memory['cpu_refinement_extra_original_allocation_bytes']=0
        self.setup_seconds=perf_counter()-started
    def extra_buffer_sizes(self, asset):
        return []

    def require_open(self):
        if self.handle is None:
            raise ValueError('retained runtime is closed')
    def view(self,slot,dtype,shape):
        """Borrow a buffer view valid only until close(); never owns storage."""
        self.require_open()
        dtype=np.dtype(dtype);n=int(np.prod(shape))*dtype.itemsize
        pointer=self.lib.sec_buffer(self.handle,slot,n)
        if not pointer:raise ValueError('invalid runtime buffer view')
        return np.frombuffer((C.c_ubyte*n).from_address(pointer),dtype=dtype).reshape(shape)
    def close(self):
        if self.handle:self.lib.sec_destroy(self.handle);self.handle=None
    def __del__(self):
        if getattr(self,'handle',None):self.close()
    def synchronize(self):
        self.require_open()
        # sec_scan returns only after its sole owned queue completes.
    def scan(self,h,sample_id,rng_seed,bits,*,fused,debug=True):
        self.require_open()
        start=perf_counter();self.last_host_state_setup_seconds=0.0
        if h.shape!=(self.asset.d,):raise ValueError('hidden shape mismatch')
        hidden=_preserved_fp32(h,'hidden')
        if not 0x00800000<=bits<0x7f800000:raise PreservingFallback('temperature outside normal FP32 domain')
        _,counter,key=address_for_block(TapeKey(rng_seed,sample_id,0,'gumbel',1),0)
        self.params[7:12]=[bits,counter[0],counter[1],*key]
        self.view(3,np.float32,(self.asset.d,))[:]=hidden
        self.last_host_state_setup_seconds=perf_counter()-start
        if self.lib.sec_scan(self.handle,int(fused)):raise RuntimeError('retained command failed; no token')
        summary=self.view(12,np.uint32,(4,)).copy()
        if summary[2]:raise PreservingFallback('retained sticky arithmetic or LUT tail',status_words=(int(summary[2]),))
        result={'count':int(summary[0]),'token':int(summary[1]),'gpu_seconds':self.lib.sec_gpu_seconds(self.handle),
            'transfer_bytes':hidden.nbytes,'scan_seconds':perf_counter()-start,'host_state_setup_seconds':self.last_host_state_setup_seconds}
        if debug or summary[0]!=1:
            result['contenders']=np.flatnonzero(self.view(10,np.uint32,(self.asset.V,))).copy()
        if debug:
            result['logits']=self.view(7,np.float32,(self.asset.V,2)).copy();result['scores']=self.view(8,np.float32,(self.asset.V,2)).copy()
        return result
    def sample(self,method,oracle,h,sample_id,rng_seed,bits):
        self.require_open()
        if self.admission is None:raise ValueError('unqualified retained runtime cannot issue strict tokens')
        if oracle is not self.source_oracle:raise ValueError('refinement oracle differs from prepared runtime adapter')
        oracle=self.cpu_oracle
        started=perf_counter()
        from sec.samplers_cpu import dense_gumbel,_gumbel
        from sec.intervals_cpu import exact_vector
        from sec.mass_tapes import dump_cursor
        try:
            scan=self.scan(h,sample_id,rng_seed,bits,fused=method=='dense_fused',debug=False)
        except PreservingFallback as error:
            failed_scan_seconds=perf_counter()-started
            bounded=self.asset.V if error.status_words else 0
            tapes={i:TapeCursor(TapeKey(rng_seed,sample_id,i,'gumbel',1),0,b'') for i in self.asset.support_row_ids}
            result=dense_gumbel(oracle,h,self.asset,tapes,bits)
            exact=result.telemetry['original_row_reads']
            telemetry={'method_id':method,'runtime_qualification_id':self.admission,'method_binding_id':self.method_binding_id,
                'fallback_reason':str(error),'failure_status_words':list(error.status_words),
                'bounded_original_rows':bounded,'exact_refinement_rows':exact,'original_row_reads':bounded+exact,
                'distinct_original_rows_count':self.asset.V if bounded else exact,
                'bounded_scan_seconds':failed_scan_seconds,'state_setup_seconds':self.last_host_state_setup_seconds if bounded else failed_scan_seconds,
                'gpu_seconds':self.lib.sec_gpu_seconds(self.handle) if bounded else 0.0,
                'gpu_norms_in_scan':bool(bounded),'hidden_transfer_bytes':self.asset.d*4 if bounded else 0,
                'refinement':result.telemetry,'sample_seconds':perf_counter()-started}
            return replace(result,telemetry=telemetry)
        telemetry={'method_id':method,'runtime_qualification_id':self.admission,'method_binding_id':self.method_binding_id,'original_row_reads':self.asset.V,
            'bounded_original_rows':self.asset.V,'exact_refinement_rows':0,'distinct_original_rows_count':self.asset.V,
            'state_setup_seconds':scan['host_state_setup_seconds'],'bounded_scan_seconds':scan['scan_seconds'],'gpu_norms_in_scan':True,
            'gpu_seconds':scan['gpu_seconds'],'hidden_transfer_bytes':scan['transfer_bytes'],'contender_count':scan['count'],
            'consumer_boundary':'host token/status after retained queue completion; CPU refinement included'}
        if scan['count']==1:
            telemetry['sample_seconds']=perf_counter()-started
            return SampleResult(scan['token'],'certified','certified_real_head',self.asset.certificate_id,telemetry,None)
        if scan['count']==0:raise ArithmeticError('empty contender set')
        ids=self.asset.support_row_ids;live=tuple(map(int,scan['contenders']))
        boxes=self.view(7,np.float32,(self.asset.V,2))
        tapes={i:TapeCursor(TapeKey(rng_seed,sample_id,i,'gumbel',1),0,b'') for i in ids}
        state={'elapsed_seconds':0,'method':'shortlist_gumbel','tapes':{str(i):dump_cursor(c) for i,c in tapes.items()},
            'exact_rows':{},'packed_rows':{},'temperature_f32_bits':bits,'live_rows':list(live),'precision_bits':128,
            'bounds':{str(i):[str(F(float(boxes[i,0]))),str(F(float(boxes[i,1])))] for i in live},'noise':{},
            'binding':[self.asset.weight_sha256,self.asset.certificate_id,list(map(str,exact_vector(h))),sorted(ids)]}
        state['native_handoff']={'completed_phase':'dense_scan',
            'cpu_tapes':'same-key reconstruction; native consumed prefix not exported',
            'completed_gpu_seconds':scan['gpu_seconds']}
        result=_gumbel('shortlist_gumbel',oracle,h,self.asset,tapes,bits,state)
        telemetry.update(exact_refinement_rows=result.telemetry['original_row_reads'],original_row_reads=self.asset.V+result.telemetry['original_row_reads'],distinct_original_rows_count=self.asset.V,refinement=result.telemetry,sample_seconds=perf_counter()-started)
        return replace(result,telemetry=telemetry)
