"""CPU-only frozen-box, table geometry, and candidate locality diagnostics."""
import hashlib
import json
from pathlib import Path
from fractions import Fraction as F
from time import monotonic_ns
import numpy as np
from sec.contracts import LogitIntervals,Interval,TapeKey,TapeCursor
from sec.intervals_cpu import exact_vector
from sec.random_tape import gumbel_interval,uniform_interval


class UniformPrefixTable:
    """Separate decoder; its argument is the original declared U interval.

    Never reinterpret the raw side/exponent bits as a conventional uniform
    prefix. Enclose every ordinary uniform-prefix bin intersecting this U box.
    """
    def __init__(self,manifest):
        path=Path(manifest);self.manifest=json.loads(path.read_text())
        record=self.manifest;payload=(path.parent/record['payload_file']).read_bytes()
        if record['status']!='verified' or record['format']!='uniform-prefix-gumbel-f32le-v1': raise ValueError('verified separate uniform-prefix decoder required')
        if hashlib.sha256(payload).hexdigest()!=record['payload_sha256']: raise ValueError('uniform table hash mismatch')
        self.values=np.frombuffer(payload,dtype='<f4').reshape(-1,2)
        self.size=1<<record['prefix_bits']
        if len(self.values)!=self.size: raise ValueError('uniform table layout mismatch')
    def enclose(self,u):
        if not 0<=u.lo<=u.hi<=1: raise ValueError('uniform domain')
        first=min(self.size-1,int(u.lo*self.size))
        end=u.hi*self.size
        last=max(first,min(self.size-1,(end.numerator+end.denominator-1)//end.denominator-1))
        return float(self.values[first,0]),float(self.values[last,1])


class FrozenBoxOracle:
    """Offline query/synchronization mechanism only, never GPU performance.

    True exact logits and valid boxes are evaluated beforehand and bound to h.
    Original token IDs survive arbitrary storage enumeration permutations.
    """
    def __init__(self,asset,h,exact,box,order=None):
        self.asset=asset;self.hidden=exact_vector(h);self.exact=tuple(exact);self.box=tuple(box)
        self.order=tuple(range(asset.V)) if order is None else tuple(order)
        if set(self.order)!=set(range(asset.V)): raise ValueError('permutation must preserve original IDs')
        if len(exact)!=asset.V or len(box)!=asset.V or any(not lo<=x<=hi for x,(lo,hi) in zip(exact,box)): raise ValueError('invalid frozen box')
        self.query_batches=[]
    def _check(self,h,asset):
        if asset is not self.asset or exact_vector(h)!=self.hidden: raise ValueError('frozen hidden/target mismatch')
    def _validate(self,h,ids,asset):
        self._check(h,asset);return self.hidden
    def packed_exact_rows(self,h,ids,asset):
        self._check(h,asset);return {}
    def sketch_intervals(self,h,asset):
        self._check(h,asset)
        return LogitIntervals(self.order,np.array([self.box[i][0] for i in self.order],object),
                              np.array([self.box[i][1] for i in self.order],object),'offline-frozen-real-box',True)
    def exact_dyadic_rows(self,h,ids,asset):
        self._check(h,asset);self.query_batches.append(list(ids));return {i:self.exact[i] for i in ids}
    def original_intervals(self,h,ids,asset):
        values=self.exact_dyadic_rows(h,ids,asset)
        x=np.array([values[i] for i in ids],object)
        return LogitIntervals(ids,x,x,'exact-offline-original',True)
    def exact_packed_rows(self,h,ids,asset):
        # No exact packed shortcut is asserted by this oracle.
        raise NotImplementedError


def table_diagnostic(manifest,seed,sample_id,rows=256,dyadic_manifest=None):
    table=UniformPrefixTable(manifest);values=[]
    if dyadic_manifest is None: raise ValueError('dyadic comparison manifest required')
    dyadic_path=Path(dyadic_manifest);record=json.loads(dyadic_path.read_text())
    payload=(dyadic_path.parent/record['payload_file']).read_bytes()
    if record['status']!='verified' or record['format']!='dyadic-side-exponent-mantissa-gumbel-f32le-v1' or hashlib.sha256(payload).hexdigest()!=record['payload_sha256']:
        raise ValueError('verified dyadic table required')
    dyadic=np.frombuffer(payload,dtype='<f4').reshape(2,record['table_exponents'],1<<record['mantissa_bits'],2)
    for row in range(rows):
        cursor=TapeCursor(TapeKey(seed,sample_id,row,'gumbel',1),0,b'')
        exact,cursor=gumbel_interval(cursor,128)
        u=uniform_interval(cursor)
        raw=format(int.from_bytes(cursor.prefix,'big'),f'0{len(cursor.prefix)*8}b')[:cursor.consumed_bits]
        stop=raw.find('1',1);exponent=stop-1;mantissa=int(raw[stop+1:stop+1+record['mantissa_bits']],2)
        dyadic_bounds=dyadic[int(raw[0]),exponent,mantissa] if exponent<record['table_exponents'] else np.array([-np.inf,np.inf])
        start=monotonic_ns();lo,hi=table.enclose(u);elapsed=monotonic_ns()-start
        if not lo<=float(exact.lo)<=float(exact.hi)<=hi: raise AssertionError('uniform decoder lost original U')
        values.append({'row_id':row,'uniform_bounds':[str(u.lo),str(u.hi)],
                       'gumbel_width':float(exact.hi-exact.lo),
                       'dyadic_table_width':None if not np.isfinite(dyadic_bounds[1]-dyadic_bounds[0]) else float(dyadic_bounds[1]-dyadic_bounds[0]),
                       'uniform_table_width':None if not np.isfinite(hi-lo) else hi-lo,
                       'lower':str(lo),'upper':str(hi),'lookup_ns':elapsed,'consumed_bits':cursor.consumed_bits})
    tails=[{'uniform_bounds':[str(u.lo),str(u.hi)],'bounds':[str(x) for x in table.enclose(u)]} for u in
           (Interval(F(0),F(1,2**80)),Interval(1-F(1,2**80),F(1)))]
    return {'scope':'CPU table mechanism only; original side/zero-run/mantissa U construction; no GPU speed or token claim',
            'enclosure_contract':'valid noise enclosures, infinite tail endpoints preserved','table_manifest':str(manifest),
            'dyadic_table_bytes':dyadic.nbytes,'records':values,'tail_cases':tails,'continuation':'original tape; no clamping','table_bytes':table.values.nbytes}


def locality_diagnostic(asset,h,actual,seed):
    """Identical K and arithmetic; fake contiguous/random IDs are timing only."""
    rng=np.random.default_rng(seed);actual=np.asarray(actual,dtype=np.int64);k=len(actual)
    sets={'actual':actual,'contiguous':np.arange(k),'random':rng.choice(asset.V,k,replace=False)}
    records=[]
    for name,ids in sets.items():
        for repeat in range(3):
            start=monotonic_ns();raw=asset.original_rows[ids]
            values=(raw.astype(np.uint32)<<16).view(np.float32) if raw.dtype==np.uint16 else raw
            result=values.astype(np.float64)@np.asarray(h,dtype=np.float64)
            checksum=float(np.sum(result));elapsed=monotonic_ns()-start
            records.append({'layout':name,'repeat':repeat,'K':k,'elapsed_ns':elapsed,'checksum':checksum,
                'original_logical_bytes':k*asset.d*2,'gathered_scratch_bytes':raw.nbytes+values.nbytes+result.nbytes,
                'scope':'CPU gather/dot timing diagnostic only; fake candidate sets are not valid samplers'})
    return records


class OfflineMethod:
    """Wrap existing samplers with query-batch attribution and full comparators."""
    guarantee='certified_real_head'
    def __init__(self,name,asset,h,exact,box,order=None,full=False):
        from sec.artifacts import canonical_sha256
        self.name,self.full,self.asset=name,full,asset
        self.method_id=('full_' if full else '')+name
        self.oracle=FrozenBoxOracle(asset,h,exact,box,order)
        self.config={'scope':'offline frozen-box query mechanism; excludes box/logit generation', 'full':full,'name':name}
        self.binding_id=canonical_sha256({'config':self.config,'exact':[str(x) for x in exact],
            'box':[[str(x),str(y)] for x,y in box],'order':list(self.oracle.order)})
    def sample(self,h,sample_id,rng_seed,temperature_f32_bits):
        from dataclasses import replace
        from sec.methods.squeeze import LogMassMethod
        from sec.methods.adaptive_gumbel import GumbelMethod
        from sec.mass_tapes import mass_tapes
        from sec.mass_controls import run_real
        from sec.oracles import RealHeadLogMassOracle
        from sec.samplers_cpu import dense_gumbel
        self.oracle.query_batches=[]
        if not self.full:
            cls=LogMassMethod if self.name in ('squeeze','residual_race') else GumbelMethod
            result=cls(self.name,self.asset,{},self.oracle).sample(h,sample_id,rng_seed,temperature_f32_bits)
        elif self.name=='dense_gumbel':
            tapes={i:TapeCursor(TapeKey(rng_seed,sample_id,i,'gumbel',1),0,b'') for i in self.asset.support_row_ids}
            result=dense_gumbel(self.oracle,h,self.asset,tapes,temperature_f32_bits)
        else:
            source=RealHeadLogMassOracle(h,self.asset,temperature_f32_bits,head_oracle=self.oracle)
            lo=tuple(Interval(x,x) for x,y in self.oracle.box);hi=tuple(Interval(y,y) for x,y in self.oracle.box)
            result=run_real(self.name,lo,hi,source,mass_tapes(rng_seed,sample_id),full=True)
            result=replace(result,certificate_id=self.asset.certificate_id)
        return replace(result,telemetry={**result.telemetry,'method_id':self.method_id,'scope':self.config['scope'],
            'original_query_batches':len(self.oracle.query_batches),'original_query_batch_sizes':[len(x) for x in self.oracle.query_batches],
            'distinct_original_queries':len(set(i for batch in self.oracle.query_batches for i in batch)),
            'device_synchronizations':0,'logical_original_bytes':len(set(i for batch in self.oracle.query_batches for i in batch))*self.asset.d*2})
    def synchronize(self):pass
    def resume(self,result,h):
        from dataclasses import replace
        from sec.methods.squeeze import LogMassMethod
        from sec.methods.adaptive_gumbel import GumbelMethod
        from sec.samplers_cpu import resume_gumbel
        from sec.mass_controls import run_real
        from sec.oracles import RealHeadLogMassOracle
        if not self.full:
            cls=LogMassMethod if self.name in ('squeeze','residual_race') else GumbelMethod
            return cls(self.name,self.asset,{},self.oracle).resume(result,h)
        if self.name=='dense_gumbel':return resume_gumbel(result,self.oracle,h,self.asset)
        lo=tuple(Interval(x,x) for x,y in self.oracle.box);hi=tuple(Interval(y,y) for x,y in self.oracle.box)
        source=RealHeadLogMassOracle(h,self.asset,0x3f800000,head_oracle=self.oracle)
        return replace(run_real(self.name,lo,hi,source,result.resume_state,full=True),certificate_id=self.asset.certificate_id)


def row_permutation_diagnostic(asset,h,actual,seed,out):
    """Physical row layout control with inverse map preserving original labels."""
    order=np.random.default_rng(seed).permutation(asset.V);inverse=np.argsort(order)
    path=Path(out)/'permuted-original.npy';path.parent.mkdir(parents=True,exist_ok=True)
    start=monotonic_ns()
    mapping=np.lib.format.open_memmap(path,mode='w+',dtype=asset.original_rows.dtype,shape=asset.original_rows.shape)
    for first in range(0,asset.V,256):mapping[first:first+256]=asset.original_rows[order[first:first+256]]
    mapping.flush();setup=monotonic_ns()-start
    ids=np.asarray(actual,dtype=np.int64);values=[]
    for repeat in range(3):
        start=monotonic_ns();selected=mapping[inverse[ids]]
        expanded=(selected.astype(np.uint32)<<16).view(np.float32) if selected.dtype==np.uint16 else selected
        result=expanded.astype(np.float64)@np.asarray(h,dtype=np.float64)
        elapsed=monotonic_ns()-start
        if not np.array_equal(selected,asset.original_rows[ids]):raise AssertionError('physical permutation lost original labels')
        values.append({'repeat':repeat,'elapsed_ns':elapsed,'checksum':float(result.sum()),'K':len(ids)})
    from sec.resume import file_binding
    evidence={'scope':'physical row-gather timing diagnostic only; original token IDs and tape keys retained through inverse map',
              'permutation_sha256':hashlib.sha256(order.tobytes()).hexdigest(),'mapped_original':file_binding(path),
              'setup_ns':setup,'extra_mapping_bytes':mapping.nbytes,'mapping_resident_bytes':None,
              'mapping_resident_bytes_reason':'per-mapping physical resident pages unavailable','inverse_metadata_bytes':inverse.nbytes,
              'records':values}
    del mapping
    return evidence


def gpu_locality_diagnostic(runtime,h,seed,sample_id,repeats=3):
    """Equal-K masked original loads through the qualified GPU graph.

    Fake live sets invalidate global winner coverage. No sampler result, token
    or certificate is emitted. Existing interval arithmetic is unchanged.
    """
    start=monotonic_ns()
    scan=runtime.packed_scan(h,sample_id,seed,0x3f800000,debug=True)
    runtime.synchronize()
    eligible=np.flatnonzero(runtime.zero_rho==0)
    actual=np.array([i for i in scan['contenders'] if runtime.zero_rho[i]==0],dtype=np.int64)
    k=len(actual)
    if not k:return {'diagnostic_only':True,'K':0,'records':[],
        'not_applicable_reason':'coarse contenders require no original-row loads'}
    # Find a genuinely contiguous eligible window; never force zero-rho rows
    # to read originals by altering immutable certificate metadata.
    prefix=np.r_[0,np.cumsum(np.asarray(runtime.zero_rho!=0,dtype=np.int64))]
    starts=np.flatnonzero(prefix[k:]-prefix[:-k]==0)
    if not len(starts):raise ValueError('no equal-K contiguous nonzero-rho window')
    layouts={'actual':actual,'contiguous':np.arange(starts[0],starts[0]+k),
             'random':np.random.default_rng(seed).choice(eligible,k,replace=False)}
    a=runtime.asset;groups=a.d_padded//a.group_size
    shapes={7:(a.V,2),8:(a.V,2),9:(a.V+groups,),10:(a.V,),
            11:((a.V+runtime.rows_per_group-1)//runtime.rows_per_group,),12:(4,),18:(a.V,)}
    buffers={slot:runtime.view(slot,np.float32 if slot in (7,8,11) else np.uint32,shape)
             for slot,shape in shapes.items()}
    saved={slot:array.copy() for slot,array in buffers.items()};dense_flag=int(runtime.params[15])
    setup=monotonic_ns()-start;records=[]
    try:
        for repeat in range(repeats):
            order=list(layouts);order=order[repeat%3:]+order[:repeat%3]
            for name in order:
                conditioning_start=monotonic_ns()
                for slot,array in buffers.items():array[:]=saved[slot]
                buffers[10][:]=0;buffers[10][layouts[name]]=1;buffers[18][:]=0
                conditioning=monotonic_ns()-conditioning_start
                start=monotonic_ns()
                result=runtime.masked_refine();runtime.synchronize()
                elapsed=monotonic_ns()-start
                counts=buffers[18].copy();ids=np.flatnonzero(counts)
                if int(counts.sum())!=k or not np.array_equal(ids,np.sort(layouts[name])):
                    raise AssertionError('GPU diagnostic read set differs from declared equal-K rows')
                records.append({'layout':name,'repeat':repeat,'K':k,'row_ids':list(map(int,layouts[name])),
                    'original_row_reads':int(counts.sum()),'original_logical_bytes':k*a.d*2,
                    'elapsed_ns':elapsed,'gpu_seconds':result['gpu_seconds'],'conditioning_ns':conditioning})
    finally:
        runtime.synchronize()
        for slot,array in buffers.items():array[:]=saved[slot]
        runtime.params[15]=dense_flag
    return {'diagnostic_only':True,'K':k,'coarse_candidate_count':len(scan['contenders']),
        'excluded_zero_rho_candidates':len(scan['contenders'])-k,'records':records,'setup_ns':setup,
        'setup_gpu_seconds':scan['gpu_seconds'],'runtime_qualification_id':runtime.admission,
        'method_binding_id':runtime.method_binding_id,'clock':'monotonic_ns',
        'scope':'GPU masked original dot/noise/retention diagnostic only; includes full-V mask traversal and filter/group scheduling; no certified global sample or measured bandwidth',
        'setup_scope':'packed scan, h transfer/norms, layout selection and scratch snapshots outside access timer; per-trial scratch/mask conditioning reported separately'}
