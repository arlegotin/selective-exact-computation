"""Actual-device baseline admission and development-only tuning checkpoints."""
from dataclasses import asdict
from fractions import Fraction as F
import gc
import hashlib
import json
from pathlib import Path
import statistics
from time import perf_counter
import numpy as np
from sec.artifacts import canonical_sha256
from sec.assets import save_json
from sec.runtime_build import source_hashes,build_runtime
from sec.retained_runtime import RetainedRuntime
from sec.contracts import TapeKey,TapeCursor
from sec.random_tape import gumbel_interval
from sec.oracles import CpuHeadOracle


def qualify_runtime(out):
    from sec.backend_qualification import _emulator,environment_identity
    from sec.qualification_cases import fixture_cases
    from sec.numerics_contract import NumericsContract,PreservingFallback
    from sec.methods.dense_certified import retain_contenders
    if not __debug__:raise ValueError('qualification requires assertions enabled')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);path=out/'runtime-qualification.json'
    save_json(path,{'status':'running'})
    start=perf_counter();sources=source_hashes();environment=environment_identity();emulator=_emulator()
    checks={'device_graph_matches':0,'score_enclosures':0,'retention_cases':0,'fallbacks':0,
            'selective':{'packed_device_graph_matches':0,'packed_score_enclosures':0,
                         'masked_device_graph_matches':0,'masked_cases':0}}
    try:
        checks['emulator_enclosures']=sum(emulator.check_graph_cases(mode) for mode in ('rne','rtz','rne_ftz','rtz_ftz'))
        checks['adversarial']=[emulator.check_adversarial_graphs(mode) for mode in ('rne','rtz','rne_ftz','rtz_ftz')]
        for name,a,h in fixture_cases():
            from sec.qualify_selective import check_selective_case
            check_selective_case(a,h,emulator,checks['selective'])
            oracle=CpuHeadOracle(a)
            expected,_=emulator.emulate(a,h,'rne_ftz','scalar-radius',original=True)
            exact=oracle.exact_dyadic_rows(h,a.support_row_ids,a)
            for rows in (1,2,4,8):
                runtime=RetainedRuntime(a,{'qualification_mode':True,'rows_per_group':rows})
                try:
                    for fused in (False,True):
                        scan=runtime.scan(h,2**64-1,2**100+7,0x3f800000,fused=fused)
                        assert scan['logits'].tolist()==[[float(x) for x in row[:2]] for row in expected],(name,rows,fused)
                        checks['device_graph_matches']+=a.V
                        for i in range(a.V):
                            noise,_=gumbel_interval(TapeCursor(TapeKey(2**100+7,2**64-1,i,'gumbel',1),0,b''),128)
                            assert F(float(scan['scores'][i,0]))<=exact[i]+noise.lo
                            assert F(float(scan['scores'][i,1]))>=exact[i]+noise.hi
                            checks['score_enclosures']+=1
                        assert tuple(scan['contenders'])==retain_contenders(scan['scores'],rows)[1]
                        checks['retention_cases']+=1
                    runtime.view(5,np.float32,(524288,2))[:]=[-2**60,2**60]
                    for fused in (False,True):
                        scan=runtime.scan(np.zeros_like(h),0,0,0x3f800000,fused=fused)
                        assert scan['count']==a.V and scan['contenders'].tolist()==list(range(a.V))
                        checks['retention_cases']+=1
                    bad=h.copy();bad[0]=np.nextafter(np.float32(0),np.float32(1))
                    try:runtime.scan(bad,0,0,0x3f800000,fused=True)
                    except PreservingFallback:checks['fallbacks']+=1
                    else:raise AssertionError('subnormal hidden accepted')
                    build=runtime.build;device=runtime.device_name;table=runtime.table_sha256
                finally:runtime.close()
        if sources!=source_hashes() or environment!=environment_identity():raise ValueError('qualification source/environment changed')
        identity={'source_hashes':sources,'build_id':build['build_id'],'build_artifacts':build['artifacts'],'environment':environment,
            'device':device,'table_sha256':table,'rows_per_group':[1,2,4,8],'contract':asdict(NumericsContract.for_dimension(576)),
            'checks_sha256':canonical_sha256(checks)}
        result={'status':'qualified',**identity,'identity':identity,'qualification_id':'retained-'+canonical_sha256(identity),
            'checks':checks,'elapsed_seconds':perf_counter()-start,'build':build}
        save_json(path,result);return result
    except BaseException as error:
        save_json(path,{'status':'failed','failure':repr(error),'checks':checks});raise


def qualify_baselines(config,out,*,resume_manifest=None):
    import subprocess
    import sys
    from sec.collect_states import clean_source_commit
    from sec.baseline_tuning import tune_baselines
    from sec.operation_recovery import operation_binding,check_operation_binding,operation_invocation
    from sec.resume import file_binding
    invocation_source=clean_source_commit();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    binding=operation_binding(resume_manifest,'qualify-baselines',config,out)
    source_commit=binding['producer_source_commit'] if binding else invocation_source
    progress_path=out/'development.json'
    if progress_path.exists():
        prior=json.loads(progress_path.read_text());check_operation_binding(prior.get('recovery_binding'),binding)
        if prior['identity']['source_commit']!=source_commit:raise ValueError('legacy partial journal lacks original used-byte evidence across HEAD; new lineage required')
        if binding is not None:
            if prior.get('admission')!=file_binding(out/'runtime-qualification.json'):raise ValueError('original admission bytes changed or missing')
            admission_or_qualify(out)
    invocation=operation_invocation(invocation_source,source_commit,binding)
    save_json(out/'qualification.json',{'status':'running','source_commit':source_commit,'invocation':invocation})
    try:
        tests=subprocess.run([sys.executable,'-m','pytest','tests/test_baselines.py','tests/test_dense_fused.py','-q'],capture_output=True,text=True)
        (out/'coupling-tests.log').write_text(tests.stdout+tests.stderr)
        if tests.returncode:raise RuntimeError('baseline target/coupling tests failed; see coupling-tests.log')
        qualification=admission_or_qualify(out)
        development=tune_baselines(config,out,qualification,source_commit,recovery_binding=binding,invocation=invocation)
        if binding is not None:
            clean_source_commit()
            if operation_binding(resume_manifest,'qualify-baselines',config,out)!=binding:raise ValueError('used bytes changed during baseline execution')
            if admission_or_qualify(out)['qualification_id']!=qualification['qualification_id']:raise ValueError('current admission changed during baseline execution')
        result={'status':'qualified','source_commit':source_commit,'invocation':invocation,'runtime':qualification['qualification_id'],
            'coupling_tests':tests.stdout.strip(),'development_path':str(out/'development.json'),
            'selected':{m:d['selected'] for m,d in development['models'].items()},
            'scope':'Task 8 development baseline qualification; no primary sketch format or protected-study conclusion'}
        save_json(out/'qualification.json',result);return result
    except BaseException as error:
        save_json(out/'qualification.json',{'status':'failed','source_commit':source_commit,'invocation':invocation,'failure':repr(error)})
        raise


def admission_or_qualify(out):
    """Reuse only a validated current admission; preserve its original producer."""
    from sec.backend_qualification import environment_identity
    path=Path(out)/'runtime-qualification.json'
    if path.exists():
        record=json.loads(path.read_text())
        if record.get('status')=='qualified':
            from sec.runtime_admission import validate_admission
            _,_,record=validate_admission(path)
            return record
    return qualify_runtime(out)
