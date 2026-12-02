"""Closed executable reproduction operations with explicit consumer lineage."""
from pathlib import Path
import importlib.metadata
import json
import math
import re
import os
import shlex
import subprocess
import sys
from time import perf_counter
from sec.artifacts import canonical_sha256, publish_json, read_verified_json
from sec.contracts import JsonMap
from sec.resume import file_binding, verify_used_inputs

REQUIRED = {'numerical','regressions','certificate_state','qualification','representative','study_verification'}
OPERATION_FIELDS={'numerical':{'kind'},'regressions':{'kind'},'certificate_state':{'kind'},'qualification':{'kind'},
    'representative':{'kind','template','state_collection','model','documents','max_new_tokens','context_limit','prefill_chunk_size'},
    'study_verification':{'kind','study'}}
REGRESSION_PATHS=('tests/test_intervals_cpu.py','tests/test_random_tape.py','tests/test_fallbacks.py',
    'tests/test_selective_gumbel.py','tests/test_failure_records.py','tests/test_resume.py','tests/test_evidence_refs.py')


def operation_requests(plan):
    operations=plan.get('operations',[])
    if plan.get('format')!='sec-reproduce-v1' or not operations:raise ValueError('closed reproduction manifest requires operations')
    if plan.get('scope','development') not in ('development','final'):raise ValueError('explicit reproduction scope required')
    if any(not isinstance(item,dict) or item.get('kind') not in REQUIRED or set(item)!=OPERATION_FIELDS[item['kind']] for item in operations):
        raise ValueError('closed operation fields differ')
    kinds=[item['kind'] for item in operations]
    if len(kinds)!=len(set(kinds)):raise ValueError('duplicate reproduction operations')
    return {item['kind']:item for item in operations}



def compare_reproduction(expected, actual):
    """Only explicit deterministic values compare; timings remain measured data."""
    fields = ('tokens','certificate_sha256','state_sha256')
    mismatches = [key for key in fields if key not in expected or key not in actual or expected[key] != actual[key]]
    return {'matches':not mismatches, 'mismatches':mismatches,
            'timing_policy':'ordinary elapsed differences do not invalidate numerical reproduction'}


def consumer_identity():
    import sec
    from sec.confirm import executable_hashes
    root=Path.cwd().resolve()
    imported=Path(sec.__file__).resolve()
    if not imported.is_relative_to(root):
        raise ValueError('fresh consumer imported code outside its project')
    source=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    return {'project_root':str(root),'import_path':str(imported),'prefix':sys.prefix,
            'executable':str(Path(sys.executable).absolute()),'python_binding':file_binding(Path(sys.executable)),'source_commit':source,
            'executable_hashes':executable_hashes(),'dependency_lock':file_binding(root/'requirements.lock'),
            'packages':{d.metadata['Name']:d.version for d in importlib.metadata.distributions()},
            'pythonpath':os.environ.get('PYTHONPATH')}


def numerical(out):
    """Real CPU exact draws over a small fully specified saved BF16 target."""
    import numpy as np
    from sec.contracts import HeadAsset, Interval
    from sec.oracles import CpuHeadOracle
    from sec.methods import prepare_method
    from sec.intervals_cpu import exact_dot, exp_interval, log_interval
    from fractions import Fraction
    values=json.loads(Path('tests/fixtures/numeric_cases.json').read_text())
    for case in values['cases']:
        interval={'exp':exp_interval,'log':log_interval}[case['operation']](Interval(Fraction(case['input']),Fraction(case['input'])),128)
        if not interval.lo <= Fraction(case['lower']) <= Fraction(case['upper']) <= interval.hi:
            raise ValueError('directed numerical regression differs')
    tiny=np.nextafter(np.float32(0),np.float32(1))
    if exact_dot([tiny,-0.0],[tiny,1]) != Fraction(1,2**298):
        raise ValueError('subnormal preservation regression')
    rows=np.frombuffer(np.array([[0x3f00,0xbe80],[0x3f80,0]],np.uint16).tobytes(),np.uint16).reshape(2,2)
    asset=HeadAsset(model_revision='reproduction-numeric-v1',weight_sha256=canonical_sha256(rows.tolist()),
        vocabulary_sha256=canonical_sha256([0,1]),V=2,d=2,d_padded=64,source_dtype='bfloat16',
        packed_codes=np.zeros((2,12),np.uint32),scales=np.zeros((2,1),np.float32),affine_biases=np.zeros((2,1),np.float32),
        residual_norm_up=np.ones((2,1),np.float32),group_size=64,bits=6,original_rows=rows,output_bias=None,
        certificate_id='exact-original-numerical-regression',support_row_ids=(0,1),manifest_path=out/'target.json')
    oracle=CpuHeadOracle(asset)
    method=prepare_method('dense_certified',asset,{'backend':'cpu_reference'},oracle)
    tokens=[]
    for sample in range(4):
        result=method.sample(np.array([1.,-.5],np.float32),sample,73019,0x3f800000)
        if result.status != 'certified':raise ValueError('unfinished numerical draw requires continuation')
        tokens.append(result.token_id)
    result={'tokens':tokens,'cases':len(values['cases']),'target_sha256':asset.weight_sha256,
            'fixture':file_binding(Path('tests/fixtures/numeric_cases.json')),
            'operation':'numerical-v1','sample_ids':list(range(4)),'rng_seed':73019,
            'temperature_f32_bits':0x3f800000,'hidden':[1.,-.5]}
    result['raw_result']=None
    raw={k:v for k,v in result.items() if k!='raw_result'}
    publish_json(out/'numeric.json',raw)
    result['raw_result']=file_binding(out/'numeric.json')
    return result


def certificate_state(out):
    """Rebuild and independently verify a saved residual/state boundary shard."""
    import numpy as np
    from sec.certificates import propose_residual_bounds, verify_residual_bounds, _publish_tile, _read_tile
    from sec.collect_states import publish_state_shard, read_state_shard
    weights=np.zeros((2,64),np.float32);weights[0,:2]=[.75,1.];weights[1,0]=np.nextafter(np.float32(0),np.float32(1))
    codes=np.zeros((2,64),np.uint8);scale=bias=np.zeros((2,1),np.float32)
    rho,tag,stats=propose_residual_bounds(weights,codes,scale,bias)
    tile=_publish_tile(out/'certificate.npz',{'packed':np.zeros((2,12),np.uint32),'scales':scale,'biases':bias,'rho':rho})
    saved=_read_tile(out,tile)
    from sec.pack import decode_codes
    proof=verify_residual_bounds(weights,decode_codes(saved['packed'],6,64),saved['scales'],saved['biases'],saved['rho'])
    shard=publish_state_shard(out/'states.npz',weights,{'producer':'deterministic-reproduction-boundary-v1','scope':'numerical boundary shard; separate real-model shard operation'})
    if not np.array_equal(read_state_shard(out/'states.npz',shard),weights):raise ValueError('rebuilt state mismatch')
    return {'certificate_sha256':tile['sha256'],'state_sha256':shard['sha256'],'proof':proof,'representation':tag,
            'certificate':file_binding(out/'certificate.npz'),'state':file_binding(out/'states.npz')}


def regressions(out):
    """Committed regressions cover preserving fallbacks and recovery modes."""
    paths=list(REGRESSION_PATHS)
    command=[sys.executable,'-m','pytest',*paths,'-q']
    with (out/'pytest.log').open('w') as stream:
        process=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
    if process.returncode:raise ValueError('numerical/fallback regressions failed; see '+str(out/'pytest.log'))
    return {'command':command,'returncode':0,'log':file_binding(out/'pytest.log'),
            'tests':{p:file_binding(Path(p)) for p in paths}}


def representative_inputs(request,result,producer_root):
    from sec.report import verified_evidence
    from sec.assets import verify_file
    collection=json.loads(verified_evidence(request['state_collection']).read_text())
    state=collection['models'][request['model']]['documents'][request['documents']['code']]
    if state['shard']!=result['original_state']:raise ValueError('representative state belongs to another requested collection/document')
    verify_file(Path(state['path']),state['shard']['sha256'],state['shard']['bytes'])
    path=Path(producer_root)/'artifacts/sketches/task7-v1'/(request['model']+'-q6-g64')/'manifest.json'
    sketch=json.loads(path.read_text());tile=sketch['tiles'][0]
    if tile!=result['original_tile']:raise ValueError('representative certificate belongs to another fixed shard')
    verify_file(path.parent/tile['path'],tile['sha256'],tile['bytes'])


def historical_expectations(binding):
    """Read v1 development selectors from actual raw files, never admit v1 final evidence."""
    from sec.report import verified_evidence
    from sec.report_synthesis import historical_phase
    from sec.assets import file_sha256
    record=read_verified_json(verified_evidence(binding))
    if record.get('format')!='sec-reproduction-proof-v1' or record.get('scope')!='development' or record.get('status')!='passed':
        raise ValueError('historical v1 development producer required')
    verify_used_inputs({'used_inputs':record['outputs']})
    plan=read_verified_json(verified_evidence(record['inputs']['manifest']))
    requests=operation_requests(plan)
    if set(requests)!=set(record['operations']):raise ValueError('historical operation coverage differs')
    deterministic={}
    for kind,result in record['operations'].items():
        matches=[b for b in record['outputs'].values() if Path(b['path']).name==kind+'-operation.json']
        if len(matches)!=1 or read_verified_json(verified_evidence(matches[0]))!=result:
            raise ValueError('historical operation differs from saved result')
        root=Path(matches[0]['path']).parent
        if kind=='numerical':
            raw=read_verified_json(root/'numerical/numeric.json')
            if raw!={k:v for k,v in result.items() if k!='elapsed_seconds'} or raw['tokens']!=[0,0,0,1]:
                raise ValueError('historical numerical tokens differ from raw known-answer fixture')
            verified_evidence(raw['fixture'])
            if raw['target_sha256']!=canonical_sha256([[0x3f00,0xbe80],[0x3f80,0]]):raise ValueError('historical numerical target differs')
        elif kind=='certificate_state':
            for key in ('certificate','state'):
                if file_sha256(verified_evidence(result[key]))!=result[key+'_sha256']:raise ValueError('historical rebuilt boundary child differs')
        elif kind=='representative':
            representative_inputs(requests[kind],result,record['consumer']['project_root'])
            collection=read_verified_json(verified_evidence(result['collection']));tokens=[]
            for entry in collection['phase_reports'].values():
                _,raw,_=historical_phase(file_binding(Path(entry['directory'])/'result.json'))
                if not raw['complete_latency_mean_eligible']:raise ValueError('historical expected draw unresolved')
                tokens.extend(row['result']['telemetry']['trajectory']['token_ids'] for row in raw['observations'])
            if tokens!=result['tokens']:raise ValueError('historical representative tokens differ from raw journal')
            _,raw,_=historical_phase(result['balanced_result'])
            if not raw['complete_latency_mean_eligible'] or [r['token_id'] for r in raw['observations']]!=result['balanced_tokens']:
                raise ValueError('historical balanced pair differs')
            base=Path(result['collection']['path']).parent.parent
            for name,key,original in [('original-model-states.npz','state_sha256','original_state'),('original-certificate-tile.npz','certificate_sha256','original_tile')]:
                if file_sha256(base/name)!=result[key] or result[original]['sha256']!=result[key]:
                    raise ValueError('historical model artifact differs')
        elif kind in ('qualification','regressions'):
            # Existing bytes remain historical; no old installed/admission check
            # is retagged as current qualification by this selector-only reader.
            verified_evidence(result['admission'] if kind=='qualification' else result['log'])
        else:raise ValueError('historical operation has no selector reader')
        for key in ('tokens','certificate_sha256','state_sha256'):
            if key in result:deterministic.setdefault(key,{})[kind]=result[key]
    if deterministic!=record['deterministic']:raise ValueError('historical raw selectors differ from proof metadata')
    return {'deterministic':deterministic,'producer':record['consumer'],'proof':binding,
            'scope':'historical raw-checked v1 development expectation only; no current admission/final approval'}


def _verify_local_execution(record):
    """Verify concrete execution evidence in its actual recorded import prefix."""
    from sec.report import verified_evidence
    actual=consumer_identity()
    for key in ('project_root','prefix','executable','import_path','executable_hashes','dependency_lock','packages'):
        if actual[key]!=record['consumer'][key]:raise ValueError('consumer prefix/source/environment differs: '+key)
    plan=read_verified_json(verified_evidence(record['inputs']['manifest']))
    requests=operation_requests(plan)
    root=Path(record['output_root'])
    if set(requests)!=set(record['operations']):raise ValueError('operation coverage differs from manifest')
    deterministic={}
    for kind,result in record['operations'].items():
        if kind not in REQUIRED:raise ValueError('unknown operation')
        binding=record['operation_evidence'][kind]
        if Path(binding['path'])!=root/(kind+'-operation.json'):raise ValueError('operation output location differs')
        if binding not in record['outputs'].values():raise ValueError('operation result outside bound output inventory')
        saved=read_verified_json(verified_evidence(binding))
        expected={'format':'sec-reproduction-operation-v1','kind':kind,'request':requests[kind],
                  'manifest':record['inputs']['manifest'],'output_root':str(root),'consumer_sha256':canonical_sha256(record['consumer']),
                  'result':result}
        if saved!=expected:raise ValueError('operation differs from saved raw result or lineage')
        if type(result.get('elapsed_seconds')) not in (int,float) or not math.isfinite(result['elapsed_seconds']) or result['elapsed_seconds']<0:
            raise ValueError('operation elapsed provenance absent')
        for key in ('tokens','certificate_sha256','state_sha256'):
            if key in result:deterministic.setdefault(key,{})[kind]=result[key]
        if kind=='numerical':
            if Path(result['raw_result']['path'])!=root/'numerical/numeric.json':raise ValueError('numerical output lineage differs')
            raw=read_verified_json(verified_evidence(result['raw_result']))
            if raw!={k:v for k,v in result.items() if k not in ('raw_result','elapsed_seconds')}:
                raise ValueError('numerical operation tokens differ from raw result')
            fixture=file_binding(Path('tests/fixtures/numeric_cases.json'))
            expected={'operation':'numerical-v1','sample_ids':list(range(4)),'rng_seed':73019,
                      'temperature_f32_bits':0x3f800000,'hidden':[1.,-.5],'tokens':[0,0,0,1],
                      'target_sha256':canonical_sha256([[0x3f00,0xbe80],[0x3f80,0]]),'fixture':fixture,
                      'cases':len(json.loads(verified_evidence(fixture).read_text())['cases'])}
            if raw!=expected:raise ValueError('numerical fixed fixture/operation lineage differs')
        elif kind=='study_verification':
            from sec.report import audit_study
            study=requests[kind]['study']
            if result['study']!=study:raise ValueError('study operation belongs to another study')
            replay=audit_study(study)
            if result['audit']!=replay:raise ValueError('study operation differs from locked raw reanalysis')
        elif kind=='qualification':
            from sec.runtime_admission import validate_admission
            _,build,admission=validate_admission(verified_evidence(result['admission']))
            if result['qualification_id']!=admission['qualification_id'] or result['build_id']!=build['build_id']:
                raise ValueError('consumer actual admission/build differs')
        elif kind=='representative':
            representative_inputs(requests[kind],result,record['consumer']['project_root'])
            from sec.reproduction_setup import validate_representative
            validate_representative(result)
        elif kind=='regressions':
            if result['returncode']!=0:raise ValueError('numerical regression command failed')
            if result['command']!=[sys.executable,'-m','pytest',*REGRESSION_PATHS,'-q'] or set(result['tests'])!=set(REGRESSION_PATHS):
                raise ValueError('required regression command/test coverage differs')
            log=verified_evidence(result['log'])
            if log!=root/'regressions/pytest.log' or not re.search(r'\b[1-9][0-9]* passed\b',log.read_text()) or re.search(r'\b[1-9][0-9]* (failed|error)',log.read_text()):
                raise ValueError('actual successful regression output missing')
            for name,binding in result['tests'].items():
                if binding!=file_binding(Path(name)):raise ValueError('regression test source differs')
        elif kind=='certificate_state':
            from sec.assets import file_sha256
            for key in ('certificate','state'):
                if file_sha256(verified_evidence(result[key]))!=result[key+'_sha256']:
                    raise ValueError('rebuilt boundary artifact differs')
            import numpy as np
            from sec.certificates import verify_residual_bounds
            from sec.pack import decode_codes
            expected=np.zeros((2,64),np.float32);expected[0,:2]=[.75,1.];expected[1,0]=np.nextafter(np.float32(0),np.float32(1))
            with np.load(verified_evidence(result['state']),allow_pickle=False) as state:
                if not np.array_equal(state['states'],expected):raise ValueError('boundary state differs from fixed original fixture')
            with np.load(verified_evidence(result['certificate']),allow_pickle=False) as tile:
                proof=verify_residual_bounds(expected,decode_codes(tile['packed'],6,64),tile['scales'],tile['biases'],tile['rho'])
                if proof!=result['proof']:raise ValueError('boundary certificate proof differs from exact verifier')

    if deterministic!=record['deterministic']:raise ValueError('raw operation deterministic selectors differ')
    if record['expected'] and record['scope']=='development' and 'producer_proof' in record['inputs']:
        historical=historical_expectations(record['inputs']['producer_proof'])
        if historical['deterministic']!=record['expected'] or historical['producer']!=record['producer'] or historical!=record['expected_validation']:
            raise ValueError('historical expected producer/raw lineage differs')
    if record['expected'] and compare_reproduction(record['expected'],deterministic)!=record['comparison']:
        raise ValueError('reproduction comparison differs from actual selectors')
    return {'consumer':actual,'deterministic':deterministic,'status':'verified'}


def _verify_in_consumer_prefix(path, record, final):
    """Closed local verifier preserves the recorded fresh venv invocation path."""
    from sec.report import verify_producer_context
    root,interpreter=verify_producer_context(record['consumer'])
    environment={key:value for key,value in os.environ.items() if key not in ('PYTHONPATH','PYTHONHOME')}
    environment['PYTHONDONTWRITEBYTECODE']='1'
    command=[str(interpreter),'-m','sec','verify-reproduction','--proof',str(Path(path).resolve())]
    if final:command.append('--final')
    result=subprocess.run(command,cwd=root,env=environment,capture_output=True,text=True)
    if result.returncode:raise ValueError('recorded consumer verification failed: '+result.stderr)
    try:response=json.loads(result.stdout)
    except json.JSONDecodeError as error:raise ValueError('consumer verification response malformed') from error
    if response!={'status':'verified','proof':file_binding(Path(path)),'consumer_root':str(root),'prefix':record['consumer']['prefix'],'final':final}:
        raise ValueError('consumer verification response lineage differs')


def verify_reproduction_proof(path, *, final=False, study=None, _ancestors=()):
    path=Path(path).resolve()
    if str(path) in _ancestors:raise ValueError('cyclic original reproduction proof')
    record=read_verified_json(path)
    if record.get('format')!='sec-reproduction-proof-v2':raise ValueError('operation-bound current reproduction proof required')
    if record.get('status')!='passed':raise ValueError('reproduction did not pass')
    if not record.get('outputs') or not record.get('operations'):
        raise ValueError('actual operation outputs and raw journals required')
    original_path=Path(record['output_root'])/'reproduction.json'
    if file_binding(original_path)['sha256']!=file_binding(path)['sha256']:raise ValueError('proof output-root lineage differs')
    verify_used_inputs({'used_inputs':record['outputs']})
    verify_used_inputs({'used_inputs':record['inputs']})
    identity=record['consumer'];root=Path(identity['project_root'])
    if not Path(identity['import_path']).is_relative_to(root):raise ValueError('wrong consumer import prefix')
    if identity['executable_hashes']!=__import__('sec.confirm',fromlist=['executable_hashes']).executable_hashes():
        raise ValueError('consumer executable bytes differ')
    if final:
        if record.get('scope')!='final' or not record.get('final_delivery_proof') or not REQUIRED<=set(record['operations']):
            raise ValueError('representative fresh execution or required operations missing')
        parent=record['producer']
        if root==Path(parent['project_root']) or identity['prefix']==parent['prefix']:
            raise ValueError('independent project/environment required')
        if not record['expected'] or not compare_reproduction(record['expected'],record['deterministic'])['matches']:
            raise ValueError('original deterministic expectation missing or mismatched')
        original=verify_reproduction_proof(record['inputs']['producer_proof']['path'],_ancestors=(*_ancestors,str(path)))
        if not (REQUIRED-{'study_verification'})<=set(original['operations']):raise ValueError('original representative producer evidence incomplete')
        if original['deterministic']!=record['expected'] or original['consumer']!=parent:
            raise ValueError('original expected numerical producer lineage differs')
    try:
        if root.resolve()!=Path.cwd().resolve() or identity['prefix']!=sys.prefix:
            _verify_in_consumer_prefix(path,record,final)
        else:
            _verify_local_execution(record)
    except (KeyError,TypeError,OSError) as error:
        raise ValueError('actual operation evidence incomplete: '+str(error)) from error
    if study is not None:
        if record['operations'].get('study_verification',{}).get('study')!=study:
            raise ValueError('reproduction belongs to a different delivered study')
    return record


def reproduce(manifest: Path, out: Path) -> JsonMap:
    from sec.report import read_index
    from sec.operation_recovery import _inventory
    manifest=Path(manifest).resolve();out=Path(out).resolve()
    plan=read_index(manifest)
    requests=operation_requests(plan);operations=plan['operations'];kinds=list(requests)
    verify_used_inputs({'used_inputs':plan.get('inputs',{})})
    out.mkdir(parents=True,exist_ok=True)
    identity=consumer_identity();results={};deterministic={}
    for item in operations:
        kind=item['kind'];directory=out/kind;directory.mkdir(exist_ok=True)
        started=perf_counter()
        if kind=='numerical':result=numerical(directory)
        elif kind=='certificate_state':result=certificate_state(directory)
        elif kind=='regressions':result=regressions(directory)
        elif kind=='qualification':
            from sec.benchmark_study import ensure_admission
            from sec.runtime_admission import validate_admission
            admission=ensure_admission(directory);_,build,qualified=validate_admission(admission)
            result={'admission':file_binding(admission),'qualification_id':qualified['qualification_id'],'build_id':build['build_id']}
        elif kind=='study_verification':
            from sec.report import audit_study
            result={'study':item['study'],'audit':audit_study(item['study'],directory)}
        elif kind=='representative':
            from sec.reproduction_setup import representative
            result=representative({**item,'_manifest':str(manifest)}, directory, results['qualification']['admission'])
        result={**result,'elapsed_seconds':perf_counter()-started}
        results[kind]=result
        for key in ('tokens','certificate_sha256','state_sha256'):
            if key in result:deterministic.setdefault(key,{})[kind]=result[key]
        publish_json(out/(kind+'-operation.json'),{'format':'sec-reproduction-operation-v1','kind':kind,
            'request':item,'manifest':file_binding(manifest),'output_root':str(out),'consumer_sha256':canonical_sha256(identity),'result':result})
    if consumer_identity()!=identity:raise ValueError('consumer identity changed during reproduction')
    expected=plan.get('expected')
    comparison=compare_reproduction(expected,deterministic) if expected else {'matches':None,'reason':'development producer establishes deterministic expectations'}
    if expected and not comparison['matches']:raise ValueError('reproduction deterministic mismatch: '+str(comparison['mismatches']))
    expected_validation=historical_expectations(plan['inputs']['producer_proof']) if expected and plan.get('scope','development')=='development' and 'producer_proof' in plan.get('inputs',{}) else None
    final=bool(plan.get('scope')=='final' and REQUIRED<=set(kinds) and expected)
    record={'format':'sec-reproduction-proof-v2','status':'passed','scope':plan.get('scope','development'),
            'final_delivery_proof':final,'output_root':str(out),'consumer':identity,'producer':plan.get('producer'),
            'inputs':{'manifest':file_binding(manifest),**plan.get('inputs',{})},
            'outputs':_inventory([out],excluded=[out/'reproduction.json']),
            'operation_evidence':{kind:file_binding(out/(kind+'-operation.json')) for kind in kinds},
            'operations':results,'deterministic':deterministic,'expected':expected,'expected_validation':expected_validation,'comparison':comparison,
            'restart_command':shlex.join([sys.executable,'-m','sec','reproduce','--manifest',str(manifest),'--out',str(out)])}
    publish_json(out/'reproduction.json',record)
    verify_reproduction_proof(out/'reproduction.json',final=final)
    return record
