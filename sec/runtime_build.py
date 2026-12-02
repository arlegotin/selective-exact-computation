"""Independent offline build/admission identity for the retained SIMD runtime."""
import hashlib
import json
import platform
import re
from time import perf_counter
from pathlib import Path
from sec.artifacts import canonical_sha256
from sec.metal_backend import _command,FLAGS,ROOT

ARTIFACTS=('runtime.metal','runtime.ll','runtime.air','runtime.metallib','retained_runtime.mm','runtime.dylib','commands.json')
AUDIT_KEYS={'explicit_fma','shuffle','fast_math_disabled','denorms_disabled','fp64_absent','no_unsafe_flags','normal_guard','sticky_guard','explicit_tree','bf16_integer_expansion'}


def source_hashes():
    names=['../schemas/evidence-index.schema.json','report_evidence.py','report_synthesis.py','evidence_refs.py','report.py','reproduce.py','reproduction_setup.py','process_identity.py','replication.py','../schemas/replication.schema.json','decode.py','decode_runtime.py','../schemas/config.schema.json','runtime_admission.py','token_plan.py','../schemas/token-plan.schema.json','confirm.py','operation_recovery.py','bench_native.py','collect_states.py','diagnose_bounds.py','analysis.py','method_order.py','pilot.py','development_tuning.py','pilot_calibration.py','pilot_measurement.py','preregister.py','config.py','__main__.py','../schemas/protocol.schema.json','benchmark_reports.py','benchmark.py','benchmark_study.py','controls.py','control_mechanisms.py','attribution.py','approximation.py','methods/approximate.py','baseline_tuning.py','qualify_baselines.py','retained_runtime.py','runtime_build.py','methods/__init__.py','methods/dense_certified.py',
        'methods/adaptive_gumbel.py','methods/squeeze.py','methods/residual_race.py','oracles.py','samplers_cpu.py',
        'random_tape.py','recovery_control.py','failures.py','exact_codec.py','resume.py','verified_block.py','recover_development.py','artifacts.py','numerics_contract.py','contracts.py','progress.py','build_gumbel_table.py',
        'intervals_cpu.py','mass_controls.py','mass_tapes.py','log_domain.py','certificates.py','pack.py','assets.py',
        'backend_qualification.py','qualification_cases.py','metal_backend.py','model_adapter.py','methods/native_dense.py',
        '../tests/fp32_emulator.py','../tests/test_baselines.py','../tests/test_dense_fused.py','../tests/fixtures/arithmetic_graph_cases.json',
        'selective_runtime.py','qualify_selective.py','verify_method.py','methods/selective_gumbel.py','../tests/test_selective_gumbel.py','../tests/test_fallbacks.py',
        'metal/interval_ops.metal','metal/dense_fused.metal','metal/selective.metal','metal/retained_runtime.mm']
    return {n:hashlib.sha256((ROOT/'sec'/n).read_bytes()).hexdigest() for n in names}


def build_identity():
    directory=ROOT/'sec'/'metal'
    names=('interval_ops.metal','dense_fused.metal','selective.metal','retained_runtime.mm')
    identity={'sources':{n:hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in names},
        'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'compiler':_command(['xcrun','metal','--version']),'host_compiler':_command(['xcrun','clang++','--version']),'flags':FLAGS,'os':platform.mac_ver()[0],
        'architecture':platform.machine(),'sdk':_command(['xcrun','--show-sdk-version']),
        'route':'preserved-textual-AIR-to-binary-AIR-to-metallib; retained ObjC++ C ABI',
        'physical_threads_per_row':32,'tree_strides':[16,8,4,2,1]}
    return identity


def _read_cached_build(cache,identity):
    key=canonical_sha256(identity)
    try:
        record=json.loads((cache/'build.json').read_text())
        if (record.get('build_id')!=key or record.get('identity')!=identity or
            not isinstance(record.get('artifacts'),dict) or set(record['artifacts'])!=set(ARTIFACTS) or
            not isinstance(record.get('audit'),dict) or set(record['audit'])!=AUDIT_KEYS or
            any(value is not True for value in record['audit'].values())):
            raise ValueError('retained build cache identity/artifact/audit metadata mismatch')
        if any(hashlib.sha256((cache/n).read_bytes()).hexdigest()!=record['artifacts'][n] for n in ARTIFACTS):
            raise ValueError('retained build cache artifact changed')
    except (OSError,KeyError,TypeError,json.JSONDecodeError) as error:
        raise ValueError('retained build cache missing or malformed') from error
    return cache,record


def read_existing_runtime_build():
    """Validate current cached bytes without mkdir, compilation or qualification."""
    identity=build_identity()
    cache=ROOT/'.cache'/'retained-metal'/canonical_sha256(identity)
    return _read_cached_build(cache,identity)


def build_runtime():
    identity=build_identity();key=canonical_sha256(identity)
    directory=ROOT/'sec'/'metal'
    names=('interval_ops.metal','dense_fused.metal','selective.metal','retained_runtime.mm')
    cache=ROOT/'.cache'/'retained-metal'/key;cache.mkdir(parents=True,exist_ok=True)
    manifest=cache/'build.json'
    if manifest.exists():return _read_cached_build(cache,identity)
    combined='\n'.join((directory/n).read_text() for n in names[:-1]);(cache/'runtime.metal').write_text(combined)
    (cache/'retained_runtime.mm').write_bytes((directory/'retained_runtime.mm').read_bytes())
    commands=[['xcrun','metal',*FLAGS,f'-fmodules-cache-path={cache}/modules','-S','-emit-llvm',str(cache/'runtime.metal'),'-o',str(cache/'runtime.ll')],
        ['xcrun','metal','-c',str(cache/'runtime.ll'),'-o',str(cache/'runtime.air')],
        ['xcrun','metallib',str(cache/'runtime.air'),'-o',str(cache/'runtime.metallib')],
        ['xcrun','clang++','-std=c++17','-fobjc-arc','-dynamiclib','-O3','-framework','Foundation','-framework','Metal',str(cache/'retained_runtime.mm'),'-o',str(cache/'runtime.dylib')]]
    (cache/'commands.json').write_text(json.dumps(commands,indent=2))
    command_timings=[]
    for command in commands:
        start=perf_counter();_command(command);command_timings.append({'command':command,'seconds':perf_counter()-start})
    ir=(cache/'runtime.ll').read_text()
    audit={'explicit_fma':'@air.fma.f32' in ir,'shuffle':'shuffle' in ir,
        'fast_math_disabled':'air.compile.fast_math_disable' in ir,'denorms_disabled':'air.compile.denorms_disable' in ir,
        'fp64_absent':not re.search(r'\bdouble\b',ir),
        'no_unsafe_flags':not re.search(r'\b(?:fadd|fsub|fmul|fdiv|call)\s+(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b',ir),
        'normal_guard':'8388608' in ir,'sticky_guard':'2139095038' in ir,'explicit_tree': 'simd_sum' not in combined,
        'bf16_integer_expansion':'shl' in ir}
    if not all(audit.values()):raise RuntimeError(f'retained AIR audit failed: {audit}')
    files=ARTIFACTS
    record={'build_id':key,'identity':identity,'audit':audit,'command_timings':command_timings,'compile_wall_seconds':sum(x['seconds'] for x in command_timings),'artifacts':{n:hashlib.sha256((cache/n).read_bytes()).hexdigest() for n in files}}
    manifest.write_text(json.dumps(record,indent=2,sort_keys=True));return cache,record
