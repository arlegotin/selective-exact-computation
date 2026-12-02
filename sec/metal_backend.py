"""Controlled precompiled Metal qualification transport (one synchronous process/call).

This correctness transport counts IPC/copies in host wall time. It is not the
steady-state inference runtime; a persistent/in-process integration must retain
this exact library identity or undergo requalification.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import platform
import re
import struct
import subprocess
import time
import numpy as np
from sec.artifacts import canonical_sha256
from sec.contracts import validate_array

SOURCES = ('interval_ops.metal','packed_q6.metal','dot_interval.metal','dot_center.metal','random_tape.metal')
FLAGS = ['-std=metal3.2','-fmetal-math-mode=safe','-fmetal-math-fp32-functions=precise','-ffp-contract=off']
ROOT = Path(__file__).resolve().parent.parent
LAST_DISPATCH = {}


def _command(args):
    p = subprocess.run(args, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f'{args!r}: {p.stderr}')
    return p.stdout.strip()


def build_backend():
    directory = Path(__file__).parent/'metal'
    files = {n: hashlib.sha256((directory/n).read_bytes()).hexdigest() for n in (*SOURCES,'runner.mm')}
    files['metal_backend.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    compiler = _command(['xcrun','metal','--version'])
    identity = {'sources':files,'compiler':compiler,'flags':FLAGS,'os':platform.mac_ver()[0],
                'architecture':platform.machine(),'sdk':_command(['xcrun','--show-sdk-version']),
                'route':'offline-metal3.2-linked-audited-air; no MLX runtime JIT',
                'logical_lanes':32,'physical_threads_per_row':1,'tree_strides':[16,8,4,2,1]}
    key = canonical_sha256(identity)
    cache = ROOT/'.cache'/'metal'/key
    cache.mkdir(parents=True,exist_ok=True)
    manifest = cache/'build.json'
    if manifest.exists():
        record=json.loads(manifest.read_text())
        if all(hashlib.sha256((cache/n).read_bytes()).hexdigest()==h for n,h in record['artifacts'].items()):
            return cache,record
        raise RuntimeError('controlled Metal build artifact changed; remove corrupt cache explicitly')
    for n in (*SOURCES,'runner.mm'):
        (cache/n).write_bytes((directory/n).read_bytes())
    combined = '\n'.join(f'// BEGIN {n}\n'+(directory/n).read_text() for n in SOURCES)
    (cache/'qualified.metal').write_text(combined)
    module = str(cache/'modules')
    commands = [
        ['xcrun','metal',*FLAGS,f'-fmodules-cache-path={module}','-S','-emit-llvm',str(cache/'qualified.metal'),'-o',str(cache/'qualified.ll')],
        ['xcrun','metal','-c',str(cache/'qualified.ll'),'-o',str(cache/'qualified.air')],
        ['xcrun','metallib',str(cache/'qualified.air'),'-o',str(cache/'qualified.metallib')],
        ['xcrun','clang++','-std=c++17','-fobjc-arc','-framework','Foundation','-framework','Metal',str(cache/'runner.mm'),'-o',str(cache/'runner')],
    ]
    (cache/'commands.json').write_text(json.dumps(commands,indent=2))
    for command in commands:
        _command(command)
    ir=(cache/'qualified.ll').read_text()
    audit = {'fma_intrinsic':'@air.fma.f32' in ir,'sqrt_intrinsic':'@air.sqrt.f32' in ir,
             'fast_math_disabled':'air.compile.fast_math_disable' in ir,
             'denorms_disabled':'air.compile.denorms_disable' in ir,
             'fp64_absent':not re.search(r'(?<![A-Za-z])double(?![A-Za-z])',ir),
             'no_unsafe_fp_flags':not re.search(r'\b(?:fadd|fsub|fmul|fdiv|call)\s+(?:fast|reassoc|nnan|ninf|nsz|arcp|contract|afn)\b',ir),
             'sticky_integer_guard':'2139095038' in ir and 'or i32' in ir,
             'integer_normal_threshold':'8388608' in ir,
             'fixed_lane_loop':'32' in ir and '16' in ir,
             'no_native_reduction':'simd_sum' not in ir,
             'linked_input':'qualified.air compiled from preserved qualified.ll'}
    if not all(v for v in audit.values()):
        raise RuntimeError(f'controlled AIR audit failed: {audit}')
    names=['qualified.metal','qualified.ll','qualified.air','qualified.metallib','runner','commands.json']
    record={'build_id':key,'identity':identity,'audit':audit,
            'artifacts':{n:hashlib.sha256((cache/n).read_bytes()).hexdigest() for n in names}}
    manifest.write_text(json.dumps(record,indent=2,sort_keys=True))
    return cache,record


def dispatch(kernel, arrays, output_bytes, grid):
    if grid <= 0:
        raise ValueError('nonempty dispatch required')
    cache, record=build_backend()
    payload=b''
    for array in arrays:
        raw=np.ascontiguousarray(array).tobytes()
        if not raw or len(raw)>=2**32:
            raise ValueError('qualification transport requires nonempty buffers smaller than 2^32 bytes')
        payload += struct.pack('<I',len(raw))+raw
    args=[str(cache/'runner'),str(cache/'qualified.metallib'),kernel,str(grid),str(len(arrays)),*map(str,output_bytes)]
    begin=time.perf_counter()
    p=subprocess.run(args,input=payload,capture_output=True)
    elapsed=time.perf_counter()-begin
    if p.returncode:
        raise RuntimeError(f'Metal dispatch failed ({p.returncode}): {p.stderr.decode(errors="replace")}')
    if len(p.stdout)!=sum(output_bytes):
        raise RuntimeError('Metal transport output size mismatch')
    LAST_DISPATCH.clear()
    LAST_DISPATCH.update(json.loads(p.stderr),host_seconds=elapsed,input_bytes=len(payload),output_bytes=len(p.stdout),
                         build_id=record['build_id'],kernel=kernel,grid=grid,
                         boundary='new process, shared buffers, command waitUntilCompleted, host copy')
    offset=0; results=[]
    for size in output_bytes:
        results.append(p.stdout[offset:offset+size]); offset+=size
    return results


def metal_decode(packed,bits,d_padded):
    from sec.pack import decode_codes
    # Enforce layout/domain without treating native dequantize as the authority.
    decode_codes(packed,bits,d_padded)
    a=np.asarray(packed)
    p=np.array([a.shape[0],d_padded,a.shape[1],bits],dtype=np.uint32)
    n=a.shape[0]*d_padded
    return np.frombuffer(dispatch('decode_codes',[p,a],[n*4],n)[0],dtype=np.uint32).reshape(a.shape[0],d_padded)


def metal_philox(addresses):
    layout=validate_array(addresses)
    if layout.dtype!='uint32' or len(layout.shape)!=2 or layout.shape[1]!=6 or not layout.shape[0]:
        raise ValueError('Philox addresses require nonempty [n,6] uint32')
    n=layout.shape[0]
    return np.frombuffer(dispatch('philox_words',[np.array([n],np.uint32),addresses],[n*16],n)[0],np.uint32).reshape(n,4)
