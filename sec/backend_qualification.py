"""Actual-device qualification publisher. A skipped/unavailable GPU fails the gate."""
from __future__ import annotations
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from sec.artifacts import canonical_bytes, canonical_sha256, publish_atomic
from sec.contracts import TapeKey
from sec.metal_backend import ROOT, build_backend, metal_decode, metal_philox
from sec.numerics_contract import NumericsContract, _dot_intervals, _source_hashes
from sec.pack import decode_codes
from sec.qualification_cases import run_numerical_cases, fixture_cases
from sec.random_tape import address_for_block, philox4x32_10


def _save(path,value):
    payload=canonical_bytes(value)
    publish_atomic(path,payload,hashlib.sha256(payload).hexdigest())


def _emulator():
    path=ROOT/'tests'/'fp32_emulator.py'
    spec=importlib.util.spec_from_file_location('sec_qualification_emulator',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def environment_identity():
    import importlib.metadata
    import platform
    import sys
    packages={}
    for name in ['mlx','mlx-lm','numpy','gmpy2']:
        d=importlib.metadata.distribution(name)
        packages[name]={'version':d.version,'RECORD_sha256':hashlib.sha256(d.read_text('RECORD').encode()).hexdigest()}
    return {'python':sys.version,'packages':packages,'os':platform.mac_ver()[0],
            'lock_sha256':hashlib.sha256((ROOT/'requirements.lock').read_bytes()).hexdigest()}


def current_device(cache):
    result=subprocess.run([str(cache/'runner'),'--device'],capture_output=True,text=True,check=True)
    return json.loads(result.stdout)


def qualify_backend(config,out):
    if not __debug__:
        raise ValueError('qualification requires assertions enabled; do not use Python -O')
    if config.get('backend',{}).get('device')!='gpu':
        raise ValueError('actual Metal GPU qualification requires backend.device=gpu')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Global admission is invalidated first; individual old records are historical
    # until the final success manifest atomically names the newly admitted IDs.
    _save(out/'qualification.json',{'status':'running','config_sha256':canonical_sha256(config)})
    started=time.perf_counter()
    try:
        for path in out.glob('metal-*.json'):
            value=json.loads(path.read_text());value['status']='requalifying';_save(path,value)
        source=_source_hashes()
        environment=environment_identity()
        cache,build=build_backend()
        device=current_device(cache)
        emulator=_emulator()
        checks=run_numerical_cases()
        checks['emulator_enclosures']=sum(emulator.check_graph_cases(m) for m in ['rne','rtz','rne_ftz','rtz_ftz'])
        adversarial=[emulator.check_adversarial_graphs(m) for m in ['rne','rtz','rne_ftz','rtz_ftz']]
        checks['emulator_adversarial_enclosures']=sum(a['enclosures'] for a in adversarial)
        checks['emulator_sticky_overflow']=sum(a['sticky'] for a in adversarial)
        checks['device_graph_matches']=0
        for name,a,h in fixture_cases():
            for variant in ['operation-wise','scalar-radius']:
                for fine in [False,True]:
                    expected,_=emulator.emulate(a,h,'rne_ftz',variant,original=fine)
                    actual=_dot_intervals(h,a,a.support_row_ids,variant,original=fine)
                    assert actual.tolist()==[[float(x) for x in row] for row in expected], (name,variant,fine)
                    checks['device_graph_matches']+=len(actual)
        # Native emitted packs plus exhaustive integer boundary/strided fixtures.
        checks['native_decoded_codes']=0
        checks['exhaustive_decoded_codes']=0
        for _,a,_ in fixture_cases():
            expected=decode_codes(a.packed_codes,a.bits,a.d_padded)
            assert np.array_equal(metal_decode(a.packed_codes,a.bits,a.d_padded),expected)
            checks['native_decoded_codes']+=expected.size
        for bits in [4,6,8]:
            codes=np.array([[(j+row)%(1<<bits) for j in range(576)] for row in range(1<<bits)],np.uint8)
            # Independent Python big-integer little-endian encoding.
            packed=np.zeros((len(codes),576*bits//32),np.uint32)
            for row,values in enumerate(codes):
                integer=sum(int(x)<<(bits*j) for j,x in enumerate(values))
                packed[row]=[(integer>>(32*j))&0xffffffff for j in range(packed.shape[1])]
            strided=np.zeros((len(codes),packed.shape[1]*2),np.uint32);strided[:,::2]=packed
            for candidate,target in [(packed,codes),(strided[::-1,::2],codes[::-1])]:
                assert np.array_equal(decode_codes(candidate,bits,576),target)
                assert np.array_equal(metal_decode(candidate,bits,576),target)
                checks['exhaustive_decoded_codes']+=target.size
        cases=[((0,0,0,0),(0,0)),((0xffffffff,)*4,(0xffffffff,)*2)]
        for seed in [0,1,2**80+17]:
            for purpose in ['gumbel','["sec-draw-v1","proposal-height",7]','["sec-draw-v1","proposal-label",7]']:
                key=TapeKey(seed,2**64-1,2**32-1,purpose,1)
                for block in [0,1,2**32-1,2**32,2**32+1]:
                    _,counter,words=address_for_block(key,block);cases.append((counter,words))
        actual=metal_philox(np.array([c+k for c,k in cases],np.uint32))
        assert actual.tolist()==[list(philox4x32_10(c,k)) for c,k in cases]
        checks['metal_random_words']=int(actual.size)
        if source!=_source_hashes() or environment!=environment_identity():
            raise RuntimeError('sources/dependencies changed during qualification')
        # Preserve actual compiled/linked inputs, commands, and controlled transport.
        artifact_dir=out/'compiler'/build['build_id'];artifact_dir.mkdir(parents=True,exist_ok=True)
        for name in build['artifacts']:
            shutil.copy2(cache/name,artifact_dir/name)
        _save(artifact_dir/'build.json',build)
        _save(out/'checks.json',checks)
        git_commit=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,check=True).stdout.strip()
        provenance={'source_commit':git_commit,'source_hashes':source,'environment':environment,'device':device,'build':build,
                    'evidence_fixture_sha256':hashlib.sha256((ROOT/'tests/fixtures/arithmetic_graph_cases.json').read_bytes()).hexdigest(),
                    'emulator_sha256':hashlib.sha256((ROOT/'tests/fp32_emulator.py').read_bytes()).hexdigest(),
                    'contract':asdict(NumericsContract.for_dimension(576,build=build)),
                    'runtime':'synchronous subprocess correctness transport; includes copies/allocations/process overhead; not a steady-state benchmark',
                    'native_qmm':'not dispatched or admitted; only independently decoded MLX affine packed storage is admitted',
                    'mlx_jit':'not used; runtime MSL4 JIT is distinct from this actual offline MSL3.2 route'}
        _save(out/'provenance.json',provenance)
        ids={}
        for variant in ['operation-wise','scalar-radius']:
            identity={'build_id':build['build_id'],'build_artifacts':build['artifacts'],'python_sources':source,'variant':variant,'device':device,
                      'environment':environment,'evidence_fixture_sha256':provenance['evidence_fixture_sha256'],
                      'emulator_sha256':provenance['emulator_sha256'],'formats':[4,6,8],'group_sizes':[32,64],
                      'domain':asdict(NumericsContract.for_dimension(576,build=build))}
            key='metal-'+canonical_sha256(identity)
            record={'identity':identity,'status':'qualified','checks_sha256':canonical_sha256(checks),
                    'provenance_sha256':canonical_sha256(provenance),'qualification_id':key}
            _save(out/f'{key}.json',record)
            from sec.numerics_contract import _QUALIFICATION_PATHS
            _QUALIFICATION_PATHS[key]=out/f'{key}.json'
            ids[variant]=key
        result={'status':'qualified','qualification_ids':ids,'checks':checks,'device':device,
                'build_id':build['build_id'],'elapsed_seconds':time.perf_counter()-started,
                'remaining':'real checkpoint assets/every-group certificates, in-process runtime, efficient variants, complete model/pilot/protected experiments; no speedup claim'}
        _save(out/'qualification.json',result)
        return result
    except BaseException as error:
        _save(out/'qualification.json',{'status':'failed','reason':f'{type(error).__name__}: {error}'})
        # Old record contents remain historical; global admission fails closed.
        raise
