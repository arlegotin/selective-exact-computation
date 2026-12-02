"""Command dispatch for reproducible experiment operations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from sec.artifacts import canonical_sha256
from sec.config import load_config
from sec.environment import doctor


def main() -> None:
    parser = argparse.ArgumentParser(prog="sec")
    commands = parser.add_subparsers(dest="command", required=True)
    discovery = commands.add_parser("doctor", help="publish read-only environment and smoke-check evidence")
    discovery.add_argument("--out", type=Path, required=True)
    config = commands.add_parser("validate-config", help="validate and save canonical config/hash beside YAML")
    config.add_argument("path", type=Path)
    audit = commands.add_parser("audit-sources", help="verify supplied PDF/ZIP and safely extract derived evidence")
    audit.add_argument("--out", type=Path, required=True)
    audit.add_argument("--root", type=Path, default=Path.cwd())
    table = commands.add_parser("build-gumbel-table", help="build checkpointed directed Gumbel endpoints offline")
    table.add_argument("--out", type=Path, required=True)
    table.add_argument("--format", choices=("dyadic", "uniform-prefix"), default="dyadic")
    verify = commands.add_parser("verify-gumbel-table", help="independently certify every saved Gumbel endpoint")
    verify.add_argument("--manifest", type=Path, required=True)
    math = commands.add_parser("verify-math", help="verify CPU constructions, exact boxes and negative controls")
    math.add_argument("--config", type=Path, required=True)
    math.add_argument("--out", type=Path, required=True)
    baselines = commands.add_parser('qualify-baselines', help='qualify retained dense and classical controls on development states')
    baselines.add_argument('--config',type=Path,required=True)
    baselines.add_argument('--out',type=Path,required=True)
    method = commands.add_parser('verify-method', help='verify complete selective execution on development states')
    method.add_argument('--method', choices=('selective_gumbel', 'dispatched_selective_gumbel'), required=True)
    method.add_argument('--split', choices=('development',), required=True)
    method.add_argument('--config', type=Path, required=True)
    backend = commands.add_parser("qualify-backend", help="qualify actual packed Metal numerical graphs")
    backend.add_argument("--config", type=Path, required=True)
    backend.add_argument("--out", type=Path, required=True)
    historical = commands.add_parser('reproduce-historical')
    historical.add_argument('--bundle',type=Path,required=True)
    historical.add_argument('--assets',type=Path,required=True)
    historical.add_argument('--out',type=Path,required=True)
    build = commands.add_parser('build-sketch')
    build.add_argument('--config',type=Path,required=True)
    diagnose = commands.add_parser('diagnose-bounds')
    diagnose.add_argument('--split',choices=('development',),required=True)
    diagnose.add_argument('--config',type=Path,required=True)
    for name in ('acquire', 'collect-states', 'bench-native'):
        command = commands.add_parser(name)
        command.add_argument('--config', type=Path, required=True)
        if name == 'collect-states':
            command.add_argument('--split', choices=('development', 'protected'), required=True)
    recovery = commands.add_parser('recover-development', help='durable interrupted real-state sample and balanced-block recovery')
    recovery.add_argument('--config', type=Path, required=True)
    recovery.add_argument('--resume-manifest', type=Path, required=True)
    for name in ('bench', 'controls'):
        command = commands.add_parser(name, help='complete development sampling and attribution evidence')
        command.add_argument('--config', type=Path, required=True)
        command.add_argument('--out', type=Path, required=True)
        command.add_argument('--resume-manifest', type=Path)
        if name == 'bench': command.add_argument('--split', choices=('development',), required=True)
    pilot_command = commands.add_parser('pilot', help='development-only collection and sampling calibration')
    pilot_command.add_argument('--config', type=Path, required=True)
    pilot_command.add_argument('--out', type=Path, required=True)
    warmup_command = commands.add_parser('pilot-warmup', help='focused development precision-warmup validation')
    warmup_command.add_argument('--config', type=Path, required=True)
    warmup_command.add_argument('--out', type=Path, required=True)
    freeze = commands.add_parser('freeze-protocol', help='validate final pilot and source-ready gates before freezing protocols')
    freeze.add_argument('--config', type=Path, required=True)
    freeze.add_argument('--pilot', type=Path, required=True)
    freeze.add_argument('--out', type=Path, default=Path('protocol'))
    seal = commands.add_parser('seal-run-binding', help='bind clean committed executable bytes after protocol commit')
    seal.add_argument('--protocol-root', type=Path, default=Path('protocol'))
    seal.add_argument('--out', type=Path, required=True)
    confirm_command=commands.add_parser('confirm',help='execute immutable component confirmation schedule')
    confirm_command.add_argument('--protocol',type=Path,required=True)
    confirm_command.add_argument('--out',type=Path,required=True)
    decode_command=commands.add_parser('confirm-decode',help='execute integrated decoding and separate replication schedules')
    decode_command.add_argument('--protocol',type=Path,required=True)
    decode_command.add_argument('--out',type=Path,required=True)
    decode_command.add_argument('--resume-manifest',type=Path)
    proof_verifier=commands.add_parser('verify-reproduction',help='read-only actual consumer-prefix reproduction verification')
    proof_verifier.add_argument('--proof',type=Path,required=True)
    proof_verifier.add_argument('--final',action='store_true')
    verifier=commands.add_parser('verify-study',help='read-only original-prefix sealed evidence verification')
    verifier.add_argument('--request',type=Path,required=True)
    verifier.add_argument('--out',type=Path,required=True)
    report_command=commands.add_parser('report',help='render raw-bound interim or completed evidence')
    report_command.add_argument('--run-index',type=Path,required=True)
    report_command.add_argument('--out',type=Path,required=True)
    report_command.add_argument('--include-failed-runs',action='store_true',default=True)
    reproduce_command=commands.add_parser('reproduce',help='execute closed numerical and representative reproduction operations')
    reproduce_command.add_argument('--manifest',type=Path,required=True)
    reproduce_command.add_argument('--out',type=Path,required=True)
    from sec.operation_recovery import RECOVERABLE,recover_cli
    for action in commands.choices.values():
        if action.prog.split()[-1] in RECOVERABLE:
            action.add_argument('--resume-manifest',type=Path)
    arguments = parser.parse_args()
    if arguments.command in RECOVERABLE:
        recover_cli(arguments,_dispatch)
    else:
        _dispatch(arguments)


def _dispatch(arguments):
    if arguments.command=='verify-reproduction':
        from sec.reproduce import verify_reproduction_proof
        from sec.resume import file_binding
        result=verify_reproduction_proof(arguments.proof,final=arguments.final)
        print(json.dumps({'status':'verified','proof':file_binding(arguments.proof),'consumer_root':result['consumer']['project_root'],'prefix':result['consumer']['prefix'],'final':arguments.final}),flush=True)
        return result
    if arguments.command=='verify-study':
        from sec.report import verify_study_request
        return verify_study_request(arguments.request,arguments.out)
    if arguments.command=='report':
        from sec.report import report
        result=report(arguments.run_index,arguments.out,arguments.include_failed_runs)
        print(json.dumps({'status':result['delivery']['status'],'out':str(arguments.out)}),flush=True)
        return result
    if arguments.command=='reproduce':
        from sec.reproduce import reproduce
        result=reproduce(arguments.manifest,arguments.out)
        print(json.dumps({'status':result['status'],'out':str(arguments.out)}),flush=True)
        return result
    if arguments.command=='confirm-decode':
        from sec.decode import decode_compare
        result=decode_compare(arguments.protocol,arguments.out,arguments.resume_manifest)
        print(json.dumps({'status':result['status'],'out':str(arguments.out),'restart_command':result['restart_command']}),flush=True)
        if result['status'] not in ('awaiting_finalization','awaiting_parent','awaiting_session'):raise SystemExit(130 if result['status']=='interrupted' else 1)
        return result
    if arguments.command=='confirm':
        from sec.confirm import confirm
        result=confirm(arguments.protocol,arguments.out,arguments.resume_manifest)
        print(json.dumps({'status':result['status'],'out':str(arguments.out),'restart_command':result['restart_command']}),flush=True)
        if result['status'] not in ('complete','awaiting_integrated'):raise SystemExit(130 if result['status']=='interrupted' else 1)
        return result
    if arguments.command == 'pilot-warmup':
        from sec.pilot_measurement import rehearse_warmup
        result = rehearse_warmup(load_config(arguments.config), arguments.out)
        print(json.dumps({'status': result['status'], 'out': str(arguments.out)}), flush=True)
        return result
    if arguments.command == 'pilot':
        from sec.pilot import pilot
        result = pilot(load_config(arguments.config), arguments.out)
        print(json.dumps({'status': result['status'], 'out': str(arguments.out)}), flush=True)
        return result
    if arguments.command == 'freeze-protocol':
        from sec.preregister import freeze_protocol
        print(json.dumps(freeze_protocol(arguments.config, arguments.pilot, arguments.out)), flush=True)
        return
    if arguments.command == 'seal-run-binding':
        from sec.preregister import seal_run_binding
        print(json.dumps(seal_run_binding(arguments.protocol_root, arguments.out)), flush=True)
        return
    if arguments.command in ('bench', 'controls'):
        if arguments.command == 'bench':
            from sec.benchmark_study import bench
            result = bench(load_config(arguments.config), arguments.out, arguments.split, arguments.resume_manifest, config_path=arguments.config)
        else:
            from sec.controls import run_attribution_controls
            result = run_attribution_controls(load_config(arguments.config), arguments.out, arguments.resume_manifest, config_path=arguments.config)
        print(json.dumps({'status': result['status'], 'out': str(arguments.out)}), flush=True)
        if result['status'] == 'interrupted': raise SystemExit(130)
    elif arguments.command == 'recover-development':
        from sec.recover_development import recover_development
        result = recover_development(arguments.config, arguments.resume_manifest)
        print(json.dumps({k: result[k] for k in ('status', 'recovery_comparison', 'restart_command') if k in result}), flush=True)
        if result['status'] == 'interrupted':
            raise SystemExit(130)
    elif arguments.command == 'reproduce-historical':
        from sec.diagnose_bounds import reproduce_historical
        from sec.collect_states import clean_source_commit
        clean_source_commit()
        settings=load_config(arguments.assets)['assets']
        result=reproduce_historical(arguments.bundle,Path(settings['manifest_root'])/'smol.json',arguments.out)
        print(json.dumps({'status':result['status'],'path':str(arguments.out/'reproduction.json'),'configurations':len(result['results'])}))
        return result
    elif arguments.command == 'build-sketch':
        import copy
        import gc
        from sec.certificates import build_sketch,verify_certificates,asset_bytes
        from sec.collect_states import clean_source_commit
        from sec.assets import save_json
        clean_source_commit()
        config=load_config(arguments.config);settings=config['method']['asset_build']
        for model in ('smol','qwen'):
            for bits in settings['bits_grid']:
                for group in settings['groups']:
                    selected=copy.deepcopy(config);selected['method'].update(bits=bits,group_size=group)
                    out=Path(settings['out'])/f'{model}-q{bits}-g{group}'
                    asset=build_sketch(Path(settings['manifest_root'])/f'{model}.json',selected,out)
                    proof=verify_certificates(asset)
                    save_json(out/'independent-verification.json',proof)
                    print(json.dumps({'model':model,'bits':bits,'group_size':group,'proof':proof,'bytes':asset_bytes(asset)}),flush=True)
                    del asset;gc.collect()
        return {'status':'complete'}
    elif arguments.command == 'diagnose-bounds':
        import gc
        from sec.collect_states import clean_source_commit
        from sec.certificates import load_sketch
        from sec.diagnose_bounds import diagnostic_design,diagnose_asset
        clean_source_commit()
        config=load_config(arguments.config);settings=config['pilot']['bounds_diagnostic']
        diagnostic_design(Path(settings['state_manifest']),Path(settings['out']))
        qualification=json.loads(Path(settings['qualification_manifest']).read_text())
        diagnostic={**settings,'qualification_id':qualification['qualification_ids']['scalar-radius']}
        for model in ('smol','qwen'):
            for bits in (4,6,8):
                for group in (32,64):
                    asset=load_sketch(Path(settings['sketch_root'])/f'{model}-q{bits}-g{group}'/'manifest.json')
                    result=diagnose_asset(asset,Path(settings['state_manifest']),{'diagnostic':diagnostic})
                    print(json.dumps({'model':model,'bits':bits,'group_size':group,'status':result['status'],'states':len(result['states']),'production':len(result['production']),'seconds':result['total_seconds']}),flush=True)
                    del asset;gc.collect()
        return {'status':'complete'}
    elif arguments.command in ('acquire', 'collect-states', 'bench-native'):
        config = load_config(arguments.config)
        if arguments.command == 'acquire':
            from sec.assets import acquire_assets
            result = acquire_assets(config)
        elif arguments.command == 'collect-states':
            from sec.collect_states import collect_states
            result = collect_states(config, arguments.split)
        else:
            from sec.bench_native import bench_native
            result = bench_native(config)
        print(json.dumps(result, sort_keys=True))
        return result
    elif arguments.command == 'qualify-baselines':
        from sec.qualify_baselines import qualify_baselines
        result=qualify_baselines(load_config(arguments.config),arguments.out,resume_manifest=arguments.resume_manifest)
        print(json.dumps(result,sort_keys=True));return result
    elif arguments.command == 'verify-method':
        from sec.verify_method import verify_method
        result = verify_method(arguments.method, load_config(arguments.config), arguments.split,resume_manifest=arguments.resume_manifest)
        print(json.dumps({'status': result['status'], 'runtime_qualification_id': result['runtime_qualification_id'],
                          'models': {name: data['mean_seconds'] for name, data in result['models'].items()}}, sort_keys=True))
        return result
    elif arguments.command == "qualify-backend":
        from sec.numerics_contract import qualify_backend
        result=qualify_backend(load_config(arguments.config), arguments.out)
        print(json.dumps(result,sort_keys=True));return result
    elif arguments.command == "verify-math":
        from sec.verify_math import verify_math
        print(json.dumps(verify_math(load_config(arguments.config), arguments.out), sort_keys=True))
    elif arguments.command == "doctor":
        value = doctor(arguments.out)
        print(json.dumps({"out": str(arguments.out), "sha256": canonical_sha256(value), "mpfr": value["mpfr"]["status"], "mlx": value["mlx"]["status"], "gpu_numerical_qualification": value["gpu_numerical_qualification"]}, sort_keys=True))
    elif arguments.command == "audit-sources":
        from sec.audit_sources import audit_sources
        value = audit_sources(arguments.root, arguments.out)
        print(json.dumps({"out": str(arguments.out), "source_sha256": value["source_sha256"], "verified_entry_count": value["verified_entry_count"]}, sort_keys=True))
    elif arguments.command == "validate-config":
        print(canonical_sha256(load_config(arguments.path)))
    elif arguments.command == "build-gumbel-table":
        from sec.build_gumbel_table import build_table, build_uniform_prefix_table
        value = build_table(arguments.out) if arguments.format == "dyadic" else build_uniform_prefix_table(arguments.out)
        print(json.dumps(value, sort_keys=True))
        return value
    elif arguments.command == "verify-gumbel-table":
        from sec.build_gumbel_table import verify_table
        result=verify_table(arguments.manifest,resume=arguments.resume_manifest is not None)
        print(json.dumps(result,sort_keys=True));return result


if __name__ == "__main__":
    main()
