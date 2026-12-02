"""Focused development attribution families, each with an explicit scope."""
import cProfile
import gc
import json
from pathlib import Path
import sys
from time import monotonic_ns
import numpy as np
from sec.artifacts import publish_json,read_verified_json,canonical_sha256
from sec.resume import file_binding
from sec.benchmark import run_balanced_blocks
from sec.benchmark_study import (settings_for,study_manifest,ensure_admission,runtime_config,
    prepare_model,balanced_schedule,resources,HostNative)
from sec.control_mechanisms import OfflineMethod,table_diagnostic,locality_diagnostic,row_permutation_diagnostic


class BodyInterleaved:
    def __init__(self,method,adapter): self.method,self.adapter=method,adapter;self.kv=None;self.body_ns=[]
    def __getattr__(self,name):return getattr(self.method,name)
    def condition_input(self):
        import mlx.core as mx
        start=monotonic_ns();self.kv=self.adapter.new_cache()
        h=self.adapter.final_hidden(mx.array([[0,1,2,3]],dtype=mx.int32),self.kv)
        mx.eval(h);mx.synchronize();self.body_ns.append(monotonic_ns()-start)
    def sample(self,*args):return self.method.sample(*args)
    def synchronize(self):return self.method.synchronize()


def _run(methods,states,settings,used,restart,model,out,regime,repeats=1):
    schedule=balanced_schedule(methods,states,settings,used,restart,model,repeats,regime)
    result=run_balanced_blocks(tuple(methods),states,schedule,out)
    if result['status']!='complete': raise InterruptedError(f'unfinished {regime}; resume original manifest')
    return result


def _common_box(asset,h,exact,box,states,settings,used,restart,model,out):
    result={}
    names=('squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel')
    variants={'common_fp32':box,'widened':[(lo-1,hi+1) for lo,hi in box], 'zero_width':[(x,x) for x in exact]}
    for variant,bounds in variants.items():
        methods=[OfflineMethod(name,asset,h,exact,bounds) for name in names]
        methods += [OfflineMethod(name,asset,h,exact,bounds,full=True) for name in ('squeeze','residual_race','dense_gumbel')]
        run=_run(methods,states,settings,used,restart,model,out/variant,'offline-'+variant)
        tokens={row['method_id']:row['token_id'] for row in run['statistical_input']['observations']}
        for name in names:
            ref='full_'+(name if name in ('squeeze','residual_race') else 'dense_gumbel')
            if tokens[name]!=tokens[ref]:raise AssertionError('construction-matched full reference failure')
        result[variant]=run
    # Row order changes enumeration/storage while retaining original labels and tape keys.
    permutation=np.random.default_rng(settings['seed']).permutation(asset.V).tolist()
    methods=[OfflineMethod(name,asset,h,exact,box,permutation) for name in names]
    permuted=_run(methods,states,settings,used,restart,model,out/'permuted','offline-row-permutation')
    original={r['method_id']:r['token_id'] for r in result['common_fp32']['statistical_input']['observations']}
    if any(r['token_id']!=original[r['method_id']] for r in permuted['statistical_input']['observations']):raise AssertionError('row order changed token/tape mapping')
    result['permutation']=permuted
    result['scope']='offline CPU query mechanisms on identical boxes and exact row oracle; precomputed box/logits excluded; no GPU latency claim'
    return result


def run_controls(config,out,resume_manifest=None,config_path=None):
    from sec.methods import prepare_method
    from sec.methods.approximate import exact_projection
    from sec.approximation import divergence_intervals
    from sec.exact_codec import encode_fraction,decode_fraction
    settings=settings_for(config);out=Path(out)
    identity,manifest=study_manifest(config,out,'attribution-controls',resume_manifest,config_path)
    admission=ensure_admission(out);cfg=runtime_config(settings,admission)
    report_path=out/'report.json'
    report=read_verified_json(report_path) if report_path.exists() else {'status':'running','identity':identity,'admission':file_binding(admission),'models':{},'protected_outcomes':'sealed'}
    config_source=identity['used_inputs'].get('configuration',{}).get('path','configs/pilot.yaml')
    restart=f'{sys.executable} -m sec controls --config {config_source} --out {out} --resume-manifest {manifest}'
    for model in ('smol','qwen'):
        record=report['models'].setdefault(model,{'formats':{},'families':{}})
        for bits,group in ((4,32),(4,64),(6,32),(6,64),(8,32),(8,64)):
            key=f'q{bits}-g{group}'
            if record['formats'].get(key,{}).get('status')=='complete':continue
            # Release prior-format adapters/graphs before the next model load.
            # These are loop locals, so gc.collect alone would retain them.
            dispatched=methods=selected=native_eager=native_compiled=fused=cpu=None
            asset,oracle,all_states,metadata=prepare_model(model,settings,identity,bits,group)
            states={key:all_states[key] for key in list(all_states)[:settings['control_states']]}
            one={'0':states['0']};h=one['0']['h']
            preparation_start=monotonic_ns()
            selective=prepare_method('selective_gumbel',asset,cfg,oracle)
            dense=prepare_method('dense_certified',asset,cfg,oracle)
            metadata['method_preparation_ns']=monotonic_ns()-preparation_start
            metadata['setup_scope']='model/state load and verified packed context in setup_ns; retained method construction and fixed-target fingerprints in method_preparation_ns; lazy compilation retained in durable warmup'
            runtime=selective.runtime
            used={**identity['used_inputs'],'asset':file_binding(asset.manifest_path),'admission':file_binding(admission)}
            item={**metadata,'status':'running','certificate_id':asset.certificate_id}
            try:
                warm=_run([selective,dense],one,settings,used,restart,model,out/model/key/'warmup','format-warmup')
                measured=_run([selective,dense],states,settings,used,restart,model,out/model/key/'format','format-grid')
                item.update(warmup=warm,measurement=measured,resources=resources(asset,oracle,runtime),
                    logical_traffic={'packed_codes_bytes':asset.packed_codes.nbytes,'scale_bias_rho_bytes':sum(x.nbytes for x in (asset.scales,asset.affine_biases,asset.residual_norm_up)),
                        'dense_original_bytes':asset.V*asset.d*2,'definition':'logical one-pass bytes; excludes caches/reloads; no measured hardware bandwidth'})
                if group==64:
                    approximate_preparation_start=monotonic_ns()
                    approximate=prepare_method(f'approx_q{bits}',asset,{},oracle)
                    approximate_preparation_ns=monotonic_ns()-approximate_preparation_start
                    approxrun=_run([approximate],states,settings,used,restart,model,out/model/key/'approximate','approximate')
                    evaluation_path=out/model/key/'divergence.json'
                    if evaluation_path.exists(): evaluation=read_verified_json(evaluation_path)
                    else:
                        started=monotonic_ns()
                        exact,quantized=exact_projection(asset,h)
                        evaluation={'state_id':'0','provenance':one['0']['provenance'],
                            'guarantee':'empirical_only','target_class':'approximate_quantized_head','target':'real original versus real affine reconstructed head softmax at tau=1; finite sampler has additional unbounded-by-this-evaluation arithmetic error',
                            'divergence':divergence_intervals(exact,quantized),'evaluation_ns':monotonic_ns()-started,
                            'quality_tradeoff_claimed':False,'nll_perplexity':'not claimed',
                            'original_logits':[encode_fraction(x) for x in exact]}
                        publish_json(evaluation_path,evaluation)
                    item['approximate']={'measurement':approxrun,'evaluation_file':file_binding(evaluation_path),
                        'preparation_ns':approximate_preparation_ns,
                        'divergence':evaluation['divergence'],'quality_tradeoff_claimed':False,
                        'resources':resources(asset,oracle,runtime,extra=[{'name':'MLX approximate '+name,'allocation_id':'approx-'+name,'bytes':getattr(approximate,name).nbytes} for name in ('codes','scales','biases')])}
                    del approximate
                if bits==6 and group==64:
                    families=record['families']
                    if 'regimes' not in families:
                        dispatched=prepare_method('dispatched_selective_gumbel',asset,cfg,oracle)
                        methods=[selective,dispatched,dense]
                        regimes={}
                        for regime,chosen in [('hot',one),('varied',states),('body_interleaved',states)]:
                            selected=methods if regime!='body_interleaved' else [BodyInterleaved(method,oracle.adapter) for method in methods]
                            regimes[regime]=_run(selected,chosen,settings,used,restart,model,out/model/'regimes'/regime,regime,repeats=2)
                            if regime=='body_interleaved':
                                regimes[regime]['body_conditioning_ns']=[m.body_ns for m in selected]
                                regimes[regime]['resource_snapshot']=resources(asset,oracle,runtime,
                                    [cache for wrapper in selected for cache in wrapper.kv])
                        families['regimes']={'runs':regimes,'dispatch_policy':'disabled pending Task12; always-dense comparator is dense_certified; no fitted dispatch benefit claimed'}
                    if 'optimizations' not in families:
                        native_eager=HostNative(prepare_method('native_dense',asset,{'compiled':False},oracle))
                        native_compiled=HostNative(prepare_method('native_dense',asset,{'compiled':True},oracle))
                        native_eager.method.method_id='native_eager';native_compiled.method.method_id='native_compiled'
                        fused=prepare_method('dense_fused',asset,cfg,oracle)
                        families['optimizations']=_run([native_eager,native_compiled,dense,fused],states,settings,used,restart,model,out/model/'optimizations','common-dense-optimizations',repeats=2)
                        families['optimizations']['lut_policy']='D1, D2 and selective share the identical retained dyadic table and bound decoder; dense fusion differs only in common scan/selection optimization'
                    if 'cpu_concrete' not in families:
                        cpu=[prepare_method(name,asset,{'backend':'cpu_reference'},oracle) for name in ('squeeze','residual_race','gumbel_shortlist_cpu','adaptive_gumbel')]
                        families['cpu_concrete']=_run(cpu,one,settings,used,restart,model,out/model/'cpu-concrete','concrete-cpu-reference')
                        families['cpu_concrete']['scope']='complete CPU implementations with their actual FP64 packed box; not a matched-box comparison with retained FP32'
                    if 'common_box' not in families:
                        exact=[decode_fraction(x) for x in evaluation['original_logits']]
                        start=monotonic_ns();scan=runtime.packed_scan(h,0,settings['seed'],0x3f800000,debug=True);runtime.synchronize()
                        generation=monotonic_ns()-start
                        from fractions import Fraction as F
                        box=[(F(float(lo)),F(float(hi))) for lo,hi in scan['logits']]
                        families['common_box']=_common_box(asset,h,exact,box,one,settings,used,restart,model,out/model/'common-box')
                        families['common_box']['separate_box_generation_ns']=generation
                        families['locality']=locality_diagnostic(asset,h,scan['contenders'],settings['seed'])
                        families['physical_row_permutation']=row_permutation_diagnostic(asset,h,scan['contenders'],settings['seed'],out/model/'physical-permutation')
                    families['uniform_prefix']=table_diagnostic(settings['uniform_table_manifest'],settings['seed'],0,dyadic_manifest=settings['table_manifest'])
                    profile_path=out/model/'selective-profile.prof'
                    profiler=cProfile.Profile();start=monotonic_ns()
                    result=profiler.runcall(selective.sample,h,0,settings['seed'],0x3f800000);selective.synchronize()
                    profiler.dump_stats(str(profile_path))
                    families['profile']={'file':file_binding(profile_path),'elapsed_ns_with_profile_overhead':monotonic_ns()-start,
                                         'telemetry':result.telemetry,'scope':'separate instrumented replay; never pooled into serial latency'}
                item['status']='complete';record['formats'][key]=item
                publish_json(report_path,report)
                print(json.dumps({'model':model,'format':key,'status':'complete'}),flush=True)
            finally: runtime.close()
            del runtime,selective,dense,oracle,asset,all_states,states;gc.collect()
            import mlx.core as mx
            mx.clear_cache()
        record['status']='complete'
        record['cost_explanation']='All six formats retain packed/metadata traffic and actual serial timings. Query counts, CPU batch calls, logical bytes, allocation sizes and latency are distinct. CPU locality timings isolate gathers, not GPU bandwidth. Zero-width certificates diagnose algorithmic uncertainty; wide certificates increase refinement. No speed or quality tradeoff is assumed.'
        publish_json(report_path,report)
    report['status']='complete';publish_json(report_path,report);return report
