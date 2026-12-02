"""Evidence audits do not confuse an interim CPU report with delivered science."""
import copy
import pytest
from sec.artifacts import publish_json, read_verified_json
from sec.resume import file_binding
from sec.development_tuning import verify_pilot_sampling as actual_pilot_sampling


@pytest.fixture
def interim_cpu_index(tmp_path):
    source=tmp_path/'cpu.json';publish_json(source,{'work_packages':['WP00','WP01'],'target':'real-dyadic','status':'complete'})
    return {'format':'sec-run-index-v2','requirements':{'R02':[{'kind':'source_review','evidence':file_binding(source)}]},
            'runs':[{'id':'cpu','kind':'cpu','evidence':file_binding(source),'outcome':'complete','producer_source_commit':'historical-cpu'}],
            'limitations':['No protected component or integrated results collected.']}


def test_missing_gpu_experiments_are_not_final_delivery(interim_cpu_index):
    from sec.report import delivery_status
    result=delivery_status(interim_cpu_index)
    assert result['status']=='in_progress'
    assert 'R01' in result['open_requirements']


def test_interim_report_renders_raw_bindings_and_retains_failed_runs(interim_cpu_index,tmp_path):
    from sec.report import report
    index=interim_cpu_index
    index['runs'].append({**index['runs'][0],'id':'failed','outcome':'invalid','reason':'retained counterexample'})
    path=tmp_path/'index.json';publish_json(path,index)
    result=report(path,tmp_path/'report')
    assert result['delivery']['status']=='in_progress'
    assert len(result['runs'])==2 and result['runs'][1]['reason']=='retained counterexample'
    text=(tmp_path/'report'/'RESULTS.md').read_text()
    assert 'in_progress' in text and index['runs'][0]['evidence']['sha256'] in text
    assert read_verified_json(tmp_path/'report'/'summary.json')==result


def test_status_flags_do_not_substitute_for_actual_evidence(interim_cpu_index):
    from sec.report import delivery_status
    fake={**interim_cpu_index,'status':'delivered','project_status':'delivered','stages':{'WP08':{'status':'complete'}},'requirements':{f'R{i:02}':[] for i in range(1,26)}}
    result=delivery_status(fake)
    assert result['status']=='in_progress' and len(result['open_requirements'])==25


def test_changed_evidence_cannot_render_valid_report(interim_cpu_index,tmp_path):
    from sec.report import report
    path=tmp_path/'index.json';publish_json(path,interim_cpu_index)
    from pathlib import Path
    Path(interim_cpu_index['runs'][0]['evidence']['path']).write_text('corrupt')
    with pytest.raises(ValueError,match='evidence'):report(path,tmp_path/'out')


def test_storage_forecast_keeps_stress_separate_from_ordinary_rates():
    from sec.report import storage_forecast
    result=storage_forecast({'ordinary':{'rows':2,'bytes':100,'control_seconds':.5},'interrupted':{'rows':12,'bytes':3500,'control_seconds':3}},
        {'component_rows':100,'integrated_rows':20,'retained_copies':2},available_bytes=10000)
    assert result['ordinary_estimated_bytes']==12000
    assert result['interrupted_scenario']['observed_bytes']==3500
    assert result['fits_observed_available'] is False and result['stopping_quota'] is False


@pytest.fixture
def complete_negative_study(tmp_path, monkeypatch):
    """Synthetic physical boundaries; real full-family audit and locked analyzer.

    Native admission and producer normalizers have dedicated integration suites.
    Here their returned rows are explicit, immutable complete negative vectors.
    """
    from test_analysis import two_document_analysis_case
    from sec.analysis import analyze_paired
    from sec.artifacts import canonical_sha256
    import yaml
    rows,analysis=two_document_analysis_case.__wrapped__()
    rows=tuple({**r,'elapsed_us':10 if r['method_id']=='dense' else 20,
                  'elapsed_lower_us':10 if r['method_id']=='dense' else 20} for r in rows)
    names={'dense':'dense_certified','sec':'selective_gumbel'}
    rows=tuple({**r,'method_id':names[r['method_id']]} for r in rows)
    analysis.update(baseline_id=names['dense'],sec_id=names['sec'])
    analysis['schedule']=[{**r,'method_id':names[r['method_id']]} for r in analysis['schedule']]
    analysis['schedule_sha256']=canonical_sha256(analysis['schedule'])
    p={'analysis':analysis,'runner':{'mode':'protected'},'qualification_id':'test-qualification'}
    protocol=tmp_path/'protocol.yaml';protocol.write_text(yaml.safe_dump(p))
    replica=tmp_path/'replica.yaml';replica.write_text(yaml.safe_dump(p))
    monkeypatch.setattr('sec.confirm.normalize_collection',lambda path,p:rows)
    monkeypatch.setattr('sec.decode.normalize_collection',lambda path,p:())
    monkeypatch.setattr('sec.decode.normalize_replication_collection',lambda path,p:rows)
    monkeypatch.setattr('sec.replication.validate_parent_link',lambda *a:None)
    monkeypatch.setattr('sec.replication.analyze',lambda *a:{'status':'complete','role':'separate_descriptive_replication'})
    monkeypatch.setattr('sec.runtime_admission.validate_admission',lambda *a,**k:None)
    def save(name,value):
        path=tmp_path/(name+'.json');publish_json(path,value);return file_binding(path)
    dummy=save('physical-boundary',{'scope':'synthetic; no actual native study claim'})
    import json
    qualification=tmp_path/'qualification.json';qualification.write_text(json.dumps({'qualification_id':'test-qualification'}))
    ledger={'primary_schedule_sha256':analysis['schedule_sha256'],'primary_rows':len(rows),'replication_rows':len(rows),
            'primary_lineages':[r['lineage_sha256'] for r in rows],'replication_lineages':[r['lineage_sha256'] for r in rows]}
    study={'protocol':file_binding(protocol),'replication_protocol':file_binding(replica),'component':dummy,'integrated':dummy,'replication':dummy,
           'qualification':file_binding(qualification),'analysis':save('analysis',analyze_paired(rows,analysis)),'resolved_samples':save('ledger',ledger)}
    reproduction=save('reproduction',{'scope':'synthetic fresh boundary'})
    monkeypatch.setattr('sec.reproduce.verify_reproduction_proof',lambda *a,**k:None)
    from test_report_evidence import populate_typed_negative
    typed=populate_typed_negative(tmp_path,monkeypatch,study,analyze_paired(rows,analysis),rows)
    return {'format':'sec-run-index-v2','study':study,**typed}


def test_completed_negative_study_is_deliverable(complete_negative_study):
    from sec.report import delivery_status
    result=delivery_status(complete_negative_study)
    assert result['status']=='delivered' and result['open_requirements']==[]
    assert result['study']['analysis']['primary_effect_us']==-10
    assert not result['study']['analysis']['primary_gate_open']


@pytest.mark.parametrize('field',['component','integrated','qualification','resolved_samples','replication','analysis'])
def test_missing_required_study_evidence_prevents_delivery(complete_negative_study,field):
    from sec.report import delivery_status
    del complete_negative_study['study'][field]
    assert delivery_status(complete_negative_study)['status']=='in_progress'


def test_missing_reproduction_prevents_delivery(complete_negative_study):
    from sec.report import delivery_status
    del complete_negative_study['reproduction']
    assert 'R23' in delivery_status(complete_negative_study)['open_requirements']


def test_source_ready_gate_consumes_current_flat_bindings_and_rejects_drift(tmp_path):
    from sec.preregister import _source_order_gate
    from sec.assets import file_sha256
    import subprocess
    source=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
    bindings={}
    for phase,paths in {'13A':['sec/confirm.py'],'14A':['sec/decode.py'],'16A':['sec/report.py','sec/reproduce.py']}.items():
        path=tmp_path/(phase+'.json')
        publish_json(path,{'phase':phase,'status':'source_ready','reviewed':True,'source_commit':source,
                           'source_hashes':{name:file_sha256(__import__('pathlib').Path(name)) for name in paths}})
        bindings[phase]=file_binding(path)
    _source_order_gate(bindings)
    record=read_verified_json(bindings['16A']['path']);record['source_hashes']['sec/reproduce.py']='0'*64
    publish_json(bindings['16A']['path'],record);bindings['16A']=file_binding(__import__('pathlib').Path(bindings['16A']['path']))
    with pytest.raises(ValueError,match='bytes changed'):_source_order_gate(bindings)
    del bindings['16A']
    with pytest.raises(KeyError):_source_order_gate(bindings)


def test_producer_verification_rejects_changed_root_binary_source_and_lock(tmp_path):
    from sec.report import verify_producer_context
    from sec.reproduce import consumer_identity
    context=consumer_identity()
    context['python_binding']=file_binding(__import__('pathlib').Path(context['executable']))
    verify_producer_context(context)
    for key,value in [('project_root',str(tmp_path)),('python_binding',{'path':context['python_binding']['path'],'sha256':'0'*64}),
                      ('executable',str(tmp_path/'missing-python')),('dependency_lock',{'path':context['dependency_lock']['path'],'sha256':'0'*64}),
                      ('executable_hashes',{'sec/report.py':'0'*64})]:
        changed=copy.deepcopy(context);changed[key]=value
        with pytest.raises((ValueError,OSError)):verify_producer_context(changed)


def test_closed_producer_subprocess_checks_actual_prefix_and_import(tmp_path):
    from sec.report import producer_verification
    from sec.reproduce import consumer_identity
    from pathlib import Path
    context=consumer_identity();context['python_binding']=file_binding(Path(context['executable']))
    # A failed sealed input is sufficient to prove the actual closed command ran
    # its original-context checks before any normalization or body access.
    request=tmp_path/'request.json';publish_json(request,{'producer':context,'study':{'protocol':{'path':str(tmp_path/'missing-protocol'),'sha256':'0'*64}}})
    with pytest.raises(ValueError,match='producer verification failed'):
        producer_verification(request,tmp_path/'response.json')
    log=(tmp_path/'response.json.log').read_text()
    assert 'missing-protocol' in log
    changed=read_verified_json(request);changed['producer']['prefix']=str(Path(context['prefix']).parent);publish_json(request,changed)
    with pytest.raises(ValueError,match='producer verification failed'):
        producer_verification(request,tmp_path/'wrong-response.json')
    assert 'producer prefix/import' in (tmp_path/'wrong-response.json.log').read_text()


def test_storage_forecast_uses_actual_phase_checkpoint_and_block_counts():
    from sec.report import storage_forecast
    observations={'ordinary':{'rows':8,'bytes':88000000,'control_seconds':1,
        'storage_components':{'fixed_bytes':100,'per_phase_bytes':2000,'per_checkpoint_bytes':300,'per_block_bytes':400,'other_per_measured_row_bytes':500}}}
    counts={'component_rows':10,'integrated_rows':20,'retained_copies':2,'phases':3,'checkpoints':90,'blocks':45}
    result=storage_forecast(observations,counts,available_bytes=1000000)
    assert result['ordinary_estimated_bytes']==2*(100+3*2000+90*300+45*400+30*500)
    assert result['estimate_model']=='explicit_phase_checkpoint_block_components'


def test_unrelated_r07_bytes_do_not_close_a_populated_study(complete_negative_study,tmp_path):
    from sec.report import delivery_status
    path=tmp_path/'unrelated.txt';path.write_text('not original evidence')
    complete_negative_study['requirements']['R07']=[{'kind':'source_audit','evidence':file_binding(path)}]
    assert 'R07' in delivery_status(complete_negative_study)['open_requirements']


def test_contradictory_authoritative_review_cannot_be_overridden(complete_negative_study):
    from sec.report import delivery_status
    from pathlib import Path
    binding=complete_negative_study['reviews']['scientific_claim_scope'];receipt=read_verified_json(binding['path'])
    assessment=read_verified_json(receipt['assessment']['path']);assessment['verdict']='needs_fixes'
    publish_json(Path(receipt['assessment']['path']),assessment);receipt['assessment']=file_binding(Path(receipt['assessment']['path']))
    publish_json(Path(binding['path']),receipt)
    complete_negative_study['reviews']['scientific_claim_scope']=file_binding(Path(binding['path']))
    assert 'R25' in delivery_status(complete_negative_study)['open_requirements']


def test_dense_only_tuning_cannot_satisfy_r18(complete_negative_study):
    from sec.report import delivery_status
    from pathlib import Path
    item=next(e for e in complete_negative_study['requirements']['R18'] if e['kind']=='calibration')
    path=Path(item['evidence']['path']);record=read_verified_json(path);del record['tuning']['qwen']['selective_gumbel'];publish_json(path,record)
    item['evidence']=file_binding(path)
    assert 'R18' in delivery_status(complete_negative_study)['open_requirements']


def test_wrong_review_study_binding_prevents_delivery(complete_negative_study):
    from sec.report import delivery_status
    from pathlib import Path
    binding=complete_negative_study['reviews']['implementation_recovery'];receipt=read_verified_json(binding['path'])
    receipt['subject']['study_sha256']='0'*64;publish_json(Path(binding['path']),receipt)
    complete_negative_study['reviews']['implementation_recovery']=file_binding(Path(binding['path']))
    assert 'R25' in delivery_status(complete_negative_study)['open_requirements']


def test_common_configuration_only_is_not_independent_tuning(complete_negative_study):
    from sec.report import delivery_status
    from pathlib import Path
    item=next(e for e in complete_negative_study['requirements']['R18'] if e['kind']=='calibration')
    value=read_verified_json(item['evidence']['path'])
    value['tuning']={model:{m:rows[-1:] for m,rows in methods.items()} for model,methods in value['tuning'].items()}
    path=Path(item['evidence']['path']);publish_json(path,value);item['evidence']=file_binding(path)
    assert 'R18' in delivery_status(complete_negative_study)['open_requirements']


def test_selected_configuration_must_minimize_actual_weighted_cost(complete_negative_study):
    from sec.report_evidence import calibration
    from pathlib import Path
    from sec.artifacts import canonical_sha256
    item=next(e for e in complete_negative_study['requirements']['R18'] if e['kind']=='calibration')
    path=Path(item['evidence']['path']);record=read_verified_json(path)
    record['selected']['smol']['dense_fused']=canonical_sha256(record['tuning']['smol']['dense_fused'][0]['configuration'])
    publish_json(path,record)
    with pytest.raises(ValueError,match='weighted complete-cost minimum'):calibration(file_binding(path))


def test_tuning_measurements_cannot_be_relabelled_to_other_model(complete_negative_study):
    from sec.report_evidence import calibration
    from pathlib import Path
    item=next(e for e in complete_negative_study['requirements']['R18'] if e['kind']=='calibration')
    path=Path(item['evidence']['path']);record=read_verified_json(path)
    record['tuning']['smol']['dense_fused']=record['tuning']['qwen']['dense_fused']
    publish_json(path,record)
    with pytest.raises(ValueError,match='configuration/model'):calibration(file_binding(path))


def test_rendered_run_and_endpoint_tables_have_adjacent_markdown_rows(tmp_path,monkeypatch):
    from sec.report import report
    # Presentation-only seam: semantic validation has independent raw tests.
    # This fixture checks the final writer, not just render_sections' fragments.
    raw=tmp_path/'raw.json';publish_json(raw,{'scope':'synthetic formatting fixture'})
    row={'method_id':'dense','measurement_role':'complete_request','complete_request_us':10,'ttft_us':8,
         'decode_us_per_generated_token':2,'tokens_per_request_second':100000,'prompt_tokens':5,'generated_tokens':1,
         'termination':'eos','head_fraction':.2,'amdahl_head_elimination_speedup':1.25,'provenance':{'raw':file_binding(raw)}}
    monkeypatch.setattr('sec.report.delivery_status',lambda index:{'status':'in_progress','open_requirements':['R01'],'study':None,
        'synthesis':{'development':[{'endpoints':[row]}]}})
    index=tmp_path/'index.json';publish_json(index,{'format':'sec-run-index-v2','runs':[{'id':'fixture','outcome':'complete','producer_source_commit':'synthetic','evidence':file_binding(raw)}]})
    report(index,tmp_path/'out');lines=(tmp_path/'out/RESULTS.md').read_text().splitlines()
    for header in ('| Run |','| Method |'):
        i=next(i for i,line in enumerate(lines) if line.startswith(header))
        assert lines[i+1].startswith('|---') and lines[i+2].startswith('| ')
    assert '| dense | complete_request | 10 | 8 | 2 | 100000 | 5/1 | eos | 0.2 | 1.25 | '+file_binding(raw)['sha256']+' |' in lines


def test_r18_rejects_final_claim_without_actual_sampling_domains(complete_negative_study,monkeypatch):
    from sec.report_evidence import calibration
    monkeypatch.setattr('sec.development_tuning.verify_pilot_sampling',actual_pilot_sampling)
    index=complete_negative_study
    binding=next(item['evidence'] for item in index['requirements']['R18'] if item['kind']=='calibration')
    with pytest.raises(ValueError,match='sampling domain'):
        calibration(binding)


@pytest.mark.parametrize('mutation',['format','baseline','asset'])
def test_r18_joins_replica_to_its_selected_model_format_and_baseline(complete_negative_study,mutation):
    import yaml
    from pathlib import Path
    from sec.report_evidence import calibration
    binding=next(item['evidence'] for item in complete_negative_study['requirements']['R18'] if item['kind']=='calibration')
    record=read_verified_json(binding['path']);freeze=read_verified_json(record['freeze']['path'])
    path=Path(freeze['protocols']['replication']['path']);replica=yaml.safe_load(path.read_text())
    if mutation=='format':replica['contrasts']['primary']['sec_config']=replica['sec_config']
    elif mutation=='baseline':
        replica['contrasts']['primary']['baseline_id']='dense_fused'
        configs=replica['runner']['contrasts']['primary']['method_configs']
        configs['dense_fused']=configs.pop('dense_certified')
    else:
        spec=replica['runner']['contrasts']['primary']
        source=Path(spec['sketch_manifest']);asset=__import__('json').loads(source.read_text())
        asset['identity']=replica['sec_config'];source.write_text(__import__('json').dumps(asset))
        replica['runner']['used_inputs']['smol-sketch']=file_binding(source)
    path.write_text(yaml.safe_dump(replica));freeze['protocols']['replication']=file_binding(path)
    publish_json(Path(record['freeze']['path']),freeze);record['freeze']=file_binding(Path(record['freeze']['path']))
    publish_json(Path(binding['path']),record)
    with pytest.raises(ValueError,match='selected.*format|format.*selected|selected.*baseline'):
        calibration(file_binding(Path(binding['path'])))


def test_r18_cannot_hide_declared_contrast_by_omitting_runner_entry(complete_negative_study):
    import copy
    import yaml
    from pathlib import Path
    from sec.report_evidence import calibration
    binding=next(item['evidence'] for item in complete_negative_study['requirements']['R18'] if item['kind']=='calibration')
    record=read_verified_json(binding['path']);freeze=read_verified_json(record['freeze']['path'])
    path=Path(freeze['protocols']['replication']['path']);replica=yaml.safe_load(path.read_text())
    # A second actual declared and joined contrast remains valid after primary
    # is removed, so neither an empty mapping nor unrelated row checks explain
    # rejection. Existing R18 physical-phase readers/minimum checks still run.
    replica['contrasts']['kept']=copy.deepcopy(replica['contrasts']['primary'])
    replica['runner']['contrasts']['kept']=copy.deepcopy(replica['runner']['contrasts']['primary'])
    replica['runner']['contrasts'].pop('primary')
    replica['contrasts']['primary'].pop('sec_config')
    replica['contrasts']['primary']['baseline_id']='wrong-selected-baseline'
    path.write_text(yaml.safe_dump(replica));freeze['protocols']['replication']=file_binding(path)
    publish_json(Path(record['freeze']['path']),freeze);record['freeze']=file_binding(Path(record['freeze']['path']))
    publish_json(Path(binding['path']),record)
    with pytest.raises(ValueError,match='declared.*runner.*coverage'):
        calibration(file_binding(Path(binding['path'])))


@pytest.mark.parametrize('mutation',['substituted','missing','extra','unknown_underlying'])
def test_r18_rejects_invalid_method_coverage(complete_negative_study,mutation):
    import yaml
    from pathlib import Path
    from sec.report_evidence import calibration
    binding=next(item['evidence'] for item in complete_negative_study['requirements']['R18'] if item['kind']=='calibration')
    record=read_verified_json(binding['path']);freeze=read_verified_json(record['freeze']['path'])
    path=Path(freeze['protocols']['replication']['path']);replica=yaml.safe_load(path.read_text())
    pair={'baseline_id':'native_dense','sec_id':'selective_gumbel','comparison_role':'native_practical'}
    replica['contrasts']['primary'].update(pair)
    replica['analysis']['contrast_methods']={'primary':copy.deepcopy(pair)}
    spec=replica['runner']['contrasts']['primary']
    spec['method_configs']={m:copy.deepcopy(record['tuning']['smol'][m][-1]['configuration'])
                            for m in ('native_dense','selective_gumbel')}
    def save():
        path.write_text(yaml.safe_dump(replica));freeze['protocols']['replication']=file_binding(path)
        publish_json(Path(record['freeze']['path']),freeze);record['freeze']=file_binding(Path(record['freeze']['path']))
        publish_json(Path(binding['path']),record)
        return file_binding(Path(binding['path']))
    # Both actual selected configurations, model format, bound asset and the
    # declared/analysis pair agree before the only malformed-key mutation.
    assert calibration(save())==record
    if mutation=='substituted':
        spec['method_configs']={'unknown_native':{},'unknown_selective':{}}
    elif mutation=='missing':
        spec['method_configs'].pop('selective_gumbel')
    elif mutation=='extra':
        spec['method_configs']['unknown_selective']={}
    else:
        # Exact slots alone cannot establish an actual tuned method.
        pair['sec_id']='unknown_selective'
        replica['contrasts']['primary']['sec_id']=pair['sec_id']
        replica['analysis']['contrast_methods']['primary']['sec_id']=pair['sec_id']
        spec['method_configs'][pair['sec_id']]=spec['method_configs'].pop('selective_gumbel')
    assert replica['analysis']['contrast_methods']['primary']==pair
    assert all(replica['contrasts']['primary'][key]==value for key,value in pair.items())
    with pytest.raises(ValueError,match='method.*coverage|method.*pair|method.*selected'):
        calibration(save())


@pytest.mark.parametrize('baseline,sec', [
    ('constant_dispatch/dense_certified', 'constant_dispatch/selective_gumbel'),
    ('dense_certified', 'dispatched_selective_gumbel'),
])
def test_r18_accepts_complete_selected_wrapper_pairs(complete_negative_study, baseline, sec):
    import yaml
    from pathlib import Path
    from sec.development_tuning import underlying_method
    from sec.report_evidence import calibration
    binding=next(item['evidence'] for item in complete_negative_study['requirements']['R18'] if item['kind']=='calibration')
    record=read_verified_json(binding['path']);freeze=read_verified_json(record['freeze']['path'])
    path=Path(freeze['protocols']['replication']['path']);replica=yaml.safe_load(path.read_text())
    pair={'baseline_id':baseline,'sec_id':sec,'comparison_role':'strict_same_tape'}
    replica['contrasts']['primary'].update(pair)
    replica['analysis']['contrast_methods']={'primary':copy.deepcopy(pair)}
    replica['runner']['contrasts']['primary']['method_configs']={
        m:record['tuning']['smol'][underlying_method(m)][-1]['configuration'] for m in (baseline,sec)}
    path.write_text(yaml.safe_dump(replica));freeze['protocols']['replication']=file_binding(path)
    publish_json(Path(record['freeze']['path']),freeze);record['freeze']=file_binding(Path(record['freeze']['path']))
    publish_json(Path(binding['path']),record)
    assert calibration(file_binding(Path(binding['path'])))==record
