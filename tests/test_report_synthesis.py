"""Literal endpoints/resources retain their raw and inferential provenance."""
import pytest
from sec.artifacts import publish_json
from sec.resume import file_binding


def test_request_endpoints_do_not_confuse_generation_with_head_projection(tmp_path):
    from sec.report_synthesis import request_endpoint
    raw=tmp_path/'raw.json';publish_json(raw,{'fixture':'explicit synthetic timing'})
    row={'elapsed_ns':100000,'method_id':'dense','document_id':'d','sample_id':1,'guarantee':'certified_real_head',
         'result':{'telemetry':{'trajectory':{'request_ns':90000,'prefill_ns':50000,'ttft_ns':70000,'decode_ns':40000,
           'generated_length':2,'prefill_chunk_lengths':[3,2],'kv_offsets':[5,6], 'sampled_eos_steps':[1],'termination':'eos',
           'workload':{'kind':'natural_eos','context_limit':32,'max_new_tokens':4},'step_times':[{'head_ns':10000,'body_ns':5000,'decode_ns':20000}]*2}}}}
    result=request_endpoint(row,'complete_request',file_binding(raw))
    assert result['complete_request_us']==100 and result['ttft_us']==70
    assert result['decode_us_per_generated_token']==20 and result['tokens_per_request_second']==20000
    assert result['prompt_tokens']==5 and result['generated_tokens']==2 and result['sampled_eos_steps']==[1]
    assert result['head_fraction']==.2 and result['amdahl_head_elimination_speedup']==1.25
    assert result['provenance']['raw']==file_binding(raw)
    assert 'projection' in result['amdahl_scope'] and result['memory']['value'] is None


def test_complete_synthesis_requires_actual_endpoint_and_resource_sections():
    from sec.report_synthesis import validate_final_synthesis
    with pytest.raises(ValueError,match='synthesis|section'):validate_final_synthesis({'format':'sec-synthesis-v1'})


from test_reproduce import representative_raw_fixture


def test_historical_reader_rejects_changed_actual_committed_child(representative_raw_fixture,tmp_path):
    from sec.report_synthesis import historical_phase
    result,raw,manifest=historical_phase(file_binding(tmp_path/'balanced/result.json'))
    assert len(raw['observations'])==2
    next((tmp_path/'balanced').rglob('observations-*.json')).write_bytes(b'changed')
    with pytest.raises(ValueError):historical_phase(file_binding(tmp_path/'balanced/result.json'))


def test_endpoint_renderer_exposes_measured_and_projected_distinctions(tmp_path):
    from sec.report_synthesis import render_sections
    row={'method_id':'dense','measurement_role':'natural_eos','complete_request_us':10,'ttft_us':8,
         'decode_us_per_generated_token':2,'tokens_per_request_second':100000,'prompt_tokens':5,'generated_tokens':1,
         'termination':'eos','head_fraction':.2,'amdahl_head_elimination_speedup':1.25,'provenance':{'raw':{'sha256':'a'*64}}}
    text='\n'.join(render_sections({'development':[{'endpoints':[row]}]}))
    assert 'TTFT us' in text and 'Decode us/token' in text and 'Amdahl projection' in text and 'a'*64 in text
