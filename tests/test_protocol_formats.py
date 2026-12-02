"""Independent model selections survive final freeze and physical admission."""
import copy
import json
from pathlib import Path

import numpy as np
import pytest

from sec.artifacts import canonical_sha256, read_verified_json
from sec.contracts import SampleResult
from sec.resume import file_binding
from sec.development_tuning import validate_selected_configs
from test_preregister import concrete_protocol, freeze_case
from test_runtime_admission import admission_case


@pytest.fixture
def model_formats(tmp_path):
    selected = {}
    protocol = {'sec_config': {'bits': 6, 'group_size': 64},
                'analysis': {'primary_id': 'primary'}, 'contrasts': {},
                'runner': {'contrasts': {}, 'used_inputs': {}}}
    for contrast, model, fmt, baseline in (
        ('primary', 'qwen', {'bits': 6, 'group_size': 64}, 'dense_certified'),
        ('smol', 'smol', {'bits': 4, 'group_size': 32}, 'dense_fused'),
    ):
        configs = {'dense_certified': {'rows_per_group': 8, 'table_manifest': 'table'},
                   'dense_fused': {'rows_per_group': 2, 'table_manifest': 'table'},
                   'selective_gumbel': {'rows_per_group': 4, 'group_indexing': 'shift', 'table_manifest': 'table'},
                   'native_dense': {'compiled': True, 'logits_dtype': 'float32'}}
        selected[model] = {'sec_config': fmt, 'baseline_id': baseline, 'method_configs': configs}
        sketch = tmp_path / (model + '.json')
        sketch.write_text(json.dumps({'identity': fmt, 'certificate_id': model + '-certificate'}))
        protocol['runner']['used_inputs'][model] = file_binding(sketch)
        protocol['contrasts'][contrast] = {
            'model': model, 'sec_config': fmt, 'baseline_id': baseline,
            'sec_id': 'selective_gumbel', 'comparison_role': 'strict_same_tape',
            'temperature_f32_bits': '0x3f800000'}
        protocol['runner']['contrasts'][contrast] = {
            'sketch_manifest': str(sketch), 'certificate_id': model + '-certificate',
            'method_configs': {m: copy.deepcopy(configs[m]) for m in (baseline, 'selective_gumbel')}}
    return protocol, selected


def test_selected_formats_accept_independent_models_and_legacy_primary_fallback(model_formats):
    from sec.development_tuning import validate_selected_formats
    protocol, selected = model_formats
    validate_selected_configs(protocol, selected)
    protocol['contrasts']['primary'].pop('sec_config')
    validate_selected_formats(protocol, selected)


def test_new_final_selection_requires_explicit_format_even_when_global_matches(model_formats):
    protocol, selected = model_formats
    protocol['contrasts']['primary'].pop('sec_config')
    with pytest.raises(ValueError, match='explicit.*format'):
        validate_selected_configs(protocol, selected)


def test_final_selected_asset_requires_actual_byte_binding(model_formats):
    protocol, selected = model_formats
    protocol['runner']['used_inputs']['smol']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='bound.*sketch|sketch.*bound'):
        validate_selected_configs(protocol, selected)


@pytest.mark.parametrize('mutation', ['missing', 'extra'])
def test_selected_format_join_requires_exact_declared_runner_coverage(model_formats, mutation):
    from sec.development_tuning import validate_selected_formats
    protocol, selected = model_formats
    validate_selected_formats(protocol, selected, require_explicit=True)
    if mutation == 'missing':
        protocol['runner']['contrasts'].pop('smol')
        # These invalid declared choices cannot be hidden by omitting the join.
        protocol['contrasts']['smol'].pop('sec_config')
        protocol['contrasts']['smol']['baseline_id'] = 'dense_certified'
    else:
        protocol['runner']['contrasts']['undeclared'] = copy.deepcopy(protocol['runner']['contrasts']['smol'])
    with pytest.raises(ValueError, match='declared.*runner.*coverage'):
        validate_selected_formats(protocol, selected, require_explicit=True)


@pytest.mark.parametrize('mutation', ['declared', 'missing', 'asset', 'certificate', 'baseline'])
def test_final_selection_rejects_substituted_smol_format_or_pair(model_formats, mutation):
    protocol, selected = model_formats
    definition = protocol['contrasts']['smol']
    spec = protocol['runner']['contrasts']['smol']
    if mutation == 'declared':
        definition['sec_config'] = protocol['sec_config']
    elif mutation == 'missing':
        definition.pop('sec_config')
    elif mutation == 'asset':
        Path(spec['sketch_manifest']).write_text(json.dumps({
            'identity': protocol['sec_config'], 'certificate_id': spec['certificate_id']}))
        protocol['runner']['used_inputs']['smol'] = file_binding(Path(spec['sketch_manifest']))
    elif mutation == 'certificate':
        spec['certificate_id'] = 'wrong'
    else:
        definition['baseline_id'] = 'dense_certified'
        spec['method_configs'].pop('dense_fused')
        spec['method_configs']['dense_certified'] = selected['smol']['method_configs']['dense_certified']
    with pytest.raises(ValueError, match='selected.*format|format.*selected|certificate|selected.*baseline|explicit.*format'):
        validate_selected_configs(protocol, selected)


@pytest.mark.parametrize('role', ['native', 'attribution'])
def test_other_declared_comparisons_keep_own_baseline(model_formats, role):
    protocol, selected = model_formats
    definition = protocol['contrasts'].pop('smol')
    spec = protocol['runner']['contrasts'].pop('smol')
    name = 'native_practical' if role == 'native' else 'dense_attribution'
    baseline = 'native_dense' if role == 'native' else 'dense_certified'
    definition.update(baseline_id=baseline, comparison_role='native_practical' if role == 'native' else 'strict_same_tape')
    spec['method_configs'] = {m: selected['smol']['method_configs'][m] for m in (baseline, 'selective_gumbel')}
    protocol['contrasts'][name] = definition
    protocol['runner']['contrasts'][name] = spec
    validate_selected_configs(protocol, selected)


def test_protocol_schema_accepts_model_formats_but_keeps_primary_global(concrete_protocol):
    from sec.preregister import validate_protocol
    protocol = concrete_protocol
    protocol['contrasts']['smol']['sec_config'] = {'bits': 4, 'group_size': 32}
    protocol['contrasts']['primary']['sec_config'] = copy.deepcopy(protocol['sec_config'])
    validate_protocol(protocol)
    protocol['contrasts']['primary']['sec_config'] = {'bits': 8, 'group_size': 32}
    with pytest.raises(ValueError, match='primary.*format|primary.*configuration'):
        validate_protocol(protocol)


def test_real_smol_asset_admits_its_format_without_body_or_sampling(admission_case, monkeypatch):
    from sec.confirm import preflight_contrast
    _, admission, _, _, record = admission_case
    path = Path('artifacts/sketches/task7-v1/smol-q4-g32/manifest.json')
    if not path.exists():
        pytest.skip('local original certified sketch unavailable')
    manifest = json.loads(path.read_text())
    monkeypatch.setattr('sec.model_adapter.ModelAdapter.load', lambda *a: pytest.fail('admission evaluated body'))
    protocol = {'sec_config': {'bits': 6, 'group_size': 64}, 'qualification_id': record['qualification_id'],
                'contrasts': {'smol': {'model': 'smol', 'sec_config': {'bits': 4, 'group_size': 32},
                                      'temperature_f32_bits': '0x3f800000'}},
                'runner': {'mode': 'development_rehearsal', 'contrasts': {'smol': {
                    'sketch_manifest': str(path), 'certificate_id': manifest['certificate_id'],
                    'model_manifest': 'assets/manifests/smol.json', 'admission_manifest': str(admission),
                    'method_configs': {'selective_gumbel': {'rows_per_group': 8}}}}}}
    asset, actual = preflight_contrast(protocol, 'smol')
    assert (asset.bits, asset.group_size) == (4, 32)
    assert actual['qualification_id'] == record['qualification_id']
    protocol['contrasts']['smol']['sec_config'] = protocol['sec_config']
    with pytest.raises(ValueError, match='format/certificate'):
        preflight_contrast(protocol, 'smol')


def test_warmup_journal_records_actual_model_format(tmp_path):
    from sec.confirm import run_warmup, verify_warmup
    from sec.pilot_calibration import warmup_rule
    class Method:
        method_id = 'selective_gumbel'
        guarantee = 'certified_real_head'
        binding_id = 'synthetic-warmup'
        config = {}
        def sample(self, *args):
            return SampleResult(0, 'certified', self.guarantee, 'certificate', {}, None)
        def synchronize(self):
            pass
    fmt = {'bits': 4, 'group_size': 32}
    protocol = {'sec_config': {'bits': 6, 'group_size': 64},
                'contrasts': {'smol': {'model': 'smol', 'sec_config': fmt, 'temperature_f32_bits': '0x3f800000'}},
                'calibration': {'warmup_rule': warmup_rule(1000.)},
                'runner': {'rng_seed': 3322, 'used_inputs': {}, 'mode': 'development_rehearsal',
                           'warmup_policy': 'development_functional'}}
    states = {'s': {'h': np.array([1.], dtype=np.float32),
                    'provenance': {'document_id': 'wikitext/validation/0', 'position': 0}}}
    record = run_warmup(protocol, 'smol', (Method(),), states, tmp_path, 'synthetic')
    assert record['status'] == 'complete'
    journal = read_verified_json(tmp_path / 'compilation' / 'resume.json')
    assert journal['method_order']['stratum']['format_id'] == canonical_sha256(fmt)
    verify_warmup(record, tmp_path, protocol, contrast='smol')
    protocol['contrasts']['smol']['sec_config'] = protocol['sec_config']
    with pytest.raises(ValueError, match='warmup.*format'):
        verify_warmup(record, tmp_path, protocol, contrast='smol')


def test_three_protocol_freeze_preserves_independent_model_formats(freeze_case):
    import yaml
    from sec.artifacts import publish_json
    from sec.preregister import freeze_protocol
    from sec.replication import validate_parent_link
    from test_replication import replication_fixture
    config, draft, pilot_path, out = freeze_case
    pilot = read_verified_json(pilot_path)
    smol_format = {'bits': 4, 'group_size': 32}
    pilot['result']['selected']['smol']['sec_config'] = smol_format
    publish_json(pilot_path, pilot)
    sketch = out.parent / 'smol-selected.json'
    sketch.write_text(json.dumps({'identity': smol_format, 'certificate_id': 'smol-selected'}))
    bundle = config['confirmation']['locked_protocols']
    for role in ('component', 'decode'):
        protocol = bundle[role]
        protocol['pilot_manifest_sha256'] = file_binding(pilot_path)['sha256']
        protocol['contrasts']['body']['model'] = 'smol'
        protocol['runner']['used_inputs']['smol-selected'] = file_binding(sketch)
        for contrast, definition in protocol['contrasts'].items():
            if definition['model'] == 'smol':
                definition['sec_config'] = smol_format
                protocol['runner']['contrasts'][contrast].update(
                    sketch_manifest=str(sketch), certificate_id='smol-selected')
    bundle['replication'] = replication_fixture(bundle['component'], out.parent)
    draft.write_text(yaml.safe_dump(config))
    result = freeze_protocol(draft, pilot_path, out)
    frozen = {role: yaml.safe_load(Path(binding['path']).read_text()) for role, binding in result['protocols'].items()}
    assert frozen['component']['sec_config'] == {'bits': 6, 'group_size': 64}
    assert frozen['replication']['contrasts']['body']['sec_config'] == smol_format
    validate_parent_link(frozen['replication'], frozen['component'])
    frozen['replication']['contrasts']['body']['sec_config'] = frozen['component']['sec_config']
    with pytest.raises(ValueError, match='original workload'):
        validate_parent_link(frozen['replication'], frozen['component'])


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'substituted'])
def test_selected_formats_require_exact_declared_method_slots(model_formats, mutation):
    from sec.development_tuning import validate_selected_formats
    protocol, selected = model_formats
    validate_selected_formats(protocol, selected, require_explicit=True)
    spec = protocol['runner']['contrasts']['smol']
    if mutation == 'missing':
        spec['method_configs'].pop('selective_gumbel')
    elif mutation == 'extra':
        spec['method_configs']['native_dense'] = selected['smol']['method_configs']['native_dense']
    else:
        spec['method_configs'] = {'unknown_baseline': {}, 'unknown_sec': {}}
    with pytest.raises(ValueError, match='method.*coverage|method.*pair'):
        validate_selected_formats(protocol, selected, require_explicit=True)


@pytest.mark.parametrize('baseline,sec', [
    ('native_dense', 'selective_gumbel'),
    ('constant_dispatch/dense_fused', 'constant_dispatch/selective_gumbel'),
    ('dense_fused', 'dispatched_selective_gumbel'),
])
def test_selected_method_slots_preserve_supported_wrappers(model_formats, baseline, sec):
    from sec.development_tuning import underlying_method
    protocol, selected = model_formats
    definition = protocol['contrasts']['smol']
    definition.update(baseline_id=baseline, sec_id=sec,
                      comparison_role='native_practical' if baseline=='native_dense' else 'strict_same_tape')
    protocol['runner']['contrasts']['smol']['method_configs'] = {
        m: selected['smol']['method_configs'][underlying_method(m)] for m in (baseline, sec)}
    validate_selected_configs(protocol, selected)
