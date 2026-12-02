"""Real-model tests require explicit opt-in; fixtures never qualify a checkpoint."""
import os
from pathlib import Path
import pytest


def test_adapter_rejects_unverified_manifest(tmp_path):
    from sec.model_adapter import ModelAdapter
    p = tmp_path / 'manifest.json'; p.write_text('{}')
    with pytest.raises(ValueError, match='manifest|verified'):
        ModelAdapter.load(p)


@pytest.mark.real_assets
@pytest.mark.parametrize('name', ['smol', 'qwen'])
def test_pinned_body_head_equivalence_and_support_cache_isolation(name):
    if os.environ.get('SEC_REAL_ASSETS') != '1':
        pytest.skip('set SEC_REAL_ASSETS=1 for actual pinned model qualification')
    import mlx.core as mx
    from sec.model_adapter import ModelAdapter
    adapter = ModelAdapter.load(Path('assets/manifests') / f'{name}.json')
    report = adapter.check_equivalence()
    assert report['bitwise_equal'] and report['cache_bitwise_equal']
    assert adapter.head_weight is adapter.model.model.embed_tokens.weight
    assert adapter.head_weight.dtype == mx.bfloat16
    assert adapter.support_row_ids == tuple(range(adapter.manifest['V']))
    # Model rows absent from tokenizer display vocabulary remain legal embeddings.
    ids = mx.array([[0, adapter.manifest['V']-1]], dtype=mx.int32)
    hidden = adapter.final_hidden(ids, None)
    assert hidden.dtype == mx.bfloat16
    logits = adapter.native_logits(hidden[:, -1, :])
    mx.eval(logits)
    assert logits.shape == (1, adapter.manifest['V'])
    reference = adapter.new_cache(); isolated = adapter.new_cache()
    adapter.final_hidden(mx.array([[1, 2]], dtype=mx.int32), reference)
    offsets = [c.offset for c in reference]
    adapter.final_hidden(mx.array([[3]], dtype=mx.int32), isolated)
    assert [c.offset for c in reference] == offsets
    from sec.methods.native_dense import NativeDense
    method = NativeDense(adapter)
    assert callable(method.sample) and callable(method.synchronize)
    result = method.sample(hidden[:, -1, :], 0, 1701, 0x3f800000)
    assert result.status == 'native_finite' and result.guarantee == 'empirical_only'
    assert 0 <= result.token_id < adapter.manifest['V']
    with pytest.raises(ValueError, match='temperature'):
        method.sample(hidden[:, -1, :], 0, 1701, 0)
