"""Local original-BF16 MLX-LM boundary with the stock tied output projection."""
from __future__ import annotations
import hashlib
import inspect
import json
from pathlib import Path
from sec.assets import file_sha256, verify_manifest
from sec.artifacts import canonical_sha256
from sec.contracts import Array


BOS_POLICY='encode(add_special_tokens=False); prepend tokenizer.bos_token_id once when non-null; no chat template'


def encode_tokens(tokenizer,text,vocabulary_size):
    ids=tokenizer.encode(text,add_special_tokens=False)
    if tokenizer.bos_token_id is not None:ids=[tokenizer.bos_token_id]+ids
    if not ids or any(i<0 or i>=vocabulary_size for i in ids):
        raise ValueError('token outside original embedding support')
    return tuple(ids)


class ModelAdapter:
    @staticmethod
    def verified_manifest(model_manifest: Path):
        manifest = json.loads(Path(model_manifest).read_text())
        if manifest.get('status') != 'verified' or not manifest.get('inventory_sha256'):
            raise ValueError('model manifest must be verified and inventory-bound')
        inventory = json.loads(Path('configs/pinned_sources.json').read_text())
        if canonical_sha256(inventory) != manifest['inventory_sha256']:
            raise ValueError('model manifest inventory hash mismatch')
        candidates = [entry for entry in inventory['models'].values() if entry['repository'] == manifest.get('repository')]
        if len(candidates) != 1 or any(manifest.get(key) != candidates[0][key] for key in ('directory', 'revision', 'files')):
            raise ValueError('model manifest differs from pinned source')
        verify_manifest(manifest)
        source_config = json.loads((Path(manifest['directory'])/'config.json').read_text())
        if source_config.get('model_type') not in ('llama', 'qwen3') or source_config.get('auto_map') or source_config.get('quantization') or source_config.get('quantization_config'):
            raise ValueError('only inspected builtin unquantized model classes admitted')
        if not source_config.get('tie_word_embeddings'):
            raise ValueError('original model requires tied embeddings')
        return manifest,source_config

    @classmethod
    def load_encoder(cls,model_manifest:Path):
        """Load only the verified local tokenizer, with body encoder semantics."""
        manifest,config=cls.verified_manifest(model_manifest)
        from mlx_lm.utils import load_tokenizer
        tokenizer=load_tokenizer(Path(manifest['directory']).resolve(),
            {'trust_remote_code':False},eos_token_ids=config.get('eos_token_id'))
        encode=lambda text:encode_tokens(tokenizer,text,manifest['V'])
        encode.eos_token_ids=tuple(sorted(tokenizer.eos_token_ids))
        encode.model_context_limit=config['max_position_embeddings']
        return encode

    @classmethod
    def load(cls,model_manifest:Path)->'ModelAdapter':
        manifest,_=cls.verified_manifest(model_manifest)
        import mlx.core as mx
        from mlx_lm import load
        model, tokenizer = load(str(Path(manifest['directory']).resolve()), trust_remote_code=False)
        weight = model.model.embed_tokens.weight
        if weight.shape != (manifest['V'], manifest['d']) or weight.dtype != mx.bfloat16:
            raise ValueError('native source shape/dtype mismatch')
        if hasattr(model, 'lm_head'):
            raise ValueError('unexpected untied head')
        instance = cls()
        instance.model, instance.tokenizer, instance.manifest = model, tokenizer, manifest
        instance.head_weight = weight
        instance.support_row_ids = tuple(range(manifest['V']))
        module = Path(inspect.getfile(type(model)))
        instance.source_identity = {'model_class_source': str(module), 'model_class_sha256': file_sha256(module),
                                    'checkpoint_sha256': manifest['weight_sha256'],
                                    'tokenizer_sha256': manifest['files']['tokenizer.json']['sha256'],
                                    'head': 'model.model.embed_tokens.as_linear', 'tied_identity': True,
                                    'body_dtype': 'bfloat16', 'hidden_dtype': 'bfloat16', 'kv_dtype': 'bfloat16',
                                    'bos_policy': BOS_POLICY}
        return instance

    def new_cache(self):
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(self.model)

    def encode(self, text: str) -> tuple[int, ...]:
        return encode_tokens(self.tokenizer,text,self.manifest['V'])

    def final_hidden(self, token_ids: Array, kv_state: object | None = None) -> Array:
        return self.model.model(token_ids, cache=kv_state)

    def native_logits(self, h: Array) -> Array:
        return self.model.model.embed_tokens.as_linear(h)

    def check_equivalence(self) -> dict:
        """Check actual stock body/head and independent sequential KV paths."""
        import mlx.core as mx
        ids = mx.array([[0, 1, 2, self.manifest['V']-1]], dtype=mx.int32)
        stock = self.model(ids)
        hidden = self.final_hidden(ids, None)
        extracted = self.native_logits(hidden)
        mx.eval(stock, hidden, extracted)
        equal = bool(mx.array_equal(stock.view(mx.uint16), extracted.view(mx.uint16)).item())
        stock_cache, adapter_cache = self.new_cache(), self.new_cache()
        cache_equal = True
        for token in (ids[:, :3], ids[:, 3:]):
            original = self.model(token, cache=stock_cache)
            rebuilt = self.native_logits(self.final_hidden(token, adapter_cache))
            mx.eval(original, rebuilt)
            cache_equal &= bool(mx.array_equal(original.view(mx.uint16), rebuilt.view(mx.uint16)).item())
        if not equal or not cache_equal:
            raise ValueError('stock model and adapter source equivalence failed')
        return {'bitwise_equal': equal, 'cache_bitwise_equal': cache_equal, 'positions': 4,
                'incremental_positions': 4, 'vocabulary_rows': self.manifest['V'],
                'hidden_dtype': str(hidden.dtype), 'logits_dtype': str(stock.dtype),
                'reserved_last_row': self.manifest['V']-1, 'source_identity': self.source_identity}
