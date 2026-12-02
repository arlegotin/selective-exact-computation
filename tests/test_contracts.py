"""Boundary tests: wrong publication/config/result states must fail closed."""
import dataclasses
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import pytest
import yaml

from sec.artifacts import canonical_sha256, publish_atomic
from sec.config import load_config, temperature_from_text, temperature_route, validate_record
from sec.contracts import Array, Interval, SampleResult, TapeCursor, TapeKey, validate_array


def write_config(tmp_path, changes=None):
    value = {"schema_version": 1, "kind": "reference", "experiment_phase": "exploratory", "reference": {"law": "real_dot_full_softmax", "weight_dtype": "bfloat16", "hidden_storage_dtype": "float32", "body_quantization": "none", "temperature_requested_text": "1.0", "temperature_f32_bits": "0x3f800000", "top_k": None, "top_p": None, "min_p": None, "fixed_mask": None}, "missing_fields": {}}
    value.update(changes or {})
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value))
    return path


def test_canonical_hash_ignores_mapping_order():
    assert canonical_sha256({"a": 1, "b": 2}) == canonical_sha256({"b": 2, "a": 1})
    assert canonical_sha256({"a": 1}) == "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"


@pytest.mark.parametrize("key", ["project_timeout_seconds", "max_refinement_rounds", "max_precision_bits", "surprise"])
def test_unknown_config_key_rejected(tmp_path, key):
    with pytest.raises(ValueError):
        load_config(write_config(tmp_path, {key: 1}))


def test_nested_unknown_key_rejected(tmp_path):
    path = write_config(tmp_path)
    value = yaml.safe_load(path.read_text())
    value["reference"]["max_precision_bits"] = 100
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize("text", ["0", "-1", "NaN", "Infinity", "-Infinity", "1e-1000", "1e1000"])
def test_invalid_temperature_rejected(text):
    with pytest.raises(ValueError):
        temperature_from_text(text)


def test_subnormal_preserved_and_cpu_routed(tmp_path):
    assert temperature_from_text("1.401298464324817070923729583289916131280e-45") == 1
    assert temperature_route(1) == "cpu"
    path = write_config(tmp_path)
    value = yaml.safe_load(path.read_text())
    value["reference"].update(temperature_requested_text="1.401298464324817e-45", temperature_f32_bits="0x00000001")
    path.write_text(yaml.safe_dump(value))
    assert load_config(path)["reference"]["temperature_f32_bits"] == "0x00000001"


def test_temperature_rounds_directly_to_nearest_even_binary32():
    # Above a binary32 midpoint but rounds to that midpoint in binary64.
    assert temperature_from_text("1.0000000596046447753906250000000000000001") == 0x3F800001
    assert temperature_from_text("1.000000059604644775390625") == 0x3F800000


def test_load_writes_canonical_json_and_hash(tmp_path):
    path = write_config(tmp_path)
    value = load_config(path)
    assert json.loads(path.with_suffix(".canonical.json").read_text()) == value
    assert path.with_suffix(".sha256").read_text().strip() == canonical_sha256(value)


@pytest.mark.parametrize("token,certificate", [(None, "q1"), (1, None)])
def test_certified_requires_token_and_certificate(token, certificate):
    with pytest.raises(ValueError):
        SampleResult(token, "certified", "certified_real_head", certificate, {}, None)


@pytest.mark.parametrize("status", ["unresolved", "invalid"])
def test_unfinished_result_cannot_emit_token(status):
    with pytest.raises(ValueError):
        SampleResult(3, status, "certified_real_head", None, {"failure_reason": "unfinished"}, {"sample_id": 1})


def test_unfinished_result_requires_recovery_evidence():
    with pytest.raises(ValueError):
        SampleResult(None, "unresolved", "certified_real_head", None, {}, None)


def test_interval_and_tape_are_immutable_and_validate():
    with pytest.raises(ValueError):
        Interval(Fraction(2), Fraction(1))
    cursor = TapeCursor(TapeKey(7, 1, 2, "gumbel", 1), 1, b"\x80")
    with pytest.raises(dataclasses.FrozenInstanceError):
        cursor.consumed_bits = 2
    with pytest.raises(ValueError):
        TapeCursor(cursor.key, 9, b"\x80")


def test_array_records_actual_layout_and_rejects_objects():
    import numpy as np
    raw = np.zeros((2, 3), dtype=np.float32)
    assert isinstance(raw, Array)
    array = validate_array(raw)
    assert array.shape == (2, 3)
    assert array.strides == (12, 4)
    assert array.dtype == "float32"
    with pytest.raises(TypeError):
        validate_array([[0]])


def test_corrupt_publication_leaves_no_final_or_partial_file(tmp_path):
    out = tmp_path / "shard.bin"
    with pytest.raises(ValueError):
        publish_atomic(out, b"corrupt", hashlib.sha256(b"correct").hexdigest())
    assert list(tmp_path.iterdir()) == []


def test_atomic_publication_publishes_verified_bytes(tmp_path):
    out = tmp_path / "shards" / "one.bin"
    publish_atomic(out, b"correct", hashlib.sha256(b"correct").hexdigest())
    assert out.read_bytes() == b"correct"


def test_run_schema_requires_hash_for_used_artifact():
    record = {"schema_version": 1, "used_artifacts": ["model_file_hashes"]}
    with pytest.raises(ValueError):
        validate_record("run", record)


def test_run_index_delivered_cannot_have_open_requirements():
    record = {"schema_version": 1, "project_status": "delivered", "stages": {}, "open_requirements": [{"id": "R01", "reason": "not run", "restart_command": ".venv/bin/python -m sec doctor --out artifacts/environment.json"}], "run_manifests": [], "protocols": []}
    with pytest.raises(ValueError):
        validate_record("run-index", record)
    record["project_status"] = "in_progress"
    validate_record("run-index", record)


def test_all_repository_configs_are_valid():
    for path in Path("configs").glob("*.yaml"):
        load_config(path)


def test_mpfr_smoke_certifies_strict_enclosure():
    from sec.environment import mpfr_smoke
    result = mpfr_smoke()
    assert result["status"] == "passed"
    lo = Fraction(result["lower_numerator"], result["lower_denominator"])
    hi = Fraction(result["upper_numerator"], result["upper_denominator"])
    assert lo < Fraction(1, 3) < hi


def test_doctor_records_real_environment_and_publishes(tmp_path):
    from sec.environment import doctor
    path = tmp_path / "environment.json"
    result = doctor(path)
    assert result["python"]["version"].startswith("3.12.")
    assert result["disk"]["free_bytes"] > 0
    assert result["mpfr"]["status"] == "passed"
    assert result["gpu_numerical_qualification"] == "not_performed"
    assert "vm_stat" in result["commands"]
    assert "permission" in result["mlx"]["status"] or result["mlx"]["status"] in {"passed", "unavailable", "probe_failed"}
    assert json.loads(path.read_text()) == result


def test_missing_null_reason_rejected_for_config(tmp_path):
    value = yaml.safe_load(Path("configs/backend.yaml").read_text())
    value["missing_fields"] = {}
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        load_config(path)


def test_confirmation_refuses_pilot_unknowns(tmp_path):
    value = yaml.safe_load(Path("configs/confirmation_draft.yaml").read_text())
    value["experiment_phase"] = "confirmatory"
    path = tmp_path / "freeze.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        load_config(path)


def interim_run():
    absent = "end_utc source_dirty_patch_sha256 model_repository model_revision model_file_hashes tokenizer_hashes dataset_revision document_manifest_sha256 hidden_state_manifest_sha256 weight_layout_sha256 sketch_sha256 certificate_sha256 gumbel_table_sha256 kernel_source_sha256 compiled_options qualification_id rng_algorithm rng_mapping_version seed sample_id_range temperature_f32_bits temperature_requested_text timing_boundary cache_regime replay_order_hash warmup_rule block_order_seed session_weights resource_budget_bytes actual_peak_memory_bytes output_shard_hashes failure_or_exclusion_reason parent_run_id".split()
    return {"schema_version": 1, "run_id": "wp00-test", "phase": "exploratory", "status": "complete", "start_utc": "2026-11-03T00:00:00Z", "source_commit": "e90ce00eedf8f1731e79d1b21bd89c622ebbc61f", "dependency_lock_sha256": hashlib.sha256(b"actual lock fixture").hexdigest(), "protocol_sha256": hashlib.sha256(b"actual protocol fixture").hexdigest(), "canonical_config_sha256": hashlib.sha256(b"actual config fixture").hexdigest(), "environment_sha256": hashlib.sha256(b"actual environment fixture").hexdigest(), **dict.fromkeys(absent), "missing_fields": dict.fromkeys(absent, "not_reached"), "used_artifacts": ["dependency_lock_sha256", "protocol_sha256", "canonical_config_sha256", "environment_sha256"]}


def test_interim_run_accepts_unreached_artifacts_but_rejects_used_missing_hash():
    record = interim_run()
    validate_record("run", record)
    record["used_artifacts"].append("model_file_hashes")
    with pytest.raises(ValueError):
        validate_record("run", record)


def test_run_nulls_need_reasons_and_hashes_cannot_be_empty():
    record = interim_run()
    del record["missing_fields"]["model_file_hashes"]
    with pytest.raises(ValueError):
        validate_record("run", record)
    record = interim_run()
    record["environment_sha256"] = ""
    with pytest.raises(ValueError):
        validate_record("run", record)


def test_duplicate_yaml_keys_rejected(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("schema_version: 1\nschema_version: 2\n")
    with pytest.raises(ValueError):
        load_config(path)


def test_corrupt_publication_preserves_existing_final(tmp_path):
    path = tmp_path / "existing.bin"
    path.write_bytes(b"previous verified evidence")
    with pytest.raises(ValueError):
        publish_atomic(path, b"bad", hashlib.sha256(b"good").hexdigest())
    assert path.read_bytes() == b"previous verified evidence"


def test_run_index_delivered_rejects_pending_stage_even_when_ledger_empty():
    value = {"schema_version": 1, "project_status": "delivered", "stages": {"WP01": {"status": "pending", "run_manifest_paths": [], "protocol_sha256": None, "reason": "not started", "restart_command": "python -m sec doctor --out artifacts/environment.json"}}, "open_requirements": [], "run_manifests": [], "protocols": []}
    with pytest.raises(ValueError):
        validate_record("run-index", value)


def test_head_asset_rejects_wrong_metadata_dtype_and_missing_source_hash():
    import numpy as np
    from sec.contracts import HeadAsset
    kwargs = dict(model_revision="abc", weight_sha256="", vocabulary_sha256=hashlib.sha256(b"vocabulary fixture").hexdigest(), V=2, d=3, d_padded=64, source_dtype="bfloat16", packed_codes=np.zeros((2, 12), dtype=np.uint32), scales=np.zeros((2, 1), dtype=np.float64), affine_biases=np.zeros((2, 1), dtype=np.float32), residual_norm_up=np.zeros((2, 1), dtype=np.float32), group_size=64, bits=6, original_rows=np.zeros((2, 3), dtype=np.uint16), output_bias=None, certificate_id="q1", support_row_ids=(0, 1), manifest_path=Path("fixture.json"))
    with pytest.raises(ValueError):
        HeadAsset(**kwargs)
    kwargs["weight_sha256"] = hashlib.sha256(b"weights fixture").hexdigest()
    with pytest.raises(ValueError):
        HeadAsset(**kwargs)


def test_math_config_binds_normative_temperature_and_target():
    value = load_config(Path("configs/math.yaml"))
    target = value["math"]["reference"]
    assert temperature_from_text(target["temperature_requested_text"]) == int(target["temperature_f32_bits"], 16) == 0x3F800000
    assert all(target[key] is None for key in ["top_k", "top_p", "min_p", "fixed_mask"])


def test_invalid_nested_math_temperature_fails(tmp_path):
    value = yaml.safe_load(Path("configs/math.yaml").read_text())
    value["math"]["reference"]["temperature_f32_bits"] = "0x00000000"
    path = tmp_path / "math.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        load_config(path)


def test_json_schema_itself_rejects_unexplained_run_null():
    from jsonschema import Draft202012Validator
    record = interim_run()
    del record["missing_fields"]["model_file_hashes"]
    schema = json.loads(Path("schemas/run.schema.json").read_text())
    assert list(Draft202012Validator(schema).iter_errors(record))


def test_doctor_redacts_identifying_metadata():
    from sec.environment import _redact
    value = _redact("Serial Number (system): SECRET\nHardware UUID: 1234\nChip: Apple M3 Max\n")
    assert "SECRET" not in value and "1234" not in value
    assert "Apple M3 Max" in value


def test_confirmatory_config_rejects_unreached_backend_qualification(tmp_path):
    value = yaml.safe_load(Path("configs/backend.yaml").read_text())
    value["experiment_phase"] = "confirmatory"
    path = tmp_path / "backend.yaml"
    path.write_text(yaml.safe_dump(value))
    with pytest.raises(ValueError):
        load_config(path)


def native_observation():
    """Complete native observation; omitted diagnostics are explicitly inapplicable."""
    unavailable = "support_mask_id coupled_reference_token mismatch_classification ideal_Q ideal_Q_G maximum_bound_width arithmetic_contribution noise_contribution initial_contenders final_contenders block_count mpfr_precisions_bits fallback_kind certificate_sha256 failure_or_exclusion_reason".split()
    record = {
        "schema_version": 1, "run_id": "native-fixture-run", "method_id": "D0",
        "model_id": "fixture-head", "document_id": "fixture-document", "chunk_id": "chunk-0",
        "timing_block_id": "block-0", "session_id": "session-0", "position": 0,
        "sample_id": 1, "V": 2, "d": 3, "d_p": 64, "B": 1, "context_tokens": 1,
        "elapsed_ns": 1000, "phase": "exploratory", "temperature_f32_bits": "0x3f800000",
        "hidden_state_sha256": hashlib.sha256(b"fixture hidden state").hexdigest(),
        "stage_ns": {"head": 1000}, "complete_boundary": True,
        "synchronization": "all_owned_streams_complete", "stream_ids": ["cpu"],
        "token_id": 1, "status": "native_finite", "guarantee": "empirical_only",
        "original_distinct_rows": 2, "row_read_count": 2, "modeled_bytes": 12,
        "fallback_count": 0, "fallback_ns": 0, "mpfr_rounds": 0, "random_words_consumed": 1,
        "device_active_bytes": 64, "device_cache_bytes": 0, "device_peak_bytes": 64,
        "process_rss_bytes": 1024, "swap_used_bytes": 0, "invalid_flag": False,
        "overflow_flag": False, "memory_pressure": "normal", "compile_status": "compiled",
        "warm_status": "warm", "config_sha256": hashlib.sha256(b"fixture config").hexdigest(),
        "protocol_sha256": hashlib.sha256(b"fixture protocol").hexdigest(),
        "kernel_sha256": hashlib.sha256(b"fixture kernel").hexdigest(),
        **dict.fromkeys(unavailable), "missing_fields": dict.fromkeys(unavailable, "not_applicable"),
        "used_artifacts": ["hidden_state_sha256", "config_sha256", "protocol_sha256", "kernel_sha256"],
    }
    record["raw_record_sha256"] = canonical_sha256(record)
    return record


@pytest.mark.parametrize("token,guarantee", [(None, "empirical_only"), (1, "certified_real_head"), (None, "certified_real_head")])
def test_native_finite_observation_rejects_missing_token_or_strict_guarantee(token, guarantee):
    from jsonschema import Draft202012Validator
    record = native_observation()
    validator = Draft202012Validator(json.loads(Path("schemas/observation.schema.json").read_text()))
    assert not list(validator.iter_errors(record))
    validate_record("observation", record)
    record.update(token_id=token, guarantee=guarantee)
    if token is None:
        record["missing_fields"]["token_id"] = "not_applicable"
    assert list(validator.iter_errors(record))
    with pytest.raises(ValueError):
        validate_record("observation", record)


@pytest.mark.parametrize("name", ["assets", "backend", "baselines", "confirmation_draft", "pilot", "sketch", "workloads"])
def test_standalone_config_schema_rejects_unresolved_confirmation(name):
    from jsonschema import Draft202012Validator
    value = yaml.safe_load(Path(f"configs/{name}.yaml").read_text())
    if name == "assets":
        # Acquired pins are now resolved. Construct the unresolved case explicitly
        # instead of assuming the production configuration remains incomplete.
        value["assets"]["models"][0]["weight_sha256"] = None
        value["missing_fields"]["assets.models.0.weight_sha256"] = "not_reached"
    validator = Draft202012Validator(json.loads(Path("schemas/config.schema.json").read_text()))
    assert not list(validator.iter_errors(value))
    value.update(experiment_phase="confirmatory", missing_fields={})
    assert list(validator.iter_errors(value))


def test_standalone_confirmatory_math_schema_preserves_full_softmax_policy_nulls():
    from jsonschema import Draft202012Validator
    value = yaml.safe_load(Path("configs/math.yaml").read_text())
    value["experiment_phase"] = "confirmatory"
    validator = Draft202012Validator(json.loads(Path("schemas/config.schema.json").read_text()))
    assert not list(validator.iter_errors(value))
    validate_record("config", value)


def test_standalone_confirmatory_backend_schema_accepts_concrete_settings():
    from jsonschema import Draft202012Validator
    value = yaml.safe_load(Path("configs/backend.yaml").read_text())
    value.update(experiment_phase="confirmatory", missing_fields={})
    value["backend"].update(qualification_id="fixture-qualified-kernel", compiler_options=["-fno-fast-math"], safety_allowance_bytes=1073741824)
    validator = Draft202012Validator(json.loads(Path("schemas/config.schema.json").read_text()))
    assert not list(validator.iter_errors(value))
    validate_record("config", value)
