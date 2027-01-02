import json

import pytest

from canifinetune.bench.runner import BenchConfig, run_bench
from canifinetune.configuration import TrainingConfig
from canifinetune.estimator.memory import EstimateRequest, estimate
from canifinetune.recipes import RecipeRequest, generate_recipe
from canifinetune.training.runtime import RunConfig, train


def test_configuration_agrees_across_entrypoints(tmp_path):
    shared = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "method": "lora",
        "base_dtype": "fp32",
        "optimizer": "adamw_torch",
        "seq_len": 128,
        "micro_batch_size": 2,
        "lora_rank": 8,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "gradient_checkpointing": False,
        "attention_implementation": "eager",
        "loss_mode": "assistant",
    }
    request = EstimateRequest(**shared, gpu_vram_gb=16)
    bench = BenchConfig(**shared)
    recipe = RecipeRequest(**shared, gradient_accumulation_steps=1, output_dir=tmp_path / "recipe")
    generate_recipe(recipe)
    loaded = RunConfig.from_yaml(recipe.output_dir / "config.yaml")
    for key, value in request.training_fields().items():
        if key == "target_modules":
            continue
        assert bench.training_fields()[key] == value
        assert loaded.training_fields()[key] == value
    assert loaded.target_modules == estimate(request).planned_configuration["target_modules"]
    assert loaded.quantization == "none"


def test_invalid_and_unknown_configuration_is_rejected():
    for fields in (
        {"base_dtype": "guess"},
        {"attention_implementation": "auto"},
        {"optimizer": "rmsprop"},
        {"loss_backend": "chunked", "use_liger_kernel": True},
        {"seq_len": 1},
        {"surprise_option": True},
        {"method": "qlora", "quantization": "bf16"},
    ):
        with pytest.raises(ValueError):
            TrainingConfig(model_id="test/model", **fields)


def test_config_paths_and_unknown_yaml_fields(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        json.dumps(
            {"model_id": "test/model", "dataset_path": "data.jsonl", "output_dir": "trained"}
        )
    )
    loaded = RunConfig.from_yaml(path)
    assert loaded.dataset_path == str(tmp_path / "data.jsonl")
    assert loaded.output_dir == str(tmp_path / "trained")
    path.write_text('{"model_id": "test/model", "typo": 1}')
    with pytest.raises(ValueError, match="typo"):
        RunConfig.from_yaml(path)


def test_free_budget_does_not_change_overhead_or_repeat_safety():
    full = estimate(EstimateRequest(model_id="Qwen/Qwen2.5-1.5B-Instruct", gpu_vram_gb=16))
    free = estimate(
        EstimateRequest(model_id="Qwen/Qwen2.5-1.5B-Instruct", gpu_vram_gb=16, available_vram_gb=6)
    )
    assert free.memory == full.memory
    assert free.feasible == "no" and full.feasible == "yes"


def test_liger_calibrated_qwen_shrinks_logits_and_uncalibrated_family_stays_low():
    stock = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-1.5B-Instruct", gpu_vram_gb=16, seq_len=4096, use_network=False
        )
    )
    liger = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            gpu_vram_gb=16,
            seq_len=4096,
            use_liger_kernel=True,
            use_network=False,
        )
    )
    assert liger.confidence == "medium"
    assert liger.planned_configuration["loss_backend"] == "liger"
    assert liger.memory.logits_gb < stock.memory.logits_gb * 0.1

    uncalibrated = estimate(
        EstimateRequest(
            model_id="mistralai/Mistral-7B-v0.1",
            gpu_vram_gb=24,
            use_liger_kernel=True,
            use_network=False,
        )
    )
    assert uncalibrated.confidence == "low"
    assert any("uncalibrated" in warning for warning in uncalibrated.warnings)


def test_secondary_cuda_device_is_rejected_before_loading(monkeypatch):
    import sys
    from types import SimpleNamespace

    from canifinetune.configuration import TrainingConfig
    from canifinetune.training.runtime import validate_device

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    with pytest.raises(ValueError, match="secondary CUDA device"):
        validate_device(TrainingConfig(model_id="org/model"), "cuda:1")


@pytest.mark.parametrize(
    ("option", "value"), [("task", "dpo"), ("task", "grpo"), ("loss_backend", "chunked")]
)
def test_estimation_options_cannot_silently_run_as_stock_sft(tmp_path, option, value):
    fields = {"model_id": "test/tiny-llama", "local_files_only": True, option: value}
    plan = estimate(EstimateRequest(**fields, gpu_vram_gb=16, use_network=False))
    assert plan.planned_configuration[option] == value

    recipe = tmp_path / "recipe"
    with pytest.raises(ValueError, match=value):
        generate_recipe(RecipeRequest(**fields, output_dir=recipe))
    assert not recipe.exists()

    # Users can also edit a config after the recipe was generated.
    path = tmp_path / "config.yaml"
    path.write_text(json.dumps({**fields, "output_dir": "trained"}), encoding="utf-8")
    with pytest.raises(ValueError, match=value):
        train(RunConfig.from_yaml(path))
    assert not (tmp_path / "trained").exists()

    result = run_bench(BenchConfig(**fields))
    assert not result.success
    assert result.status == "configuration_error"
    assert result.completed_steps == 0
    assert not result.effective_configuration
    assert any(value in note for note in result.notes)
