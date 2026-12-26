"""Regression tests anchoring the estimator to real GPU measurements.

The measured numbers are ``torch.cuda.max_memory_allocated`` /
``max_memory_reserved`` peaks from ``canifinetune bench`` runs on an RTX 4080
(16 GB), torch 2.6.0+cu124, transformers 5.8.1, peft 0.19.1, bitsandbytes
0.49.2 (result JSONs under ``benchmarks/``). They pin the *shape* of the
formulas — the logits/loss chain, the fp32-upcast embeddings under QLoRA, the
checkpointed-activation slope — so a future "simplification" cannot silently
reintroduce the 2-4x under-estimates these tests were written against.

If a stack upgrade legitimately moves real memory use, re-run
``scripts/collect_baselines.py`` / ``canifinetune bench`` and update the
table together with the bands.
"""

from __future__ import annotations

import pytest

from canifinetune.estimator.memory import EstimateRequest, estimate

# (model_id, method, seq_len, micro_batch, ckpt, measured_max_allocated_gb)
MEASURED_RTX4080 = [
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", 512, 1, True, 2.794),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", 1024, 1, True, 4.041),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", 2048, 1, True, 6.530),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", 4096, 1, True, 11.507),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", 1024, 2, True, 6.531),
    ("Qwen/Qwen2.5-1.5B-Instruct", "qlora", 1024, 1, False, 9.341),
    ("Qwen/Qwen2.5-0.5B-Instruct", "qlora", 2048, 1, True, 5.522),
    ("Qwen/Qwen2.5-0.5B-Instruct", "lora", 1024, 1, True, 3.032),
    ("Qwen/Qwen2.5-3B-Instruct", "qlora", 1024, 1, True, 5.174),
    ("Qwen/Qwen2.5-7B-Instruct", "qlora", 1024, 1, True, 10.002),
]


def _real_components_gb(est) -> float:
    """Estimated bytes that map onto ``max_memory_allocated`` (i.e. total
    minus the fragmentation headroom and the policy safety margin)."""
    m = est.memory
    return m.total_estimated_gb - m.cuda_overhead_gb - m.safety_margin_gb


@pytest.mark.parametrize(
    "model_id,method,seq_len,batch,ckpt,measured_gb",
    MEASURED_RTX4080,
    ids=[
        f"{m.split('/')[-1]}-{meth}-s{s}-b{b}-{'ckpt' if c else 'nockpt'}"
        for m, meth, s, b, c, _ in MEASURED_RTX4080
    ],
)
def test_estimate_tracks_measured_peak(model_id, method, seq_len, batch, ckpt, measured_gb):
    est = estimate(
        EstimateRequest(
            model_id=model_id,
            method=method,
            gpu_vram_gb=16.0,
            seq_len=seq_len,
            micro_batch_size=batch,
            lora_rank=16,
            gradient_checkpointing=ckpt,
        )
    )
    ratio = _real_components_gb(est) / measured_gb
    assert 0.85 <= ratio <= 1.25, (
        f"estimate {_real_components_gb(est):.2f} GB vs measured {measured_gb:.2f} GB "
        f"(ratio {ratio:.2f}) for {model_id} {method} s{seq_len} b{batch} ckpt={ckpt}"
    )


def test_seq_len_slope_matches_measurement():
    """Doubling seq_len roughly doubles the dynamic memory (logits dominate);
    measured 4.04 -> 6.53 -> 11.51 GiB for 1024/2048/4096 on Qwen2.5-1.5B."""

    def real(seq):
        est = estimate(
            EstimateRequest(
                model_id="Qwen/Qwen2.5-1.5B-Instruct",
                method="qlora",
                gpu_vram_gb=16.0,
                seq_len=seq,
                micro_batch_size=1,
            )
        )
        return _real_components_gb(est)

    d1 = real(2048) - real(1024)  # measured ~2.5 GiB
    d2 = real(4096) - real(2048)  # measured ~5.0 GiB
    assert 2.0 <= d1 <= 3.2
    assert 2.0 * 0.85 <= d2 / d1 <= 2.0 * 1.15  # near-linear slope


def test_batch_and_seq_are_interchangeable():
    """b=2,s=1024 measured within 0.1 GiB of b=1,s=2048 — the estimator
    should agree instead of charging batch differently from sequence."""

    def real(seq, batch):
        est = estimate(
            EstimateRequest(
                model_id="Qwen/Qwen2.5-1.5B-Instruct",
                method="qlora",
                gpu_vram_gb=16.0,
                seq_len=seq,
                micro_batch_size=batch,
            )
        )
        return _real_components_gb(est)

    assert real(1024, 2) == pytest.approx(real(2048, 1), rel=0.05)


def test_qlora_static_includes_fp32_embeddings():
    """Qwen2.5-1.5B loads at 1.51 GiB after prepare_model_for_kbit_training
    (0.61 GiB packed 4-bit + 0.87 GiB fp32 tied embedding), not the 0.79 GiB
    an all-params-quantized model would predict."""
    est = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            method="qlora",
            gpu_vram_gb=16.0,
            seq_len=1024,
            micro_batch_size=1,
        )
    )
    assert 1.35 <= est.memory.static_model_gb <= 1.75


def test_untied_lm_head_costs_a_second_embedding():
    """Qwen2.5-7B (untied) pays fp32 for embedding AND lm_head: measured
    7.21 GiB static vs 3.04 GiB packed linear weights."""
    est = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            method="qlora",
            gpu_vram_gb=24.0,
            seq_len=1024,
            micro_batch_size=1,
        )
    )
    assert 6.5 <= est.memory.static_model_gb <= 8.0


def test_logits_term_scales_with_vocab():
    base = {
        "method": "qlora",
        "gpu_vram_gb": 16.0,
        "seq_len": 1024,
        "micro_batch_size": 1,
        "override": {
            "family": "llama",
            "hidden_size": 1024,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "intermediate_size": 4096,
            "total_params": 500_000_000,
        },
    }
    small = estimate(
        EstimateRequest(
            model_id="x/small-vocab",
            **{**base, "override": {**base["override"], "vocab_size": 32_000}},
        )
    )
    large = estimate(
        EstimateRequest(
            model_id="x/large-vocab",
            **{**base, "override": {**base["override"], "vocab_size": 152_064}},
        )
    )
    assert large.memory.logits_gb == pytest.approx(
        small.memory.logits_gb * 152_064 / 32_000, rel=0.01
    )
    # At Qwen-like vocab the logits chain must be GiB-scale (measured ~2 GiB
    # of the 4.04 GiB peak at seq 1024).
    assert large.memory.logits_gb > 1.5


def test_gradient_checkpointing_does_not_shrink_logits():
    kwargs = {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "method": "qlora",
        "gpu_vram_gb": 16.0,
        "seq_len": 1024,
        "micro_batch_size": 1,
    }
    on = estimate(EstimateRequest(**kwargs, gradient_checkpointing=True))
    off = estimate(EstimateRequest(**kwargs, gradient_checkpointing=False))
    assert on.memory.logits_gb == off.memory.logits_gb
    assert on.memory.activations_gb < off.memory.activations_gb


# Multi-GPU reserved-peak measurements from Colab T4 (14.56 GiB, fp16),
# NVIDIA L4 (22.03 GiB, bf16), and A100-SXM4-80GB (79.25 GiB, bf16).
MEASURED_MULTIGPU_RESERVED = [
    # (model_id, method, dtype, gpu_vram, seq, batch, rank, scope, opt, ckpt, reserved_gb)
    (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "lora",
        "fp16",
        14.563,
        512,
        1,
        8,
        "attention",
        "adamw_torch",
        True,
        2.3672,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "qlora",
        "fp16",
        14.563,
        1024,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        5.0840,
    ),
    (
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "qlora",
        "fp16",
        14.563,
        1024,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        2.0605,
    ),
    (
        "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "qlora",
        "fp16",
        14.563,
        1024,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        2.4941,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "qlora",
        "fp16",
        14.563,
        1024,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        11.2363,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "full",
        "bf16",
        22.034,
        1024,
        1,
        16,
        "attention",
        "adamw_torch_fused",
        True,
        13.9414,
    ),
    (
        "Qwen/Qwen2.5-3B-Instruct",
        "lora",
        "bf16",
        22.034,
        2048,
        1,
        16,
        "attention",
        "adamw_torch_fused",
        True,
        11.8105,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "qlora",
        "bf16",
        22.034,
        2048,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        15.8750,
    ),
    (
        "Qwen/Qwen2.5-0.5B-Instruct",
        "lora",
        "bf16",
        79.251,
        512,
        1,
        8,
        "attention",
        "adamw_torch",
        True,
        2.3672,
    ),
    (
        "Qwen/Qwen2.5-3B-Instruct",
        "full",
        "bf16",
        79.251,
        1024,
        1,
        16,
        "attention",
        "adamw_torch_fused",
        True,
        26.0898,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "lora",
        "bf16",
        79.251,
        2048,
        2,
        16,
        "all_linear",
        "adamw_torch_fused",
        True,
        26.6152,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "full",
        "bf16",
        79.251,
        1024,
        1,
        16,
        "attention",
        "adamw_torch_fused",
        True,
        58.7285,
    ),
    (
        "Qwen/Qwen3-8B",
        "qlora",
        "bf16",
        79.251,
        2048,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        16.3379,
    ),
    (
        "Qwen/Qwen3-8B",
        "lora",
        "bf16",
        79.251,
        2048,
        1,
        16,
        "attention",
        "adamw_torch_fused",
        True,
        21.6641,
    ),
    (
        "Qwen/Qwen2.5-14B-Instruct",
        "qlora",
        "bf16",
        79.251,
        2048,
        1,
        16,
        "attention",
        "paged_adamw_8bit",
        True,
        21.4355,
    ),
    (
        "Qwen/Qwen2.5-14B-Instruct",
        "lora",
        "bf16",
        79.251,
        1024,
        1,
        16,
        "attention",
        "adamw_torch_fused",
        True,
        31.2344,
    ),
]


@pytest.mark.parametrize(
    "model_id,method,dtype,gpu_vram,seq_len,batch,rank,scope,optimizer,ckpt,reserved_gb",
    MEASURED_MULTIGPU_RESERVED,
    ids=[
        f"{m.split('/')[-1]}-{meth}-{int(vram)}g-s{s}"
        for m, meth, _, vram, s, *_ in MEASURED_MULTIGPU_RESERVED
    ],
)
def test_multigpu_process_reserved_proxy_stays_within_15_percent(
    model_id, method, dtype, gpu_vram, seq_len, batch, rank, scope, optimizer, ckpt, reserved_gb
):
    est = estimate(
        EstimateRequest(
            model_id=model_id,
            method=method,
            base_dtype=dtype,
            gpu_vram_gb=gpu_vram,
            seq_len=seq_len,
            micro_batch_size=batch,
            lora_rank=rank,
            lora_target_scope=scope,
            optimizer=optimizer,
            gradient_checkpointing=ckpt,
            use_network=False,
        )
    )
    proxy_gb = est.memory.total_estimated_gb - est.memory.safety_margin_gb
    err = abs(proxy_gb - reserved_gb) / reserved_gb
    assert err <= 0.15, (
        f"proxy {proxy_gb:.3f} GiB vs measured reserved {reserved_gb:.3f} GiB "
        f"({err * 100:.1f}% error) for {model_id} {method} on {gpu_vram} GiB GPU"
    )


def test_cuda_overhead_is_invariant_across_gpu_vram_sizes():
    """Observed allocator overhead for the same workload was identical across
    14.6 GiB T4, 22.0 GiB L4, and 79.3 GiB A100."""
    common = {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "method": "lora",
        "seq_len": 512,
        "micro_batch_size": 1,
        "lora_rank": 8,
        "optimizer": "adamw_torch",
        "use_network": False,
    }
    t4 = estimate(EstimateRequest(**common, gpu_vram_gb=14.563))
    l4 = estimate(EstimateRequest(**common, gpu_vram_gb=22.034))
    a100 = estimate(EstimateRequest(**common, gpu_vram_gb=79.251))
    assert t4.memory.cuda_overhead_gb == l4.memory.cuda_overhead_gb == a100.memory.cuda_overhead_gb
    assert a100.memory.cuda_overhead_gb < 1.0


# v0.6.0 Blackwell 96GB measurements (NVIDIA RTX PRO 6000 Blackwell Server Edition, 95.59 GiB)
# covering Liger fused-CE, DPO, GRPO, fused-3D MoE (OLMoE-1B-7B & Qwen3-30B-A3B), and 32B dense.
MEASURED_BLACKWELL_V060 = [
    # (model_id, task, method, loss_backend, seq, prompt, comp, g, opt, reserved_gb)
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "sft",
        "lora",
        "liger",
        2048,
        None,
        None,
        4,
        "adamw_torch_fused",
        3.5371,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "sft",
        "lora",
        "liger",
        4096,
        None,
        None,
        4,
        "adamw_torch_fused",
        3.9375,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "sft",
        "qlora",
        "liger",
        4096,
        None,
        None,
        4,
        "paged_adamw_8bit",
        3.4258,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "sft",
        "lora",
        "liger",
        2048,
        None,
        None,
        4,
        "adamw_torch_fused",
        15.3691,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "sft",
        "lora",
        "liger",
        4096,
        None,
        None,
        4,
        "adamw_torch_fused",
        16.2305,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "sft",
        "qlora",
        "liger",
        4096,
        None,
        None,
        4,
        "paged_adamw_8bit",
        11.3750,
    ),
    ("Qwen/Qwen3-8B", "sft", "lora", "liger", 2048, None, None, 4, "adamw_torch_fused", 16.6152),
    (
        "Qwen/Qwen2.5-14B-Instruct",
        "sft",
        "qlora",
        "liger",
        4096,
        None,
        None,
        4,
        "paged_adamw_8bit",
        19.3262,
    ),
    (
        "Qwen/Qwen2.5-32B-Instruct",
        "sft",
        "qlora",
        "stock",
        1024,
        None,
        None,
        4,
        "paged_adamw_8bit",
        27.0293,
    ),
    (
        "Qwen/Qwen2.5-32B-Instruct",
        "sft",
        "qlora",
        "stock",
        2048,
        None,
        None,
        4,
        "paged_adamw_8bit",
        31.5645,
    ),
    (
        "Qwen/Qwen2.5-32B-Instruct",
        "sft",
        "qlora",
        "liger",
        2048,
        None,
        None,
        4,
        "paged_adamw_8bit",
        26.5547,
    ),
    (
        "Qwen/Qwen2.5-32B-Instruct",
        "sft",
        "lora",
        "stock",
        1024,
        None,
        None,
        4,
        "paged_adamw_8bit",
        64.8770,
    ),
    (
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "sft",
        "lora",
        "stock",
        1024,
        None,
        None,
        4,
        "adamw_torch_fused",
        14.1113,
    ),
    (
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "sft",
        "lora",
        "stock",
        2048,
        None,
        None,
        4,
        "adamw_torch_fused",
        15.2090,
    ),
    (
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "sft",
        "qlora",
        "stock",
        2048,
        None,
        None,
        4,
        "paged_adamw_8bit",
        29.9551,
    ),
    (
        "allenai/OLMoE-1B-7B-0125-Instruct",
        "sft",
        "full",
        "stock",
        1024,
        None,
        None,
        4,
        "adamw_torch_fused",
        52.2852,
    ),
    (
        "Qwen/Qwen3-30B-A3B",
        "sft",
        "lora",
        "stock",
        1024,
        None,
        None,
        4,
        "paged_adamw_8bit",
        59.9590,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "dpo",
        "lora",
        "stock",
        1024,
        None,
        None,
        4,
        "adamw_torch_fused",
        7.3496,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "dpo",
        "lora",
        "stock",
        2048,
        None,
        None,
        4,
        "adamw_torch_fused",
        11.5273,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "dpo",
        "full",
        "stock",
        1024,
        None,
        None,
        4,
        "adamw_torch_fused",
        18.8203,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "dpo",
        "lora",
        "stock",
        1024,
        None,
        None,
        4,
        "adamw_torch_fused",
        18.8691,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "dpo",
        "lora",
        "stock",
        2048,
        None,
        None,
        4,
        "adamw_torch_fused",
        23.2285,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "dpo",
        "qlora",
        "stock",
        2048,
        None,
        None,
        4,
        "paged_adamw_8bit",
        19.9355,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "grpo",
        "lora",
        "stock",
        768,
        256,
        512,
        4,
        "adamw_torch_fused",
        5.2402,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "grpo",
        "lora",
        "chunked",
        768,
        256,
        512,
        4,
        "adamw_torch_fused",
        4.2285,
    ),
    (
        "Qwen/Qwen2.5-1.5B-Instruct",
        "grpo",
        "lora",
        "chunked",
        768,
        256,
        512,
        8,
        "adamw_torch_fused",
        4.4180,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "grpo",
        "lora",
        "chunked",
        768,
        256,
        512,
        4,
        "adamw_torch_fused",
        15.7695,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "grpo",
        "lora",
        "chunked",
        768,
        256,
        512,
        8,
        "adamw_torch_fused",
        16.0020,
    ),
    (
        "Qwen/Qwen2.5-7B-Instruct",
        "grpo",
        "qlora",
        "chunked",
        768,
        256,
        512,
        8,
        "paged_adamw_8bit",
        12.7031,
    ),
    (
        "Qwen/Qwen2.5-14B-Instruct",
        "grpo",
        "qlora",
        "chunked",
        768,
        256,
        512,
        4,
        "paged_adamw_8bit",
        20.0312,
    ),
]


@pytest.mark.parametrize(
    "model_id,task,method,loss_backend,seq,prompt_len,comp_len,group_size,opt,reserved_gb",
    MEASURED_BLACKWELL_V060,
    ids=[
        f"{m.split('/')[-1]}-{t}-{meth}-{lb}-s{s}-g{g}"
        for m, t, meth, lb, s, _, _, g, _, _ in MEASURED_BLACKWELL_V060
    ],
)
def test_blackwell_v060_process_reserved_stays_within_15_percent(
    model_id, task, method, loss_backend, seq, prompt_len, comp_len, group_size, opt, reserved_gb
):
    est = estimate(
        EstimateRequest(
            model_id=model_id,
            task=task,
            method=method,
            loss_backend=loss_backend,
            gpu_vram_gb=95.59,
            seq_len=seq,
            prompt_len=prompt_len,
            completion_len=comp_len,
            grpo_group_size=group_size,
            micro_batch_size=1,
            lora_rank=16,
            optimizer=opt,
            gradient_checkpointing=True,
            use_network=False,
        )
    )
    proxy_gb = est.memory.total_estimated_gb - est.memory.safety_margin_gb
    err = abs(proxy_gb - reserved_gb) / reserved_gb
    assert err <= 0.15, (
        f"proxy {proxy_gb:.3f} GiB vs measured {reserved_gb:.3f} GiB "
        f"({err * 100:.1f}% err) for {model_id} {task} {method} {loss_backend}"
    )


def test_fused_moe_qlora_trap_predicts_oom_and_recommends_bf16_lora():
    """Qwen3-30B-A3B QLoRA OOMs on 96 GiB (fused 3D experts upcast to fp32);
    BF16 LoRA fits at ~60 GiB and is surfaced as degradation #1."""
    from canifinetune.estimator.recommender import suggest_degradations

    req = EstimateRequest(
        model_id="Qwen/Qwen3-30B-A3B",
        method="qlora",
        gpu_vram_gb=95.59,
        seq_len=1024,
        optimizer="paged_adamw_8bit",
        use_network=False,
    )
    est = estimate(req)
    assert est.feasible == "no"
    assert est.memory.static_model_gb > 100.0
    assert any("Fused 3D MoE QLoRA trap" in w for w in est.warnings)

    steps = suggest_degradations(req)
    assert steps[0].request.method == "lora"
    assert steps[0].estimate.feasible == "yes"


def test_dpo_and_grpo_breakdown_components():
    dpo_full = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            task="dpo",
            method="full",
            gpu_vram_gb=24.0,
            seq_len=1024,
            optimizer="adamw_torch_fused",
            use_network=False,
        )
    )
    assert dpo_full.memory.reference_model_gb > 2.5

    grpo = estimate(
        EstimateRequest(
            model_id="Qwen/Qwen2.5-7B-Instruct",
            task="grpo",
            method="qlora",
            loss_backend="chunked",
            gpu_vram_gb=16.0,
            prompt_len=256,
            completion_len=512,
            grpo_group_size=8,
            use_network=False,
        )
    )
    assert grpo.memory.kv_cache_gb > 0.2
    assert grpo.feasible in {"yes", "marginal"}
