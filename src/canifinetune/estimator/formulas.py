"""Pure-math helpers for the memory estimator.

Everything here is a function on numbers — no torch, no HTTP, no I/O. Tests
exercise this module directly so the heuristics are reproducible.

References:
  * Megatron-LM activation-memory equations, "Reducing Activation Recomputation
    in Large Transformer Models" (Korthikanti et al., 2022). Used as the
    skeleton of the per-layer activation formula, with coefficients re-fitted
    against real ``torch.cuda.max_memory_allocated()`` traces (see below).
  * Hugging Face transformers + PEFT default LoRA target modules per
    architecture family.
  * bitsandbytes documentation for NF4 block size and double-quantization
    overhead.
  * PEFT ``prepare_model_for_kbit_training``, which upcasts every
    non-quantized parameter (embeddings, lm_head, norms) to fp32. Measured:
    Qwen2.5-1.5B loads at 1.51 GiB after prepare (0.61 GiB packed 4-bit +
    0.87 GiB fp32 tied embedding), Qwen2.5-7B at 7.2 GiB (3.04 GiB packed +
    2 x 2.03 GiB fp32 untied embedding/lm_head).

Coefficients were developed using historical RTX 4080 measurements and refined
with multi-GPU allocator measurements spanning Tesla T4 (14.6 GiB), RTX 4080
(16.0 GiB), NVIDIA L4 (22.0 GiB), and A100-SXM4 (79.3 GiB). Other GPU/software/
model configurations remain heuristic planning estimates.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..utils.units import dtype_bytes


@dataclass(frozen=True)
class ArchHints:
    """Shape numbers needed for the activation formula."""

    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int
    # Whether lm_head shares storage with the input embedding. Untied models
    # (Llama 3, Mistral, Qwen2.5-7B, ...) pay for the embedding matrix twice.
    tie_word_embeddings: bool = True
    # Mixture-of-experts metadata. Dense models use one expert, so these
    # defaults preserve the pre-0.3 behavior. ``moe_intermediate_size`` captures
    # per-routed-expert FFN width when config.json separates it from dense
    # ``intermediate_size`` (e.g., Qwen3-30B-A3B: 768 vs 6144).
    num_local_experts: int = 1
    num_experts_per_tok: int = 1
    moe_intermediate_size: int | None = None


# Families whose MLP is a classic 2-matmul block (fc1 -> act -> fc2) rather
# than the 3-matmul SwiGLU (gate/up/down) used by llama-likes.
CLASSIC_MLP_FAMILIES = {"gpt2", "phi", "opt", "bloom", "gpt_neox", "falcon"}

# MoE model families whose routed expert weights are stored as fused 3D
# nn.Parameter tensors in transformers >= 5.0 (rather than nn.Linear). Because
# bitsandbytes only quantizes nn.Linear layers, these expert tensors stay
# unquantized under QLoRA and are upcast to fp32 by PEFT's
# prepare_model_for_kbit_training() (measured on OLMoE-1B-7B and Qwen3-30B-A3B).
FUSED_MOE_FAMILIES = {
    "olmoe",
    "qwen3_moe",
    "qwen2_moe",
    "mixtral",
    "deepseek_v2",
    "deepseek_v3",
}


def _is_swiglu(family: str) -> bool:
    return (family or "").lower() not in CLASSIC_MLP_FAMILIES


def effective_mlp_intermediate_size(arch: ArchHints) -> int:
    """Return per-expert FFN width for MoE models or standard intermediate_size."""
    if arch.num_local_experts > 1 and arch.moe_intermediate_size:
        return arch.moe_intermediate_size
    return arch.intermediate_size


def moe_unquantized_expert_params(arch: ArchHints, family: str, num_params: int) -> int:
    """Fused 3D nn.Parameter MoE expert weights skipped by bitsandbytes 4-bit."""
    if arch.num_local_experts <= 1 or (family or "").lower() not in FUSED_MOE_FAMILIES:
        return 0
    h = arch.hidden_size
    ff = effective_mlp_intermediate_size(arch)
    ffn_matmuls = 2 if not _is_swiglu(family) else 3
    expert_params = arch.num_hidden_layers * arch.num_local_experts * ffn_matmuls * h * ff
    return min(max(0, num_params - embedding_params(arch)), expert_params)


def unquantized_params(arch: ArchHints, *, family: str = "", num_params: int | None = None) -> int:
    """Total parameters kept at full precision (fp32 under k-bit prep)."""
    emb = embedding_params(arch)
    if num_params is None:
        return emb
    return min(num_params, emb + moe_unquantized_expert_params(arch, family, num_params))


# ---------------------------------------------------------------------------
# Weight memory
# ---------------------------------------------------------------------------


def embedding_params(arch: ArchHints) -> int:
    """Parameters stored at full precision in a k-bit quantized model: the
    input embedding, the lm_head when untied, and the (tiny) norm weights."""
    copies = 1 if arch.tie_word_embeddings else 2
    embeds = arch.vocab_size * arch.hidden_size * copies
    norms = arch.num_hidden_layers * 2 * arch.hidden_size + arch.hidden_size
    return embeds + norms


def weights_bytes(
    *,
    num_params: int,
    base_dtype: str,
    quantization: str | None,
    arch: ArchHints | None = None,
    kbit_upcast_fp32: bool = True,
    family: str = "",
) -> float:
    """Bytes used to store the *base* model weights at rest.

    ``quantization`` overrides ``base_dtype`` when set. For 4/8-bit schemes,
    only the transformer Linear layers are actually quantized by bitsandbytes;
    embeddings / lm_head / norms (and fused 3D nn.Parameter MoE experts in
    transformers >= 5.0) stay in full precision — and PEFT's
    ``prepare_model_for_kbit_training`` upcasts them to fp32
    (``kbit_upcast_fp32``). When ``arch`` is unknown we fall back to the old
    all-params-quantized lower bound.
    """
    if quantization and quantization.lower() not in {"none", "fp16", "bf16", "fp32"}:
        q = quantization.lower()
        bytes_per_param = dtype_bytes(_quant_storage_dtype(q))
        if arch is None:
            return num_params * bytes_per_param
        full_precision = unquantized_params(arch, family=family, num_params=num_params)
        linear = max(0, num_params - full_precision)
        fp_bytes = 4.0 if kbit_upcast_fp32 else dtype_bytes(base_dtype)
        return linear * bytes_per_param + full_precision * fp_bytes
    return num_params * dtype_bytes(base_dtype)


def _quant_storage_dtype(quantization: str) -> str:
    if quantization in {"int8", "fp8"}:
        return "int8"
    if quantization in {"nf4", "fp4", "int4", "nf4_double_quant"}:
        return "nf4"
    raise ValueError(f"Unknown quantization {quantization!r}")


def dequant_workspace_bytes(*, arch: ArchHints, quantization: str | None) -> float:
    """Transient buffers bitsandbytes uses to dequantize one layer's weights.

    Each 4-bit matmul materializes a bf16 copy of the weight tile; the largest
    resident copy is the MLP projection (hidden x intermediate), and forward +
    backward can hold two of them briefly. Zero for non-quantized runs.
    """
    if not quantization or quantization.lower() in {"none", "fp16", "bf16", "fp32"}:
        return 0.0
    ff = effective_mlp_intermediate_size(arch)
    return 2.0 * arch.hidden_size * ff * 2.0


# ---------------------------------------------------------------------------
# LoRA / QLoRA trainable parameter counting
# ---------------------------------------------------------------------------


def _lora_params_for_linear(in_dim: int, out_dim: int, rank: int) -> int:
    """LoRA parameters added by ``Linear[in,out]`` with rank ``rank``.

    A LoRA adapter on a Linear layer adds ``A: [rank, in]`` and ``B: [out, rank]``.
    Some configurations also keep a separate scalar ``alpha`` / ``dropout`` which
    contribute negligibly.
    """
    return rank * (in_dim + out_dim)


# Default target modules per HF architecture, mirroring PEFT defaults.
# "attention" subset is the common conservative choice.
TARGET_MODULES_BY_FAMILY: dict[str, dict[str, list[str]]] = {
    "llama": {
        "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all_linear": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "conservative": ["q_proj", "v_proj"],
    },
    "qwen2": {
        "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all_linear": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "conservative": ["q_proj", "v_proj"],
    },
    "mistral": {
        "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all_linear": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "conservative": ["q_proj", "v_proj"],
    },
    "phi": {
        "attention": ["q_proj", "k_proj", "v_proj", "dense"],
        "all_linear": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
        "conservative": ["q_proj", "v_proj"],
    },
    "phi3": {
        "attention": ["qkv_proj", "o_proj"],
        "all_linear": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"],
        "conservative": ["qkv_proj"],
    },
    "gpt2": {
        "attention": ["c_attn", "c_proj"],
        "all_linear": ["c_attn", "c_proj", "c_fc"],
        "conservative": ["c_attn"],
    },
    "gemma": {
        "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all_linear": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "conservative": ["q_proj", "v_proj"],
    },
    "mixtral": {
        "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all_linear": ["q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"],
        "conservative": ["q_proj", "v_proj"],
    },
    "olmoe": {
        "attention": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "all_linear": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "conservative": ["q_proj", "v_proj"],
    },
}


def _canonical_target_family(family: str) -> str:
    fam = (family or "").lower()
    if fam in TARGET_MODULES_BY_FAMILY:
        return fam
    if fam.startswith("qwen"):
        return "qwen2"
    if fam.startswith("llama"):
        return "llama"
    if fam.startswith("gemma"):
        return "gemma"
    if fam.startswith("phi3"):
        return "phi3"
    if fam.startswith("phi"):
        return "phi"
    if "mixtral" in fam:
        return "mixtral"
    if "olmoe" in fam:
        return "olmoe"
    return fam


def default_target_modules(
    family: str,
    scope: str = "attention",
    *,
    strict: bool = False,
) -> list[str]:
    """Get default target_modules for a model family ('attention'/'all_linear'/'conservative')."""
    fam = _canonical_target_family(family)
    table = TARGET_MODULES_BY_FAMILY.get(fam)
    if table is None:
        if strict:
            raise ValueError(
                f"No verified LoRA target-module mapping for model family {family!r}. "
                "Use a supported family or provide target modules explicitly."
            )
        table = TARGET_MODULES_BY_FAMILY["llama"]
    if scope not in table:
        scope = "attention"
    return list(table[scope])


def lora_trainable_params(
    *,
    arch: ArchHints,
    family: str,
    rank: int,
    scope: str = "attention",
    include_lm_head: bool = False,
) -> int:
    """Estimate LoRA adapter parameter count.

    The accounting walks each layer once per target-module name. For GQA models
    we use ``num_key_value_heads`` to size the K/V projections.
    """
    h = arch.hidden_size
    ff = effective_mlp_intermediate_size(arch)
    kv_dim = max(
        1,
        (arch.hidden_size // max(1, arch.num_attention_heads)) * arch.num_key_value_heads,
    )

    targets = default_target_modules(family, scope=scope)
    per_layer = 0
    for name in targets:
        if name == "c_proj" and family.lower() == "gpt2":
            # PEFT matches by module suffix. GPT-2 has both attn.c_proj
            # (h -> h) and mlp.c_proj (ff -> h), so one target name attaches
            # adapters to both modules.
            per_layer += _lora_params_for_linear(h, h, rank)
            per_layer += _lora_params_for_linear(ff, h, rank)
        elif name in {"q_proj", "o_proj", "c_proj", "dense"}:
            per_layer += _lora_params_for_linear(h, h, rank)
        elif name == "qkv_proj":
            per_layer += _lora_params_for_linear(h, h + 2 * kv_dim, rank)
        elif name == "gate_up_proj":
            per_layer += arch.num_local_experts * _lora_params_for_linear(h, 2 * ff, rank)
        elif name in {"k_proj", "v_proj"}:
            per_layer += _lora_params_for_linear(h, kv_dim, rank)
        elif name in {"gate_proj", "up_proj", "fc1", "w1", "w3"}:
            copies = arch.num_local_experts
            per_layer += copies * _lora_params_for_linear(h, ff, rank)
        elif name in {"down_proj", "fc2", "w2"}:
            copies = arch.num_local_experts
            per_layer += copies * _lora_params_for_linear(ff, h, rank)
        elif name == "c_attn":
            # GPT-2 fuses q,k,v into one Conv1D of shape (h, 3h).
            per_layer += _lora_params_for_linear(h, 3 * h, rank)
        elif name == "c_fc":
            per_layer += _lora_params_for_linear(h, ff, rank)
        else:
            # Unknown linear name; charge a square h x h adapter to stay safe.
            per_layer += _lora_params_for_linear(h, h, rank)

    total = per_layer * arch.num_hidden_layers
    if include_lm_head:
        total += _lora_params_for_linear(h, arch.vocab_size, rank)
    return int(total)


def adapter_weights_bytes(*, trainable_params: int) -> float:
    """Bytes for the LoRA adapter weights themselves.

    PEFT keeps adapters in fp32 on quantized bases (``prepare_model_for_
    kbit_training``) and they are tiny either way, so charge 4 B/param.
    """
    return trainable_params * 4.0


# ---------------------------------------------------------------------------
# Gradients
# ---------------------------------------------------------------------------


def gradients_bytes(*, trainable_params: int, grad_dtype: str = "fp32") -> float:
    """Gradient buffer bytes. With LoRA, gradients exist only for adapters
    (which PEFT keeps in fp32, hence the fp32 default)."""
    return trainable_params * dtype_bytes(grad_dtype)


# ---------------------------------------------------------------------------
# Optimizer states
# ---------------------------------------------------------------------------

# Bytes per *trainable* parameter for the most common optimizers.
OPTIMIZER_BYTES_PER_PARAM: dict[str, float] = {
    # FP32 native states + conservative foreach update workspace.
    # Native AdamW has no automatic fp32 master-weight copy.
    "adamw_torch": 12.0,
    "adamw_torch_fused": 8.0,
    "adamw": 12.0,
    # 8-bit AdamW from bitsandbytes: m + v in int8 + a small absmax block.
    "adamw_8bit": 2.5,
    "paged_adamw_8bit": 2.5,
    "paged_adamw_32bit": 12.0,
    "sgd": 0.0,
    "sgd_momentum": 8.0,
    "lion_8bit": 2.0,
    "adafactor": 4.0,
}


def optimizer_bytes(
    *, trainable_params: int, optimizer: str, parameter_dtype: str = "fp32"
) -> float:
    """Bytes used by optimizer states for ``trainable_params``."""
    key = optimizer.lower()
    if key in {"adamw", "adamw_torch", "adamw_torch_fused"}:
        # Native AdamW states follow parameter dtype. It does not allocate an
        # automatic fp32 master copy. Non-fused CUDA foreach adds a one-tensor
        # planning allowance during the update; fused retains only two states.
        copies = 2 if key == "adamw_torch_fused" else 3
        return trainable_params * dtype_bytes(parameter_dtype) * copies
    if key == "sgd":
        return 0.0  # runtime uses SGD without momentum
    per_param = OPTIMIZER_BYTES_PER_PARAM.get(key, 12.0)
    return trainable_params * per_param


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

# Fitted per-layer activation coefficients (see module docstring):
#   * ATTN_SCALARS x hidden scalars for the attention block, norms, and
#     residual stream (q/k/v/sdpa-out/o-out + fp32 RMSNorm intermediates).
#   * MLP tensors proportional to intermediate_size: gate/up/act/mul for
#     SwiGLU, fc1-out/act for classic MLPs. Under QLoRA these are held in
#     fp32 (bitsandbytes/kbit-prepare upcasting), measured at ~4 B/scalar.
ATTN_SCALARS = 9.0
MLP_TENSORS_SWIGLU = 4.5
MLP_TENSORS_CLASSIC = 2.8


def per_layer_activation_bytes(
    *,
    seq_len: int,
    batch_size: int,
    arch: ArchHints,
    activation_dtype: str = "bf16",
    use_gradient_checkpointing: bool = False,
    attention_implementation: str = "sdpa",
    family: str = "llama",
    quantized_base: bool = False,
    use_liger: bool = False,
) -> float:
    """Per-transformer-layer activation bytes (training, mixed precision).

    Shaped after the accounting in "Reducing Activation Recomputation in Large
    Transformer Models" (Korthikanti et al., 2022), with changes grounded in
    measurement on the modern HF stack:

      * Fused flash / SDPA attention does not materialize the (b, a, s, s)
        softmax matrix, so that term only applies to ``eager`` attention.
      * SwiGLU MLPs keep ~4.5 intermediate tensors of width
        ``intermediate_size`` (or ``moe_intermediate_size`` for MoE experts)
        alive, and under QLoRA those intermediates are stored in fp32
        (~4 B/scalar) rather than bf16.
      * When Liger Kernel fuses RMSNorm, RoPE, and SwiGLU, transient per-layer
        intermediates shrink by ~35% during recomputation.

    With gradient checkpointing only each block's input is kept; the
    recomputation peak of a single layer is added once by
    :func:`activations_bytes`, not per layer.
    """
    s = seq_len
    b = batch_size
    h = arch.hidden_size
    ff = effective_mlp_intermediate_size(arch)
    a = max(1, arch.num_attention_heads)

    act_bytes = dtype_bytes(activation_dtype)

    if use_gradient_checkpointing:
        # Activation recomputation: only the block input is kept.
        return s * b * 2.0 * h * act_bytes

    mlp_tensors = MLP_TENSORS_SWIGLU if _is_swiglu(family) else MLP_TENSORS_CLASSIC
    mlp_tensors *= max(1, arch.num_experts_per_tok)
    if use_liger:
        attn_scalars = ATTN_SCALARS * 0.65
        mlp_tensors *= 0.65
    else:
        attn_scalars = ATTN_SCALARS
    mlp_scalar_bytes = 4.0 if quantized_base else act_bytes

    layer = s * b * (attn_scalars * h * act_bytes + mlp_tensors * ff * mlp_scalar_bytes)
    if attention_implementation.lower() not in {"flash", "flash_attention_2", "sdpa"}:
        # Eager attention materializes the (b, a, s, s) probability matrix
        # for forward and backward.
        layer += 5.0 * a * s * s * b * act_bytes
    return layer


def activations_bytes(
    *,
    seq_len: int,
    batch_size: int,
    arch: ArchHints,
    activation_dtype: str = "bf16",
    use_gradient_checkpointing: bool = False,
    attention_implementation: str = "sdpa",
    family: str = "llama",
    quantized_base: bool = False,
    use_liger: bool = False,
) -> float:
    """Sum activations across the whole transformer stack.

    With gradient checkpointing the total is ``layers x saved-input`` plus the
    recomputation peak of one full layer (recomputation happens one layer at a
    time during backward).
    """
    per_layer = per_layer_activation_bytes(
        seq_len=seq_len,
        batch_size=batch_size,
        arch=arch,
        activation_dtype=activation_dtype,
        use_gradient_checkpointing=use_gradient_checkpointing,
        attention_implementation=attention_implementation,
        family=family,
        quantized_base=quantized_base,
        use_liger=use_liger,
    )
    total = per_layer * arch.num_hidden_layers
    if use_gradient_checkpointing:
        total += per_layer_activation_bytes(
            seq_len=seq_len,
            batch_size=batch_size,
            arch=arch,
            activation_dtype=activation_dtype,
            use_gradient_checkpointing=False,
            attention_implementation=attention_implementation,
            family=family,
            quantized_base=quantized_base,
            use_liger=use_liger,
        )
    return total


def kv_cache_bytes(
    *,
    seq_len: int,
    batch_size: int,
    arch: ArchHints,
    dtype: str = "bf16",
) -> float:
    """KV-cache memory for batched autoregressive generation (e.g. GRPO rollouts)."""
    head_dim = arch.hidden_size // max(1, arch.num_attention_heads)
    return (
        2.0
        * arch.num_hidden_layers
        * arch.num_key_value_heads
        * head_dim
        * batch_size
        * seq_len
        * dtype_bytes(dtype)
    )


# ---------------------------------------------------------------------------
# Logits / loss chain
# ---------------------------------------------------------------------------


def logits_loss_bytes(
    *,
    seq_len: int,
    batch_size: int,
    vocab_size: int,
    logits_dtype: str = "bf16",
    loss_backend: str = "stock",
    task: str = "sft",
) -> float:
    """Peak bytes of the lm_head output and the cross-entropy / log-prob loss chain.

    * ``stock`` (SFT): transformers materializes the full ``(b, s, vocab)``
      logits tensor and upcasts it to fp32 for cross-entropy + backward grad
      (~14 B per token per vocab entry with bf16 logits).
    * ``stock`` (DPO / GRPO): selected-token ``log_softmax`` + gather avoids
      one cross-entropy workspace copy (~12 B per token per vocab entry).
    * ``liger``: Liger Kernel ``FusedLinearCrossEntropy`` processes small token
      chunks in Triton without materializing the full ``(b, s, vocab)`` tensor
      (empirically saving 12.9-13.6 B/token/vocab across 1.5B-32B Qwen models).
    * ``chunked``: chunked selected-token cross-entropy (as used by miniVERL
      RLVR / GRPO) bounds peak logits to a 256-token slice.
    """
    backend = (loss_backend or "stock").lower()
    if backend == "liger":
        chunk_tokens = min(seq_len * batch_size, 64)
        return chunk_tokens * vocab_size * (dtype_bytes(logits_dtype) + 4.0)
    if backend == "chunked":
        chunk_tokens = min(seq_len * batch_size, 256)
        return chunk_tokens * vocab_size * (dtype_bytes(logits_dtype) + 12.0)
    extra = 10.0 if (task or "sft").lower() in {"dpo", "grpo"} else 12.0
    return seq_len * batch_size * vocab_size * (dtype_bytes(logits_dtype) + extra)


# ---------------------------------------------------------------------------
# Misc buffers + safety margin
# ---------------------------------------------------------------------------


def cuda_overhead_bytes(
    *,
    available_vram_gb: float = 0.0,
    working_set_bytes: float | None = None,
    overhead_fraction: float = 0.10,
    base_overhead_gb: float = 0.25,
    max_dynamic_overhead_gb: float = 2.0,
) -> float:
    """Headroom for CUDA context, allocator fragmentation, and workspaces.

    Multi-GPU measurements across T4 (14.6 GiB), RTX 4080 (16.0 GiB), L4
    (22.0 GiB), and A100-SXM4 (79.3 GiB) show that PyTorch's caching-allocator
    gap (``peak_reserved - peak_allocated``) depends on the workload's working
    set rather than scaling linearly with total GPU capacity. When
    ``working_set_bytes`` is supplied, we charge a small fixed CUDA context
    floor (default 0.25 GiB) plus a capped fraction of the working set
    (default 10%, capped at 2.0 GiB). Legacy callers that only pass
    ``available_vram_gb`` retain the historical 8%-of-VRAM fallback.
    """
    gib = 1024.0**3
    if working_set_bytes is not None:
        dynamic = min(
            max(0.0, working_set_bytes) * overhead_fraction, max_dynamic_overhead_gb * gib
        )
        return base_overhead_gb * gib + dynamic
    return 0.08 * available_vram_gb * gib


def safety_margin_bytes(*, available_vram_gb: float, margin_fraction: float = 0.05) -> float:
    """A small unused-VRAM buffer so we don't recommend the absolute brink."""
    return margin_fraction * available_vram_gb * (1024.0**3)
