"""Isolated-subprocess A100-80GB benchmark suite for canifinetune v0.6.0.

Measures four empirical cohorts with zero cross-case caching-allocator leakage:
  1. ``liger``: matched Stock HF vs Liger Kernel fused-linear-CE pairs (1.5B-14B, seq 2048/4096).
  2. ``post_training``: real DPO (shared-ref LoRA/QLoRA & separate-ref full FT) and
     GRPO (KV-cache rollout + stock/chunked selected-token log-prob updates, G=4/8).
  3. ``moe``: Mixture-of-Experts architectures (OLMoE-1B-7B 64-expert, Qwen3-30B-A3B 128-expert).
  4. ``scale_32b``: 32B dense fine-tuning & OOM boundary (Qwen2.5-32B-Instruct QLoRA/Liger/LoRA).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

WORKER_SCRIPT = r'''
import contextlib
import gc
import importlib.metadata
import json
import math
import os
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, BitsAndBytesConfig


def _gib(x: int) -> float:
    return round(x / (1024.0 ** 3), 4)


def _snap(label: str) -> dict:
    torch.cuda.synchronize()
    return {
        "label": label,
        "allocated_gb": _gib(torch.cuda.memory_allocated()),
        "reserved_gb": _gib(torch.cuda.memory_reserved()),
        "max_allocated_gb": _gib(torch.cuda.max_memory_allocated()),
        "max_reserved_gb": _gib(torch.cuda.max_memory_reserved()),
    }


def _is_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def _dtype(name: str):
    return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]


def _default_targets(model_type: str, scope: str = "attention") -> list[str]:
    mt = (model_type or "").lower()
    if scope == "all_linear":
        return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def _build_optimizer(params, name: str):
    if name in {"paged_adamw_8bit", "adamw_8bit"}:
        import bitsandbytes as bnb

        cls = bnb.optim.PagedAdamW8bit if name == "paged_adamw_8bit" else bnb.optim.AdamW8bit
        return cls(params, lr=2e-4)
    if name in {"adamw_torch_fused", "adamw_torch", "adamw"}:
        return torch.optim.AdamW(params, lr=2e-4, fused=(name == "adamw_torch_fused"))
    raise ValueError(f"unsupported optimizer {name}")


def _load_model(spec: dict):
    model_id = spec["model_id"]
    method = spec["method"]
    dt = _dtype(spec.get("base_dtype", "bf16"))
    attn = spec.get("attention_implementation", "sdpa")
    use_liger = bool(spec.get("use_liger_kernel", False))
    ckpt = bool(spec.get("gradient_checkpointing", True))

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    kwargs = {
        "config": cfg,
        "trust_remote_code": False,
        "attn_implementation": attn,
        "dtype": dt,
    }
    if method == "qlora":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dt,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}

    if use_liger:
        mt = (getattr(cfg, "model_type", "") or "").lower()
        try:
            from liger_kernel.transformers import AutoLigerKernelForCausalLM

            model = AutoLigerKernelForCausalLM.from_pretrained(model_id, **kwargs)
        except Exception:
            if mt == "qwen3":
                from liger_kernel.transformers import apply_liger_kernel_to_qwen3

                apply_liger_kernel_to_qwen3(fused_linear_cross_entropy=True)
            elif mt == "qwen2":
                from liger_kernel.transformers import apply_liger_kernel_to_qwen2

                apply_liger_kernel_to_qwen2(fused_linear_cross_entropy=True)
            elif mt == "llama":
                from liger_kernel.transformers import apply_liger_kernel_to_llama

                apply_liger_kernel_to_llama(fused_linear_cross_entropy=True)
            else:
                raise
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    if method != "qlora":
        model = model.to("cuda")
    else:
        from bitsandbytes.nn import Linear4bit
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=ckpt,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        for mod in model.modules():
            if isinstance(mod, Linear4bit) and hasattr(mod, "compute_type_is_set"):
                mod.compute_dtype = dt
                mod.compute_type_is_set = True

    if ckpt and method != "qlora":
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    if method != "full":
        from peft import LoraConfig, get_peft_model

        targets = _default_targets(getattr(cfg, "model_type", ""), spec.get("lora_target_scope", "attention"))
        model = get_peft_model(
            model,
            LoraConfig(
                r=int(spec.get("lora_rank", 16)),
                lora_alpha=int(spec.get("lora_alpha", 32)),
                lora_dropout=0.0,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=targets,
            ),
        )
    return model, cfg


def _selected_token_logprobs(model, input_ids, target_ids, *, chunked: bool, chunk_size: int = 256):
    """Compute per-token log-probabilities for target_ids (shape [B, T])."""
    if not chunked:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    # Chunked selected-token CE using backbone hidden states + lm_head (miniVERL v0.18 pattern)
    inner = model
    if hasattr(inner, "base_model") and hasattr(inner.base_model, "model"):
        inner = inner.base_model.model
    backbone = getattr(inner, "model", None)
    lm_head = getattr(inner, "lm_head", None)
    if backbone is None or lm_head is None:
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        return -F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_ids.reshape(-1),
            reduction="none",
        ).view_as(target_ids)

    hidden = backbone(input_ids=input_ids, use_cache=False).last_hidden_state[:, :-1, :]
    bsz, seqlen, hdim = hidden.shape
    flat_h = hidden.reshape(-1, hdim)
    flat_t = target_ids.reshape(-1)
    chunks = []
    for start in range(0, flat_h.size(0), chunk_size):
        end = min(start + chunk_size, flat_h.size(0))
        c_logits = lm_head(flat_h[start:end]).float()
        c_nll = F.cross_entropy(c_logits, flat_t[start:end], reduction="none")
        chunks.append(-c_nll)
    return torch.cat(chunks, dim=0).view(bsz, seqlen)


def run_case(spec: dict) -> dict:
    props = torch.cuda.get_device_properties(0)
    _, total_b = torch.cuda.mem_get_info(0)
    task = spec.get("task", "sft")
    snaps = []
    notes = []

    pkgs = {}
    for p in ("torch", "transformers", "peft", "accelerate", "bitsandbytes", "liger-kernel"):
        try:
            pkgs[p] = importlib.metadata.version(p)
        except Exception:
            pkgs[p] = None

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    snaps.append(_snap("before_load"))

    status = "success"
    oom_stage = None
    last_loss = None
    step_times = []
    total_tokens = 0
    model_meta = {}
    ref_model = None

    try:
        model, cfg = _load_model(spec)
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        model_meta = {
            "model_type": getattr(cfg, "model_type", "unknown"),
            "hidden_size": int(getattr(cfg, "hidden_size", 0)),
            "num_hidden_layers": int(getattr(cfg, "num_hidden_layers", 0)),
            "intermediate_size": int(getattr(cfg, "intermediate_size", 0)),
            "moe_intermediate_size": getattr(cfg, "moe_intermediate_size", None),
            "num_local_experts": getattr(cfg, "num_local_experts", getattr(cfg, "num_experts", 1)),
            "num_experts_per_tok": getattr(cfg, "num_experts_per_tok", 1),
            "vocab_size": int(getattr(cfg, "vocab_size", 32000)),
            "tie_word_embeddings": bool(getattr(cfg, "tie_word_embeddings", True)),
            "observed_total_params": int(total_params),
            "observed_trainable_params": int(trainable_params),
        }
        snaps.append(_snap("after_load"))

        if task == "dpo" and spec["method"] == "full":
            ref_cfg = AutoConfig.from_pretrained(spec["model_id"], trust_remote_code=False)
            ref_model = AutoModelForCausalLM.from_pretrained(
                spec["model_id"],
                config=ref_cfg,
                trust_remote_code=False,
                attn_implementation=spec.get("attention_implementation", "sdpa"),
                dtype=_dtype(spec.get("base_dtype", "bf16")),
            ).to("cuda")
            ref_model.eval()
            ref_model.requires_grad_(False)
            snaps.append(_snap("after_ref_load"))

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = _build_optimizer(trainable, spec.get("optimizer", "adamw_torch_fused"))
        snaps.append(_snap("after_optimizer_init"))

        dt = _dtype(spec.get("base_dtype", "bf16"))
        vocab = int(getattr(cfg, "vocab_size", 32000))
        steps = int(spec.get("steps", 2))
        gen = torch.Generator(device="cuda").manual_seed(42)

        model.train()
        if task == "sft":
            seq_len = int(spec["seq_len"])
            bsz = int(spec.get("micro_batch_size", 1))
            for step in range(steps):
                input_ids = torch.randint(10, min(vocab, 32000), (bsz, seq_len), device="cuda", generator=gen)
                attn_mask = torch.ones_like(input_ids)
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    out = model(input_ids=input_ids, attention_mask=attn_mask, labels=input_ids)
                    loss = out.loss
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite SFT loss: {loss}")
                last_loss = float(loss.detach().cpu().item())
                if step == 0:
                    snaps.append(_snap("after_first_forward"))
                loss.backward()
                if step == 0:
                    snaps.append(_snap("after_first_backward"))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step == 0:
                    snaps.append(_snap("after_first_optimizer_step"))
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t0)
                total_tokens += bsz * seq_len

        elif task == "dpo":
            seq_len = int(spec["seq_len"])
            bsz = int(spec.get("micro_batch_size", 1))
            beta = float(spec.get("dpo_beta", 0.1))
            chunked_lp = bool(spec.get("chunked_logprobs", False))
            for step in range(steps):
                chosen = torch.randint(10, min(vocab, 32000), (bsz, seq_len), device="cuda", generator=gen)
                rejected = torch.randint(10, min(vocab, 32000), (bsz, seq_len), device="cuda", generator=gen)
                pair_ids = torch.cat([chosen, rejected], dim=0)
                targets = pair_ids[:, 1:]
                t0 = time.perf_counter()
                with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    if ref_model is not None:
                        ref_lp = _selected_token_logprobs(ref_model, pair_ids, targets, chunked=chunked_lp).sum(dim=-1)
                    else:
                        with model.disable_adapter():
                            ref_lp = _selected_token_logprobs(model, pair_ids, targets, chunked=chunked_lp).sum(dim=-1)
                with torch.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    pol_lp = _selected_token_logprobs(model, pair_ids, targets, chunked=chunked_lp).sum(dim=-1)
                    pol_c, pol_r = pol_lp[:bsz], pol_lp[bsz:]
                    ref_c, ref_r = ref_lp[:bsz], ref_lp[bsz:]
                    logits_diff = beta * ((pol_c - ref_c) - (pol_r - ref_r))
                    loss = -F.logsigmoid(logits_diff).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite DPO loss: {loss}")
                last_loss = float(loss.detach().cpu().item())
                if step == 0:
                    snaps.append(_snap("after_first_forward"))
                loss.backward()
                if step == 0:
                    snaps.append(_snap("after_first_backward"))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step == 0:
                    snaps.append(_snap("after_first_optimizer_step"))
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t0)
                total_tokens += 2 * bsz * seq_len

        elif task == "grpo":
            prompt_len = int(spec.get("prompt_len", 256))
            comp_len = int(spec.get("completion_len", 512))
            group_size = int(spec.get("grpo_group_size", 4))
            chunked_lp = bool(spec.get("chunked_logprobs", True))
            micro_bsz = int(spec.get("micro_batch_size", 1))
            for step in range(steps):
                t0 = time.perf_counter()
                # Phase 1: Batched KV-cache rollout of G completions for 1 prompt
                prompt_ids = torch.randint(10, min(vocab, 32000), (group_size, prompt_len), device="cuda", generator=gen)
                attn_mask = torch.ones_like(prompt_ids)
                model.eval()
                model.config.use_cache = True
                with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    seqs = model.generate(
                        input_ids=prompt_ids,
                        attention_mask=attn_mask,
                        min_new_tokens=comp_len,
                        max_new_tokens=comp_len,
                        do_sample=True,
                        temperature=1.0,
                        pad_token_id=0,
                        use_cache=True,
                    )
                model.config.use_cache = False
                if step == 0:
                    snaps.append(_snap("after_rollout"))
                targets = seqs[:, 1:]
                comp_mask = torch.zeros_like(targets, dtype=torch.float32)
                comp_mask[:, prompt_len - 1 :] = 1.0
                # Phase 2: Old & reference log-probs under no_grad (sequential microbatches)
                old_lps = []
                ref_lps = []
                with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                    for i in range(0, group_size, micro_bsz):
                        sl = slice(i, i + micro_bsz)
                        old_lps.append(_selected_token_logprobs(model, seqs[sl], targets[sl], chunked=chunked_lp))
                        with model.disable_adapter():
                            ref_lps.append(_selected_token_logprobs(model, seqs[sl], targets[sl], chunked=chunked_lp))
                old_lp = torch.cat(old_lps, dim=0)
                ref_lp = torch.cat(ref_lps, dim=0)
                if step == 0:
                    snaps.append(_snap("after_ref_logprobs"))
                # Synthetic normalized group advantages
                adv = torch.linspace(-1.0, 1.0, group_size, device="cuda").unsqueeze(-1)
                # Phase 3: Policy gradient update with gradient accumulation across microbatches
                model.train()
                optimizer.zero_grad(set_to_none=True)
                n_chunks = math.ceil(group_size / micro_bsz)
                total_loss_val = 0.0
                for i in range(0, group_size, micro_bsz):
                    sl = slice(i, i + micro_bsz)
                    with torch.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
                        cur_lp = _selected_token_logprobs(model, seqs[sl], targets[sl], chunked=chunked_lp)
                        ratio = torch.exp(cur_lp - old_lp[sl])
                        surr1 = ratio * adv[sl]
                        surr2 = torch.clamp(ratio, 0.8, 1.2) * adv[sl]
                        kl = torch.exp(ref_lp[sl] - cur_lp) - (ref_lp[sl] - cur_lp) - 1.0
                        tok_loss = (-torch.minimum(surr1, surr2) + 0.04 * kl) * comp_mask[sl]
                        mb_loss = tok_loss.sum() / (comp_mask[sl].sum().clamp_min(1.0) * n_chunks)
                    total_loss_val += float(mb_loss.detach().cpu().item())
                    mb_loss.backward()
                last_loss = total_loss_val
                if step == 0:
                    snaps.append(_snap("after_first_backward"))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step == 0:
                    snaps.append(_snap("after_first_optimizer_step"))
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t0)
                total_tokens += group_size * (prompt_len + comp_len)

        snaps.append(_snap("after_run"))
    except Exception as exc:
        if _is_oom(exc):
            status = "oom"
            oom_stage = snaps[-1]["label"] if snaps else "init"
            notes.append(f"OOM after {oom_stage}: {exc}")
        else:
            status = "runtime_error"
            notes.append(f"{type(exc).__name__}: {exc}")
            notes.append(traceback.format_exc(limit=4))

    peak_alloc = max((s["max_allocated_gb"] for s in snaps), default=0.0)
    peak_resv = max((s["max_reserved_gb"] for s in snaps), default=0.0)
    load_alloc = next((s["allocated_gb"] for s in snaps if s["label"] == "after_load"), None)
    load_resv = next((s["reserved_gb"] for s in snaps if s["label"] == "after_load"), None)

    return {
        "schema_version": 3,
        "cohort": spec.get("cohort", "v0.6.0-a100"),
        "case_name": spec["case_name"],
        "task": task,
        "status": status,
        "oom_stage": oom_stage,
        "gpu": {
            "name": props.name,
            "total_vram_gb": _gib(total_b),
            "compute_capability": f"{props.major}.{props.minor}",
        },
        "env": pkgs,
        "config": spec,
        "model_meta": model_meta,
        "measured": {
            "load_allocated_gb": load_alloc,
            "load_reserved_gb": load_resv,
            "peak_allocated_gb": peak_alloc if status == "success" else None,
            "peak_reserved_gb": peak_resv if status == "success" else None,
            "loss_last_step": last_loss,
        },
        "avg_step_time_s": round(sum(step_times) / len(step_times), 4) if step_times else 0.0,
        "tokens_per_second": round(total_tokens / max(1e-6, sum(step_times)), 2) if step_times else 0.0,
        "snapshots": snaps,
        "notes": notes,
    }


if __name__ == "__main__":
    import sys

    spec = json.loads(sys.argv[1])
    out_path = Path(sys.argv[2])
    payload = run_case(spec)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    m = payload["measured"]
    print(
        f"[case] {spec['case_name']} ({spec.get('cohort')}) -> {payload['status']} | "
        f"load={m['load_allocated_gb']} alloc={m['peak_allocated_gb']} "
        f"resv={m['peak_reserved_gb']} GiB | tps={payload['tokens_per_second']}",
        flush=True,
    )
'''


def build_cases() -> list[dict]:
    q15 = "Qwen/Qwen2.5-1.5B-Instruct"
    q7 = "Qwen/Qwen2.5-7B-Instruct"
    q8 = "Qwen/Qwen3-8B"
    q14 = "Qwen/Qwen2.5-14B-Instruct"
    olmoe = "allenai/OLMoE-1B-7B-0125-Instruct"
    q30 = "Qwen/Qwen3-30B-A3B"
    q32 = "Qwen/Qwen2.5-32B-Instruct"

    base = {
        "base_dtype": "bf16",
        "attention_implementation": "sdpa",
        "gradient_checkpointing": True,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lora_target_scope": "attention",
    }

    cases: list[dict] = []

    # --- Block 1: Liger Kernel vs Stock HF matched pairs (grouped by model to maximize cache hits) ---
    liger_pairs = [
        ("qwen25-1.5b_lora_s2048", q15, "lora", 2048, "adamw_torch_fused", 3),
        ("qwen25-1.5b_lora_s4096", q15, "lora", 4096, "adamw_torch_fused", 3),
        ("qwen25-1.5b_qlora_s4096", q15, "qlora", 4096, "paged_adamw_8bit", 3),
        ("qwen25-7b_lora_s2048", q7, "lora", 2048, "adamw_torch_fused", 2),
        ("qwen25-7b_lora_s4096", q7, "lora", 4096, "adamw_torch_fused", 2),
        ("qwen25-7b_qlora_s4096", q7, "qlora", 4096, "paged_adamw_8bit", 2),
        ("qwen3-8b_lora_s2048", q8, "lora", 2048, "adamw_torch_fused", 2),
        ("qwen25-14b_qlora_s4096", q14, "qlora", 4096, "paged_adamw_8bit", 2),
    ]
    for slug, mid, meth, seq, opt, steps in liger_pairs:
        for use_liger, tag in ((False, "stock"), (True, "liger")):
            cases.append(
                {
                    **base,
                    "cohort": "liger",
                    "task": "sft",
                    "case_name": f"{slug}_{tag}",
                    "model_id": mid,
                    "method": meth,
                    "seq_len": seq,
                    "micro_batch_size": 1,
                    "optimizer": opt,
                    "use_liger_kernel": use_liger,
                    "loss_backend": tag,
                    "steps": steps,
                }
            )

    # --- Block 2: Post-training (DPO & GRPO) reusing cached 1.5B, 7B, 14B ---
    cases.extend(
        [
            # DPO
            {
                **base,
                "cohort": "post_training",
                "task": "dpo",
                "case_name": "dpo_qwen25-1.5b_lora_s1024_sharedref",
                "model_id": q15,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": False,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "dpo",
                "case_name": "dpo_qwen25-1.5b_lora_s2048_sharedref",
                "model_id": q15,
                "method": "lora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": False,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "dpo",
                "case_name": "dpo_qwen25-1.5b_full_s1024_sepref",
                "model_id": q15,
                "method": "full",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": False,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "dpo",
                "case_name": "dpo_qwen25-7b_lora_s1024_sharedref",
                "model_id": q7,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": False,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "dpo",
                "case_name": "dpo_qwen25-7b_lora_s2048_sharedref",
                "model_id": q7,
                "method": "lora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": False,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "dpo",
                "case_name": "dpo_qwen25-7b_qlora_s2048_sharedref",
                "model_id": q7,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "chunked_logprobs": False,
                "steps": 2,
            },
            # GRPO (stock full logits vs chunked selected-token log-probs)
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-1.5b_lora_p256_c512_g4_stocklp",
                "model_id": q15,
                "method": "lora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 4,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": False,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-1.5b_lora_p256_c512_g4_chunked",
                "model_id": q15,
                "method": "lora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 4,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": True,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-1.5b_lora_p256_c512_g8_chunked",
                "model_id": q15,
                "method": "lora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 8,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": True,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-7b_lora_p256_c512_g4_chunked",
                "model_id": q7,
                "method": "lora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 4,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": True,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-7b_lora_p256_c512_g8_chunked",
                "model_id": q7,
                "method": "lora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 8,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "chunked_logprobs": True,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-7b_qlora_p256_c512_g8_chunked",
                "model_id": q7,
                "method": "qlora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 8,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "chunked_logprobs": True,
                "steps": 2,
            },
            {
                **base,
                "cohort": "post_training",
                "task": "grpo",
                "case_name": "grpo_qwen25-14b_qlora_p256_c512_g4_chunked",
                "model_id": q14,
                "method": "qlora",
                "prompt_len": 256,
                "completion_len": 512,
                "grpo_group_size": 4,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "chunked_logprobs": True,
                "steps": 2,
            },
        ]
    )

    # --- Block 3: MoE architectures (OLMoE-1B-7B + Qwen3-30B-A3B) ---
    cases.extend(
        [
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "olmoe-1b-7b_lora_s1024",
                "model_id": olmoe,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "olmoe-1b-7b_lora_s2048",
                "model_id": olmoe,
                "method": "lora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "olmoe-1b-7b_qlora_s2048",
                "model_id": olmoe,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "steps": 2,
            },
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "olmoe-1b-7b_full_s1024",
                "model_id": olmoe,
                "method": "full",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "qwen3-30b-a3b_qlora_s1024",
                "model_id": q30,
                "method": "qlora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "steps": 2,
            },
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "qwen3-30b-a3b_qlora_s2048",
                "model_id": q30,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "steps": 2,
            },
            {
                **base,
                "cohort": "moe",
                "task": "sft",
                "case_name": "qwen3-30b-a3b_lora_s1024",
                "model_id": q30,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "steps": 2,
            },
        ]
    )

    # --- Block 4: 32B dense scale (Qwen2.5-32B-Instruct) ---
    cases.extend(
        [
            {
                **base,
                "cohort": "scale_32b",
                "task": "sft",
                "case_name": "qwen25-32b_qlora_s1024_stock",
                "model_id": q32,
                "method": "qlora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "use_liger_kernel": False,
                "loss_backend": "stock",
                "steps": 2,
            },
            {
                **base,
                "cohort": "scale_32b",
                "task": "sft",
                "case_name": "qwen25-32b_qlora_s2048_stock",
                "model_id": q32,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "use_liger_kernel": False,
                "loss_backend": "stock",
                "steps": 2,
            },
            {
                **base,
                "cohort": "scale_32b",
                "task": "sft",
                "case_name": "qwen25-32b_qlora_s2048_liger",
                "model_id": q32,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "use_liger_kernel": True,
                "loss_backend": "liger",
                "steps": 2,
            },
            {
                **base,
                "cohort": "scale_32b",
                "task": "sft",
                "case_name": "qwen25-32b_lora_s1024_boundary",
                "model_id": q32,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "paged_adamw_8bit",
                "use_liger_kernel": False,
                "loss_backend": "stock",
                "steps": 2,
            },
        ]
    )

    return cases


def _evict_all_hf_cache_except(keep_model_id: str | None = None) -> None:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return
    keep_slug = ("models--" + keep_model_id.replace("/", "--")) if keep_model_id else None
    for child in hub.iterdir():
        if child.is_dir() and child.name.startswith("models--") and child.name != keep_slug:
            shutil.rmtree(child, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("/content/cift_v060_a100"))
    parser.add_argument("--cohorts", nargs="*", default=None)
    parser.add_argument("--min-free-disk-gib", type=float, default=90.0)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_path = out_dir / "_worker.py"
    worker_path.write_text(WORKER_SCRIPT, encoding="utf-8")

    cases = build_cases()
    if args.cohorts:
        allowed = set(args.cohorts)
        cases = [c for c in cases if c["cohort"] in allowed]

    # Sort by model_id within contiguous groups so small models finish before eviction
    t_start = time.time()
    summary = []
    for idx, spec in enumerate(cases, 1):
        free_gb = shutil.disk_usage("/").free / (1024.0**3)
        if free_gb < args.min_free_disk_gib:
            print(
                f"[disk] free={free_gb:.1f} GiB < {args.min_free_disk_gib}; evicting old HF models",
                flush=True,
            )
            _evict_all_hf_cache_except(spec["model_id"])

        out_path = out_dir / spec["cohort"] / f"a100__{spec['case_name']}.json"
        if out_path.is_file():
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            if existing.get("status") in {"success", "oom"}:
                print(
                    f"[{idx}/{len(cases)}] SKIP cached {spec['case_name']} ({existing['status']})",
                    flush=True,
                )
                summary.append(
                    {
                        "case_name": spec["case_name"],
                        "cohort": spec["cohort"],
                        "status": existing["status"],
                        "cached": True,
                    }
                )
                continue

        t0 = time.time()
        proc = subprocess.run(
            [sys.executable, str(worker_path), json.dumps(spec), str(out_path)],
            check=False,
        )
        dt = round(time.time() - t0, 1)
        status = (
            json.loads(out_path.read_text(encoding="utf-8")).get("status", "unknown")
            if out_path.is_file()
            else f"crash_rc_{proc.returncode}"
        )
        summary.append(
            {
                "case_name": spec["case_name"],
                "cohort": spec["cohort"],
                "rc": proc.returncode,
                "status": status,
                "elapsed_s": dt,
            }
        )
        print(f"[{idx}/{len(cases)}] {spec['case_name']}: {status} ({dt}s)", flush=True)

    worker_path.unlink(missing_ok=True)
    manifest = {
        "total_cases": len(cases),
        "total_elapsed_s": round(time.time() - t_start, 1),
        "cases": summary,
    }
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tar_path = out_dir.parent / "cift_v060_a100_results.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname="v0.6.0-a100")
    print(
        f"DONE: {tar_path} ({tar_path.stat().st_size} bytes) in {manifest['total_elapsed_s']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
