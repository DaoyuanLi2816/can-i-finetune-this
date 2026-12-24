# 0.5.0 multi-GPU measurements and overhead recalibration

`canifinetune` 0.5.0 extends empirical coverage from a single native Windows RTX 4080 to **four NVIDIA GPUs across three architectures, two operating systems, both `fp16` and `bf16`, and a 5.4× VRAM span (14.6 GiB to 79.3 GiB)**.

![0.5.0 multi-GPU calibration chart: cross-GPU MAPE drops from 31.20% to 6.37% across RTX 4080, Tesla T4, NVIDIA L4, and A100-80GB](assets/multigpu-mape-0.5.0.svg)

All 38 new Colab runs executed in isolated subprocesses using `canifinetune.bench.runner.run_bench` (load + first optimizer-state allocation + 2–3 bounded optimizer updates on synthetic full-length tokens, SDPA attention, stock all-token loss). Each record is preserved verbatim under [`benchmarks/multigpu-0.5.0/`](https://github.com/DaoyuanLi2816/can-i-finetune-this/tree/main/benchmarks/multigpu-0.5.0) alongside the machine-readable paired comparison in [`analysis/summary.json`](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/benchmarks/multigpu-0.5.0/analysis/summary.json).

> **Honest evidence boundary.** The workload-scaled CUDA overhead change in `0.5.0` was designed after inspecting these T4, L4, and A100-80GB observations alongside the existing RTX 4080 baselines. The `0.4.0` vs `0.5.0` numbers below therefore demonstrate retrospective cross-GPU fit consistency across 42 cases (38 successes + 4 OOM boundaries), not a blind prospective validation on unseen hardware.

## Key empirical finding: allocator overhead does not scale with GPU VRAM

In `0.4.0`, CUDA / PyTorch caching-allocator overhead was modeled as a flat **8% of total GPU VRAM** (`1.17 GiB` on T4, `1.28 GiB` on RTX 4080, `1.76 GiB` on L4, and **`6.34 GiB`** on A100-80GB). Running the exact same workloads across four GPUs disproved that assumption:

| Model & config | GPU (Total VRAM, OS, dtype) | Peak allocated | Peak reserved | Allocator gap (`resv - alloc`) | 0.4.0 proxy (err) | 0.5.0 proxy (err) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B LoRA `s=512` `r=8` | RTX 4080 (`15.99 GiB`, Win, `bf16`) | 1.992 GiB | 2.375 GiB | 0.383 GiB | 3.304 (`+39.1%`) | 2.477 (`+4.3%`) |
| Qwen2.5-0.5B LoRA `s=512` `r=8` | Tesla T4 (`14.56 GiB`, Linux, `fp16`) | 1.993 GiB | 2.367 GiB | 0.375 GiB | 3.189 (`+34.7%`) | 2.477 (`+4.6%`) |
| Qwen2.5-0.5B LoRA `s=512` `r=8` | NVIDIA L4 (`22.03 GiB`, Linux, `bf16`) | 1.993 GiB | 2.367 GiB | 0.375 GiB | 3.787 (`+60.0%`) | 2.477 (`+4.6%`) |
| Qwen2.5-0.5B LoRA `s=512` `r=8` | A100-SXM4 (`79.25 GiB`, Linux, `bf16`) | 1.993 GiB | 2.367 GiB | 0.375 GiB | 8.364 (`+253.3%`) | 2.477 (`+4.6%`) |
| Qwen2.5-1.5B QLoRA `s=1024` `r=16` | Tesla T4 (`14.56 GiB`, Linux, `fp16`) | 4.187 GiB | 5.084 GiB | 0.897 GiB | 5.132 (`+1.0%`) | 4.614 (`-9.2%`) |
| Qwen2.5-1.5B QLoRA `s=1024` `r=16` | NVIDIA L4 (`22.03 GiB`, Linux, `bf16`) | 4.187 GiB | 5.084 GiB | 0.897 GiB | 5.730 (`+12.7%`) | 4.614 (`-9.2%`) |
| Qwen2.5-1.5B QLoRA `s=1024` `r=16` | A100-SXM4 (`79.25 GiB`, Linux, `bf16`) | 4.187 GiB | 5.084 GiB | 0.897 GiB | 10.307 (`+102.7%`) | 4.614 (`-9.2%`) |
| Qwen2.5-7B QLoRA `s=2048` `r=16` | NVIDIA L4 (`22.03 GiB`, Linux, `bf16`) | 13.154 GiB | 15.875 GiB | 2.721 GiB | 14.917 (`-6.0%`) | 14.720 (`-7.3%`) |
| Qwen2.5-7B QLoRA `s=2048` `r=16` | A100-SXM4 (`79.25 GiB`, Linux, `bf16`) | 13.154 GiB | 15.875 GiB | 2.721 GiB | 19.495 (`+22.8%`) | 14.720 (`-7.3%`) |

Even when moving from a **14.56 GiB T4** to a **79.25 GiB A100**, `peak_allocated_gb`, `peak_reserved_gb`, and the caching-allocator gap remain practically invariant for the same workload and software stack.

`0.5.0` therefore replaces `0.08 * gpu_vram_gb` with a workload-scaled overhead:

```text
cuda_overhead = 0.25 GiB + min(0.10 * working_set, 2.0 GiB)
```

where `working_set = weights + quantization_overhead + adapters + gradients + optimizer + activations + logits`. The separate `5%` policy safety margin (`safety_margin_gb`) is unchanged.

## Per-GPU summary: 0.4.0 vs 0.5.0

All Colab runs used Linux Python 3.13.18, `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `accelerate 1.16.0`, and `bitsandbytes 0.51.0`. The RTX 4080 cohort preserves the frozen `0.4.0` native Windows records (`torch 2.6.0+cu124`, `transformers 5.8.1`, `peft 0.19.1`, `bitsandbytes 0.49.2`).

| GPU cohort | Stack / dtype | Successes + OOMs | 0.4.0 MAPE (error range) | 0.5.0 MAPE (error range) | 0.5.0 median signed err | False feasible (`yes` → OOM) | False infeasible (`no` → ok) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 4080** (`15.99 GiB`) | Win, `bf16` | `4 + 0` | 46.23% (`+29.3%` to `+63.7%`) | **5.76%** (`-6.1%` to `+11.4%`) | `+1.52%` | `0/4` | — |
| **Tesla T4** (`14.56 GiB`) | Linux, `fp16` | `11 + 1` | 18.70% (`-5.0%` to `+42.6%`) | **6.17%** (`-9.2%` to `+12.7%`) | `+2.05%` | `0/10` | `0/1` |
| **NVIDIA L4** (`22.03 GiB`) | Linux, `bf16` | `11 + 2` | 19.83% (`-6.0%` to `+60.0%`) | **7.37%** (`-9.2%` to `+14.3%`) | `+2.12%` | `0/10` | `0/2` |
| **A100-SXM4** (`79.25 GiB`) | Linux, `bf16` | `12 + 1` | 48.06% (`+11.9%` to `+253.3%`) | **5.85%** (`-9.2%` to `+9.7%`) | `+4.78%` | `0/12` | `0/1` |
| **Combined Colab (3 GPUs)** | Linux, `fp16/bf16` | `34 + 4` | 29.43% (`-6.0%` to `+253.3%`) | **6.44%** (`-9.2%` to `+14.3%`) | `+3.62%` | **`0/32`** | **`0/4`** |
| **Combined all 4 GPUs** | Win + Linux | `38 + 4` | 31.20% (`-6.0%` to `+253.3%`) | **6.37%** (`-9.2%` to `+14.3%`) | `+3.62%` | **`0/36`** | **`0/4`** |

## Full Colab multi-GPU observations (38 runs)

### Tesla T4 (`14.56 GiB`, Turing `sm_75`, native `fp16` + GradScaler)

| Model | Method | Seq / B | Optimizer | Status | Alloc (GiB) | Reserved (GiB) | 0.5.0 proxy | 0.5.0 err | tok/s |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | lora (`r=8`) | 512 / 1 | adamw_torch | success | 1.993 | 2.367 | 2.477 | `+4.6%` | 1,020 |
| Qwen2.5-0.5B-Instruct | qlora (`r=8`) | 512 / 1 | adamw_torch | success | 2.020 | 2.400 | 2.253 | `-6.1%` | 1,023 |
| Qwen2.5-0.5B-Instruct | lora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 3.032 | 3.682 | 3.670 | `-0.3%` | 2,496 |
| Qwen2.5-1.5B-Instruct | lora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 5.037 | 5.865 | 5.985 | `+2.0%` | 1,455 |
| Qwen2.5-1.5B-Instruct | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 4.187 | 5.084 | 4.614 | `-9.2%` | 1,194 |
| Qwen2.5-1.5B-Instruct | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | success | 6.388 | 7.897 | 7.224 | `-8.5%` | 1,290 |
| TinyLlama-1.1B-Chat-v1.0 | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 1.748 | 2.061 | 2.200 | `+6.8%` | 1,495 |
| TinyLlama-1.1B-Chat-v1.0 | lora (`r=16`) | 2048 / 1 | adamw_torch | success | 3.160 | 3.637 | 4.098 | `+12.7%` | 1,832 |
| SmolLM2-1.7B-Instruct | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 2.240 | 2.494 | 2.774 | `+11.2%` | 1,043 |
| Qwen2.5-3B-Instruct | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 5.462 | 6.117 | 5.954 | `-2.7%` | 644 |
| Qwen2.5-7B-Instruct | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 10.726 | 11.236 | 11.640 | `+3.6%` | 315 |
| Qwen2.5-7B-Instruct | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | **oom** | — | — | 14.720 (`no`) | — | — |

Note: An additional 13th probe (`Qwen2.5-7B` unquantized `lora` on standard 12.7 GiB host RAM T4) was terminated by the Linux host OOM killer during CPU weight loading (`SIGKILL`) before CUDA transfer and is excluded from GPU VRAM counts.

### NVIDIA L4 (`22.03 GiB`, Ada `sm_89`, `bf16`)

| Model | Method | Seq / B | Optimizer | Status | Alloc (GiB) | Reserved (GiB) | 0.5.0 proxy | 0.5.0 err | tok/s |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | lora (`r=8`) | 512 / 1 | adamw_torch | success | 1.993 | 2.367 | 2.477 | `+4.6%` | 959 |
| Qwen2.5-0.5B-Instruct | qlora (`r=8`) | 512 / 1 | adamw_torch | success | 2.020 | 2.400 | 2.253 | `-6.1%` | 992 |
| Qwen2.5-0.5B-Instruct | full | 1024 / 1 | adamw_torch_fused | success | 4.877 | 5.850 | 6.683 | `+14.3%` | 2,864 |
| Qwen2.5-1.5B-Instruct | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 4.187 | 5.084 | 4.614 | `-9.2%` | 1,693 |
| Qwen2.5-1.5B-Instruct | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | success | 6.388 | 7.897 | 7.224 | `-8.5%` | 2,237 |
| Qwen2.5-1.5B-Instruct | lora (`r=16`, all_linear) | 2048 / 1 | adamw_torch_fused | success | 7.336 | 8.922 | 8.767 | `-1.7%` | 2,190 |
| Qwen2.5-1.5B-Instruct | full | 1024 / 1 | adamw_torch_fused | success | 12.684 | 13.941 | 15.427 | `+10.7%` | 1,841 |
| SmolLM2-1.7B-Instruct | lora (`r=16`) | 2048 / 1 | adamw_torch | success | 4.790 | 5.518 | 5.974 | `+8.3%` | 2,764 |
| Qwen2.5-3B-Instruct | lora (`r=16`) | 2048 / 1 | adamw_torch_fused | success | 10.311 | 11.811 | 12.061 | `+2.1%` | 1,817 |
| Qwen2.5-7B-Instruct | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | success | 13.154 | 15.875 | 14.720 | `-7.3%` | 728 |
| Qwen2.5-7B-Instruct | lora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 16.536 | 17.430 | 18.863 | `+8.2%` | 906 |
| Qwen2.5-7B-Instruct | lora (`r=16`) | 2048 / 2 | adamw_torch | **oom** | — | — | 27.172 (`no`) | — | — |
| Qwen2.5-7B-Instruct | full | 512 / 1 | adamw_torch | **oom** | — | — | 74.495 (`no`) | — | — |

### NVIDIA A100-SXM4-80GB (`79.25 GiB`, Ampere `sm_80`, `bf16`)

| Model | Method | Seq / B | Optimizer / ckpt | Status | Alloc (GiB) | Reserved (GiB) | 0.5.0 proxy | 0.5.0 err | tok/s |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-0.5B-Instruct | lora (`r=8`) | 512 / 1 | adamw_torch | success | 1.993 | 2.367 | 2.477 | `+4.6%` | 867 |
| Qwen2.5-1.5B-Instruct | qlora (`r=16`) | 1024 / 1 | paged_adamw_8bit | success | 4.187 | 5.084 | 4.614 | `-9.2%` | 1,786 |
| Qwen2.5-3B-Instruct | full | 1024 / 1 | adamw_torch_fused | success | 24.859 | 26.090 | 27.681 | `+6.1%` | 2,255 |
| Qwen2.5-7B-Instruct | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | success | 13.154 | 15.875 | 14.720 | `-7.3%` | 2,664 |
| Qwen2.5-7B-Instruct | lora (`r=16`) | 2048 / 1 | adamw_torch_fused | success | 18.828 | 20.428 | 21.821 | `+6.8%` | 3,200 |
| Qwen2.5-7B-Instruct | lora (`r=16`, all_linear) | 2048 / 2 | adamw_torch_fused | success | 23.660 | 26.615 | 27.586 | `+3.6%` | 2,867 |
| Qwen2.5-7B-Instruct | lora (`r=16`, no ckpt) | 1024 / 1 | adamw_torch_fused | success | 21.498 | 22.684 | 24.891 | `+9.7%` | 2,439 |
| Qwen2.5-7B-Instruct | full | 1024 / 1 | adamw_torch_fused | success | 57.216 | 58.729 | 61.628 | `+4.9%` | 1,683 |
| Qwen3-8B | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | success | 14.470 | 16.338 | 15.721 | `-3.8%` | 2,092 |
| Qwen3-8B | lora (`r=16`) | 2048 / 1 | adamw_torch_fused | success | 20.101 | 21.664 | 23.269 | `+7.4%` | 2,440 |
| Qwen2.5-14B-Instruct | qlora (`r=16`) | 2048 / 1 | paged_adamw_8bit | success | 19.766 | 21.436 | 21.436 | `0.0%` | 1,429 |
| Qwen2.5-14B-Instruct | lora (`r=16`) | 1024 / 1 | adamw_torch_fused | success | 30.470 | 31.234 | 33.311 | `+6.6%` | 1,379 |
| Qwen2.5-14B-Instruct | full | 1024 / 1 | adamw_torch | **oom** | — | — | 142.981 (`no`) | — | — |

## Turing (`sm_75`) BF16 detection fix

During Tesla T4 testing on `torch 2.14.1+cu130`, `torch.cuda.is_bf16_supported()` returned `True` because recent PyTorch enables `including_emulation=True` by default, even though Turing (`cc=7.5`) lacks native BF16 Tensor Cores. `0.5.0` switches runtime validation and environment reporting to `torch.cuda.is_bf16_supported(including_emulation=False)` (with a `TypeError` fallback for older PyTorch), so T4/V100-class GPUs accurately require explicit `fp16` rather than silently running emulated `bf16`.

## Reproduce on your own GPU or Colab

Run [`scripts/run_colab_multigpu_bench.py`](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/scripts/run_colab_multigpu_bench.py) on any single CUDA GPU (T4, L4, A100, H100, or consumer RTX) to reproduce the isolated-subprocess matrix and pack the raw JSON records.
