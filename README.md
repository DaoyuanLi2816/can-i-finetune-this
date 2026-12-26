<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.6.0/docs/banner.svg" alt="canifinetune — Can I fine-tune this LLM on my GPU? Estimate a memory budget, measure local training, and generate a runnable recipe." width="880">
</p>

<p align="center">
  <a href="https://daoyuanli2816.github.io/can-i-finetune-this/">Documentation</a> ·
  <a href="https://daoyuanli2816.github.io/can-i-finetune-this/quickstart/">Quickstart</a> ·
  <a href="https://pypi.org/project/canifinetune/">PyPI</a>
</p>

[![CI](https://github.com/DaoyuanLi2816/can-i-finetune-this/actions/workflows/ci.yml/badge.svg)](https://github.com/DaoyuanLi2816/can-i-finetune-this/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/canifinetune)](https://pypi.org/project/canifinetune/)
[![Docs](https://img.shields.io/badge/docs-online-0f766e)](https://daoyuanli2816.github.io/can-i-finetune-this/)
[![Python](https://img.shields.io/badge/core-Python%203.10–3.14-2563eb)](https://daoyuanli2816.github.io/can-i-finetune-this/compatibility/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/LICENSE)

**Can I fine-tune this LLM on my GPU? Make a plan before loading the weights.**

You have a single NVIDIA GPU — from a 15–16 GiB consumer or cloud card (T4,
RTX 4080) to an L4 (22 GiB), A100 (80 GiB), or **RTX PRO 6000 Blackwell (96 GiB)**
— and an open-weight **dense (0.5B–32B) or MoE (7B–30B)** model in mind.
How much memory will **SFT, DPO, or GRPO** need? How much does **Liger Kernel**
save? Does **QLoRA on fused-3D MoEs** actually fit or blow up?

`canifinetune` turns those questions into a calibrated memory breakdown,
degradation advice, and a runnable recipe. Core estimation needs **no PyTorch
and no model-weight download**.

## Your first result

Start in a virtual environment; you do not need to clone this repository.

```console
python -m pip install canifinetune
canifinetune estimate --model Qwen/Qwen2.5-1.5B-Instruct --method qlora --gpu-vram-gb 16 --seq-len 2048 --offline
canifinetune estimate --model Qwen/Qwen2.5-7B-Instruct --method qlora --loss-backend liger --gpu-vram-gb 16 --seq-len 4096 --offline
canifinetune estimate --model Qwen/Qwen2.5-7B-Instruct --task grpo --method qlora --loss-backend chunked --prompt-len 256 --completion-len 512 --grpo-group-size 8 --gpu-vram-gb 16 --offline
canifinetune estimate --model Qwen/Qwen3-30B-A3B --method qlora --gpu-vram-gb 96 --seq-len 1024 --offline
canifinetune demo
```

The `0.6.0` estimate for `Qwen2.5-1.5B` QLoRA at `seq_len=2048` is **8.024 GiB**,
`YES` against a 16 GiB budget (`medium` confidence). Adding `--loss-backend liger`
drops `Qwen2.5-7B` QLoRA at `seq_len=4096` from `21.82 GiB` to **`11.38 GiB`**,
while asking about `Qwen3-30B-A3B` QLoRA immediately flags the empirically
discovered **fused-3D MoE QLoRA trap** (`>115 GiB` FP32 expert upcast) and
recommends **BF16 LoRA (`~60 GiB`)** instead.

`demo` serves a local interactive entry at [127.0.0.1:8765](http://127.0.0.1:8765).
Choose a model (0.5B–32B dense or OLMoE/Qwen3-MoE), task (`SFT / DPO / GRPO`),
loss backend (`stock / liger / chunked`), and total/currently-free memory; inspect
the breakdown and copy matching CLI commands. It uses the same Python estimator.

<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.6.0/docs/demo-desktop.jpg" alt="Local preflight demo: model/configuration form, memory breakdown and matching commands" width="880">
</p>

## Choose your path

| You want to… | Start here | What you get |
| --- | --- | --- |
| **Check a memory budget** | [Estimate and recommend](https://daoyuanli2816.github.io/can-i-finetune-this/workflows/) | A component breakdown, assumptions and candidate configurations |
| **Run a real fine-tune** | [PyPI-only quickstart](https://daoyuanli2816.github.io/can-i-finetune-this/quickstart/) | A pinned 0.5B QLoRA recipe, real updates, an adapter and a reload check |
| **Try training without Hub weights** | [Offline CPU smoke](https://daoyuanli2816.github.io/can-i-finetune-this/quickstart/#linux-shell-wsl-shell) | A locally created tiny model and full update/save/reload execution |
| **Understand or contribute evidence** | [Measurements and limits](https://daoyuanli2816.github.io/can-i-finetune-this/evidence/) | Defined metrics, raw observations and opt-in redacted export |

## How it works

<picture>
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.6.0/docs/assets/architecture-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.6.0/docs/assets/architecture.svg" alt="Model metadata, GPU memory and one shared configuration feed the estimator and recommender; installed recipes and benchmarks load weights, record execution and produce reviewable evidence." width="1000">
</picture>

One configuration contract connects the plan to execution. The estimate accounts
for weights, quantization, trainable gradients, optimizer state, activations,
logits/loss and overhead. Generated recipes use one Transformers/PEFT runtime,
preserve system and multi-turn data, and record requested/effective settings.
Benchmarks cover loading, first optimizer-state allocation and the bounded updates.

- **Inspect the budget.** See where memory goes, including large-vocabulary loss
  buffers and the unquantized parts of QLoRA models.
- **Carry the configuration through.** Dtype, attention, targets, optimizer,
  checkpointing, quantization and supervision have explicit meanings and errors.
- **Get usable artifacts.** Recipes save a full model or adapter through a staged
  save, record the outcome and provide a reload/generation command.
- **Keep evidence traceable.** Reports separate measured peaks, planning safety,
  historical fits, independent observations and unreviewed community submissions.

[Architecture guide](https://daoyuanli2816.github.io/can-i-finetune-this/how-it-works/) ·
[Training/data contract](https://daoyuanli2816.github.io/can-i-finetune-this/training/)

## What has been measured

<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.6.0/docs/assets/v0.6.0-blackwell-calibration.svg" alt="0.6.0 Blackwell 96GB calibration chart: Liger fused-CE savings, fused-3D MoE QLoRA trap, and 5.72% MAPE across 38 Blackwell cases plus 2 OOM boundaries (6.04% MAPE across all 5 GPUs)" width="940">
</p>

Empirical benchmarks now span **82 isolated cases (76 ok + 6 verified OOMs) across
five NVIDIA GPU architectures from 14.6 GiB to 95.6 GiB**: Windows RTX 4080 plus
Linux Colab **Tesla T4** (`fp16`), **NVIDIA L4** (`bf16`), **A100-SXM4-80GB** (`bf16`),
and **RTX PRO 6000 Blackwell Server Edition (95.6 GiB, `sm_120`, `bf16`)**, covering
**0.5B–32B dense models**, **64–128 expert MoE models (`OLMoE-1B-7B`, `Qwen3-30B-A3B`)**,
**Liger Kernel fused linear CE**, and **DPO / GRPO post-training**:

| GPU / Cohort (VRAM, dtype) | Cases (`ok + oom`) | 0.6.0 MAPE | Error range | False feasible | False infeasible |
| --- | --- | ---: | ---: | ---: | ---: |
| RTX 4080 (`15.99 GiB`, Win, `bf16`, SFT) | `4 + 0` | **5.76%** | `-6.1%` to `+11.4%` | `0/4` | — |
| Tesla T4 (`14.56 GiB`, Linux, `fp16`, SFT) | `11 + 1` | **6.17%** | `-9.2%` to `+12.7%` | `0/10` | `0/1` |
| NVIDIA L4 (`22.03 GiB`, Linux, `bf16`, SFT) | `11 + 2` | **7.37%** | `-9.2%` to `+14.3%` | `0/10` | `0/2` |
| A100-SXM4 (`79.25 GiB`, Linux, `bf16`, SFT) | `12 + 1` | **5.85%** | `-9.2%` to `+9.7%` | `0/12` | `0/1` |
| **Blackwell RTX PRO 6000 (`95.59 GiB`, Liger/DPO/GRPO/MoE/32B)** | **`38 + 2`** | **5.72%** | **`-10.2%` to `+12.3%`** | **`0/38`** | **`0/2`** |
| **All 5 NVIDIA GPUs combined** | **`76 + 6`** | **6.04%** | **`-10.2%` to `+14.3%`** | **`0/76`** | **`0/6`** |

Key empirical discoveries in `0.6.0`:
- **Fused-3D MoE QLoRA trap (`transformers >= 5.0`)**: `bitsandbytes` skips fused
  3D `nn.Parameter` MoE expert tensors and `prepare_model_for_kbit_training()` upcasts
  them to FP32 — making `OLMoE-1B-7B` QLoRA take **`29.96 GiB`** vs **`15.21 GiB`**
  for BF16 LoRA (`1.97x`), and causing `Qwen3-30B-A3B` QLoRA to **OOM at load on
  96 GiB** while BF16 LoRA runs cleanly at **`59.96 GiB`**. `canifinetune` models
  this directly and recommends BF16 LoRA as degradation step #1.
- **Liger Kernel fused linear CE**: across 9 matched Stock vs Liger pairs (1.5B–32B),
  Liger saves **5.0–10.44 GiB** (`12.9–13.6 B/token/vocab` allocated, up to `4.04x`
  on 1.5B QLoRA 4K).
- **DPO & GRPO post-training**: `5.77%` MAPE across 13 DPO/GRPO workloads (`7B QLoRA
  GRPO G=8` fits in **`12.70 GiB`**, `14B QLoRA GRPO G=4` in **`20.03 GiB`**).

[0.6.0 Blackwell validation](https://daoyuanli2816.github.io/can-i-finetune-this/blackwell-v0.6.0-validation/) ·
[0.5.0 multi-GPU measurements](https://daoyuanli2816.github.io/can-i-finetune-this/multigpu-validation-0.5.0/) ·
[0.4.0 prospective validation](https://daoyuanli2816.github.io/can-i-finetune-this/validation-0.4.0/) ·
[Historical baselines](https://daoyuanli2816.github.io/can-i-finetune-this/rtx4080_baselines/)

## Install and compatibility

| Layer | Install | Scope |
| --- | --- | --- |
| Core | `pip install canifinetune` | Python 3.10–3.14; estimate, recommend, recipes, reports and local demo |
| Training | Qualified Torch wheel, then `pip install "canifinetune[train]"` with constraints | Python 3.10–3.13; real training and benchmarks |
| Reporting extras | `pip install "canifinetune[report]"` | Optional pandas/tabulate |

Training supports `torch 2.6–2.15`, `transformers 4.57.6–5.26`, `peft 0.18.1–0.22`,
`accelerate 1.12–1.16`, and `bitsandbytes 0.49.2–0.51`. Native Windows RTX 4080
CUDA/CPU, Linux CPU, and Linux CUDA on **T4 / L4 / A100-80GB** (PyTorch 2.14+cu130)
are empirically measured; Flash Attention and Liger remain experimental/unqualified.

[Compatibility and migration](https://daoyuanli2816.github.io/can-i-finetune-this/compatibility/) ·
[Troubleshooting](https://daoyuanli2816.github.io/can-i-finetune-this/troubleshooting/)

## Contribute and develop

Improve a documented model family, reproduce a bounded measurement, or make the
first-use workflow clearer. Measurements are **manual and opt-in**, redacted by
default and unreviewed until checked; uploads do not automatically enter fits.

```console
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy src
pytest -q -m "not training" --cov=canifinetune --cov-fail-under=70
python scripts/check_generated.py
```

[Contributing](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/CONTRIBUTING.md) ·
[Changelog](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/CHANGELOG.md) ·
[Release process](https://daoyuanli2816.github.io/can-i-finetune-this/releasing/) ·
[License](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/v0.5.0/LICENSE)

MIT. Maintainer: Daoyuan Li.
