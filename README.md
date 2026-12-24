<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.5.0/docs/banner.svg" alt="canifinetune — Can I fine-tune this LLM on my GPU? Estimate a memory budget, measure local training, and generate a runnable recipe." width="880">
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
RTX 4080) to an L4 (22 GiB) or A100 (80 GiB) — and an open-weight model in mind.
How much memory will training need? Which sequence length, batch size and LoRA
rank should you start with? What should you change when the budget is tight?

`canifinetune` turns those questions into a memory breakdown, configuration
suggestions and a runnable recipe. Then it helps you measure an actual local run
and compare the observation with the plan. Core estimation needs **no PyTorch
and no model-weight download**.

## Your first result

Start in a virtual environment; you do not need to clone this repository.

```console
python -m pip install canifinetune
canifinetune estimate --model Qwen/Qwen2.5-1.5B-Instruct --method qlora --gpu-vram-gb 16 --seq-len 2048 --offline
canifinetune demo
```

The 0.5.0 estimate is **8.024 GiB**, `YES` against a 16 GiB budget, with heuristic
confidence `medium`. It includes the stock logits/loss allocation, workload-scaled
allocator headroom and a separate 5% safety allowance. A planning result is not a
guarantee that training will fit.

`demo` serves a local interactive entry at [127.0.0.1:8765](http://127.0.0.1:8765).
Choose a model, training settings and total/currently-free memory; inspect the
breakdown and copy matching CLI commands. It uses the same Python estimator.

<p align="center">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.5.0/docs/demo-desktop.jpg" alt="Local preflight demo: model/configuration form, 8.024 GiB memory breakdown and matching commands" width="880">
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
  <source media="(max-width: 760px)" srcset="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.5.0/docs/assets/architecture-mobile.svg">
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.5.0/docs/assets/architecture.svg" alt="Model metadata, GPU memory and one shared configuration feed the estimator and recommender; installed recipes and benchmarks load weights, record execution and produce reviewable evidence." width="1000">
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
  <img src="https://raw.githubusercontent.com/DaoyuanLi2816/can-i-finetune-this/v0.5.0/docs/assets/multigpu-mape-0.5.0.svg" alt="0.5.0 multi-GPU calibration chart: cross-GPU MAPE drops from 31.20% to 6.37% across RTX 4080, Tesla T4, NVIDIA L4, and A100-80GB with zero false feasible or false infeasible verdicts" width="920">
</p>

Empirical benchmarks now cover **four NVIDIA GPUs across 14.6 GiB to 79.3 GiB**
(native Windows RTX 4080 plus Linux Colab **Tesla T4** `fp16`, **NVIDIA L4** `bf16`,
and **A100-SXM4-80GB** `bf16`), spanning **0.5B to 14B** models (`Qwen2.5`,
`Qwen3-8B`, `TinyLlama-1.1B`, `SmolLM2-1.7B`), **LoRA / QLoRA / full fine-tuning**,
and **4 verified CUDA OOM boundaries**:

| GPU (VRAM, OS, dtype) | Cases (`ok + oom`) | 0.4.0 MAPE | 0.5.0 MAPE | 0.5.0 error range | False feasible | False infeasible |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4080 (`15.99 GiB`, Win, `bf16`) | `4 + 0` | 46.23% | **5.76%** | `-6.1%` to `+11.4%` | `0/4` | — |
| Tesla T4 (`14.56 GiB`, Linux, `fp16`) | `11 + 1` | 18.70% | **6.17%** | `-9.2%` to `+12.7%` | `0/10` | `0/1` |
| NVIDIA L4 (`22.03 GiB`, Linux, `bf16`) | `11 + 2` | 19.83% | **7.37%** | `-9.2%` to `+14.3%` | `0/10` | `0/2` |
| A100-SXM4 (`79.25 GiB`, Linux, `bf16`) | `12 + 1` | 48.06% | **5.85%** | `-9.2%` to `+9.7%` | `0/12` | `0/1` |
| **All 4 GPUs combined** | **`38 + 4`** | **31.20%** | **6.37%** | **`-9.2%` to `+14.3%`** | **`0/36`** | **`0/4`** |

Measuring identical workloads across 14.6 GiB, 22.0 GiB, and 79.3 GiB showed that
PyTorch's caching-allocator gap does not grow linearly with total GPU VRAM (which
had pushed 0.4.0 error to `+253.3%` on A100-80GB). Replacing the flat 8%-of-VRAM
charge with workload-scaled overhead (`0.25 GiB + min(0.10 * working_set, 2.0 GiB)`)
brings retrospective error across all four GPUs down to **6.37% MAPE** (median
`+3.62%`). Because this overhead update was informed by the multi-GPU observations,
these numbers are retrospective fit evidence rather than a blind prospective proof.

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
