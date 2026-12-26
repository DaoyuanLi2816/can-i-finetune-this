---
hide:
  - toc
---

<div class="cft-hero">
  <div>
    <p class="cft-eyebrow">CANIFINETUNE / SINGLE GPU PREFLIGHT</p>
    <h1>Can I fine-tune this LLM on my GPU?</h1>
    <p class="cft-lead">Make a memory plan before loading weights. Then generate a recipe and check it with a real local run.</p>
    <div class="cft-actions"><a class="md-button md-button--primary" href="quickstart/">Get your first result</a><a class="md-button" href="how-it-works/">How it works</a></div>
  </div>
</div>

<div class="cft-grid" markdown="1">

<div class="cft-card" markdown="1">
### Plan

Estimate weights, gradients, optimizer state, activations and loss memory.
Core needs no torch and downloads no model weights.

[Choose a configuration →](workflows.md)
</div>

<div class="cft-card" markdown="1">
### Execute

Generate a versioned Transformers/PEFT recipe, perform real updates, save a
model or adapter, and reload it for generation.

[Run the quickstart →](quickstart.md)
</div>

<div class="cft-card" markdown="1">
### Measure

Compare the planning budget with a scoped process peak. Keep outcomes,
effective settings and the source of evidence visible.

[Read the measurements →](evidence.md)
</div>

</div>

## One install, a useful first answer

```console
python -m pip install canifinetune
canifinetune estimate --model Qwen/Qwen2.5-1.5B-Instruct --method qlora --gpu-vram-gb 16 --seq-len 2048 --offline
canifinetune demo
```

**8.024 GiB · YES against 16 GiB · heuristic confidence medium.** The estimate
is a planning budget, not a promise that a long training run cannot OOM.
Create a virtual environment first; [platform-specific instructions](quickstart.md)
cover native Windows and Linux/WSL.

## Explore the same estimator in your browser

![Local interactive preflight: configuration, memory breakdown and matching commands](demo-desktop.jpg)

`canifinetune demo` serves a **local** page at `http://127.0.0.1:8765`.
It does not train, query arbitrary URLs, upload data or require an account.
This documentation site contains guides and recorded examples; the live estimator
runs on your machine.

## From plan to evidence

<picture>
  <source media="(max-width: 760px)" srcset="assets/architecture-mobile.svg">
  <img src="assets/architecture.svg" alt="Shared configuration connects metadata planning to installed training and scoped measurement records">
</picture>

[Architecture](how-it-works.md) explains the shared contract.
[Training semantics](training.md) describe system/multi-turn processing, labels,
truncation and save/reload behavior.

## What the evidence supports

![0.6.0 Blackwell 96GB calibration chart: Liger fused-CE savings, fused-3D MoE QLoRA trap, and 5.72% MAPE across 38 Blackwell cases plus 2 OOM boundaries](assets/v0.6.0-blackwell-calibration.svg)

Empirical measurements now span **five NVIDIA GPUs (14.6 GiB to 95.6 GiB, 82 cases)**:
Windows RTX 4080 plus Linux Colab **Tesla T4** (`fp16`), **NVIDIA L4** (`bf16`),
**A100-SXM4-80GB** (`bf16`), and **RTX PRO 6000 Blackwell** (`95.6 GiB`, `sm_120`, `bf16`),
covering 0.5B–32B dense models, 64–128 expert MoE models (`OLMoE-1B-7B`,
`Qwen3-30B-A3B`), Liger Kernel fused linear CE, DPO & GRPO post-training, and
6 verified CUDA OOM boundaries. Combined retrospective error across all 76
successful measurements is **6.04% MAPE** (`5.72%` across the 38 Blackwell cases)
with **0/76** false-feasible and **0/6** false-infeasible predictions.

[0.6.0 Blackwell validation](blackwell-v0.6.0-validation.md) ·
[0.5.0 multi-GPU measurements](multigpu-validation-0.5.0.md) ·
[0.4.0 prospective report](validation-0.4.0.md) ·
[Historical development evidence](rtx4080_baselines.md) ·
[Compatibility](compatibility.md)

## Help make the next run easier

Contribute a documented model-family check, a reproducible bounded measurement,
or a first-use improvement. Export is opt-in, redacted and manual; community
records remain unreviewed until checked.

[Contribution guide](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/CONTRIBUTING.md) ·
[GitHub](https://github.com/DaoyuanLi2816/can-i-finetune-this) ·
[PyPI](https://pypi.org/project/canifinetune/)
