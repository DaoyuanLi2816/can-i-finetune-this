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

![0.5.0 multi-GPU calibration chart: cross-GPU MAPE drops from 31.20% to 6.37% across RTX 4080, Tesla T4, NVIDIA L4, and A100-80GB](assets/multigpu-mape-0.5.0.svg)

Multi-GPU measurements span **four NVIDIA GPUs (14.6 GiB to 79.3 GiB)**:
Windows RTX 4080 plus Linux Colab **Tesla T4** (`fp16`), **NVIDIA L4** (`bf16`),
and **A100-SXM4-80GB** (`bf16`), covering 0.5B–14B models, LoRA/QLoRA/full
fine-tuning, and 4 verified CUDA OOM boundaries. With workload-scaled allocator
overhead (`0.5.0`), retrospective error across all 38 successful runs drops from
**31.20% MAPE** (`0.4.0`, up to `+253.3%` on A100-80GB) to **6.37% MAPE**
(`-9.2%` to `+14.3%`), with **0/36** false-feasible and **0/4** false-infeasible
predictions.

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
