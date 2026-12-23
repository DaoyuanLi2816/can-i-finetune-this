# Changelog

## 0.5.0

- Add 38 isolated-subprocess Linux CUDA measurements across **Tesla T4** (`14.56 GiB`,
  `fp16`), **NVIDIA L4** (`22.03 GiB`, `bf16`), and **A100-SXM4-80GB** (`79.25 GiB`,
  `bf16`), covering 0.5B–14B models (`Qwen2.5`, `Qwen3-8B`, `TinyLlama-1.1B`,
  `SmolLM2-1.7B`), LoRA/QLoRA/full fine-tuning, and 4 verified CUDA OOM boundaries
  (`benchmarks/multigpu-0.5.0/`).
- Replace the flat `8% * total_vram` CUDA overhead model (`estimator_version 0.4.0`,
  up to `+253.3%` error on A100-80GB) with workload-scaled allocator overhead
  (`0.25 GiB + min(0.10 * working_set, 2.0 GiB)`, `estimator_version 0.5.0`),
  reducing combined 4-GPU retrospective error from **31.20% MAPE** to **6.37% MAPE**
  (`-9.2%` to `+14.3%`, `0/36` false-feasible, `0/4` false-infeasible).
- Fix BF16 hardware detection (`torch.cuda.is_bf16_supported(including_emulation=False)`)
  so Turing GPUs (`sm_75`, e.g. Tesla T4) accurately report non-native BF16.
- Add `Qwen/Qwen2.5-14B-Instruct`, `Qwen/Qwen3-8B`, and `HuggingFaceTB/SmolLM2-1.7B-Instruct`
  to the offline curated model catalog (`KNOWN_MODELS`).
- Recognize `maintainer-colab` alongside `maintainer-local` in `evidence.error_summary`.
- Expand training stack compatibility to `torch <2.16`, `transformers <5.27`,
  `peft <0.23`, `accelerate <1.17`, and `bitsandbytes <0.52`, and add a reproducible
  multi-GPU benchmark script (`scripts/run_colab_multigpu_bench.py`).
- Remove the custom project logo and Chinese README/quickstart; keep the README
  and documentation in English with the banner, demo and architecture visuals.

## 0.4.1

- Restore the README banner, architecture visual and first-use story with a new
  project logo, English/Chinese entry points and the local demo screenshot.
- Publish searchable Material documentation with workflow, architecture,
  compatibility and evidence guides, plus a Chinese quickstart.
- Keep the 0.4.0 estimator model and original experiment records unchanged;
  this patch improves presentation and documentation, with installed-package
  qualification repeated for the new distribution files.

## 0.4.0

- Replace divergent TRL/Trainer paths with one package-backed runtime and strict
  requested/effective configuration; preserve explicit dtype and attention.
- Preserve native system/multi-turn chat, keep all-token loss by default, add
  verified assistant masks, reject silent truncation and check causal labels.
- Execute real updates, stage model/adapter saves, protect output directories and
  verify reload; report dependency/configuration/access/OOM failures explicitly.
- Add a torch-free loopback interactive estimator and opt-in redacted evidence
  export/validation with manual community review.
- Separate GiB/process peaks/safety/free-device budgets, fix native optimizer and
  full-gradient accounting, constrain calibration to compatible development data
  and report fresh same-cohort old/new validation including negative results.
- Qualify minimum/recommended CPU stacks and native Windows RTX 4080 CUDA paths;
  CI checks actual training, installed wheels and rendered Python.
- Publish the same hashed, qualified wheel/sdist through the existing Trusted
  Publisher; verify official PyPI hashes and fresh public installs.

Migration: regenerate recipes, install their versioned package requirements and
remove unknown legacy YAML keys. Training no longer needs TRL/datasets. Default
truncation now errors; opt into right truncation deliberately. Regenerate old
calibration caches. Confidence remains heuristic; Liger remains experimental.

## 0.3.0

- Use Hugging Face safetensors metadata when available for exact parameter counts.
- Account for all experts in mixture-of-experts model weights and active experts in
  activation estimates.
- Keep quantization metadata separate from packed weight memory.
- Calibrate dynamic memory and allocator overhead without rescaling static weights.
- Fail clearly when requested QLoRA or 8-bit optimizer dependencies are unavailable.
- Refuse to overwrite non-empty recipe directories unless `--force` is passed.
- Add optional Liger kernels to generated recipes with `--liger`.
- Add broader tests, static type checks, formatting checks, and release-tag validation.

## 0.2.0

- Add calibrated memory estimates, benchmark reporting, and generated training recipes.
- Improve activation, attention, and logits memory accounting.
- Add RTX 4080 benchmark baselines.
