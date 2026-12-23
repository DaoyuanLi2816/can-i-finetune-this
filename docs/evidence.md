# Read and contribute measurement evidence

## Know which question a record answers

| Evidence | Use | Boundary |
| --- | --- | --- |
| Historical development measurements | Explain fitted coefficients and regression behavior | Not independent validation |
| Frozen prospective cohort | Compare predictions on new matched observations | One GPU/model, four short cases |
| Installed-package qualification | Prove update/save/reload and effective configuration | Not language quality or estimator accuracy |
| Community export | Supply a reviewable observation from another machine | Unreviewed by default; excluded from fits |

The [0.5.0 multi-GPU report](multigpu-validation-0.5.0.md) adds 38 isolated-process
Linux CUDA runs across Tesla T4 (`fp16`), NVIDIA L4 (`bf16`), and A100-SXM4-80GB
(`bf16`), covering 0.5B–14B models, LoRA/QLoRA/full fine-tuning, and 4 verified
OOM boundaries. Combined with the four frozen RTX 4080 observations, retrospective
error drops from 31.20% MAPE (`0.4.0`) to 6.37% MAPE (`0.5.0`), with 0/36
false-feasible and 0/4 false-infeasible counts.

The [prospective 0.4.0 report](validation-0.4.0.md) preserves the four original
observations and the old/new paired comparison unchanged.

## Compare matching measurements

All `*_gb` fields mean **GiB**, including historical JSON. Torch allocated and
reserved peaks describe the process allocator. Device total/free memory has a
different scope. A planning process proxy excludes the separate safety allowance;
total planning feasibility includes safety once. Do not mix these quantities.

Bench covers load through declared optimizer updates and initial state allocation.
OOM is an observed boundary with no fabricated exact peak. Missing/error/forward-only
records are not successful zero-memory runs. Reports exclude marginal/unknown,
unmatched workloads, failed/incomplete runs and unreviewed submissions from binary
feasibility rates. Confidence is an evidence grade, not a probability interval.

## Export only what you choose to share

```console
canifinetune evidence-export --input measurements/YOUR_RESULT.json
canifinetune evidence-validate --input evidence.json
```

Export is explicit opt-in and local. Inspect the preview, then share manually
through the [measurement issue form](https://github.com/DaoyuanLi2816/can-i-finetune-this/issues/new?template=measurement.yml)
or a PR. The allowlist removes private paths, samples, detailed exceptions,
model identifiers by default, GPU UUIDs and unknown fields. A separate
`--include-public-model` opt-in permits a public Hub identifier/revision.
Never include private data or credentials. There are no automatic uploads.

Community records are validated as data, not executed as instructions. Format
validation does not mean maintainer review and does not make a measurement an
authoritative accuracy sample. See
[contributing](https://github.com/DaoyuanLi2816/can-i-finetune-this/blob/main/CONTRIBUTING.md).
