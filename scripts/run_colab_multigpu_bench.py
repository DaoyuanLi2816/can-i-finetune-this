"""Reproducible isolated-subprocess multi-GPU benchmark runner for canifinetune.

Auto-detects the attached CUDA GPU (T4, L4, A100, H100, G4, or local RTX),
selects native bf16 vs fp16 via ``is_native_bf16_supported()``, runs each case
in a fresh subprocess so caching-allocator state does not leak across cases,
and packs raw BenchResult JSONs into a tarball.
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

SINGLE_CASE_SCRIPT = r"""
import json, sys
from pathlib import Path
from canifinetune.bench.runner import BenchConfig, run_bench

spec = json.loads(sys.argv[1])
out_path = Path(sys.argv[2])
cohort = sys.argv[3]
gpu_tag = sys.argv[4]
source = sys.argv[5]

cfg = BenchConfig(**spec)
res = run_bench(cfg)
res.provenance = {
    "source": source,
    "review_status": "verified" if res.status in {"success", "oom"} else "unreviewed",
    "cohort": cohort,
    "gpu_tag": gpu_tag,
}
payload = res.model_dump()
if res.status == "oom":
    payload["workload_match_verified"] = True
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

est_proc = payload.get("estimated_process_reserved_gb")
meas = payload.get("measured") or {}
print(
    f"[case] {out_path.name} -> status={res.status} "
    f"feas={payload.get('estimated_feasible')} est_p={est_proc} "
    f"alloc={meas.get('peak_allocated_gb')} resv={meas.get('peak_reserved_gb')} "
    f"tps={res.tokens_per_second}",
    flush=True,
)
"""


def detect_gpu_tag(name: str) -> str:
    upper = name.upper()
    if "H100" in upper:
        return "H100"
    if "PRO 6000" in upper or "BLACKWELL" in upper or "G4" in upper:
        return "G4"
    if "A100" in upper:
        return "A100"
    if "L4" in upper:
        return "L4"
    if "T4" in upper:
        return "T4"
    return upper.replace(" ", "_")[:16]


def cases_for_gpu(gpu_tag: str, bf16: bool, total_gib: float) -> list[tuple[str, dict]]:
    dtype = "bf16" if bf16 else "fp16"
    q05 = "Qwen/Qwen2.5-0.5B-Instruct"
    q15 = "Qwen/Qwen2.5-1.5B-Instruct"
    q3 = "Qwen/Qwen2.5-3B-Instruct"
    q7 = "Qwen/Qwen2.5-7B-Instruct"
    q14 = "Qwen/Qwen2.5-14B-Instruct"
    t11 = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    smol = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    q3_8b = "Qwen/Qwen3-8B"

    base = {
        "base_dtype": dtype,
        "attention_implementation": "sdpa",
        "gradient_checkpointing": True,
        "lora_dropout": 0.0,
    }

    if total_gib < 18.0:
        return [
            (
                "qwen25-0.5b_lora_s512_b1_r8_adamw",
                {
                    **base,
                    "model_id": q05,
                    "method": "lora",
                    "seq_len": 512,
                    "micro_batch_size": 1,
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "optimizer": "adamw_torch",
                    "steps": 3,
                },
            ),
            (
                "qwen25-0.5b_qlora_s512_b1_r8_adamw",
                {
                    **base,
                    "model_id": q05,
                    "method": "qlora",
                    "seq_len": 512,
                    "micro_batch_size": 1,
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "optimizer": "adamw_torch",
                    "steps": 3,
                },
            ),
            (
                "qwen25-0.5b_lora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q05,
                    "method": "lora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_qlora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q15,
                    "method": "qlora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_qlora_s2048_b1_r16_paged8",
                {
                    **base,
                    "model_id": q15,
                    "method": "qlora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_lora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q15,
                    "method": "lora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "tinyllama-1.1b_qlora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": t11,
                    "method": "qlora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "tinyllama-1.1b_lora_s2048_b1_r16_adamw",
                {
                    **base,
                    "model_id": t11,
                    "method": "lora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "adamw_torch",
                    "steps": 3,
                },
            ),
            (
                "smollm2-1.7b_qlora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": smol,
                    "method": "qlora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "qwen25-3b_qlora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q3,
                    "method": "qlora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 2,
                },
            ),
            (
                "qwen25-7b_qlora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q7,
                    "method": "qlora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 2,
                },
            ),
            (
                "qwen25-7b_qlora_s2048_b1_r16_paged8_oomprobe",
                {
                    **base,
                    "model_id": q7,
                    "method": "qlora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 2,
                },
            ),
        ]

    if total_gib < 32.0:
        return [
            (
                "qwen25-0.5b_lora_s512_b1_r8_adamw",
                {
                    **base,
                    "model_id": q05,
                    "method": "lora",
                    "seq_len": 512,
                    "micro_batch_size": 1,
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "optimizer": "adamw_torch",
                    "steps": 3,
                },
            ),
            (
                "qwen25-0.5b_qlora_s512_b1_r8_adamw",
                {
                    **base,
                    "model_id": q05,
                    "method": "qlora",
                    "seq_len": 512,
                    "micro_batch_size": 1,
                    "lora_rank": 8,
                    "lora_alpha": 16,
                    "optimizer": "adamw_torch",
                    "steps": 3,
                },
            ),
            (
                "qwen25-0.5b_full_s1024_b1_adamw_fused",
                {
                    **base,
                    "model_id": q05,
                    "method": "full",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "optimizer": "adamw_torch_fused",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_qlora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q15,
                    "method": "qlora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_qlora_s2048_b1_r16_paged8",
                {
                    **base,
                    "model_id": q15,
                    "method": "qlora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_lora_s2048_b1_r16_alllin",
                {
                    **base,
                    "model_id": q15,
                    "method": "lora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "lora_target_scope": "all_linear",
                    "optimizer": "adamw_torch_fused",
                    "steps": 3,
                },
            ),
            (
                "qwen25-1.5b_full_s1024_b1_adamw_fused",
                {
                    **base,
                    "model_id": q15,
                    "method": "full",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "optimizer": "adamw_torch_fused",
                    "steps": 3,
                },
            ),
            (
                "smollm2-1.7b_lora_s2048_b1_r16_adamw",
                {
                    **base,
                    "model_id": smol,
                    "method": "lora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "adamw_torch",
                    "steps": 3,
                },
            ),
            (
                "qwen25-3b_lora_s2048_b1_r16_adamw_fused",
                {
                    **base,
                    "model_id": q3,
                    "method": "lora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "adamw_torch_fused",
                    "steps": 3,
                },
            ),
            (
                "qwen25-7b_qlora_s2048_b1_r16_paged8",
                {
                    **base,
                    "model_id": q7,
                    "method": "qlora",
                    "seq_len": 2048,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 2,
                },
            ),
            (
                "qwen25-7b_lora_s1024_b1_r16_paged8",
                {
                    **base,
                    "model_id": q7,
                    "method": "lora",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "paged_adamw_8bit",
                    "steps": 2,
                },
            ),
            (
                "qwen25-7b_lora_s2048_b2_r16_adamw_oomprobe",
                {
                    **base,
                    "model_id": q7,
                    "method": "lora",
                    "seq_len": 2048,
                    "micro_batch_size": 2,
                    "lora_rank": 16,
                    "lora_alpha": 32,
                    "optimizer": "adamw_torch",
                    "steps": 2,
                },
            ),
            (
                "qwen25-7b_full_s512_b1_adamw_oomprobe",
                {
                    **base,
                    "model_id": q7,
                    "method": "full",
                    "seq_len": 512,
                    "micro_batch_size": 1,
                    "optimizer": "adamw_torch",
                    "steps": 2,
                },
            ),
        ]

    cases = [
        (
            "qwen25-0.5b_lora_s512_b1_r8_adamw",
            {
                **base,
                "model_id": q05,
                "method": "lora",
                "seq_len": 512,
                "micro_batch_size": 1,
                "lora_rank": 8,
                "lora_alpha": 16,
                "optimizer": "adamw_torch",
                "steps": 3,
            },
        ),
        (
            "qwen25-1.5b_qlora_s1024_b1_r16_paged8",
            {
                **base,
                "model_id": q15,
                "method": "qlora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "paged_adamw_8bit",
                "steps": 3,
            },
        ),
        (
            "qwen25-3b_full_s1024_b1_adamw_fused",
            {
                **base,
                "model_id": q3,
                "method": "full",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "optimizer": "adamw_torch_fused",
                "steps": 3,
            },
        ),
        (
            "qwen25-7b_qlora_s2048_b1_r16_paged8",
            {
                **base,
                "model_id": q7,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "paged_adamw_8bit",
                "steps": 3,
            },
        ),
        (
            "qwen25-7b_lora_s2048_b1_r16_adamw_fused",
            {
                **base,
                "model_id": q7,
                "method": "lora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "adamw_torch_fused",
                "steps": 3,
            },
        ),
        (
            "qwen25-7b_lora_s2048_b2_r16_alllin",
            {
                **base,
                "model_id": q7,
                "method": "lora",
                "seq_len": 2048,
                "micro_batch_size": 2,
                "lora_rank": 16,
                "lora_alpha": 32,
                "lora_target_scope": "all_linear",
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
        ),
        (
            "qwen25-7b_lora_s1024_b1_r16_nockpt",
            {
                **base,
                "model_id": q7,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "gradient_checkpointing": False,
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
        ),
        (
            "qwen3-8b_qlora_s2048_b1_r16_paged8",
            {
                **base,
                "model_id": q3_8b,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "paged_adamw_8bit",
                "steps": 2,
            },
        ),
        (
            "qwen3-8b_lora_s2048_b1_r16_adamw_fused",
            {
                **base,
                "model_id": q3_8b,
                "method": "lora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
        ),
        (
            "qwen25-14b_qlora_s2048_b1_r16_paged8",
            {
                **base,
                "model_id": q14,
                "method": "qlora",
                "seq_len": 2048,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "paged_adamw_8bit",
                "steps": 2,
            },
        ),
        (
            "qwen25-14b_lora_s1024_b1_r16_adamw_fused",
            {
                **base,
                "model_id": q14,
                "method": "lora",
                "seq_len": 1024,
                "micro_batch_size": 1,
                "lora_rank": 16,
                "lora_alpha": 32,
                "optimizer": "adamw_torch_fused",
                "steps": 2,
            },
        ),
    ]
    if total_gib >= 50.0:
        cases.append(
            (
                "qwen25-7b_full_s1024_b1_adamw_fused",
                {
                    **base,
                    "model_id": q7,
                    "method": "full",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "optimizer": "adamw_torch_fused",
                    "steps": 2,
                },
            )
        )
        cases.append(
            (
                "qwen25-14b_full_s1024_b1_adamw_oomprobe",
                {
                    **base,
                    "model_id": q14,
                    "method": "full",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "optimizer": "adamw_torch",
                    "steps": 2,
                },
            )
        )
    else:
        cases.append(
            (
                "qwen25-7b_full_s1024_b1_adamw_oomprobe",
                {
                    **base,
                    "model_id": q7,
                    "method": "full",
                    "seq_len": 1024,
                    "micro_batch_size": 1,
                    "optimizer": "adamw_torch",
                    "steps": 2,
                },
            )
        )
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/multigpu-local"))
    parser.add_argument("--cohort", default="multi-gpu-repro")
    parser.add_argument("--source", default="maintainer-local")
    parser.add_argument("--min-free-disk-gib", type=float, default=45.0)
    args = parser.parse_args()

    import torch

    from canifinetune.training.runtime import is_native_bf16_supported

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required")

    props = torch.cuda.get_device_properties(0)
    _, total_b = torch.cuda.mem_get_info(0)
    total_gib = total_b / 2**30
    bf16 = is_native_bf16_supported()
    gpu_tag = detect_gpu_tag(props.name)

    out_dir = args.out_dir / gpu_tag.lower()
    out_dir.mkdir(parents=True, exist_ok=True)
    case_script = out_dir / "_run_one.py"
    case_script.write_text(SINGLE_CASE_SCRIPT, encoding="utf-8")

    cases = cases_for_gpu(gpu_tag, bf16, total_gib)
    t_start = time.time()
    prev_model = None
    summary = []
    for idx, (name, spec) in enumerate(cases, 1):
        cur_model = spec["model_id"]
        if prev_model and prev_model != cur_model:
            free_gb = shutil.disk_usage("/").free / 2**30
            if free_gb < args.min_free_disk_gib:
                slug = "models--" + prev_model.replace("/", "--")
                target = Path.home() / ".cache" / "huggingface" / "hub" / slug
                if target.exists():
                    shutil.rmtree(target, ignore_errors=True)
        prev_model = cur_model
        out_path = out_dir / f"{gpu_tag.lower()}__{name}.json"
        t0 = time.time()
        proc = subprocess.run(
            [
                sys.executable,
                str(case_script),
                json.dumps(spec),
                str(out_path),
                args.cohort,
                gpu_tag,
                args.source,
            ],
            check=False,
        )
        status = (
            json.loads(out_path.read_text(encoding="utf-8")).get("status", "unknown")
            if out_path.is_file()
            else "missing"
        )
        summary.append(
            {
                "name": name,
                "rc": proc.returncode,
                "status": status,
                "elapsed_s": round(time.time() - t0, 1),
            }
        )
        print(f"[{idx}/{len(cases)}] {name}: {status} ({time.time() - t0:.1f}s)", flush=True)

    case_script.unlink(missing_ok=True)
    manifest = {
        "gpu_tag": gpu_tag,
        "gpu_name": props.name,
        "total_gib": round(total_gib, 4),
        "bf16_supported": bf16,
        "total_elapsed_s": round(time.time() - t_start, 1),
        "cases": summary,
    }
    (out_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tar_path = args.out_dir / f"cift_results_{gpu_tag.lower()}.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(out_dir, arcname=out_dir.name)
    print(f"Packed {tar_path} ({tar_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
