"""
Orthrus Benchmark: Autoregressive vs Diffusion Mode Comparison

Tests:
1. Token throughput (tokens/sec)
2. End-to-end latency
3. Output quality comparison
4. Memory usage
5. Long context stability
"""

import os
import sys
import json
import time
import gc
import psutil
import torch
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

# Add model path to sys.path for trust_remote_code
# Use project-relative paths for direct execution (Docker mounts to /app)
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
sys.path.insert(0, str(MODEL_DIR))

import transformers
from transformers import AutoTokenizer, TextStreamer

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Test prompts of varying lengths and difficulty
TEST_PROMPTS = {
    "short": {
        "prompt": "Explain the concept of attention mechanism in transformer models.",
        "max_tokens": 256,
    },
    "medium": {
        "prompt": "Write a Python program that implements a binary search tree with insert, delete, and search operations. Include detailed comments and type hints.",
        "max_tokens": 512,
    },
    "long": {
        "prompt": """You are given the following requirements for a distributed system:

1. The system needs to handle 100K requests per second
2. Data must be replicated across 3 data centers
3. Consistency model: eventual consistency with conflict resolution
4. Each request must be processed within 50ms p99 latency
5. The system should support horizontal scaling

Design the architecture for this system. Include:
- Component diagram description
- Data flow for a typical request
- Conflict resolution strategy
- How you would handle data center failures
- Monitoring and alerting approach""",
        "max_tokens": 1024,
    },
}


def get_gpu_memory() -> float:
    """Get current GPU memory usage in MB."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated() / (1024 * 1024)


def get_process_memory() -> float:
    """Get current process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


def warmup_gpu():
    """Warm up GPU by running a small computation."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        _ = torch.ones(100, 100, device="cuda") @ torch.ones(100, 100, device="cuda")
        torch.cuda.synchronize()


def benchmark_single_pass(
    model, tokenizer, prompt: str, max_tokens: int, use_diffusion: bool, run_name: str
) -> Dict:
    """Run a single benchmark pass and return metrics."""
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": prompt},
    ]

    input_ids = tokenizer.apply_chat_template(
        messages, return_tensors="pt", add_generation_prompt=True, enable_thinking=False
    )
    if hasattr(input_ids, 'input_ids'):
        input_ids = input_ids.input_ids
    input_ids = input_ids.to(model.device)

    prompt_tokens = input_ids.shape[1]

    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()
    warmup_gpu()

    mem_before = get_gpu_memory()
    start_time = time.time()

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_tokens,
            use_diffusion_mode=use_diffusion,
            return_dict_in_generate=True,
            output_scores=False,
        )

    end_time = time.time()
    mem_after = get_gpu_memory()

    # Extract generated tokens
    if hasattr(output_ids, "sequences"):
        generated_ids = output_ids.sequences[0][prompt_tokens:]
    else:
        generated_ids = output_ids[0][prompt_tokens:]

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    num_generated_tokens = len(generated_ids)
    elapsed_time = end_time - start_time

    return {
        "run_name": run_name,
        "mode": "diffusion" if use_diffusion else "autoregressive",
        "prompt_tokens": prompt_tokens,
        "generated_tokens": num_generated_tokens,
        "generated_text": generated_text[:200],  # First 200 chars for preview
        "elapsed_time_sec": round(elapsed_time, 3),
        "throughput_tps": round(num_generated_tokens / max(elapsed_time, 0.001), 2),
        "gpu_mem_before_mb": round(mem_before, 1),
        "gpu_mem_after_mb": round(mem_after, 1),
        "gpu_mem_peak_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
        "process_mem_mb": round(get_process_memory(), 1),
    }


def run_benchmarks(model, tokenizer) -> List[Dict]:
    """Run all benchmarks."""
    results = []

    print("=" * 60)
    print("Starting Orthrus Benchmark")
    print("=" * 60)
    print(f"Model: chiennv/Orthrus-Qwen3-1.7B")
    print(f"Device: {model.device}")
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    print(f"PyTorch: {torch.__version__}")
    print(f"Transformers: {transformers.__version__}")
    print()

    for name, config in TEST_PROMPTS.items():
        prompt = config["prompt"]
        max_tokens = config["max_tokens"]

        for mode_name, use_diffusion in [("Autoregressive", False), ("Diffusion", True)]:
            run_name = f"{name}_{mode_name.lower()}"
            print(f"[{datetime.now().strftime('%H:%M:%S')}] Running: {run_name} ...")

            result = benchmark_single_pass(
                model, tokenizer, prompt, max_tokens, use_diffusion, run_name
            )

            speedup = ""
            if use_diffusion:
                # Find matching AR result
                ar_results = [r for r in results if r["run_name"] == f"{name}_autoregressive"]
                if ar_results:
                    ar_tps = ar_results[0]["throughput_tps"]
                    if result["throughput_tps"] > 0:
                        speedup = f" (speedup: {result['throughput_tps'] / ar_tps:.2f}x)"

            print(
                f"  -> {result['generated_tokens']} tokens in {result['elapsed_time_sec']}s "
                f"= {result['throughput_tps']} tok/s{speedup}"
            )
            results.append(result)

            # Clear memory between runs
            torch.cuda.empty_cache()
            gc.collect()
            time.sleep(2)

    return results


def compute_summary(results: List[Dict]) -> Dict:
    """Compute summary statistics."""
    summary = {"comparison": [], "overall": {}}

    for name in TEST_PROMPTS.keys():
        ar = next((r for r in results if r["run_name"] == f"{name}_autoregressive"), None)
        diff = next((r for r in results if r["run_name"] == f"{name}_diffusion"), None)

        if ar and diff:
            speedup = round(diff["throughput_tps"] / max(ar["throughput_tps"], 0.01), 2)
            time_saved = round((ar["elapsed_time_sec"] - diff["elapsed_time_sec"]) / max(ar["elapsed_time_sec"], 0.01) * 100, 1)
            mem_diff = round(diff["gpu_mem_peak_mb"] - ar["gpu_mem_peak_mb"], 1)

            summary["comparison"].append({
                "prompt_type": name,
                "ar_throughput": ar["throughput_tps"],
                "ar_latency_sec": ar["elapsed_time_sec"],
                "ar_peak_mem_mb": ar["gpu_mem_peak_mb"],
                "diff_throughput": diff["throughput_tps"],
                "diff_latency_sec": diff["elapsed_time_sec"],
                "diff_peak_mem_mb": diff["gpu_mem_peak_mb"],
                "speedup": speedup,
                "time_saved_pct": time_saved,
                "mem_overhead_mb": mem_diff,
            })

    # Overall speedup
    if summary["comparison"]:
        avg_speedup = sum(c["speedup"] for c in summary["comparison"]) / len(summary["comparison"])
        summary["overall"] = {
            "avg_speedup": round(avg_speedup, 2),
            "num_tests": len(summary["comparison"]),
            "timestamp": datetime.now().isoformat(),
        }

    return summary


def main():
    print("Loading model...")
    model_path = str(MODEL_DIR)

    # Check if model files exist
    config_path = MODEL_DIR / "config.json"
    if not config_path.exists():
        print("ERROR: Model config.json not found in /app/models/")
        print("Please download model files to the models/ directory.")
        sys.exit(1)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Set Qwen3 chat template if not present
    if not tokenizer.chat_template:
        tokenizer.chat_template = "{% for message in messages %}{% if message['role'] == 'system' %}{{'<|im_start|>system\n' + message['content'] + '<|im_end|>\n'}}{% elif message['role'] == 'user' %}{{'<|im_start|>user\n' + message['content'] + '<|im_end|>\n'}}{% elif message['role'] == 'assistant' %}{{'<|im_start|>assistant\n' + message['content'] + '<|im_end|>\n'}}{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",  # Use sdpa instead of flash_attention_2 (simpler setup)
        trust_remote_code=True,
    ).eval()

    print(f"Model loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

    results = run_benchmarks(model, tokenizer)
    summary = compute_summary(results)

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = RESULTS_DIR / f"benchmark_results_{timestamp}.json"
    summary_path = RESULTS_DIR / f"benchmark_summary_{timestamp}.json"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nDetailed results saved to: {results_path}")

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Summary saved to: {summary_path}")

    # Print summary table
    print("\n" + "=" * 80)
    print("BENCHMARK SUMMARY")
    print("=" * 80)
    print(f"{'Prompt':<12} {'Mode':<15} {'Tokens':>6} {'Time(s)':>8} {'Tok/s':>8} {'PeakMem(MB)':>12}")
    print("-" * 80)

    for r in results:
        print(
            f"{r['run_name'].split('_')[0]:<12} {r['mode']:<15} {r['generated_tokens']:>6} "
            f"{r['elapsed_time_sec']:>8.2f} {r['throughput_tps']:>8.1f} {r['gpu_mem_peak_mb']:>12.1f}"
        )

    print("-" * 80)
    if summary["comparison"]:
        print(f"{'Average Speedup':>47} {summary['overall']['avg_speedup']:>8.2f}x")

    print("=" * 80)
    print("Benchmark complete!")

    return results, summary


if __name__ == "__main__":
    main()
