# Benchmarks

Measured on this fork. Raw per-run CSVs are in [`benchmarks/`](benchmarks/).

**Hardware:** NVIDIA RTX 5090 (consumer Blackwell, **sm_120**), 32 GB.
**Setup:** single sequence, 128-token prompt, `torch.compile` on, `bfloat16`.
Decode throughput is `decode_tps_per_seq` at **128 new tokens** (mean of the run's iters);
peak VRAM is `gpu_mem_peak_reserved`. NanoQuant rows are the ~1-bit checkpoint.
Produced with `python -m nanoquant.kernel.test_decode`.

## Decode throughput + VRAM

| Model | Config | Decode tok/s | Peak VRAM | vs bf16 |
|-------|--------|-------------:|----------:|:--------|
| **Qwen3-8B** | bf16 | 90.2 | 16.1 GB | — |
| **Qwen3-8B** | 1-bit · gemv (autotuned) | **219.1** | **3.5 GB** | **2.4× faster, 4.5× less VRAM** |
| **Qwen3-8B** | 1-bit · gemlite | 195.2 | 4.1 GB | 2.2× / 3.9× |
| **Qwen3-8B** | 1-bit · gemm (Marlin) | 132.2 | 3.6 GB | 1.5× / 4.5× |
| Qwen3-0.6B | bf16 | 486.6 | 1.35 GB | — |
| Qwen3-0.6B | 1-bit · gemv (autotuned) | 577.7 | 0.58 GB | 1.2× / 2.3× |
| Qwen3-0.6B | 1-bit · gemlite | 388.3 | 1.17 GB | 0.8× / 1.2× |
| Qwen3-0.6B | 1-bit · gemm (Marlin) | 261.8 | 0.59 GB | 0.5× / 2.3× |

## Findings

- **The sub-1-bit win scales with model size.** At 0.6B the speedup is small (decode is
  overhead-bound), but at 8B it is decisive — **2.4× faster decode and 4.5× less VRAM** —
  because decode is memory-bandwidth-bound and the 1-bit weights are ~16× smaller.
- **`torch.compile` is essential for the quant kernels.** Qwen3-0.6B gemlite: **24.4 tok/s
  eager vs 388.3 compiled** (~16×). Without compile the sub-1-bit path is ~5× *slower* than
  bf16; with it, it wins. (CUDA-graph capture hides the per-op launch overhead.)
- **gemv autotuning matters on Blackwell.** The 0.6B gemv launch config swept **103 → 577
  tok/s**; the stock hard-coded config was far from optimal. Best here:
  `NQ_TH1/2=256, NQ_RPW1/2=4, NQ_ACC1/2=2, NQ_PIPE1/2=2` (see the sm_120 kernel notes).
- **Kernel roles.** gemv (SIMT) is the decode (GEMV, memory-bound) path; gemm (Marlin
  tensor-core) targets prefill (GEMM, compute-bound). gemlite (Triton) is a portable
  middle ground.

## MoE (OLMoE-1B-7B)

Added by this fork. bf16 **wikitext-2 PPL = 7.49** (baseline, same eval path as the
compressor). MoE compression is wired and validated end-to-end — 196 Linear/block selected
(router excluded), finite per-block tuning loss and PPL, crash/recover resume — see
[MOE_SUPPORT.md](MOE_SUPPORT.md). **Full-quality compressed-model PPL is pending a complete
run** and will be added here.

## Reproduce

```bash
python -m nanoquant.kernel.test_decode \
  --model_name Qwen/Qwen3-8B-Base --qmodel_ckpt <path-to-NQ.pt> \
  --use_quant_kernels True --quant_kernel_type gemv \
  --max_new_tokens 128 --prompt_tokens 128 --dtype bfloat16 --profile_gpu_memory
```
