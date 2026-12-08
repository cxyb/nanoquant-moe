<!-- FORK NOTICE -->
> ### Fork notice
> This repository is a **community derivative** of [SamsungLabs/NanoQuant](https://github.com/SamsungLabs/NanoQuant) (Apache-2.0) — **not** an official Samsung release and **not** affiliated with or endorsed by Samsung Electronics. It adds **Mixture-of-Experts support**, factorizer robustness, and **resumable compression**, and makes the CUDA kernels build on **consumer Blackwell (sm_120)** GPUs. These additions were implemented by **Claude (Opus 4.8) via Claude Code**.
>
> The NanoQuant algorithm, paper, and all original source are the work of the Samsung authors credited below; their per-file copyright headers and the Apache-2.0 `LICENSE`/`NOTICE` are retained in full. Modifications are listed in **[CHANGES.md](CHANGES.md)**; MoE usage is documented in **[MOE_SUPPORT.md](MOE_SUPPORT.md)**, Qwen4 in **[QWEN4_SUPPORT.md](QWEN4_SUPPORT.md)**.

---

<h1>NanoQuant: Efficient Sub-1-Bit Quantization<br>of Large Language Models</h1>
<h4>Authors: <a href="mailto:c42.hyochan@samsung.com">Hyochan Chong</a><sup>*</sup>, <a href="mailto:dongkyu.k@samsung.com">Dongkyu Kim</a><sup>*,&dagger;</sup>, <a href="mailto:c046385.kim@samsung.com">Changdong Kim</a>, <a href="mailto:manner.choi@samsung.com">Minseop Choi</a></h4>
<p><sup>*</sup>Equal Contribution, <sup>&dagger;</sup>Corresponding Author</p>

---

[![arXiv](https://img.shields.io/badge/arXiv-2602.06694-b31b1b.svg)](https://arxiv.org/abs/2602.06694)
[![Hugging Face – paper](https://img.shields.io/badge/Hugging%20Face-Paper-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/papers/2602.06694)
[![ICML](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/virtual/2026/poster/61392)


**NanoQuant** is a **post-training quantization** algorithm that enables **sub-1-bit** LLM weight quantization.

<div align="center">
<img src="media/ppl_bpw.png" width="600">
</div>

---

## Abstract

> **NanoQuant** is a state-of-the-art post-training quantization method that can compress LLMs to **sub-1-bit levels**. It introduces a novel non-factored/factored decomposition of weight matrices which, combined with learnable mixture-of-rank binary bases, achieves extreme compression while preserving model accuracy. By iteratively optimizing bases via ADMM and compensating per-layer quantization error, NanoQuant enables up to **over 3x faster decoding** and **10x smaller memory footprints**, pushing the frontier of practical ultra-low-bit LLM deployment.

---

## Key Features

### Method & Efficiency
* **Sub-1-bit Compression:** Pushes quantization below 1 bit per weight via mixture-of-rank binary bases.
* **Post-Training Quantization (PTQ):** No retraining required; calibration-only compression.
* **State-of-the-art Decoding Speed:** Up to **3x faster** inference via optimized binary GEMV/GEMM kernels.
* **Extreme Memory Reduction:** Up to **10x smaller** model footprints compared to FP16.

### Supported Models
The codebase currently supports the following architectures:
* **OPT**
* **Llama** (Llama-1, Llama-2, Llama-3)
* **Qwen** (Qwen-2.5, Qwen-3; Qwen-4 dense and MoE, verified on tiny models only — see [QWEN4_SUPPORT.md](QWEN4_SUPPORT.md))
* **Gemma** (Gemma-2, Gemma-3)
* **Rnj-1**

### Custom GPU Kernels
* **GEMM (prefill):** CUDA
* **GEMV (decode):** CUDA

---

## 📦 Installation

```bash
# create conda environment (Python >= 3.11; transformers >= 5.27 is installed as a dependency)
conda create -n nanoquant python=3.12 -y
conda activate nanoquant

# Install dependencies
pip install .

# Compile CUDA kernels
cd src/nanoquant/kernel
bash compile_kernel.sh
```

Checkpoints of MoE models compressed with transformers 4.x do not load on this version
(expert layer names changed); dense checkpoints do.

---

## 🎯 Usage

### Basic Quantization

Compress a model using the main NanoQuant script. Below is an example for Llama-2-7b:

```bash
python -m nanoquant.main \
    --model_id meta-llama/Llama-2-7b-hf/ \
    --qmodel_path "Llama-2-7b-hf-1bit.pt" \
    --num_calib_samples 128 \
    --nonfact_epochs 8 \
    --fact_epochs 8 \
    --admm_outer_iters 400 \
    --ppl_task "wikitext2"
```

A run goes through four stages: calibration statistics, block-by-block reconstruction
(each block prints its output error against full precision), a final knowledge-distillation
pass over the scales, then evaluation. It ends by printing the achieved size in bits per
original weight for the factorized layers, the decoder blocks, and the whole model.

If the run is interrupted, re-run the same command: it resumes from the last finished block
(see [MOE_SUPPORT.md](MOE_SUPPORT.md#resume-per-block-checkpointing)). If `--qmodel_path`
already exists, it is loaded and only evaluation runs.

### Mixture-of-Experts models

Same command; experts are found and compressed automatically, routers stay full precision:

```bash
python -m nanoquant.main \
    --model_id allenai/OLMoE-1B-7B-0924 \
    --qmodel_path olmoe-1b-7b-NQ.pt \
    --group_experts True \
    --ppl_task "wikitext2" --zeroshot_task ""
```

`--group_experts True` compresses the experts of a block together instead of one by one. It is
several times faster and cost some fidelity on small test models, so it is off by default;
details and measurements are in [MOE_SUPPORT.md](MOE_SUPPORT.md).

### Qwen4

```bash
python -m nanoquant.main \
    --model_id Qwen/Qwen4-35B-A3B \
    --qmodel_path qwen4-35b-a3b-NQ.pt \
    --group_experts True \
    --ppl_task "wikitext2" --zeroshot_task ""
```

Only the text decoder is compressed. Qwen4 support has been verified on tiny random-weight
models only; read [QWEN4_SUPPORT.md](QWEN4_SUPPORT.md) for what a real run needs.

### Options worth knowing

| Flag | Default | Effect |
|---|---|---|
| `--bits` | `1.0` | Target bits per weight for each factorized matrix. |
| `--num_calib_samples`, `--seqlen` | `128`, `2048` | Calibration set size. |
| `--calib_dataset` | `wikitext2` | `wikitext2`, `c4`, or a path to a saved dataset. |
| `--block_ppl_every N` | `0` (off) | Full-model wikitext2 perplexity every N compressed blocks. It runs the whole test set through the whole model, so it is slow. |
| `--group_experts True` | off | MoE: compress the experts of a block together, per role. |
| `--admm_batch_size N` | `32` | Same-shaped matrices factorized per ADMM batch (applies within an expert group). Lower it if ADMM runs out of GPU memory. |
| `--nonfact_batch_size`, `--fact_batch_size` | `4`, `1` | Calibration samples per tuning step. They go through the block in one forward, so GPU memory grows with them. |
| `--tune_model False` | on | Skip the final KD pass. |
| `--model_kd_epochs`, `--model_kd_batch_size` | `8`, `1` | Epochs and samples per optimizer step for the final KD pass. |
| `--ppl_task`, `--zeroshot_task` | `""`, six tasks | Evaluation after compression; pass `""` to skip either. |

Environment variables:

| Variable | Effect |
|---|---|
| `NQ_DEVICE` | Compute device. Default: `cuda` if available, else `cpu`. |
| `NQ_MAX_GPU_MEMORY` | Cap on GPU 0 for `--device_map auto`, e.g. `80GiB`. |
| `NQ_ALLOW_PICKLE=1` | Allow loading a checkpoint that needs full pickle. Only for files you trust. |
| `NQ_PLE_PIN_GIB` | Qwen4: size above which the n-gram table is kept on CPU (default 2). |

### Tests

CPU-only, tiny random models, no downloads, about a minute:

```bash
pip install pytest
NQ_DEVICE=cpu python -m pytest tests
```

### Very Large Models (>70B)

For models that may not fit in CPU memory, use `--device_map auto` to enable GPU+CPU offloading:

```bash
python -m nanoquant.main \
    --model_id meta-llama/Llama-3-70B-Instruct \
    --device_map auto \
    --num_calib_samples 128 \
    --nonfact_epochs 8 \
    --fact_epochs 8 \
    --admm_outer_iters 400 \
    --ppl_task "wikitext2"
```

### Kernel Benchmarking

Run custom CUDA kernels for GEMV and GEMM decode-stage benchmarking. Save a 1-bit model (e.g., `Llama-3.2-1B-NQ-1bit.pt`) in the repo root, then:

```bash
# Run benchmark
cd src/nanoquant/kernel
bash bench_decode.sh
```

---

## Results

### Pareto Accuracy

We compare results across pretrained models in the Qwen3 family (0.6B, 1.7B, 4B, 8B, 14B):

<div align="center">
<img src="media/qwen3_pareto.png" width="600">
</div>

## GPU Kernel Performance

NanoQuant implements matmul-free GEMV kernels that do not require NVIDIA Tensor Cores. All tests are conducted with 128 input tokens.

### NanoQuant vs <a href="https://github.com/dropbox/gemlite">GemLite</a>

NanoQuant GEMV kernels outperform state-of-the-art binary Triton kernels from GemLite.

<div align="center">
<img src="media/h100_qwen3_gemlite_gemv.png" width="600">
</div>

### NanoQuant vs. Vector Quantization

NanoQuant GEMV kernels also outperform vector quantization kernels in both speed and memory efficiency.

<div align="center">
<img src="media/h100_gemv_nq_vs_vq.png" width="600">
</div>

---

## Citation

If you find NanoQuant useful or relevant to your research, please kindly cite our paper:

```bibtex
@article{chong2026nanoquant,
  title={NanoQuant: Efficient Sub-1-Bit Quantization of Large Language Models},
  author={Chong, Hyochan and Kim, Dongkyu and Kim, Changdong and Choi, Minseop},
  journal={arXiv preprint arXiv:2602.06694},
  year={2026}
}
```

## License

This project is licensed under the [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) license.
