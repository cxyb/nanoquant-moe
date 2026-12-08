# Changes from upstream NanoQuant

This repository is a derivative of [SamsungLabs/NanoQuant](https://github.com/SamsungLabs/NanoQuant),
licensed under the Apache License 2.0. Per Apache-2.0 §4(b), the modifications below are
stated prominently. All original files retain their Samsung copyright headers and the
`LICENSE`/`NOTICE`; the algorithm and paper are the work of the Samsung authors.

All modifications below were **implemented by Claude (Opus 4.8) via Claude Code.**

## Mixture-of-Experts support
Upstream listed `mixtral` in its layer table but matched only the dense `mlp.*` names, so
every expert was silently left uncompressed (~95% of a MoE's weights). Now:
- `utils.get_layers_to_factorize` enumerates expert + attention Linears across decoder
  blocks and excludes routers/gates by name **and** shape (`out_features == num_experts`,
  or `== 1` for binary gates). The expert FFN weight `gate_proj` is correctly *not* treated
  as a router.
- `utils.num_experts_of` detects experts across `num_local_experts` / `num_experts` /
  `n_routed_experts` (Mixtral / Qwen-MoE·OLMoE / DeepSeek).
- `utils.get_decoder_layers` gains a generic `model.model.layers` fallback for MoE stacks.
- Handles routed **and** shared experts, and mixed dense-then-MoE stacks (DeepSeek-V3).

## Factorizer robustness
- `core/admm_nq._admm_solve_step`: the Cholesky fallback no longer calls
  `torch.linalg.solve` on the singular Gram matrix a cold/rarely-routed expert produces
  (which raised). It escalates a diagonal ridge, then falls back to an SVD pseudo-inverse,
  and sanitizes non-finite values. Never crashes.
- `core/importance.register_stats`: falls back to uniform importance for never-routed
  **and non-finite** (near-cold) calibration stats, which would otherwise feed NaN into
  ADMM and the tuning loss. Reports the count.
- `core/compress_model`: MoE-aware per-block importance (averages expert down-proj norms
  instead of defaulting to uniform); guards activation propagation against NaN; prints a
  capability report.
- `utils/load_utils.load_tokenizer`: handles `generation_config.bos_token_id = None`
  (e.g. OLMoE), which previously crashed.

## Resumable compression
- New `utils/resume.py` + wiring in `core/compress_model` and `modules/hub`: a long compress
  checkpoints after every decoder block (config-fingerprinted) and resumes from the last
  completed block after a reboot / OOM / kill. On success the resume artifacts are cleared.

## Consumer Blackwell (sm_120) kernel enablement
- `kernel/cuda/gemm_kernel.cu`: arch-guard the `cp.async` path so the Marlin GEMM builds and
  runs on sm_120 (the datacenter `L2::cache_hint` variant is unsupported there).
- `kernel/cuda/gemv_kernel.cu`: add required includes.
- `kernel/setup.py`: detect the local GPU arch, honor an `NQ_NVCC_CCBIN` host-compiler
  override, and add `-lineinfo`.
- `modules/linear.py`: expose the gemv kernel launch parameters as env-tunable knobs.

## Qwen4 support (implemented by Claude (Fable 5.2) via Claude Code)
Verified on tiny random-weight models on CPU; no real checkpoint compressed yet. Details and
caveats in `QWEN4_SUPPORT.md`.
- New `utils/hybrid.py`: text-decoder loading from the multimodal checkpoint, per-expert
  Linears in place of stacked expert tensors, control paths kept in full precision, CPU-pinned
  and shared PLE n-gram table.
- `utils.get_layers_to_factorize`: role-based selection for `qwen4*`; raises on a model whose
  experts are still stacked tensors (the layout of every MoE arch on transformers 5.x).
- `utils/load_utils`: `load_model` / `load_compressed_model` apply the above;
  `cache_inputs_and_kwargs` sizes the cache from the captured activations and keeps per-sample
  block kwargs (`ple_input_ids`).
- `core/compress_model`, `core/compress_block`: block calls resolve per-sample kwargs and accept
  a bare-tensor block output; block importance is tiled across residual streams.
- Compute device is no longer hardcoded: `utils.default_device()` (env `NQ_DEVICE`, else cuda,
  else cpu).
- `tests/test_moe_support.py`: builds models through `prepare_model` (experts are stacked on
  transformers 5.x).

## Transformers 5.27 (implemented by Claude (Fable 5.2) via Claude Code)
- `pyproject.toml`: `transformers>=5.27.0` (was `==4.51.3`), `requires-python >=3.11`.
- `torch_dtype=` -> `dtype=`; `gradient_checkpointing_*` -> `activation_checkpointing_*`.
- `kernel/test_decode.py`: `StaticCache(config=, max_cache_len=)` (the old positional call would
  have passed the batch size as the cache length), `cache=` instead of `past_key_values=`, and
  `get_max_length()` instead of the removed `max_cache_len` attribute.
- Tests pass on 5.27 on CPU. Not re-run on 5.27: GPU kernels, the decode benchmark, `lm_eval`.

## Pipeline performance and sanity (implemented by Claude (Fable 5.2) via Claude Code)
Tested on tiny random-weight models on CPU only (`tests/test_pipeline.py`); not run on a GPU or a real model.
- **One model copy.** `compress_block_recon(model, None, ...)` takes each block's full-precision
  reference as a copy of the block just before compressing it; the second full model is gone.
  Same result as with a second model (tested equal).
- **KD teacher cache.** `cache_teacher` stores the teacher's last hidden state (seqlen x hidden)
  instead of full-vocabulary logits and rebuilds logits through the unquantized LM head. Falls
  back to logits for models where that does not reproduce them.
- **Batched ADMM** (`core/admm_nq.py`): accepts a stack of same-shaped matrices; identical output
  to the previous implementation per matrix. `--admm_batch_size`.
- **Expert groups** (`--group_experts True`, off by default): one tuning/factorization unit per
  expert role per block. Faster, with a measured quality cost on tiny models (MOE_SUPPORT.md).
- **Real batches in tuning.** `nonfact_batch_size` / `fact_batch_size` samples go through one
  forward (falls back to one at a time if a block cannot batch). Same gradient as before up to
  floating-point summation order, which is enough to change individual results slightly.
- **Tuning no longer crashes** when a batch routes no token to the expert being tuned.
- **Per-block perplexity is opt-in** (`--block_ppl_every`, default 0); the model is moved back to
  CPU afterwards, and the tokenized test set is cached. Every block prints its output error.
- **Resume** writes one small file per compressed block instead of rewriting the whole model.
  Checkpoints from earlier versions are not picked up.
- **Safe loading.** Checkpoints and resume meta load with `weights_only=True`; full pickle needs
  `NQ_ALLOW_PICKLE=1`.
- `--admm_reg` is now passed to the factorizer; `--model_kd_batch_size` is honoured;
  `--model_kd_epochs` added.
- `load_model` no longer leaves `nn.init` functions disabled for the rest of the process;
  `max_memory` for `device_map auto` comes from `NQ_MAX_GPU_MEMORY` instead of a hardcoded 80GiB.
- Fixed `get_calib_loader`'s string check and the `auto_map` module path in `hub.py`.
- `cleanup_memory` is called once per tuning unit instead of ~21 times per Linear.
- Achieved bits-per-weight report at the end of block reconstruction (`utils.compression_report`).
- `.github/workflows/tests.yml`: CPU test job.

## New files
- `tests/test_pipeline.py`, `.github/workflows/tests.yml`
- `src/nanoquant/utils/hybrid.py`, `tests/test_qwen4_support.py`, `QWEN4_SUPPORT.md`
- `src/nanoquant/utils/resume.py`
- `tests/test_moe_support.py` (Mixtral / Qwen3-MoE / DeepSeek-V3 selection, router-vs-gate,
  MoE importance incl. non-finite guard, resume fingerprint, expert detection)
- `MOE_SUPPORT.md`, `CHANGES.md`

## Validation
Enumeration verified on Mixtral, Qwen3-MoE, DeepSeek-V3. On OLMoE-1B-7B: 196 Linear/block
selected (router excluded), finite per-block tuning loss and PPL, crash/recover resume cycle.
Quality at scale (full compress) is pending a full run.
