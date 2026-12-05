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

## New files
- `src/nanoquant/utils/resume.py`
- `tests/test_moe_support.py` (Mixtral / Qwen3-MoE / DeepSeek-V3 selection, router-vs-gate,
  MoE importance incl. non-finite guard, resume fingerprint, expert detection)
- `MOE_SUPPORT.md`, `CHANGES.md`

## Validation
Enumeration verified on Mixtral, Qwen3-MoE, DeepSeek-V3. On OLMoE-1B-7B: 196 Linear/block
selected (router excluded), finite per-block tuning loss and PPL, crash/recover resume cycle.
Quality at scale (full compress) is pending a full run.
