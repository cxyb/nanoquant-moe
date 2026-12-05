# Mixture-of-Experts support + robustness + resume

This adds Mixture-of-Experts (MoE) compression to NanoQuant's block-reconstruction
pipeline, makes the factorizer robust on real MoE weight distributions, and makes a
long compress resumable. It is additive: dense models behave exactly as before.

## Model support

| Class | Examples | Status |
|-------|----------|--------|
| Dense | Llama, Mistral, Qwen3, Gemma, OPT | supported (unchanged) |
| Pure MoE | Mixtral, Qwen3-MoE, OLMoE, DeepSeek-V3 (routed + shared experts, dense-then-MoE) | **supported** |
| Hybrid MoE + linear-attention/SSM | Qwen4 (`qwen4exp`), Qwen3.5 (`qwen3_5`) | **not supported** (needs SSM-layer handling + state-threaded block I/O; also not loadable on the pinned transformers) |

Unsupported hybrids are not silently mis-compressed — the SSM internals would need
explicit handling before they could be enabled.

## What a MoE compress does

* Every expert FFN matrix (`...experts.{i}.{gate_proj,up_proj,down_proj}` / Mixtral
  `w1,w2,w3`) and every attention projection is factorized, including **shared experts**.
* The **router/gate** is kept in full precision — identified by module name
  (`gate`, `router`, `shared_expert_gate`, ...) *and* by shape (out-features ==
  num-experts, or == 1 for binary gates). Note the expert weight `gate_proj` is **not**
  a router and is factorized.
* Mixed dense/MoE stacks (e.g. DeepSeek's `first_k_dense_replace`) are handled: the
  factorizable-layer list is the union across all decoder blocks.
* Expert count is detected across conventions: `num_local_experts` / `num_experts` /
  `n_routed_experts` (`nanoquant.utils.utils.num_experts_of`).

Usage is unchanged — just point at a MoE model:

```bash
python -m nanoquant.main \
  --model_id allenai/OLMoE-1B-7B-0924 \
  --qmodel_path olmoe-1b-7b-NQ.pt \
  --bits 1.0 --num_calib_samples 128 --seqlen 2048 \
  --ppl_task wikitext2 --zeroshot_task ""
```

At startup it prints a capability report, e.g.:
`[NanoQuant] arch=olmoe | MoE (64 experts) | decoder blocks=16 | factorizing 196 Linear/block | bits=1.0 | router/gates kept in full precision`

## Resume (per-block checkpointing)

A long compress now checkpoints after every decoder block, so a reboot / OOM / kill
does not lose the run. Two sidecar files next to `--qmodel_path`:

* `<out>.partial.pt` — compressed-so-far state dict (written atomically)
* `<out>.resume_meta.pt` — `{next_block, config fingerprint, loop carry tensors}`

Re-running the same command resumes from `next_block` (block-recon) or jumps straight
to the KD phase if block-recon already finished. The checkpoint is **config-stamped**:
if you change `bits`/calibration/etc., the stale checkpoint is ignored and the run
starts fresh. On successful completion both sidecars are deleted.

**Disk note:** `<out>.partial.pt` currently holds the whole model state each write
(compressed blocks + the not-yet-compressed fp blocks), so it is ~model-sized (e.g.
~12 GB for a 7B model) and is rewritten every block. Point `--qmodel_path` at a volume
with several × the model size free — **not** a small `tmpfs`/`/tmp`. Slimming this to
compressed-blocks-only is listed under limitations.

## Robustness fixes (apply to dense + MoE)

* **Singular ADMM solve** (`core/admm_nq.py`): a cold / rarely-routed expert yields a
  rank-deficient Gram matrix. The solver no longer calls `torch.linalg.solve` on it
  (which raises) — it escalates a diagonal ridge and falls back to an SVD pseudo-inverse,
  and sanitizes non-finite values. Never crashes.
* **Cold-expert importance** (`core/importance.py`): an expert that never fires during
  calibration gets all-zero stats; `register_stats` now falls back to uniform importance
  for zero-mass layers (and reports the count) instead of a degenerate factorization.
* **MoE block importance** (`core/compress_model.py`): the per-block importance used by
  the tuning steps averages o_norm across expert down-projections for MoE blocks instead
  of defaulting to uniform.
* **Tokenizer** (`utils/load_utils.py`): `generation_config.bos_token_id = None`
  (e.g. OLMoE) no longer crashes `load_tokenizer`.

## Extending to a new architecture

Most llama-style MoE arches work with no code change: `get_decoder_layers` falls back
to `model.model.layers`, and `get_layers_to_factorize` enumerates block Linears and
excludes routers. To add an arch whose router isn't caught by the name/shape rule, add
its router's last-name to `router_names` in `get_layers_to_factorize`
(`nanoquant/utils/utils.py`). For a hybrid (SSM/linear-attention) arch you additionally
need: role-based exclusion of SSM internals, and a block-recon loop that threads
recurrent state — not yet implemented.

## Known limitations

* **Cold experts** are stabilized (no crash) but their factorization quality for very
  rarely-routed experts is bounded by calibration coverage — report surfaced at
  calibration time; routing-aware calibration is future work.
* **Fast serving** of a compressed MoE is not wired up: it loads and runs in PyTorch,
  but the custom gemv/gemm kernels + fused expert routing are not integrated.
* **Hybrid (SSM) arches** are out of scope (see table).
* **Resume checkpoint size** — the per-block checkpoint rewrites the whole model state
  (~model-sized) each block. Correct and proven, but disk-hungry; slimming it to the
  compressed + completed-block fp params (reloading the untouched remainder from the base
  model) would cut it to a small fraction. Future work; for now use a roomy volume.

## Tests

`python -m tests.test_moe_support` — layer selection across Mixtral / Qwen3-MoE /
DeepSeek-V3, router-vs-gate_proj, MoE importance, resume fingerprint, expert detection.
