# Mixture-of-Experts support + robustness + resume

This adds Mixture-of-Experts (MoE) compression to NanoQuant's block-reconstruction
pipeline, makes the factorizer robust on real MoE weight distributions, and makes a
long compress resumable. It is additive: dense models behave exactly as before.

## Model support

| Class | Examples | Status |
|-------|----------|--------|
| Dense | Llama, Mistral, Qwen3, Gemma, OPT | supported (unchanged) |
| Pure MoE | Mixtral, Qwen3-MoE, OLMoE, DeepSeek-V3 (routed + shared experts, dense-then-MoE) | **supported** |
| Hybrid MoE + linear attention | Qwen4 (`qwen4`, `qwen4_exp`, `qwen4_moe`) | **supported, verified on tiny models only** — see [QWEN4_SUPPORT.md](QWEN4_SUPPORT.md); needs transformers >= 5.27 |
| Hybrid MoE + linear attention | Qwen3.5 (`qwen3_5`) | **not supported** |

On transformers 5.x, MoE experts are stacked tensors; they are rebuilt as per-expert
Linears at load time (see QWEN4_SUPPORT.md). A model that skipped that step is refused
rather than silently compressed without its experts.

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

## Speed: expert groups and batched ADMM

The experts of a block run in parallel, so they do not have to be compressed one at a time:

* **Expert groups** (`--group_experts True`, **off by default**). All experts of a block
  that play the same role (`experts.*.gate_up_proj`, `experts.*.down_proj`) form one unit:
  one non-factorized tuning pass, one ADMM pass, one factorized tuning pass for the whole
  group, instead of one of each per expert. Attention and shared-expert layers are still
  handled one by one. This changes the algorithm: experts in a group no longer compensate
  for each other's quantization error one after another.
* **Batched ADMM** (`--admm_batch_size`, default 32). Within a group, same-shaped matrices
  are factorized as one stack. The result per matrix is identical to factorizing it alone.

Measured on a tiny random-weight Qwen3-MoE (2 blocks, 16 experts, CPU, 4 seeds): grouping
made block reconstruction 4.6x faster (4.8 s vs 22.0 s) and raised held-out KL to the
full-precision model by 22% on average (0.0088 vs 0.0072), worse on all 4 seeds. On a tiny
Qwen4-MoE (4 blocks, 16 experts) it was 4.1x faster (16.8 s vs 69.3 s) with held-out KL 6%
higher on average (0.00032 vs 0.00030; worse on 2 seeds, better on 1, equal on 1). That is
why it is opt-in. It has not been measured on a real model; the trade may look different
there, and for Qwen4 (512 experts per block) it is probably the only practical setting.

## Resume (per-block checkpointing)

A long compress now checkpoints after every decoder block, so a reboot / OOM / kill
does not lose the run. Two sidecar files next to `--qmodel_path`:

* `<out>.partial/block_NNNN.pt` — the packed state of compressed block N, written once
* `<out>.resume_meta.pt` — `{next_block, config fingerprint, loop carry tensors}`

Re-running the same command resumes from `next_block` (block-recon) or jumps straight
to the KD phase if block-recon already finished. The checkpoint is **config-stamped**:
if you change `bits`/calibration/etc., the stale checkpoint is ignored and the run
starts fresh. On successful completion the resume files are deleted.

**Disk note:** block files hold only compressed blocks (small); blocks not reached yet
reload from the base model. The meta file holds the two activation caches
(`num_calib_samples x seqlen x hidden` each, e.g. ~2 GB each for a 4096-wide model at the
defaults) and is rewritten every block. Checkpoints written by earlier versions
(`<out>.partial.pt`) are not picked up.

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
(`nanoquant/utils/utils.py`). For a hybrid (linear-attention) arch, see how Qwen4 is
handled in `nanoquant/utils/hybrid.py`: role-based exclusion of control paths, wide block
I/O, and per-sample block kwargs.

## Known limitations

* **Cold experts** are stabilized (no crash) but their factorization quality for very
  rarely-routed experts is bounded by calibration coverage — report surfaced at
  calibration time; routing-aware calibration is future work.
* **Fast serving** of a compressed MoE is not wired up: it loads and runs in PyTorch,
  but the custom gemv/gemm kernels + fused expert routing are not integrated.
* **Qwen3.5** is not supported; Qwen4 is, with the caveats in QWEN4_SUPPORT.md.

## Tests

`python -m tests.test_moe_support` — layer selection across Mixtral / Qwen3-MoE /
DeepSeek-V3, router-vs-gate_proj, MoE importance, resume fingerprint, expert detection.
