# Qwen4 support

Compression support for the Qwen4 family: `qwen4` (dense), `qwen4_exp`, and `qwen4_moe`
(the public `Qwen/Qwen4-35B-A3B`). It is additive; other architectures run the same code
paths as before.

**Status: verified on tiny random-weight models on CPU only.** The full pipeline
(calibrate, block reconstruction, KD, save, reload) runs end to end on a 4-block Qwen4-MoE
and the tests below pass. No real Qwen4 checkpoint has been compressed, so there are no
quality or speed numbers yet. See [What a real run needs](#what-a-real-run-needs).

## Requirements

`transformers >= 5.27` (the first release with Qwen4), which is what `pyproject.toml` now
requires, and therefore Python >= 3.11. The published benchmarks in BENCHMARKS.md were run
on transformers 4.51.3; the GPU kernels, `lm_eval` and the benchmarks have not been re-run
on 5.27.

## Usage

Unchanged. Point at the checkpoint; the text decoder is loaded out of the multimodal repo:

```bash
python -m nanoquant.main \
  --model_id Qwen/Qwen4-35B-A3B \
  --qmodel_path qwen4-35b-a3b-NQ.pt \
  --bits 1.0 --num_calib_samples 128 --seqlen 2048 \
  --ppl_task wikitext2 --zeroshot_task ""
```

Startup prints, for example:
`[NanoQuant] arch=qwen4_moe_text | MoE (256 experts), hybrid DeltaNet/sparse-attention, 4 residual streams | decoder blocks=40 | factorizing 522 Linear/block | ...`

## What is different about Qwen4, and how it is handled

All of it lives in [src/nanoquant/utils/hybrid.py](src/nanoquant/utils/hybrid.py).

| Qwen4 feature | Problem for the pipeline | Handling |
|---|---|---|
| Multimodal checkpoint (`model_type: qwen4_moe`) | `AutoModelForCausalLM` has no mapping for it | Load the text-only class (`Qwen4MoeForCausalLM`) from the same repo. Vision tower and MTP head are dropped. |
| Hyper-connections (`hc_count` residual streams) | Block I/O is `hc_count * hidden_size` wide, not `hidden_size` | Input cache sized from the captured activations; per-channel importance tiled across streams. |
| Per-Layer Embedding (PLE) blocks take `ple_input_ids` | Block kwargs were cached once and reused for every calibration sample | Per-sample kwargs are captured for every sample and resolved on each block call. |
| Experts stored as stacked 3-D tensors | Calibration hooks and the factorizer only see `nn.Linear` | Rebuilt as per-expert Linears (`mlp.experts.{i}.gate_up_proj` / `.down_proj`) at load time. |
| Gated DeltaNet (linear attention) | Recurrent state | None needed: blocks run on whole sequences with `cache=None`. |
| ~20B-parameter PLE n-gram table | Would follow its block onto the GPU, and be duplicated with the block's full-precision reference copy | Pinned to CPU; shared with the reference copy. |
| Blocks return a bare tensor | `block(...)[0]` assumed a tuple | Output normalised in one helper. |

The earlier note in MOE_SUPPORT.md that hybrids need "state-threaded block I/O" turned out
not to apply: with full-sequence calibration there is no state to carry between calls.

### What gets factorized

Per block: the token mixer (`linear_attn.{in_proj_qkv,in_proj_z,out_proj}` or
`self_attn.{q,k,v,o}_proj`), every routed expert, and the shared expert. For the dense
variant, `mlp.{gate,up,down}_proj` instead of the experts.

Kept in full precision (`KEEP_FP_NAMES`), with the reason:

| Module | Why |
|---|---|
| `linear_attn.in_proj_a`, `in_proj_b` | Per-head decay and write gates, `hidden -> 32`. Tiny, and they set the memory dynamics. |
| `self_attn.indexer.index_qk_proj` | Drives a discrete top-k token selection. It is inactive when the sequence fits the indexer budget (2048), so calibration at `seqlen 2048` cannot see the damage. |
| `*_hyper_connection.*` | Low-rank sigmoid gates that mix the residual streams. |
| `ple.key_proj`, `ple.value_proj` | One block only. |
| `mlp.gate` (router), `mlp.shared_expert_gate` | Routing, as for other MoE models. |

For Qwen4-35B-A3B these come to 0.40B of the decoder's 34.0B parameters, leaving 33.6B
factorized (counted on a model built from the public config, PLE table excluded).

## Transformers 5.x and other MoE models

Transformers 5.x stores experts as stacked tensors for **every** MoE architecture
(Mixtral, Qwen3-MoE, OLMoE, DeepSeek-V3). On 5.x the previous MoE support would have
selected no experts at all. The same expert rebuild is therefore applied to all of them,
and `get_layers_to_factorize` now raises if it is handed a model whose experts are still
stacked, instead of quietly compressing only the attention layers.

A consequence: expert names changed (`gate_proj`/`up_proj` on 4.x, fused `gate_up_proj`
on 5.x), so a compressed MoE checkpoint made on transformers 4.x will not load here.
Dense checkpoints are unaffected.

## What a real run needs

Not yet exercised. Known constraints:

* **Memory.** One copy of the decoder is held in CPU RAM (~70 GB in bf16) plus the PLE table
  (tens of GB). Calibration moves the whole decoder to the GPU, which a 32 GB card cannot
  hold; this is the same limit any ~35B model hits here.
* **Activation cache is 4x wider.** At 128 samples x 2048 tokens x 8192 channels, each of
  the cached tensors is ~4.3 GB, and two of them sit on the GPU during tuning.
* **Time.** 518-519 Linears per block x 40 blocks, each with its own tuning passes. With
  `--group_experts True` a block is 8-9 tuning units instead (token-mixer layers, two
  expert groups, the shared expert); see MOE_SUPPORT.md for the measured quality cost.
* **Checkpoint size.** The final saved model includes the uncompressed PLE table, which
  dominates the file (the compressed decoder is a few GB). Per-block resume files leave it
  out. Excluding it from the final file and reloading it from the base model is the
  obvious next step.
* **Text only.** Image/video input and the MTP head are not carried into the compressed model.
* **Serving.** As for other MoE models, the custom gemv/gemm kernels are not wired up.
* **`device_map auto`.** Accelerate's offload hooks are not carried over to the rebuilt experts.

`NQ_PLE_PIN_GIB` (default 2) sets the table size above which it is pinned to CPU.
`NQ_DEVICE` overrides the compute device (default: cuda if available, else cpu), which is
what lets the tests run without a GPU.

## Tests

```bash
NQ_DEVICE=cpu python -m pytest tests/test_qwen4_support.py
```

Covers: stacked vs per-expert equivalence (Qwen4, Mixtral, Qwen3-MoE, OLMoE), layer
selection for dense and MoE, loading the text decoder from a multimodal checkpoint,
replaying cached block inputs through the blocks to reproduce the model's logits
(streams + per-sample PLE ids), table pinning and sharing, and a full compress, KD,
save and reload round trip.
