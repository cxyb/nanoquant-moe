# SPDX-License-Identifier: Apache-2.0
# Added by the NanoQuant MoE extension (implemented by Claude Code); not part of the
# original SamsungLabs/NanoQuant release. See QWEN4_SUPPORT.md and CHANGES.md.
"""Support for the Qwen4 family (`qwen4`, `qwen4_exp`, `qwen4_moe` and their `*_text` types).

Qwen4 differs from the llama-style stacks the pipeline was written for in five ways,
each handled by one helper here:

1. Hyper-connections. A decoder block reads and writes `hc_count` residual streams,
   so block I/O is `hc_count * hidden_size` wide.            -> `stream_importance`
2. Per-sample block kwargs. Per-Layer Embedding (PLE) blocks take the token ids
   (`ple_input_ids`); the pipeline otherwise caches one kwargs dict for all samples.
                                                              -> `sample_kwargs`
3. Stacked experts. The routed experts are two 3-D `nn.Parameter`s, not `nn.Linear`
   modules, so calibration hooks and the factorizer never see them. This is true of
   every MoE architecture in transformers 5.x, so it is applied to all of them.
                                                              -> `unstack_experts`
4. Control paths. Some Linears steer discrete or gating behaviour (decay/write gates,
   the sparse-attention indexer, stream mixers, PLE projections) and stay in full
   precision.                                                 -> `KEEP_FP_NAMES`
5. Huge n-gram table. The PLE embedding (~20B parameters in Qwen4-35B-A3B) must not
   follow its block onto the GPU.                             -> `pin_large_embeddings`

Blocks are run on whole sequences with `cache=None`, so the Gated DeltaNet layers
need no recurrent state to be threaded between calls.
"""
import copy
import os

import torch
import torch.nn as nn
from torch.nn.utils import skip_init

# Kept in full precision, matched on the last component of the module name.
KEEP_FP_NAMES = frozenset({
    # Gated DeltaNet: per-head decay (a) and write (b) gates, hidden -> num_v_heads.
    "in_proj_a", "in_proj_b",
    # Qwen Sparse Attention indexer: scores drive a discrete top-k token selection. It is
    # also a no-op whenever the sequence fits the indexer budget, so calibration at the
    # usual seqlen gives no signal about the damage quantizing it would do.
    "index_qk_proj",
    # Hyper-connection stream mixers (low-rank bottleneck -> sigmoid gates) and injectors.
    "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight",
    # Per-Layer Embedding projections (fed by the n-gram table, present in a few blocks).
    "key_proj", "value_proj",
    # MoE shared-expert scalar gate.
    "shared_expert_gate",
})

# Block kwargs that differ per calibration sample.
PER_SAMPLE_KEYS = ("ple_input_ids",)
PER_SAMPLE = "_per_sample"


def is_hybrid(model_type) -> bool:
    return isinstance(model_type, str) and model_type.startswith("qwen4")


def text_config(config):
    """The decoder (text) config: the config itself, or its `text_config` for a multimodal one."""
    return getattr(config, "text_config", None) or config


def causal_lm_class(config):
    """Text-only causal-LM class for a Qwen4 checkpoint, or None to use AutoModelForCausalLM.

    The public checkpoints are multimodal (`model_type: qwen4_moe` with a `text_config`),
    which AutoModelForCausalLM does not map. The text class loads the decoder straight
    from such a checkpoint and ignores the vision tower.
    """
    if not is_hybrid(getattr(config, "model_type", None)) or getattr(config, "text_config", None) is None:
        return None
    from transformers import MODEL_FOR_CAUSAL_LM_MAPPING
    try:
        return MODEL_FOR_CAUSAL_LM_MAPPING[type(config.text_config)]
    except KeyError:
        raise ValueError(f"No text-only causal LM class registered for '{config.text_config.model_type}'. "
                         "Check the installed transformers version.") from None


def block_out(out):
    """Hidden states from a decoder block call (Qwen4 blocks return a bare tensor)."""
    return out if isinstance(out, torch.Tensor) else out[0]


def _expand_batch(value, n):
    """Expand cached batch-1 tensors (masks, position embeddings; possibly nested) to batch n."""
    if isinstance(value, torch.Tensor):
        return value.expand(n, *value.shape[1:]) if value.ndim and value.shape[0] == 1 else value
    if isinstance(value, (tuple, list)):
        return type(value)(_expand_batch(v, n) for v in value)
    return value


def sample_kwargs(kwargs, idx):
    """Block kwargs for calibration sample `idx` (an int), or for a batch of samples (a 1-D
    index tensor). Per-sample entries are resolved; for a batch, the kwargs cached from one
    sample are expanded to the batch size (some blocks concatenate them with the activations)."""
    per_sample = kwargs.get(PER_SAMPLE)
    if isinstance(idx, int):
        if per_sample is None:
            return kwargs
        out = {k: v for k, v in kwargs.items() if k != PER_SAMPLE}
        out.update({k: v[idx:idx + 1] for k, v in per_sample.items()})
        return out
    out = {k: _expand_batch(v, len(idx)) for k, v in kwargs.items() if k != PER_SAMPLE}
    if per_sample is not None:
        out.update({k: v[idx] for k, v in per_sample.items()})
    return out


def stream_importance(importance, width):
    """Tile a hidden_size importance vector across the residual streams of a block output."""
    n = importance.numel()
    if n == width:
        return importance
    if n and width % n == 0:
        return importance.repeat(width // n)
    return torch.ones(width, device=importance.device, dtype=importance.dtype)


class _Expert(nn.Module):
    def __init__(self, gate_up_proj, down_proj):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj


class UnstackedExperts(nn.ModuleList):
    """Routed experts as per-expert `nn.Linear` modules.

    Same computation as the stacked module it replaces; `{i}.gate_up_proj` holds
    `gate_up_proj[i]` and `{i}.down_proj` holds `down_proj[i]`.
    """
    def __init__(self, stacked):
        gate_up, down = stacked.gate_up_proj, stacked.down_proj
        is_meta = gate_up.device.type == "meta"

        def linear(weight):
            lin = skip_init(nn.Linear, weight.shape[1], weight.shape[0], bias=False, device=weight.device,
                            dtype=weight.dtype)
            if not is_meta:
                # clone so that dropping the stacked module frees the 3-D tensors
                lin.weight.data = weight.data.clone()
            lin.weight.requires_grad = weight.requires_grad
            return lin

        super().__init__(_Expert(linear(gate_up[i]), linear(down[i])) for i in range(gate_up.shape[0]))
        self.num_experts = gate_up.shape[0]
        self.act_fn = stacked.act_fn

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        for expert_idx in torch.unique(top_k_index).tolist():
            if expert_idx >= self.num_experts:
                continue
            token_idx, top_k_pos = torch.where(top_k_index == expert_idx)
            expert = self[expert_idx]
            gate, up = expert.gate_up_proj(hidden_states[token_idx]).chunk(2, dim=-1)
            out = expert.down_proj(self.act_fn(gate) * up)
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


def unstack_experts(model) -> int:
    """Replace stacked-tensor expert modules with `UnstackedExperts`. Returns the number replaced."""
    targets = []
    for name, module in model.named_modules():
        gate_up, down = getattr(module, "gate_up_proj", None), getattr(module, "down_proj", None)
        if (isinstance(gate_up, nn.Parameter) and isinstance(down, nn.Parameter) and gate_up.ndim == 3
                and down.ndim == 3):
            targets.append(name)
    for name in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, UnstackedExperts(getattr(parent, child)))
    return len(targets)


class PinnedEmbedding(nn.Embedding):
    """Embedding that stays on its current device when a parent module is moved or cast.

    Qwen4's n-gram embedding already looks its ids up on the table's own device and
    moves the result, so pinning the table only keeps it out of GPU memory.
    """
    def _apply(self, fn, recurse=True):
        return self


def pin_large_embeddings(model, min_gib=None) -> int:
    """Pin PLE n-gram tables of at least `min_gib` GiB (env `NQ_PLE_PIN_GIB`, default 2)."""
    if min_gib is None:
        min_gib = float(os.environ.get("NQ_PLE_PIN_GIB", "2"))
    count = 0
    for name, module in model.named_modules():
        if name.endswith("ngram_embedding") and type(module) is nn.Embedding:
            weight = module.weight
            if weight.numel() * weight.element_size() / 1024**3 >= min_gib:
                module.__class__ = PinnedEmbedding
                count += 1
    return count


def share_frozen_tables(model, fp_model) -> int:
    """Make `fp_model` reuse `model`'s PLE n-gram tables (never trained or quantized),
    so the two copies the pipeline holds do not each carry one."""
    tables = {n: m for n, m in model.named_modules() if n.endswith("ngram_embedding")}
    count = 0
    for name, module in fp_model.named_modules():
        if name in tables and module.weight.shape == tables[name].weight.shape:
            module.weight = tables[name].weight
            count += 1
    return count


def copy_block(block):
    """Deep copy of a decoder block that shares (rather than duplicates) frozen PLE n-gram tables."""
    memo = {id(m.weight): m.weight for n, m in block.named_modules() if n.endswith("ngram_embedding")}
    return copy.deepcopy(block, memo)


def has_stacked_experts(model) -> bool:
    return any(isinstance(getattr(m, "gate_up_proj", None), nn.Parameter) and m.gate_up_proj.ndim == 3
               for m in model.modules())


def prepare_model(model):
    """Structural changes applied right after a model is built or loaded.

    * Any MoE architecture whose experts are stacked tensors (every MoE model in
      transformers 5.x, Qwen4 included) gets per-expert Linears.
    * Qwen4 only: large PLE n-gram tables are pinned to their device.
    """
    n_unstacked = unstack_experts(model)
    n_pinned = pin_large_embeddings(model) if is_hybrid(getattr(model.config, "model_type", None)) else 0
    if n_unstacked or n_pinned:
        print(f"[NanoQuant] experts rebuilt as per-expert Linears in {n_unstacked} block(s); "
              f"{n_pinned} n-gram table(s) pinned to CPU")
    return model
