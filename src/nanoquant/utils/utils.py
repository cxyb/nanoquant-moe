# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import gc
import inspect
import os
import random
from typing import List

import numpy as np
import torch
import torch.nn as nn

from .hybrid import KEEP_FP_NAMES, has_stacked_experts, is_hybrid


def set_seed(seed, use_deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if use_deterministic:
        if torch.cuda.is_available():
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"


def cleanup_memory(verbose=False) -> None:
    caller_name = ""
    if verbose:
        try:
            caller_name = f" (from {inspect.stack()[1].function})"
        except (ValueError, KeyError):
            pass

    def total_reserved_mem() -> int:
        return sum(torch.cuda.memory_reserved(device=i) for i in range(torch.cuda.device_count()))

    memory_before = total_reserved_mem()

    del_vars = [k for k in list(globals().keys()) if k.startswith("_tmp_")]
    for k in del_vars:
        globals().pop(k, None)
    gc.collect()

    if torch.cuda.is_available():
        # https://discuss.pytorch.org/t/how-to-delete-a-tensor-in-gpu-to-free-up-memory/48879/33
        torch._C._cuda_clearCublasWorkspaces()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()
        memory_after = total_reserved_mem()
        if verbose:
            print(f"GPU memory{caller_name}: {memory_before / (1024 ** 3):.2f} -> {memory_after / (1024 ** 3):.2f} GiB"
                  f" ({(memory_after - memory_before) / (1024 ** 3):.2f} GiB)")


def find_layers(module, layers=None, name=''):
    """
    Recursively finds all instances of specified layers in a module.
    """
    if layers is None:
        layers = [nn.Linear]

    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(find_layers(child, layers=layers, name=name + '.' + name1 if name != '' else name1))
    return res


def default_device() -> str:
    """Device the compression pipeline runs on: env `NQ_DEVICE`, else cuda when available, else cpu."""
    return os.environ.get("NQ_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")


def num_experts_of(config):
    """Expert count across MoE naming conventions, or None for dense models.
    Mixtral: num_local_experts; Qwen/OLMoE: num_experts; DeepSeek: n_routed_experts."""
    return (getattr(config, "num_local_experts", None) or getattr(config, "num_experts", None)
            or getattr(config, "n_routed_experts", None))


def get_layers_to_factorize(model_type: str, model=None) -> list[str]:
    """Returns a list of sublayers to factorize based on the model architecture.

    Mixture-of-Experts models (Mixtral, Qwen-MoE, OLMoE, DeepSeek-MoE, ...) expose
    per-expert Linear modules under dynamic names (``...experts.{i}....``) and do not
    have the dense ``mlp.gate_proj/up_proj/down_proj`` modules the static list below
    assumes. When ``model`` is supplied and its config declares experts, we enumerate
    the real Linear modules across the decoder blocks and factorize everything except:
      * the router/gate  (``out_features == num_experts``), kept full precision, and
      * scalar gates     (``out_features == 1``, e.g. shared_expert_gate).
    This covers attention projections + every expert (routed and shared) FFN matrix.
    """
    if model is not None and has_stacked_experts(model):
        # transformers 5.x stores experts as 3-D tensors, which the Linear-based pipeline cannot
        # see. Refuse rather than silently leave ~all of a MoE model uncompressed.
        raise RuntimeError("MoE experts are still stacked tensors; load the model with "
                           "nanoquant.utils.load_utils.load_model (or call hybrid.prepare_model) first.")

    if model is not None and is_hybrid(model_type):
        # Qwen4 family: role-based selection. Everything in a block is factorized except the
        # control paths in KEEP_FP_NAMES and scalar gates. The MoE router is a bare Parameter
        # (never a Linear), and the routed experts are Linears once `unstack_experts` has run.
        seen, ret = set(), []
        for block in get_decoder_layers(model):
            for name, lin in find_layers(block).items():
                if name.rsplit(".", 1)[-1] in KEEP_FP_NAMES or lin.out_features == 1:
                    continue
                if name not in seen:
                    seen.add(name)
                    ret.append(name)
        # token mixers first, then the feed-forward path (stable within each group)
        ret.sort(key=lambda n: 0 if n.startswith(("linear_attn.", "self_attn.")) else 1)
        return ret

    if model is not None:
        n_exp = num_experts_of(model.config)
        if n_exp:
            # Router/gate modules route tokens to experts: tiny, decisive, kept in full
            # precision. Identify them by the module's own name (last component) OR by
            # shape (a router emits per-expert logits -> out_features == n_exp; a binary
            # gate emits 1). Important: the expert FFN weight 'gate_proj' is NOT a router
            # -- only a bare 'gate' / 'router' is, so match the exact last component.
            router_names = {"gate", "router", "shared_expert_gate", "wg", "e_score_correction_bias"}
            seen, ret = set(), []
            for block in get_decoder_layers(model):
                for name, lin in find_layers(block).items():
                    last = name.rsplit(".", 1)[-1]
                    if last in router_names or lin.out_features in (n_exp, 1):
                        continue  # router / scalar gate -> keep full precision
                    if name not in seen:
                        seen.add(name)
                        ret.append(name)
            if ret:
                return ret

    if model_type in ["llama", "mistral", "mixtral", "mobilellm", "qwen3"] or model_type.startswith("gemma"):
        ret = [
            'self_attn.q_proj',
            'self_attn.v_proj',
            'self_attn.o_proj',
            'self_attn.k_proj',
            'mlp.gate_proj',
            'mlp.up_proj',
            'mlp.down_proj',
        ]
    elif model_type == "opt":
        ret = [
            'self_attn.q_proj',
            'self_attn.v_proj',
            'self_attn.out_proj',
            'self_attn.k_proj',
            'fc1',
            'fc2',
        ]
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    return ret


def get_decoder_layers(model):
    """
    Returns the list of decoder layers based on the model architecture.
    """
    model_type = model.config.model_type
    if model_type in ["llama", "mistral", "mixtral", "mobilellm", "qwen3"] or model_type.startswith("gemma"):
        return model.model.layers
    elif model_type == "opt":
        return model.model.decoder.layers
    elif model_type == "gpt2":
        return model.transformer.h
    # Generic fallback for llama-style decoder stacks (covers most MoE arches:
    # qwen2_moe, qwen3_moe, olmoe, deepseek_v2/v3, ...) that nest layers at model.model.layers.
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError(f"Could not find decoder layers for model architecture '{model_type}'.")


def get_decoder_layer_cls_name(model: nn.Module) -> List[str]:
    """Helper to get the class name of the decoder blocks (to prevent accelerate from splitting blocks)."""
    try:
        layers = get_decoder_layers(model)
        if layers:
            return [layers[0].__class__.__name__]
    except AttributeError:
        pass
    return []


def calculate_ranks(model, layers_to_analyze, quant_config):
    """
    Unified entry point for bit allocation.
    """
    def _get_rank(a, b, bits, num_scales=2):
        """
        Estimates split_dim based on bit target, accounting for scale overhead.

        Standard (2 scales: pre, post):
            Total Bits = Paths * [ Rank * (a + b) + 16 * (a + b) ]
        DBF (3 scales: pre, mid, post):
            Total Bits = Paths * [ Rank * (a + b) + 16 * (a + b + Rank) ]
        """
        if bits is None or a * b == 0:
            return None

        total_budget_bits = a * b * bits
        param_sum = a + b

        if num_scales == 3:
            # Rank = (Budget - 16*(a+b)) / (a+b+16)
            return (total_budget_bits - 16 * param_sum) / (param_sum + 16)
        else:
            # Standard: Rank = (Budget / (a+b)) - 16
            return (total_budget_bits / param_sum) - 16

    def _finalize_rank(rank, min_rank):
        curr_rank = int(rank) if rank is not None else 0
        curr_rank = (curr_rank // 32) * 32
        if curr_rank == 0:
            curr_rank = min_rank
        return max(curr_rank, min_rank)

    def _validate_rank(rank, in_features, out_features):
        """Validate that rank is reasonable for layer dimensions."""
        if rank <= 0:
            return max(min(in_features, out_features) // 32, 32)
        if rank > min(in_features, out_features):
            return min(in_features, out_features)
        return rank

    num_scales = 3 if quant_config['admm_type'] == 'dbf' else 2

    print(f"Rank calculation: Bits = ({quant_config['bits']:.2f}), Scales: {num_scales}")
    ranks = {}
    for i, layer in enumerate(get_decoder_layers(model)):
        subset = find_layers(layer)
        for name in layers_to_analyze:
            if name in subset:
                lx = subset[name]
                rank = _get_rank(lx.in_features, lx.out_features, quant_config['bits'], num_scales)
                final_rank = _finalize_rank(rank, 32)
                final_rank = _validate_rank(final_rank, lx.in_features, lx.out_features)
                ranks[f"{i}.{name}"] = final_rank
    return ranks


def compression_report(model) -> str:
    """Achieved storage cost of a (partly) compressed model, in bits per original weight.

    Counts what the checkpoint stores: 1 bit per binary factor entry, 16 bits for every other
    value (scales, biases, full-precision layers, embeddings). "Original weight" is the
    weight count of the uncompressed model, so the figures are comparable with `--bits`.
    """
    from ..modules.linear import NanoQuantLinear

    def tally(root):
        q_bits = q_orig = fp = 0
        seen = set()
        for mod in root.modules():
            if isinstance(mod, NanoQuantLinear):
                q_orig += mod.in_features * mod.out_features
                for name, p in mod.named_parameters(recurse=False):
                    seen.add(id(p))
                    binary = name in ("U", "V", "U_latent", "V_latent")
                    q_bits += p.numel() * (1 if binary else 16)
        for p in root.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                fp += p.numel()
        return q_bits, q_orig, fp

    lines = ["[NanoQuant] achieved size (bits per original weight):"]
    blocks = get_decoder_layers(model)
    for label, parts in (("decoder blocks", list(blocks)), ("whole model", [model])):
        q_bits = q_orig = fp = 0
        for part in parts:
            b, o, f = tally(part)
            q_bits, q_orig, fp = q_bits + b, q_orig + o, fp + f
        if label == "decoder blocks":
            lines.append(f"    factorized layers : {q_bits / max(q_orig, 1):.3f} bpw over {q_orig / 1e6:.2f}M weights")
        total_bits, total_orig = q_bits + 16 * fp, q_orig + fp
        lines.append(f"    {label:<18}: {total_bits / max(total_orig, 1):.3f} bpw  "
                     f"({fp / 1e6:.2f}M weights kept at 16 bit, {total_bits / 8 / 1024**3:.3f} GiB)")
    return "\n".join(lines)
