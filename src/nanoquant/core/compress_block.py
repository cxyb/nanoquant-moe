# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import math
import time

import torch
import torch.nn as nn
from ..optimi import AdamW
from .admm_dbf import factorize_admm_dbf
from .admm_nq import factorize_admm_nanoquant
from ..modules.linear import NanoQuantLinear
from ..utils.utils import cleanup_memory, default_device, find_layers, set_seed
from ..utils.hybrid import block_out, sample_kwargs


@torch.jit.script
def fused_weighted_mse(pred, tgt, importance):
    return ((pred.float() - tgt.float()).square() * importance).sum()


def get_param_group_config(target_module, binary_lr=1e-5, scale_lr=1e-5, bias_lr=1e-5):
    """
    Get the parameter group config for the optimizer.
    """
    # create param groups
    groups = {'binary': [], 'scale': [], 'bias': []}
    # collect params
    for module in target_module.modules():
        for name, param in module.named_parameters(recurse=False):
            if not param.requires_grad:
                continue
            # get tag
            tag = getattr(param, 'optim_group', None)
            # fallback if no tag (for bias)
            if tag is None:
                if param.ndim == 1 and 'bias' in name:
                    tag = 'bias'
                else:
                    continue
            if tag in groups:
                groups[tag].append(param)
    # collect and return param groups with respective lr
    configs = []
    for key, lr in zip(groups.keys(), [binary_lr, scale_lr, bias_lr]):
        if groups[key]:
            configs.append({'params': groups[key], 'lr': lr})
    return configs


# Set to False the first time a multi-sample block forward fails (an architecture whose
# cached kwargs do not broadcast over the batch); tuning then falls back to one sample at a time.
_BATCHED_FORWARD = {"ok": True}


def _batch_loss(block, block_inputs, block_target_outputs, importance, kwargs, idx):
    """Summed weighted-MSE of `block` over the calibration samples in `idx` (1-D LongTensor)."""
    if len(idx) > 1 and _BATCHED_FORWARD["ok"]:
        try:
            dev_idx = idx.to(block_inputs.device)
            y = block_out(block(block_inputs[dev_idx], **sample_kwargs(kwargs, dev_idx)))
            return fused_weighted_mse(y, block_target_outputs[dev_idx], importance)
        except RuntimeError as e:
            _BATCHED_FORWARD["ok"] = False
            print(f"\t\tBatched block forward failed ({str(e).splitlines()[0][:120]}); tuning one sample at a time.")
            cleanup_memory()
    loss = 0.
    for i in idx.tolist():
        y = block_out(block(block_inputs[i:i + 1], **sample_kwargs(kwargs, i)))
        loss = loss + fused_weighted_mse(y, block_target_outputs[i:i + 1], importance)
    return loss


def _tune_loop(block, block_inputs, block_target_outputs, importance, kwargs, optimizer, scheduler, epochs,
               batch_size, num_samples):
    numel = block_target_outputs.numel()
    for epoch in range(epochs):
        data_idx = torch.randperm(num_samples, device="cpu", dtype=torch.long)
        epoch_loss = torch.zeros(1, device=block_target_outputs.device)
        for start in range(0, num_samples, batch_size):
            # one forward/backward per optimizer step (a real batch, not accumulation)
            loss = _batch_loss(block, block_inputs, block_target_outputs, importance, kwargs,
                               data_idx[start:start + batch_size])
            # A batch can touch no trainable weight (e.g. none of its tokens is routed to
            # the expert being tuned); there is then nothing to backpropagate.
            if loss.requires_grad:
                (loss / batch_size).backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += loss.detach()
        # log loss
        print(f"\t\t(Epoch {epoch+1:02d}/{epochs:02d}) Block Loss: {(epoch_loss / numel).item():.4e}")


@torch.enable_grad()
def tune_nonfact(block, block_inputs, block_target_outputs, importance, kwargs, quant_config):
    # set random seed
    set_seed(quant_config['seed'])
    # get hyperparams
    batch_size = quant_config['nonfact_batch_size']
    epochs = quant_config['nonfact_epochs']
    num_samples = quant_config['num_calib_samples']
    total_steps = math.ceil(num_samples / batch_size) * epochs
    lr = quant_config['nonfact_lr']
    # collect linear weight parameters
    params = []
    for module in block.modules():
        if isinstance(module, nn.Linear):
            module.weight.requires_grad = True
            params.append(module.weight)
    assert len(params) > 0, "No linear layers found in the block"
    # get optimizer and lr_scheduler
    optimizer = AdamW(params, lr=lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-4 * lr)
    _tune_loop(block, block_inputs, block_target_outputs, importance, kwargs, optimizer, scheduler, epochs,
               batch_size, num_samples)

    for p in params:
        p.requires_grad = False
    block.zero_grad(set_to_none=True)
    del params, optimizer


def _convert(lx, factor_results, rank, quant_config):
    """Turn `lx` (nn.Linear) into a NanoQuantLinear from one matrix's factor results.
    Returns (raw, normalized) weight reconstruction error."""
    weight = lx.weight.data
    bias = lx.bias.data.clone() if lx.bias is not None else None
    recon_error_raw = (factor_results["W_final"].float() - weight.float()).square().sum().item()
    original_norm_sq = weight.float().square().sum().item()

    do_tuning = quant_config['tune_fact']
    lx.__class__ = NanoQuantLinear
    lx.__quant_convert__(do_train=do_tuning, rank=rank, factor_results=argparse.Namespace(**factor_results))
    if not do_tuning and lx.bias is not None and bias is not None:
        lx.bias.data.copy_(bias)
    return recon_error_raw, (recon_error_raw / original_norm_sq if original_norm_sq > 0 else float("nan"))


@torch.no_grad()
def factorize_and_replace_many(layer, names, ranks, quant_config):
    """
    Factorizes and replaces several submodules with NanoQuantLinear.

    Same-shaped matrices with the same rank (the experts of a MoE block) go through ADMM as
    one stack of up to `admm_batch_size`; the result per matrix is the same as factorizing
    it alone. Returns the converted modules, in the order of `names`.
    """
    set_seed(quant_config['seed'])
    device = default_device()
    sublayers = find_layers(layer)
    batch_size = max(1, int(quant_config.get('admm_batch_size', 32)))
    if quant_config['admm_type'] != 'nanoquant':
        batch_size = 1

    groups = {}
    for name, rank in zip(names, ranks):
        groups.setdefault((tuple(sublayers[name].weight.shape), rank), []).append(name)

    for (shape, rank), members in groups.items():
        is_transpose = shape[0] < shape[1]
        for start in range(0, len(members), batch_size):
            chunk = members[start:start + batch_size]
            mods = [sublayers[n] for n in chunk]
            admm_time = time.time()
            # every stack starts from the same seed, exactly as one-at-a-time factorization does
            set_seed(quant_config['seed'])
            if quant_config['admm_type'] == 'dbf':
                lx = mods[0]
                results = [
                    factorize_admm_dbf(lx.weight.data.clone().to(device), lx.i_norm.to(device), lx.o_norm.to(device),
                                       mid_rank=rank, iters=quant_config['admm_outer_iters'],
                                       is_transpose=is_transpose)
                ]
            elif quant_config['admm_type'] == 'nanoquant':
                stacked = factorize_admm_nanoquant(
                    torch.stack([m.weight.data for m in mods]).to(device),
                    torch.stack([m.i_norm for m in mods]).to(device),
                    torch.stack([m.o_norm for m in mods]).to(device), mid_rank=rank,
                    outer_iters=quant_config['admm_outer_iters'], inner_iters=quant_config['admm_inner_iters'],
                    reg=quant_config.get('admm_reg', 3e-2), is_transpose=is_transpose,
                    rho_scheduler=quant_config['admm_penalty_scheduler'],
                    print_admm_steps=quant_config['admm_print_steps'])
                results = [{k: v[b] for k, v in stacked.items()} for b in range(len(mods))]
                del stacked
            admm_time = time.time() - admm_time

            errors = [_convert(lx, res, rank, quant_config) for lx, res in zip(mods, results)]
            del results
            raw = sum(e[0] for e in errors) / len(errors)
            norm = sum(e[1] for e in errors) / len(errors)
            what = chunk[0] if len(chunk) == 1 else f"{len(chunk)} x {tuple(shape)}"
            print(f"\t\tADMM weight recon error ({what}): raw={raw:.4f}, norm={norm:.4f}, "
                  f"per_el={raw / (shape[0] * shape[1]):.4e}, ADMM time={admm_time:.2f}s")

    cleanup_memory()
    return [sublayers[n] for n in names]


@torch.no_grad()
def factorize_and_replace(layer, name, rank, quant_config):
    """
    Factorizes and replaces a submodule with a quantized version (NanoQuantLinear).
    """
    return factorize_and_replace_many(layer, [name], [rank], quant_config)[0], None


@torch.enable_grad()
def tune_fact(block, target_linear, block_inputs, block_target_outputs, importance, kwargs, quant_config):
    """Tune the trainable factorized weights of `block`, then harden `target_linear`
    (one NanoQuantLinear or a list of them)."""
    # set random seed
    set_seed(quant_config['seed'])
    # get hyperparams
    batch_size = quant_config['fact_batch_size']
    epochs = quant_config['fact_epochs']
    num_samples = quant_config['num_calib_samples']
    total_steps = math.ceil(num_samples / batch_size) * epochs
    binary_lr = quant_config['fact_binary_lr']
    scale_lr = quant_config['fact_scale_lr']
    bias_lr = quant_config['fact_bias_lr']
    # get optimizer and lr_scheduler
    param_config = get_param_group_config(block, binary_lr=binary_lr, scale_lr=scale_lr, bias_lr=bias_lr)
    optimizer = AdamW(param_config, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-4 * scale_lr)
    _tune_loop(block, block_inputs, block_target_outputs, importance, kwargs, optimizer, scheduler, epochs,
               batch_size, num_samples)
    # harden latent binary weights
    for linear in (target_linear if isinstance(target_linear, (list, tuple)) else [target_linear]):
        linear.finalize()
    del param_config, optimizer
