# Copyright (c) 2026 Samsung Electronics Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import math
import random

import torch
import torch.nn.functional as F
from ..optimi import AdamW
from ..core.compress_block import (factorize_and_replace_many, tune_fact, tune_nonfact)
from ..modules.linear import NanoQuantLinear
from ..utils.eval_utils import evaluate_ppl_after_block
from ..utils.load_utils import cache_inputs_and_kwargs
from ..utils.utils import (calculate_ranks, cleanup_memory, compression_report, default_device, find_layers,
                           get_decoder_layers, get_layers_to_factorize, set_seed)
from ..utils.hybrid import block_out, copy_block, is_hybrid, sample_kwargs, stream_importance
from ..utils.resume import (resume_state, apply_partial_checkpoint, save_partial, move_to_device,
                            config_fingerprint)
from tqdm import tqdm, trange


def _block_importance(sublayers, hidden_size, dev):
    """Output-channel importance for a decoder block (a hidden_size vector) used by the
    tuning steps. Dense blocks read it off mlp.down_proj / fc2. MoE blocks have no single
    down projection, so average o_norm across the expert down-projections (down_proj / w2,
    whose output dim is hidden_size) instead of falling back to uniform. Uniform only if
    nothing usable is found."""
    lyr = sublayers.get('mlp.down_proj', sublayers.get('fc2', None))
    if lyr is not None and hasattr(lyr, 'o_norm'):
        return lyr.o_norm.to(dev)
    downs = [m.o_norm for n, m in sublayers.items()
             if (n.endswith('down_proj') or n.endswith('.w2')) and hasattr(m, 'o_norm')
             and m.o_norm.numel() == hidden_size and bool(torch.isfinite(m.o_norm).all())]
    if downs:
        # nan_to_num is a final guard; a single non-finite expert must not poison the mean.
        return torch.nan_to_num(torch.stack([d.to(dev) for d in downs]).mean(0))
    return torch.ones(hidden_size, device=dev)


def _tuning_units(layers_to_factorize, sublayers, quant_config):
    """Split a block's Linears into units that are tuned -> factorized -> tuned together.

    Every Linear is its own unit, except routed MoE experts: the experts of a block run in
    parallel, so with `group_experts=True` those that play the same role
    (`...experts.{i}.down_proj`) form one unit. That replaces hundreds of per-expert tuning
    rounds with one per role, at some cost in quality. Off by default.
    """
    units, by_role = [], {}
    for name in layers_to_factorize:
        if name not in sublayers:
            continue
        if quant_config.get('group_experts', False) and ".experts." in name:
            role = name.rsplit(".", 1)[-1]
            if role not in by_role:
                by_role[role] = []
                units.append(by_role[role])
            by_role[role].append(name)
        else:
            units.append([name])
    return units


@torch.no_grad()
def compress_block_recon(model, fp_model, dataloader, quant_config):
    """
    Compresses a model using a functional, sequential tune-then-factorize approach.

    `fp_model` may be None: each block's full-precision reference is then a copy of the
    block taken just before it is compressed, so only one model has to be held in memory.
    """
    # set seed
    set_seed(quant_config['seed'])
    # get device
    dev = default_device()
    # adjust model configs
    model.cpu()
    model.activation_checkpointing_disable()
    model.eval()
    model.config.use_cache = False
    # adjust fp model configs
    if fp_model is not None:
        fp_model.activation_checkpointing_disable()
        fp_model.eval()
        fp_model.config.use_cache = False
    # get relevant blocks/layers
    q_blocks = get_decoder_layers(model)
    fp_blocks = get_decoder_layers(fp_model) if fp_model is not None else None
    layers_to_factorize = get_layers_to_factorize(model.config.model_type, model)
    # get admm ranks
    admm_ranks = calculate_ranks(model, layers_to_factorize, quant_config)

    # ---- capability report (what will actually be compressed) --------------
    from ..utils.utils import num_experts_of
    n_exp = num_experts_of(model.config)
    kind = f"MoE ({n_exp} experts)" if n_exp else "dense"
    if is_hybrid(model.config.model_type):
        kind += f", hybrid DeltaNet/sparse-attention, {getattr(model.config, 'hc_count', 1)} residual streams"
    print(f"[NanoQuant] arch={model.config.model_type} | {kind} | decoder blocks={len(q_blocks)} | "
          f"factorizing {len(layers_to_factorize)} Linear/block | bits={quant_config['bits']} | "
          f"router/gates kept in full precision")

    # ---- resume support ----------------------------------------------------
    # If a per-block checkpoint exists (and its config matches), restore the already-
    # compressed blocks and the loop carry state, and continue from where we stopped.
    # Otherwise cache the first-layer inputs/kwargs as usual. (No-op without _resume_path.)
    resume_path = quant_config.get('_resume_path')
    cfg_fp = config_fingerprint(quant_config) if resume_path else None
    rs = resume_state(resume_path, cfg_fp)
    start_i = 0
    if rs is not None and 0 < rs.get('next_block', 0) <= len(q_blocks):
        start_i = rs['next_block']
        print(f"[RESUME] Restoring {start_i} compressed block(s) from checkpoint; "
              f"continuing at block {start_i + 1}/{len(q_blocks)}.")
        apply_partial_checkpoint(model, resume_path, start_i, has_mid_scale=(quant_config['admm_type'] == 'dbf'))
        q_blocks = get_decoder_layers(model)
        original_inputs = rs['original_inputs']
        compressed_inputs = rs['compressed_inputs']
        kwargs = move_to_device(rs['kwargs'], dev)
        if start_i >= len(q_blocks):
            print("[RESUME] block reconstruction already complete; proceeding to KD phase.")
            return model
    else:
        # get kwargs
        original_inputs, kwargs = cache_inputs_and_kwargs(fp_model if fp_model is not None else model, dataloader, dev)
        kwargs = {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}
        kwargs['use_cache'] = False
        if 'past_key_value' in kwargs:
            kwargs['past_key_value'] = None
        # get inputs
        compressed_inputs = original_inputs.clone().detach().cpu()

    num_samples = quant_config['num_calib_samples']
    ppl_every = int(quant_config.get('block_ppl_every', 0) or 0)

    # block reconstruction loop
    for i in trange(start_i, len(q_blocks), initial=start_i, total=len(q_blocks), desc="Compressing Layers"):
        cleanup_memory()
        # move qblock and fp_block to gpu
        q_block = q_blocks[i].to(dev)
        # the block is still full precision here, so a copy of it is its own reference
        fp_block = fp_blocks[i].to(dev) if fp_blocks is not None else copy_block(q_block)
        # Calculate target outputs in batches to minimize CPU-GPU transfers
        target_outputs = torch.zeros_like(original_inputs)
        for j in range(num_samples):
            batch_input = original_inputs[j:j + 1].to(dev)
            batch_output = block_out(fp_block(batch_input, **sample_kwargs(kwargs, j)))
            target_outputs[j:j + 1] = batch_output.cpu().detach()
        # the reference block is not needed again
        if fp_blocks is not None:
            fp_blocks[i] = fp_block.cpu()
        del fp_block
        # get all linear layers
        sublayers = find_layers(q_block)
        # per-block output-channel importance (handles dense and MoE)
        importance = _block_importance(sublayers, model.config.hidden_size, dev)
        # Qwen4 blocks emit hc_count residual streams: tile the per-channel importance across them
        importance = stream_importance(importance, target_outputs.shape[-1])
        # move data to GPU
        tuning_inputs = compressed_inputs.to(dev)
        target_outputs = target_outputs.to(dev)
        # compress the block unit by unit (one Linear, or one group of sibling experts)
        for unit in _tuning_units(layers_to_factorize, sublayers, quant_config):
            label = unit[0] if len(unit) == 1 else f"{len(unit)} x experts.*.{unit[0].rsplit('.', 1)[-1]}"
            # 1/3) tune non-factorized, full-precision weights to absorb quant error
            if quant_config['tune_nonfact']:
                print(f"\t(1/3) Block {i+1}/{len(q_blocks)}, {label} | Tuning Non-Factorized Weights...")
                tune_nonfact(q_block, tuning_inputs, target_outputs, importance, kwargs, quant_config)
            # 2/3) ADMM to factorize/initialize low-rank binary matrices and scales
            print(f"\t(2/3) Block {i+1}/{len(q_blocks)}, {label} | Initialization via ADMM...")
            nano_linears = factorize_and_replace_many(q_block, unit, [admm_ranks.get(f"{i}.{name}") for name in unit],
                                                      quant_config)
            # 3/3) tune low-rank binary and scales
            if quant_config['tune_fact']:
                print(f"\t(3/3) Block {i+1}/{len(q_blocks)}, {label} | Tuning Factorized Weights...")
                tune_fact(q_block, nano_linears, tuning_inputs, target_outputs, importance, kwargs, quant_config)
            cleanup_memory()
        del tuning_inputs

        # use qblock[i] outputs for qblocks[i+1] inputs. Sanitize non-finite values so a
        # single badly-conditioned block (e.g. an under-calibrated expert) cannot poison
        # every downstream block's reconstruction target with NaN/Inf. The per-block error
        # still reflects the degradation, so this hardens without hiding the signal.
        err_sq, ref_sq = 0., 0.
        for j in range(num_samples):
            batch_input = compressed_inputs[j:j + 1].to(dev)
            batch_output = torch.nan_to_num(block_out(q_block(batch_input, **sample_kwargs(kwargs, j))))
            compressed_inputs[j:j + 1] = batch_output.cpu().detach()
            target = target_outputs[j:j + 1].float()
            err_sq += (batch_output.float() - target).square().sum().item()
            ref_sq += target.square().sum().item()
        print(f"\t\tBlock {i}: output error vs full precision = {err_sq / max(ref_sq, 1e-30):.4e} (relative, squared)")
        q_blocks[i] = q_block.cpu()

        # fp_blocks[i+1] input = fp_blocks[i] output
        original_inputs = target_outputs.cpu()
        del q_block, target_outputs
        cleanup_memory()

        # Full-model perplexity is opt-in: it runs the whole test set through the whole model.
        if ppl_every and ((i + 1) % ppl_every == 0 or i + 1 == len(q_blocks)):
            test_ppl = evaluate_ppl_after_block(model, model_name=quant_config['model_id'], dev=dev)
            print(f"\t\tBlock {i}: Test Data PPL        = {test_ppl:.3f}")
            model.cpu()  # evaluation moves the whole model to the device; bring it back

        # resume checkpoint: this block + carry state for block i+1 (atomic, no-op if disabled)
        if resume_path:
            save_partial(q_blocks[i], i, resume_path, {
                'next_block': i + 1,
                'config_fp': cfg_fp,
                'original_inputs': original_inputs,
                'compressed_inputs': compressed_inputs,
                'kwargs': move_to_device(kwargs, 'cpu'),
            })

    print(compression_report(model))
    return model


@torch.no_grad()
def cache_teacher(fp_model, dataloader, dev=None):
    """
    Runs the full-precision model over the calibration set and caches what KD needs.

    Normally that is the last hidden state: the LM head is never quantized, so the teacher
    logits are recomputed from it on the fly (seqlen x hidden_size per sample instead of
    seqlen x vocab_size). Architectures whose logits are not `lm_head(last_hidden_state)`
    (e.g. a final logit soft-cap) are detected on the first sample and cached as logits.

    Must be called while the model is still full precision.
    """
    dev = dev or default_device()
    was_training = fp_model.training
    fp_model.eval()
    fp_model.to(dev)

    def base_hidden(batch):
        if fp_model.config.model_type == "opt":
            attention_mask = (batch != fp_model.config.pad_token_id).long()
            return fp_model.model.decoder(input_ids=batch, attention_mask=attention_mask)[0]
        return fp_model.model(batch)[0]

    kind, data = "hidden", []
    for idx in tqdm(range(len(dataloader)), desc="Caching teacher outputs (FP model)"):
        batch = dataloader[idx].unsqueeze(0).to(dev)
        if idx == 0:
            try:
                logits = fp_model(batch).logits.float()
                rebuilt = fp_model.lm_head(base_hidden(batch)).float()
                if rebuilt.shape != logits.shape or not torch.allclose(rebuilt, logits, rtol=1e-2, atol=1e-2):
                    kind = "logits"
            except Exception:
                kind = "logits"
        out = base_hidden(batch) if kind == "hidden" else fp_model(batch).logits
        data.append(out.detach().cpu())

    fp_model.cpu()
    fp_model.train(was_training)
    cleanup_memory()
    return {"kind": kind, "data": data}


def compress_model_recon(model, teacher, dataloader, quant_config, dev=None):
    """
    Use knowledge distillation to globally tune scales.

    `teacher` is the cache returned by `cache_teacher` (taken before compression), or a
    full-precision model to build that cache from.
    """
    def kl_loss_fn(student_logits, teacher_logits, mask, temperature: float = 1.0) -> torch.Tensor:
        """
        Standard Forward KL (FKL): KL(Teacher || Student)
        
        Description:
            - The standard objective for Knowledge Distillation.
            - Has a 'Mean-seeking' property, forcing the student to cover the entire teacher distribution.
            - Can lead to overestimation of low-probability regions (tail), potentially causing hallucinations in LLMs.
        
        Reference:
            Hinton et al. (2015). Distilling the Knowledge in a Neural Network.
        """
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        student_logprobs = F.log_softmax(student_logits / temperature, dim=-1)

        inf_mask = torch.isinf(student_logits)
        prod = torch.masked_fill(teacher_probs * student_logprobs, inf_mask, 0)
        x = torch.sum(prod, dim=-1).view(-1)

        # Minimize -x (which is CE)
        loss = -torch.sum(x * mask.view(-1), dim=0) / (torch.sum(mask.view(-1), dim=0) + 1e-8)
        return (temperature**2) * loss

    dev = dev or default_device()
    # set seed
    set_seed(quant_config['seed'])

    model.cpu()

    if not isinstance(teacher, dict):
        teacher = cache_teacher(teacher, dataloader, dev)

    # Identify Pad Token for Masking
    pad_token_id = -100
    if hasattr(model, "config"):
        model.config.use_cache = False  # Disable KV cache for training
        if hasattr(model.config, 'pad_token_id') and model.config.pad_token_id is not None:
            pad_token_id = model.config.pad_token_id

    model.train()
    # Enable Gradient Checkpointing to save VRAM
    model.activation_checkpointing_enable()
    model.to(dev)

    @torch.no_grad()
    def teacher_logits_for(idx):
        out = teacher["data"][idx].to(dev, non_blocking=True)
        # the LM head is full precision and frozen, identical in teacher and student
        return model.lm_head(out) if teacher["kind"] == "hidden" else out

    params_to_tune = []
    for module in model.modules():
        if isinstance(module, NanoQuantLinear):
            module.do_train = True
            for name, param in module.named_parameters():
                if 'scale' in name:
                    param.requires_grad = True
                    params_to_tune.append(param)

    print(f"Total number of scale parameters to tune: {len(params_to_tune)}")
    if not params_to_tune:
        print("No scales found to tune. Returning original model.")
        model.eval()
        return model

    optimizer = AdamW(params_to_tune, lr=quant_config['model_kd_lr'])
    epochs = quant_config["model_kd_epochs"]
    kd_batch_size = max(1, int(quant_config.get("model_kd_batch_size", 1)))
    total_steps = epochs * math.ceil(len(dataloader) / kd_batch_size)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    # Prepare data indices and pre-load if needed
    data_indices = list(range(len(dataloader)))
    dataloader = dataloader.to(device=dev, non_blocking=True)
    dataloader = [dataloader[idx].unsqueeze(0) for idx in data_indices]

    # -------------------------------------------
    # 3) KD-tuning loop (student model)
    # -------------------------------------------
    with torch.enable_grad():
        step = 0
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(1, epochs + 1):
            model.train()
            random.shuffle(data_indices)
            total_train_loss = torch.zeros(1, device=dev)

            for k, idx in enumerate(data_indices, start=1):
                batch = dataloader[idx]

                # Mask Generation
                if pad_token_id != -100:
                    mask = (batch != pad_token_id).int().to(dev)
                else:
                    mask = torch.ones_like(batch).int().to(dev)

                # KD Loss
                student_outputs = model(batch)
                student_logits = student_outputs.logits if hasattr(student_outputs, "logits") else student_outputs
                teacher_logits = teacher_logits_for(idx)

                # Pass logits + mask to KD functions
                loss = kl_loss_fn(student_logits, teacher_logits, mask)

                # model_kd_batch_size samples per optimizer step (gradient accumulation)
                (loss / kd_batch_size).backward()
                step += 1
                if k % kd_batch_size == 0 or k == len(data_indices):
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                total_train_loss += loss.detach()

            avg_train = total_train_loss / len(dataloader)
            print(f"Epoch {epoch} - Loss: {avg_train.item():.4f}")

    # -------------------------------------------
    # 4) Cleanup
    # -------------------------------------------
    del params_to_tune, optimizer, scheduler, dataloader, teacher
    cleanup_memory(verbose=True)

    for module in model.modules():
        if isinstance(module, NanoQuantLinear):
            module.do_train = False

    model.eval()
    return model
