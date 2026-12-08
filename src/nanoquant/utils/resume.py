# SPDX-License-Identifier: Apache-2.0
# Added by the NanoQuant MoE extension (implemented by Claude Code); not part of the
# original SamsungLabs/NanoQuant release. See MOE_SUPPORT.md and CHANGES.md.
"""Per-block resume support for block-reconstruction compression.

A long MoE compress (hundreds of expert matrices over many blocks) can be
interrupted by a reboot, an OOM, or the GPU being needed elsewhere. The stock
pipeline only writes its checkpoint once, at the very end, so any interruption
loses the whole run. This module adds a lightweight checkpoint written after
every decoder block:

  <out>.partial/block_NNNN.pt   packed state_dict of compressed block N only (written once)
  <out>.resume_meta.pt          {next_block, original_inputs, compressed_inputs, kwargs}

Blocks that are not compressed yet are not stored: they reload from the base model.
On restart the block loop reconstructs the already-compressed blocks from their files
(reusing the exact unpack/convert logic of load_compressed_model) and continues from
`next_block`. next_block == num_blocks marks block-recon done,
so a crash during the later KD phase resumes straight into KD instead of block 0.
"""
import hashlib
import json
import os
import shutil

import torch
import torch.nn as nn


def config_fingerprint(quant_config):
    """Short hash of the quant settings that must match for a resume to be valid.
    Resuming a checkpoint produced under different settings would silently build an
    inconsistent model, so we stamp and verify this."""
    keys = ("model_id", "bits", "admm_type", "admm_outer_iters", "admm_inner_iters", "admm_reg",
            "num_calib_samples", "seqlen", "calib_strategy", "calib_shrinkage",
            "tune_nonfact", "tune_fact", "nonfact_epochs", "fact_epochs", "seed", "group_experts")
    payload = {k: quant_config.get(k) for k in keys}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def move_to_device(obj, device):
    """Recursively move tensors in a (possibly nested dict/list/tuple) structure.
    Needed because cached block kwargs can nest RoPE tensors inside a tuple."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(v, device) for v in obj)
    return obj


# Frozen tables that never change during compression (Qwen4's PLE n-gram embedding) are left
# out of the per-block files; the block keeps the weights it was loaded with.
_SKIP_IN_BLOCK_FILES = ("ngram_embedding.",)


def _ckpt_dir(resume_path):
    return resume_path + ".partial"


def _block_path(resume_path, block_idx):
    return os.path.join(_ckpt_dir(resume_path), f"block_{block_idx:04d}.pt")


def _meta_path(resume_path):
    return resume_path + ".resume_meta.pt"


def _load_meta(path):
    """Load the resume meta with the safe unpickler; fall back to full pickle only when
    NQ_ALLOW_PICKLE=1 (the meta can hold arch-specific block kwargs that are not plain tensors)."""
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        if os.environ.get("NQ_ALLOW_PICKLE") == "1":
            return torch.load(path, map_location="cpu", weights_only=False)
        raise


def resume_state(resume_path, expected_fp=None):
    """Return the saved meta dict if a valid resume checkpoint exists, else None.
    If expected_fp is given and does not match the stamped config fingerprint, the
    checkpoint is from a different run config and is ignored (start fresh)."""
    if not resume_path:
        return None
    mp = _meta_path(resume_path)
    if not os.path.isfile(mp):
        return None
    try:
        meta = _load_meta(mp)
    except Exception as e:  # corrupt/partial meta -> start fresh rather than crash
        print(f"[RESUME] Could not read resume meta ({e}); starting fresh. "
              "(Set NQ_ALLOW_PICKLE=1 to allow loading a meta that needs full pickle.)")
        return None
    if expected_fp is not None and meta.get('config_fp') != expected_fp:
        print(f"[RESUME] Checkpoint config fingerprint {meta.get('config_fp')} != current "
              f"{expected_fp}; config changed, ignoring stale resume and starting fresh.")
        return None
    missing = [i for i in range(meta.get('next_block', 0)) if not os.path.isfile(_block_path(resume_path, i))]
    if missing:
        print(f"[RESUME] Block file(s) missing for block(s) {missing[:5]}; starting fresh.")
        return None
    return meta


def apply_partial_checkpoint(model, resume_path, num_blocks, has_mid_scale, dtype=torch.bfloat16):
    """Restore the first `num_blocks` decoder blocks from their per-block files.

    Mirrors load_compressed_model.convert_layers: only layers whose factored
    weights (V/U) are in the file are converted; the rest stay fp.
    """
    from ..modules.linear import NanoQuantLinear
    from .load_utils import _load_and_process_state_dict
    from .utils import get_decoder_layers

    blocks = get_decoder_layers(model)
    for i in range(num_blocks):
        sd = _load_and_process_state_dict(_block_path(resume_path, i), dtype, verbose=False)
        for name, module in blocks[i].named_modules():
            if type(module) is nn.Linear:
                base = f"{name}."
                if (base + "V") in sd or (base + "U") in sd:
                    module.__class__ = NanoQuantLinear
                    rank = sd[base + "V"].shape[0]
                    module.init_for_inference(rank=rank, has_scale_mid=has_mid_scale)
        blocks[i].load_state_dict(sd, strict=False)
        del sd
    return model


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)  # rename is atomic -> a crash mid-write never corrupts the file


def save_partial(block, block_idx, resume_path, meta):
    """Atomically write the just-compressed block and the meta sidecar. The meta is written
    last, so it never points at a block file that is not complete."""
    if not resume_path:
        return
    from .load_utils import get_compressed_state_dict
    os.makedirs(_ckpt_dir(resume_path), exist_ok=True)
    sd = {k: v for k, v in get_compressed_state_dict(block).items()
          if not any(skip in k for skip in _SKIP_IN_BLOCK_FILES)}
    _atomic_save(sd, _block_path(resume_path, block_idx))
    del sd
    _atomic_save(meta, _meta_path(resume_path))


def clear_resume(resume_path):
    """Remove resume artifacts (call once the final checkpoint is safely written)."""
    if not resume_path:
        return
    shutil.rmtree(_ckpt_dir(resume_path), ignore_errors=True)
    # .partial.pt is the whole-model file written by earlier versions
    for p in (_meta_path(resume_path), resume_path + ".partial.pt"):
        try:
            os.remove(p)
        except OSError:
            pass
