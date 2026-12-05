# SPDX-License-Identifier: Apache-2.0
# Added by the NanoQuant MoE extension (implemented by Claude Code); not part of the
# original SamsungLabs/NanoQuant release. See MOE_SUPPORT.md and CHANGES.md.
"""Per-block resume support for block-reconstruction compression.

A long MoE compress (hundreds of expert matrices over many blocks) can be
interrupted by a reboot, an OOM, or the GPU being needed elsewhere. The stock
pipeline only writes its checkpoint once, at the very end, so any interruption
loses the whole run. This module adds a lightweight checkpoint written after
every decoder block:

  <out>.partial.pt       full compressed-so-far state_dict (compressed blocks are
                         packed/tiny; not-yet-compressed blocks are still fp and
                         reload from here too) -- produced by get_compressed_state_dict
  <out>.resume_meta.pt   {next_block, original_inputs, compressed_inputs, kwargs}

On restart the block loop reconstructs the already-compressed blocks from the
partial checkpoint (reusing the exact unpack/convert logic of load_compressed_model)
and continues from `next_block`. next_block == num_blocks marks block-recon done,
so a crash during the later KD phase resumes straight into KD instead of block 0.
"""
import hashlib
import json
import os

import torch
import torch.nn as nn


def config_fingerprint(quant_config):
    """Short hash of the quant settings that must match for a resume to be valid.
    Resuming a checkpoint produced under different settings would silently build an
    inconsistent model, so we stamp and verify this."""
    keys = ("model_id", "bits", "admm_type", "admm_outer_iters", "admm_inner_iters",
            "num_calib_samples", "seqlen", "calib_strategy", "calib_shrinkage",
            "tune_nonfact", "tune_fact", "nonfact_epochs", "fact_epochs", "seed")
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


def _ckpt_path(resume_path):
    return resume_path + ".partial.pt"


def _meta_path(resume_path):
    return resume_path + ".resume_meta.pt"


def resume_state(resume_path, expected_fp=None):
    """Return the saved meta dict if a valid resume checkpoint exists, else None.
    If expected_fp is given and does not match the stamped config fingerprint, the
    checkpoint is from a different run config and is ignored (start fresh)."""
    if not resume_path:
        return None
    cp, mp = _ckpt_path(resume_path), _meta_path(resume_path)
    if os.path.isfile(cp) and os.path.isfile(mp):
        try:
            meta = torch.load(mp, map_location="cpu", weights_only=False)
        except Exception as e:  # corrupt/partial meta -> start fresh rather than crash
            print(f"[RESUME] Could not read resume meta ({e}); starting fresh.")
            return None
        if expected_fp is not None and meta.get('config_fp') != expected_fp:
            print(f"[RESUME] Checkpoint config fingerprint {meta.get('config_fp')} != current "
                  f"{expected_fp}; config changed, ignoring stale resume and starting fresh.")
            return None
        return meta
    return None


def apply_partial_checkpoint(model, resume_path, has_mid_scale, dtype=torch.bfloat16):
    """Convert the Linears present (as factored) in the partial checkpoint to
    NanoQuantLinear and load all weights into `model` in place.

    Mirrors load_compressed_model.convert_layers: only layers whose factored
    weights (V/U) are in the checkpoint are converted; the rest stay fp.
    """
    from ..modules.linear import NanoQuantLinear
    from .load_utils import _load_and_process_state_dict

    sd = _load_and_process_state_dict(_ckpt_path(resume_path), dtype)
    for name, module in model.named_modules():
        if type(module) is nn.Linear and "lm_head" not in name:
            base = f"{name}."
            if (base + "V") in sd or (base + "U") in sd:
                module.__class__ = NanoQuantLinear
                rank = sd[base + "V"].shape[0]
                module.init_for_inference(rank=rank, has_scale_mid=has_mid_scale)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    del sd
    return model


def save_partial(model, resume_path, meta):
    """Atomically write the compressed-so-far checkpoint and its meta sidecar."""
    if not resume_path:
        return
    from .load_utils import get_compressed_state_dict
    cp, mp = _ckpt_path(resume_path), _meta_path(resume_path)
    sd = get_compressed_state_dict(model)
    tmp = cp + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, cp)  # rename is atomic -> a crash mid-write never corrupts cp
    del sd
    tmpm = mp + ".tmp"
    torch.save(meta, tmpm)
    os.replace(tmpm, mp)


def clear_resume(resume_path):
    """Remove resume artifacts (call once the final checkpoint is safely written)."""
    if not resume_path:
        return
    for p in (_ckpt_path(resume_path), _meta_path(resume_path)):
        try:
            os.remove(p)
        except OSError:
            pass
