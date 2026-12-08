# SPDX-License-Identifier: Apache-2.0
# Added by the NanoQuant MoE extension (implemented by Claude Code); not part of the
# original SamsungLabs/NanoQuant release. See QWEN4_SUPPORT.md and CHANGES.md.
"""Tests for Qwen4 (dense + MoE) support.

Self-contained and CPU-only: tiny randomly-initialized models, no downloads. Run with pytest, or:

    NQ_DEVICE=cpu python -m tests.test_qwen4_support
"""
import os

os.environ.setdefault("NQ_DEVICE", "cpu")

import pytest
import torch
import torch.nn as nn

import nanoquant.modules.hub  # noqa: F401  (import order, see test_moe_support)
import nanoquant.core.compress_model as compress_model
from nanoquant.core.importance import collect_stats, get_shrunk_stats, register_stats
from nanoquant.modules.linear import NanoQuantLinear
from nanoquant.utils import hybrid
from nanoquant.utils.load_utils import (cache_inputs_and_kwargs, get_compressed_state_dict, load_compressed_model,
                                        load_model)
from nanoquant.utils.utils import find_layers, get_decoder_layers, get_layers_to_factorize

import transformers

SEQLEN, N_SAMPLES, VOCAB = 24, 4, 128

_COMMON = dict(vocab_size=VOCAB, hidden_size=32, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
               head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
               linear_num_value_heads=4, hc_count=4, hc_lowrank=8, indexer_n_heads=2, indexer_kv_heads=1,
               indexer_head_dim=8, indexer_budget=8, indexer_compress_ratio=4, max_position_embeddings=64,
               eos_token_id=1, bos_token_id=1,
               rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                "mrope_section": [1, 1, 0]})
MOE_TEXT = dict(_COMMON, num_experts=6, num_experts_per_tok=2, moe_intermediate_size=16,
                shared_expert_intermediate_size=16, ple_layer_ids=[2], ple_embed_dim=32, ngram_vocab_size_base=1000,
                make_ngram_vocab_size_divisible_by=8, heads_per_ngram=2, ngram_size=3, split_ngram_parts=2)
VISION = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32,
              num_position_embeddings=16, patch_size=4)

QUANT = dict(seed=0, num_calib_samples=N_SAMPLES, bits=1.0, admm_type='nanoquant', admm_outer_iters=10,
             admm_inner_iters=2, admm_penalty_scheduler='linear', admm_print_steps=False, tune_nonfact=True,
             nonfact_batch_size=2, nonfact_epochs=1, nonfact_lr=1e-4, tune_fact=True, fact_batch_size=1,
             fact_epochs=1, fact_binary_lr=1e-5, fact_scale_lr=1e-5, fact_bias_lr=1e-5, seqlen=SEQLEN,
             calib_strategy='online', calib_shrinkage=0.0, model_kd_lr=1e-5, model_kd_epochs=1)


def _ids(seed=0):
    return torch.randint(2, VOCAB, (N_SAMPLES, SEQLEN), generator=torch.Generator().manual_seed(seed))


def _moe():
    torch.manual_seed(0)
    return transformers.Qwen4MoeForCausalLM(transformers.Qwen4MoeTextConfig(**MOE_TEXT)).eval()


def _dense():
    torch.manual_seed(0)
    return transformers.Qwen4ForCausalLM(transformers.Qwen4TextConfig(**_COMMON, intermediate_size=64)).eval()


@pytest.fixture(scope="module")
def multimodal_ckpt(tmp_path_factory):
    """A saved multimodal Qwen4-MoE checkpoint, shaped like the public Qwen/Qwen4-35B-A3B one."""
    torch.manual_seed(0)
    path = str(tmp_path_factory.mktemp("qwen4_moe"))
    cfg = transformers.Qwen4MoeConfig(text_config=MOE_TEXT, vision_config=VISION)
    model = transformers.Qwen4MoeForConditionalGeneration(cfg).eval()
    model.save_pretrained(path)
    return path, model


@pytest.mark.parametrize("cfg_cls, kwargs", [
    ("MixtralConfig", dict(intermediate_size=64, num_local_experts=4)),
    ("Qwen3MoeConfig", dict(intermediate_size=64, moe_intermediate_size=16, num_experts=4)),
    ("OlmoeConfig", dict(intermediate_size=64, num_experts=4)),
])
def test_unstacked_experts_match_stacked_other_archs(cfg_cls, kwargs):
    """Per-expert Linears compute what the stacked tensors did (all 5.x MoE archs share the layout)."""
    torch.manual_seed(0)
    cfg = getattr(transformers, cfg_cls)(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                                         num_key_value_heads=2, num_experts_per_tok=2, eos_token_id=1,
                                         bos_token_id=1, pad_token_id=None, **kwargs)
    model = transformers.AutoModelForCausalLM.from_config(cfg).eval()
    assert hybrid.has_stacked_experts(model)
    ids = torch.randint(2, 64, (2, 16))
    with torch.no_grad():
        ref = model(ids).logits
        assert hybrid.unstack_experts(model) == 2
        assert torch.allclose(model(ids).logits, ref, atol=1e-6)  # same math, different summation order


def test_unstacked_experts_match_stacked_qwen4():
    model, ids = _moe(), _ids()
    with torch.no_grad():
        ref = model(ids).logits
        assert hybrid.unstack_experts(model) == 4
        assert not hybrid.has_stacked_experts(model)
        assert torch.allclose(model(ids).logits, ref, atol=1e-6)  # same math, different summation order


def test_layer_selection_moe():
    model = hybrid.prepare_model(_moe())
    sel = get_layers_to_factorize(model.config.model_type, model)
    assert len(sel) == len(set(sel))
    # token mixers of both layer types, every routed expert, and the shared expert
    for name in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
                 "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.shared_expert.gate_proj",
                 "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"):
        assert name in sel
    for i in range(6):
        assert f"mlp.experts.{i}.gate_up_proj" in sel and f"mlp.experts.{i}.down_proj" in sel
    # control paths stay full precision
    assert not {n for n in sel if n.rsplit(".", 1)[-1] in hybrid.KEEP_FP_NAMES}
    every = {n for b in get_decoder_layers(model) for n in find_layers(b)}
    assert every - set(sel) == {
        "linear_attn.in_proj_a", "linear_attn.in_proj_b", "self_attn.indexer.index_qk_proj", "mlp.shared_expert_gate",
        "ple.key_proj", "ple.value_proj", "attn_hyper_connection.input_mix_weight_down",
        "attn_hyper_connection.input_mix_weight_up", "attn_hyper_connection.block_inject_weight",
        "mlp_hyper_connection.input_mix_weight_down", "mlp_hyper_connection.input_mix_weight_up",
        "mlp_hyper_connection.block_inject_weight"
    }


def test_layer_selection_dense():
    model = hybrid.prepare_model(_dense())
    sel = get_layers_to_factorize(model.config.model_type, model)
    assert set(sel) == {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj", "self_attn.q_proj",
                        "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj",
                        "mlp.down_proj"}


def test_stacked_experts_are_refused():
    """A model that skipped prepare_model must not be silently left ~uncompressed."""
    model = _moe()
    with pytest.raises(RuntimeError, match="stacked"):
        get_layers_to_factorize(model.config.model_type, model)


def test_load_text_decoder_from_multimodal_checkpoint(multimodal_ckpt):
    path, multimodal = multimodal_ckpt
    model = load_model(path, seqlen=SEQLEN)
    assert type(model).__name__ == "Qwen4MoeForCausalLM" and model.config.model_type == "qwen4_moe_text"
    assert isinstance(model.model.layers[0].mlp.experts, hybrid.UnstackedExperts)
    ids = _ids()
    with torch.no_grad():
        ref = multimodal.to(torch.bfloat16)(input_ids=ids).logits
        out = model(ids).logits
    multimodal.float()
    assert torch.allclose(out.float(), ref.float(), atol=1e-2), (out - ref).abs().max()


def test_block_io_threads_streams_and_per_sample_ids(multimodal_ckpt):
    """Replaying the cached block inputs through the blocks must reproduce the model's own logits.

    Covers the hc_count-wide block I/O, the bare-tensor block output, and the per-sample
    `ple_input_ids` (reusing sample 0's ids for every sample would fail here).
    """
    path, _ = multimodal_ckpt
    model = load_model(path, seqlen=SEQLEN).float()
    ids = _ids(1)
    with torch.no_grad():
        ref = model(ids).logits
        inputs, kwargs = cache_inputs_and_kwargs(model, ids, "cpu")
        assert inputs.shape == (N_SAMPLES, SEQLEN, model.config.hidden_size * model.config.hc_count)
        assert torch.equal(kwargs[hybrid.PER_SAMPLE]["ple_input_ids"], ids)
        assert "ple_input_ids" not in kwargs
        for j in range(N_SAMPLES):
            h = inputs[j:j + 1].float()
            for block in get_decoder_layers(model):
                h = hybrid.block_out(block(h, **hybrid.sample_kwargs(kwargs, j)))
            logits = model.lm_head(model.model.hyper_connection_mixer(h))
            assert torch.allclose(logits, ref[j:j + 1], atol=2e-2), (j, (logits - ref[j:j + 1]).abs().max())
        # and the ids really matter: sample 0's ids on sample 1's activations give a different block-1 output
        block = get_decoder_layers(model)[1]
        h1 = hybrid.block_out(get_decoder_layers(model)[0](inputs[1:2].float(), **hybrid.sample_kwargs(kwargs, 1)))
        right = block(h1, **hybrid.sample_kwargs(kwargs, 1))
        wrong = block(h1, **hybrid.sample_kwargs(kwargs, 0))
        assert not torch.allclose(right, wrong)


def test_batched_block_forward_matches_per_sample(multimodal_ckpt):
    """Tuning runs several samples per forward; kwargs cached from one sample must batch correctly
    (the sparse-attention block concatenates them with the activations)."""
    path, _ = multimodal_ckpt
    model = load_model(path, seqlen=SEQLEN).float()
    ids = _ids(3)
    with torch.no_grad():
        inputs, kwargs = cache_inputs_and_kwargs(model, ids, "cpu")
        h = inputs.float()
        idx = torch.tensor([2, 0, 3])
        for block in get_decoder_layers(model):
            single = torch.cat([hybrid.block_out(block(h[j:j + 1], **hybrid.sample_kwargs(kwargs, j)))
                                for j in range(N_SAMPLES)])
            batched = hybrid.block_out(block(h[idx], **hybrid.sample_kwargs(kwargs, idx)))
            assert torch.allclose(batched, single[idx], atol=1e-5)
            h = single


def test_stream_importance():
    imp = torch.arange(1., 5.)
    assert torch.equal(hybrid.stream_importance(imp, 4), imp)
    assert torch.equal(hybrid.stream_importance(imp, 12), imp.repeat(3))
    assert torch.equal(hybrid.stream_importance(imp, 6), torch.ones(6))


def test_pinned_table_stays_put_and_is_shared():
    model, fp_model = hybrid.prepare_model(_moe()), hybrid.prepare_model(_moe())
    assert hybrid.pin_large_embeddings(model, min_gib=0) == 1
    table = model.model.layers[1].ple.ple_embedding.ngram_embedding
    assert isinstance(table, hybrid.PinnedEmbedding)
    model.to(torch.float64)
    assert table.weight.dtype == torch.float32 and model.lm_head.weight.dtype == torch.float64
    model.float()
    assert hybrid.share_frozen_tables(model, fp_model) == 1
    assert fp_model.model.layers[1].ple.ple_embedding.ngram_embedding.weight is table.weight
    with torch.no_grad():
        assert torch.equal(model(_ids()).logits, fp_model(_ids()).logits)
    # the full-precision reference copy of a block shares the table instead of duplicating it
    block = model.model.layers[1]
    reference = hybrid.copy_block(block)
    assert reference.ple.ple_embedding.ngram_embedding.weight is table.weight
    assert reference.mlp.shared_expert.down_proj.weight is not block.mlp.shared_expert.down_proj.weight


def test_compress_save_reload_end_to_end(multimodal_ckpt):
    """Teacher cache -> calibrate -> block reconstruction -> KD -> save -> reload on a tiny Qwen4-MoE."""
    path, _ = multimodal_ckpt
    ids = _ids(2)
    model = load_model(path, seqlen=SEQLEN)
    teacher = compress_model.cache_teacher(model, ids)
    assert teacher["kind"] == "hidden"
    stats = collect_stats(model, ids, "cpu", strategy='online')
    model = register_stats(model, get_shrunk_stats(stats, 0.0))

    quant = dict(QUANT, model_id=path, group_experts=True)
    model = compress_model.compress_block_recon(model, None, ids, quant)

    quantized = {n for n, m in model.named_modules() if isinstance(m, NanoQuantLinear)}
    # 3 DeltaNet blocks x (3 mixer + 12 expert + 3 shared) + 1 sparse-attention block x (4 + 12 + 3)
    assert len(quantized) == 3 * 18 + 19
    left_fp = {n.rsplit(".", 1)[-1] for n, m in model.named_modules() if type(m) is nn.Linear}
    assert left_fp == hybrid.KEEP_FP_NAMES | {"lm_head"}

    model = compress_model.compress_model_recon(model, teacher, ids, quant)
    with torch.no_grad():
        out = model(ids).logits
    assert torch.isfinite(out).all()

    ckpt = os.path.join(path, "q.pt")
    torch.save(get_compressed_state_dict(model), ckpt)
    reloaded = load_compressed_model(path, ckpt, SEQLEN, "cpu")
    assert isinstance(reloaded.model.layers[0].mlp.experts, hybrid.UnstackedExperts)
    with torch.no_grad():
        assert torch.allclose(reloaded(ids).logits.float(), out.float(), atol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
