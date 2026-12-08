# SPDX-License-Identifier: Apache-2.0
# Added by the NanoQuant MoE extension (implemented by Claude Code); not part of the
# original SamsungLabs/NanoQuant release. See CHANGES.md.
"""Tests for the compression pipeline itself: batched ADMM, expert grouping, the single
model copy, the KD teacher cache, per-block resume, and the size report.

Self-contained and CPU-only: tiny randomly-initialized models, no downloads.

    NQ_DEVICE=cpu python -m pytest tests/test_pipeline.py
"""
import os

os.environ.setdefault("NQ_DEVICE", "cpu")

import pytest
import torch
import torch.nn as nn
import transformers

import nanoquant.modules.hub  # noqa: F401  (import order, see test_moe_support)
import nanoquant.core.compress_model as compress_model
from nanoquant.core.admm_nq import factorize_admm_nanoquant
from nanoquant.core.compress_block import tune_fact
from nanoquant.core.importance import collect_stats, get_shrunk_stats, register_stats
from nanoquant.modules.linear import NanoQuantLinear
from nanoquant.utils import resume
from nanoquant.utils.load_utils import _no_weight_init, get_compressed_state_dict, load_compressed_model, load_model
from nanoquant.utils.utils import compression_report, find_layers, get_decoder_layers, get_layers_to_factorize

SEQLEN, N_SAMPLES, VOCAB = 16, 4, 64

QUANT = dict(seed=0, num_calib_samples=N_SAMPLES, bits=1.0, admm_type='nanoquant', admm_outer_iters=10,
             admm_inner_iters=2, admm_reg=3e-2, admm_penalty_scheduler='linear', admm_print_steps=False,
             tune_nonfact=True, nonfact_batch_size=2, nonfact_epochs=1, nonfact_lr=1e-4, tune_fact=True,
             fact_batch_size=1, fact_epochs=1, fact_binary_lr=1e-5, fact_scale_lr=1e-5, fact_bias_lr=1e-5,
             seqlen=SEQLEN, calib_strategy='online', calib_shrinkage=0.0, model_kd_lr=1e-5, model_kd_epochs=1)


def _ids(seed=0):
    return torch.randint(2, VOCAB, (N_SAMPLES, SEQLEN), generator=torch.Generator().manual_seed(seed))


def _save(tmp_path_factory, cfg, name):
    torch.manual_seed(0)
    path = str(tmp_path_factory.mktemp(name))
    transformers.AutoModelForCausalLM.from_config(cfg).save_pretrained(path)
    return path


@pytest.fixture(scope="module")
def dense_ckpt(tmp_path_factory):
    return _save(tmp_path_factory, transformers.Qwen3Config(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, eos_token_id=1, bos_token_id=1), "dense")


@pytest.fixture(scope="module")
def moe_ckpt(tmp_path_factory):
    return _save(tmp_path_factory, transformers.Qwen3MoeConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, moe_intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, num_experts=8, num_experts_per_tok=2,
        max_position_embeddings=64, eos_token_id=1, bos_token_id=1, pad_token_id=None), "moe")


def _calibrated(path, ids):
    model = load_model(path, seqlen=SEQLEN)
    return register_stats(model, get_shrunk_stats(collect_stats(model, ids, "cpu", strategy='online'), 0.0))


def _logits(model, ids):
    with torch.no_grad():
        return model.eval()(ids).logits.float()


# ----------------------------------------------------------------------------- ADMM
@pytest.mark.parametrize("shape, is_transpose", [((48, 32), False), ((24, 64), True)])
def test_batched_admm_matches_one_at_a_time(shape, is_transpose):
    g = torch.Generator().manual_seed(0)
    W = torch.randn(5, *shape, generator=g)
    i_norm, o_norm = torch.rand(5, shape[1], generator=g) + 0.5, torch.rand(5, shape[0], generator=g) + 0.5
    i_norm[1], o_norm[1] = 0, 0  # a cold expert: no calibration signal
    W[2] = 0  # a degenerate matrix
    kwargs = dict(mid_rank=16, outer_iters=30, inner_iters=3, is_transpose=is_transpose, rho_scheduler='linear')
    torch.manual_seed(0)
    batched = factorize_admm_nanoquant(W, i_norm, o_norm, **kwargs)
    for b in range(5):
        torch.manual_seed(0)
        single = factorize_admm_nanoquant(W[b], i_norm[b], o_norm[b], **kwargs)
        for key, value in single.items():
            assert batched[key][b].shape == value.shape
            assert torch.isfinite(batched[key][b]).all()
            assert torch.allclose(batched[key][b], value, rtol=1e-4, atol=1e-5), (key, b)


# ----------------------------------------------------------------------------- units
def test_expert_grouping_units(moe_ckpt):
    model = load_model(moe_ckpt, seqlen=SEQLEN)
    block = get_decoder_layers(model)[0]
    names = get_layers_to_factorize(model.config.model_type, model)
    grouped = compress_model._tuning_units(names, find_layers(block), {"group_experts": True})
    single = compress_model._tuning_units(names, find_layers(block), {"group_experts": False})
    assert sorted(n for u in grouped for n in u) == sorted(names) == sorted(n for u in single for n in u)
    assert all(len(u) == 1 for u in single)
    expert_units = [u for u in grouped if len(u) > 1]
    assert [len(u) for u in expert_units] == [8, 8]  # gate_up_proj x 8, down_proj x 8
    assert all(len({n.rsplit(".", 1)[-1] for n in u}) == 1 for u in expert_units)
    assert len(grouped) == len(names) - 16 + 2


@pytest.mark.parametrize("group_experts", [True, False])
def test_moe_compresses_grouped_and_ungrouped(moe_ckpt, group_experts):
    """Both modes compress every expert. Ungrouped tuning meets samples that route no token to
    the expert being tuned (nothing to backpropagate), which used to raise."""
    ids = _ids()
    model = _calibrated(moe_ckpt, ids)
    model = compress_model.compress_block_recon(model, None, ids, dict(QUANT, model_id=moe_ckpt,
                                                                       group_experts=group_experts))
    expert_linears = [m for n, m in model.named_modules() if ".experts." in n and hasattr(m, "in_features")]
    assert len(expert_linears) == 2 * 8 * 2 and all(isinstance(m, NanoQuantLinear) for m in expert_linears)
    assert all(not m.do_train for m in expert_linears)
    assert torch.isfinite(_logits(model, ids)).all()


def test_tune_fact_survives_batch_without_gradient():
    """A block whose only trainable weights are untouched by the batch must not crash."""
    block = nn.Linear(4, 4)
    for p in block.parameters():
        p.requires_grad_(False)

    class Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin, self.finalized = block, False

        def forward(self, x):
            return (self.lin(x), )

        def finalize(self):
            self.finalized = True

    wrapper = Wrapper()
    scale = nn.Parameter(torch.ones(1))  # trainable, tagged, but not part of the forward
    scale.optim_group = "scale"
    wrapper.unused_scale = scale
    x = torch.randn(N_SAMPLES, 3, 4)
    tune_fact(wrapper, wrapper, x, x.clone(), torch.ones(4), {}, QUANT)
    assert wrapper.finalized


# ----------------------------------------------------------------------------- one model copy
def test_block_copy_reference_matches_second_model(dense_ckpt):
    """fp_model=None (reference = copy of each block) gives the same result as a second model."""
    ids = _ids()
    quant = dict(QUANT, model_id=dense_ckpt)
    with_copy = compress_model.compress_block_recon(_calibrated(dense_ckpt, ids), None, ids, quant)
    with_fp = compress_model.compress_block_recon(_calibrated(dense_ckpt, ids), load_model(dense_ckpt, seqlen=SEQLEN),
                                                  ids, quant)
    assert torch.equal(_logits(with_copy, ids), _logits(with_fp, ids))


# ----------------------------------------------------------------------------- KD teacher
def test_teacher_cache_reproduces_logits(dense_ckpt):
    ids = _ids()
    model = load_model(dense_ckpt, seqlen=SEQLEN)
    teacher = compress_model.cache_teacher(model, ids, "cpu")
    assert teacher["kind"] == "hidden"
    assert teacher["data"][0].shape == (1, SEQLEN, model.config.hidden_size)  # not vocab-sized
    ref = _logits(model, ids)
    with torch.no_grad():
        rebuilt = torch.cat([model.lm_head(h) for h in teacher["data"]]).float()
    assert torch.allclose(rebuilt, ref, atol=1e-2)


def test_teacher_cache_falls_back_to_logits_when_head_is_not_plain(dense_ckpt):
    """If logits are not lm_head(last_hidden_state), the cache must hold real logits."""
    ids = _ids()
    model = load_model(dense_ckpt, seqlen=SEQLEN)
    plain_forward = model.forward

    def capped_forward(*args, **kwargs):
        out = plain_forward(*args, **kwargs)
        out.logits = torch.tanh(out.logits / 0.05) * 0.05  # like a final logit soft-cap
        return out

    model.forward = capped_forward
    teacher = compress_model.cache_teacher(model, ids, "cpu")
    assert teacher["kind"] == "logits"
    assert torch.allclose(torch.cat(teacher["data"]).float(), _logits(model, ids), atol=1e-3)


def test_kd_runs_with_accumulation(dense_ckpt):
    ids = _ids()
    quant = dict(QUANT, model_id=dense_ckpt, model_kd_batch_size=3)
    model = load_model(dense_ckpt, seqlen=SEQLEN)
    teacher = compress_model.cache_teacher(model, ids)
    model = register_stats(model, get_shrunk_stats(collect_stats(model, ids, "cpu", strategy='online'), 0.0))
    model = compress_model.compress_block_recon(model, None, ids, quant)
    before = _logits(model, ids)
    model = compress_model.compress_model_recon(model, teacher, ids, quant)
    after = _logits(model, ids)
    assert torch.isfinite(after).all() and not torch.equal(before, after)


# ----------------------------------------------------------------------------- resume
def test_resume_after_interruption_matches_uninterrupted_run(dense_ckpt, tmp_path, monkeypatch):
    ids = _ids()
    out = str(tmp_path / "q.pt")
    quant = dict(QUANT, model_id=dense_ckpt)
    straight = compress_model.compress_block_recon(_calibrated(dense_ckpt, ids), None, ids, quant)

    # interrupt right after block 1 (of 3) is checkpointed
    real_save = compress_model.save_partial

    def save_then_die(block, block_idx, *args, **kwargs):
        real_save(block, block_idx, *args, **kwargs)
        if block_idx == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(compress_model, "save_partial", save_then_die)
    with pytest.raises(KeyboardInterrupt):
        compress_model.compress_block_recon(_calibrated(dense_ckpt, ids), None, ids, dict(quant, _resume_path=out))
    monkeypatch.setattr(compress_model, "save_partial", real_save)

    # one small file per finished block, nothing model-sized
    assert sorted(os.listdir(out + ".partial")) == ["block_0000.pt", "block_0001.pt"]
    assert resume.resume_state(out, resume.config_fingerprint(quant))["next_block"] == 2

    resumed = compress_model.compress_block_recon(_calibrated(dense_ckpt, ids), None, ids,
                                                  dict(quant, _resume_path=out))
    assert torch.allclose(_logits(resumed, ids), _logits(straight, ids), atol=1e-3)

    # a changed config must not pick the checkpoint up
    assert resume.resume_state(out, resume.config_fingerprint(dict(quant, bits=0.8))) is None
    resume.clear_resume(out)
    assert not os.path.exists(out + ".partial") and not os.path.exists(out + ".resume_meta.pt")


def test_unsafe_checkpoint_needs_opt_in(tmp_path, monkeypatch):
    """A checkpoint that needs full pickle is refused unless NQ_ALLOW_PICKLE=1."""
    path = str(tmp_path / "ckpt.pt")
    torch.save({"w": torch.ones(2), "obj": nn.Linear(1, 1)}, path)  # a module needs full pickle
    from nanoquant.utils.load_utils import _load_and_process_state_dict
    monkeypatch.delenv("NQ_ALLOW_PICKLE", raising=False)
    with pytest.raises(RuntimeError, match="NQ_ALLOW_PICKLE"):
        _load_and_process_state_dict(path, torch.float32)
    monkeypatch.setenv("NQ_ALLOW_PICKLE", "1")
    assert "w" in _load_and_process_state_dict(path, torch.float32)


# ----------------------------------------------------------------------------- misc
def test_weight_init_is_restored_after_loading(dense_ckpt):
    originals = (nn.init.kaiming_uniform_, nn.init.uniform_, nn.init.normal_)
    with _no_weight_init():
        assert nn.init.normal_ is not originals[2]
    load_model(dense_ckpt, seqlen=SEQLEN)
    assert (nn.init.kaiming_uniform_, nn.init.uniform_, nn.init.normal_) == originals
    torch.manual_seed(0)
    assert nn.Linear(8, 8).weight.abs().max() <= 8**-0.5 + 1e-6  # really initialized


def test_compression_report_and_reload(dense_ckpt, tmp_path):
    ids = _ids()
    model = compress_model.compress_block_recon(_calibrated(dense_ckpt, ids), None, ids,
                                                dict(QUANT, model_id=dense_ckpt))
    report = compression_report(model)
    # hand count for one factorized layer: 1 bit per binary entry + 16 per scale
    lin = get_decoder_layers(model)[0].mlp.down_proj
    bits = lin.U.numel() + lin.V.numel() + 16 * (lin.scale_pre.numel() + lin.scale_post.numel())
    assert bits / (lin.in_features * lin.out_features) < 16
    factorized = float(report.split("factorized layers :")[1].split("bpw")[0])
    whole = float(report.split("whole model")[1].split(":")[1].split("bpw")[0])
    assert 0 < factorized < whole < 16  # embeddings and head stay at 16 bit

    ckpt = str(tmp_path / "q.pt")
    torch.save(get_compressed_state_dict(model), ckpt)
    reloaded = load_compressed_model(dense_ckpt, ckpt, SEQLEN, "cpu")
    assert torch.allclose(_logits(reloaded, ids), _logits(model, ids), atol=1e-3)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
