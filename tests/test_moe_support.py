# SPDX-License-Identifier: Apache-2.0
# Added by the NanoQuant MoE extension (implemented by Claude Code); not part of the
# original SamsungLabs/NanoQuant release. See MOE_SUPPORT.md and CHANGES.md.
"""Tests for Mixture-of-Experts support, layer selection, and resume robustness.

Self-contained: builds tiny randomly-initialized models locally (no downloads) and
checks the layer-selection / importance / resume logic. Run with pytest, or directly:

    python -m tests.test_moe_support
"""
import torch
import torch.nn as nn

# Import the package entrypoint first so the core/* modules initialize in the same
# order as the real pipeline (avoids a re-entrant core/__init__ import cycle).
import nanoquant.modules.hub  # noqa: F401
from nanoquant.utils.utils import get_layers_to_factorize, get_decoder_layers, find_layers, num_experts_of
from nanoquant.utils.resume import config_fingerprint
from nanoquant.core.compress_model import _block_importance

ROUTER_LASTNAMES = {"gate", "router", "shared_expert_gate", "wg"}


def _build(cfg):
    """Instantiate a config; prefer meta init, fall back to real weights."""
    from transformers import AutoModelForCausalLM
    from nanoquant.utils.hybrid import prepare_model  # per-expert Linears on transformers 5.x
    try:
        from accelerate import init_empty_weights
        with init_empty_weights():
            return prepare_model(AutoModelForCausalLM.from_config(cfg))
    except Exception:
        return prepare_model(AutoModelForCausalLM.from_config(cfg))


def _classify(model):
    n_exp = num_experts_of(model.config)
    sel = set(get_layers_to_factorize(model.config.model_type, model))
    experts, attn, shared, routers = set(), set(), set(), set()
    for b in get_decoder_layers(model):
        for name, lin in find_layers(b).items():
            last = name.rsplit(".", 1)[-1]
            if last in ROUTER_LASTNAMES or lin.out_features in (n_exp, 1):
                routers.add(name)
            if ".experts." in name:
                experts.add(name)
            elif "attn" in name:
                attn.add(name)
            elif "shared_expert" in name:
                shared.add(name)
    return n_exp, sel, experts, attn, shared, routers


def test_mixtral_enumeration():
    from transformers import MixtralConfig
    m = _build(MixtralConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             num_local_experts=4, num_experts_per_tok=2))
    n_exp, sel, experts, attn, shared, routers = _classify(m)
    assert n_exp == 4
    assert experts and experts <= sel, "all experts must be factorized"
    assert attn <= sel, "attention must be factorized"
    assert not (routers & sel), "router/gate must stay full precision"


def test_qwen3_moe_enumeration():
    from transformers import Qwen3MoeConfig
    m = _build(Qwen3MoeConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                              moe_intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                              num_key_value_heads=2, num_experts=8, num_experts_per_tok=2,
                              decoder_sparse_step=1))
    n_exp, sel, experts, attn, shared, routers = _classify(m)
    assert n_exp == 8
    assert experts and experts <= sel
    assert attn <= sel
    assert not (routers & sel)


def test_deepseek_v3_enumeration_mixed_and_shared():
    """DeepSeek-V3: dense-then-MoE layers + shared experts + a custom (non-Linear) router."""
    from transformers import DeepseekV3Config
    cfg = DeepseekV3Config(vocab_size=256, hidden_size=64, intermediate_size=128,
                           moe_intermediate_size=32, num_hidden_layers=3, first_k_dense_replace=1,
                           num_attention_heads=4, n_routed_experts=8, n_shared_experts=1,
                           num_experts_per_tok=2, n_group=1, topk_group=1, q_lora_rank=16,
                           kv_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=16,
                           max_position_embeddings=512, dtype=torch.float32)
    from transformers import AutoModelForCausalLM
    from nanoquant.utils.hybrid import prepare_model
    m = prepare_model(AutoModelForCausalLM.from_config(cfg))  # real weights (meta init trips on this config)
    n_exp, sel, experts, attn, shared, routers = _classify(m)
    blocks = get_decoder_layers(m)
    dense0 = {n for n in find_layers(blocks[0]) if n.rsplit(".", 1)[-1] in ("gate_proj", "up_proj", "down_proj")}
    assert n_exp == 8
    assert experts <= sel and attn <= sel
    assert shared and shared <= sel, "shared experts must be factorized"
    assert dense0 and dense0 <= sel, "dense (first_k) layer MLP must be factorized"
    assert not (routers & sel), "router must stay full precision"


def test_gate_proj_not_treated_as_router():
    """The expert FFN weight 'gate_proj' must be factorized; only a bare 'gate' is a router."""
    from transformers import MixtralConfig, Qwen3MoeConfig
    m = _build(Qwen3MoeConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                              moe_intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                              num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
                              decoder_sparse_step=1))
    sel = set(get_layers_to_factorize(m.config.model_type, m))
    # transformers 5.x fuses the expert gate_proj/up_proj into gate_up_proj
    assert any(n.endswith(("gate_proj", "gate_up_proj")) for n in sel), "gate_proj (expert weight) must be selected"
    assert not any(n.rsplit(".", 1)[-1] == "gate" for n in sel), "bare gate (router) must be excluded"


def test_moe_importance_averages_expert_downprojs():
    H = 64
    subs = {}
    for i in range(4):
        for w in ("w1", "w2", "w3"):
            lin = nn.Linear(H, H)
            if w == "w2":
                lin.register_buffer("o_norm", torch.full((H,), float(i + 1)))
            subs[f"block_sparse_moe.experts.{i}.{w}"] = lin
    imp = _block_importance(subs, H, "cpu")
    assert imp.shape == (H,)
    assert abs(float(imp.mean()) - 2.5) < 1e-5, "should average expert down-proj o_norms (mean of 1..4)"
    # a non-finite expert (near-cold calibration) must not poison the averaged importance
    bad = nn.Linear(H, H)
    bad.register_buffer("o_norm", torch.full((H,), float("nan")))
    subs["block_sparse_moe.experts.4.w2"] = bad
    imp_nf = _block_importance(subs, H, "cpu")
    assert torch.isfinite(imp_nf).all(), "non-finite expert must be excluded from the average"
    assert abs(float(imp_nf.mean()) - 2.5) < 1e-5, "finite experts still averaged"
    # dense path and fallback
    d = {"mlp.down_proj": nn.Linear(H, H)}
    d["mlp.down_proj"].register_buffer("o_norm", torch.arange(H).float())
    assert _block_importance(d, H, "cpu")[1].item() == 1.0
    assert bool((_block_importance({"x": nn.Linear(H, H)}, H, "cpu") == 1).all()), "uniform fallback"


def test_resume_config_fingerprint():
    base = {"model_id": "x", "bits": 1.0, "seqlen": 2048, "admm_type": "nanoquant",
            "num_calib_samples": 128}
    assert config_fingerprint(base) == config_fingerprint(dict(base))
    changed = dict(base); changed["bits"] = 0.5
    assert config_fingerprint(base) != config_fingerprint(changed)


def test_num_experts_detection():
    class C: pass
    a = C(); a.num_local_experts = 8
    b = C(); b.num_experts = 64
    c = C(); c.n_routed_experts = 256
    d = C()
    assert num_experts_of(a) == 8 and num_experts_of(b) == 64 and num_experts_of(c) == 256
    assert num_experts_of(d) is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
