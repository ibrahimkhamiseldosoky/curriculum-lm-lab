"""Stage 2 model tests: shapes, gradients, parameter count, causal mask, checkpointing."""
from __future__ import annotations

import math

import torch
import pytest

from curriculum_lab.config import ROOT, load_yaml
from curriculum_lab.model.attention import CausalSelfAttention
from curriculum_lab.model.transformer import GPT, GPTConfig
from curriculum_lab.samplers import ShuffledSampler, build_sampler
from curriculum_lab.training.checkpoint import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from curriculum_lab.training.optimizer import build_optimizer


def tiny_config(**overrides) -> GPTConfig:
    base = dict(vocab_size=64, n_layer=2, n_head=2, n_embd=32, mlp_dim=64, context_length=16, dropout=0.0, bias=False)
    base.update(overrides)
    return GPTConfig(**base)


def fresh_model(cfg: GPTConfig, seed: int = 0) -> GPT:
    model = GPT(cfg)
    model.init_weights(generator=torch.Generator().manual_seed(seed))
    return model


def test_project_model_config_parameter_count():
    model_yaml = load_yaml(ROOT / "configs" / "model.yaml")
    cfg = GPTConfig.from_dict(model_yaml)
    assert (cfg.n_layer, cfg.n_head, cfg.n_embd, cfg.mlp_dim, cfg.context_length) == (6, 5, 320, 1280, 512)
    assert cfg.head_dim == 64
    model = GPT(cfg)
    # embeddings (tied input/output) + 6 * (attn 4*C^2 + mlp 2*C*M) + final LayerNorm
    expected = (
        cfg.vocab_size * cfg.n_embd
        + cfg.context_length * cfg.n_embd
        + cfg.n_layer * (4 * cfg.n_embd * cfg.n_embd + 2 * cfg.n_embd * cfg.mlp_dim + 4 * cfg.n_embd)
        + 2 * cfg.n_embd
    )
    assert model.num_parameters() == expected
    assert model.num_parameters() == 10_104_960
    assert 9_000_000 <= model.num_parameters() <= 11_000_000
    assert model.num_parameters(exclude_embeddings=True) == expected - cfg.vocab_size * cfg.n_embd - cfg.context_length * cfg.n_embd
    # tied weights share storage
    assert model.lm_head.weight is model.wte.weight
    assert sum(1 for _ in model.parameters()) == len(list(model.parameters()))
    unique = {id(p) for p in model.parameters()}
    assert sum(model.get_parameter(n).numel() for n in dict(model.named_parameters())) == expected
    assert len(unique) == len(list(model.named_parameters()))


def test_forward_shapes_and_loss():
    cfg = tiny_config()
    model = fresh_model(cfg)
    ids = torch.randint(0, cfg.vocab_size, (3, 16))
    targets = torch.randint(0, cfg.vocab_size, (3, 16))
    logits, loss = model(ids, targets)
    assert logits.shape == (3, 16, cfg.vocab_size)
    assert loss.ndim == 0
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), targets.reshape(-1))
    assert torch.allclose(loss, expected)
    with pytest.raises(ValueError):
        model(torch.zeros(1, cfg.context_length + 1, dtype=torch.long))


def test_all_parameters_receive_gradients():
    cfg = tiny_config()
    model = fresh_model(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    _, loss = model(ids, ids)
    loss.backward()
    named = {n: p for n, p in model.named_parameters()}
    for name, p in named.items():
        assert p.grad is not None, f"no gradient for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient for {name}"
        assert p.grad.abs().sum() > 0, f"zero gradient for {name}"
    # tied output head: gradient arrives through the shared weight
    assert named["wte.weight"].grad.abs().sum() > 0


def test_causal_mask_blocks_future_tokens():
    cfg = tiny_config()
    model = fresh_model(cfg, seed=3)
    model.eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    cut = 7
    changed = ids.clone()
    changed[:, cut:] = (changed[:, cut:] + 1) % cfg.vocab_size
    with torch.no_grad():
        logits_a, _ = model(ids)
        logits_b, _ = model(changed)
    # positions before `cut` must not depend on tokens at or after `cut`
    assert torch.allclose(logits_a[:, :cut], logits_b[:, :cut], atol=1e-6)
    # positions at/after `cut` do depend on the future/own tokens
    assert not torch.allclose(logits_a[:, cut:], logits_b[:, cut:], atol=1e-6)

    # The attention buffer itself: upper triangle (j > i) is masked out.
    attn = CausalSelfAttention(n_embd=32, n_head=2, head_dim=16, context_length=16)
    mask = attn.causal_mask[0, 0]
    assert mask.shape == (16, 16)
    assert torch.equal(mask, torch.tril(torch.ones(16, 16, dtype=torch.bool)))
    assert not mask.triu(diagonal=1).any()
    # And a manual reference attention with the same weights agrees with forward.
    x = torch.randn(1, 16, 32)
    attn.eval()
    with torch.no_grad():
        out = attn(x)
        qkv = attn.qkv(x).view(1, 16, 3, 2, 16).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = q @ k.transpose(-2, -1) / math.sqrt(16)
        scores = scores.masked_fill(~torch.tril(torch.ones(16, 16, dtype=torch.bool)), float("-inf"))
        ref = (torch.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(1, 16, 32)
        ref = attn.proj(ref)
    assert torch.allclose(out, ref, atol=1e-5)


def test_initialization_is_deterministic_per_seed():
    cfg = tiny_config()
    m1, m2, m3 = GPT(cfg), GPT(cfg), GPT(cfg)
    m1.init_weights(generator=torch.Generator().manual_seed(101))
    m2.init_weights(generator=torch.Generator().manual_seed(101))
    m3.init_weights(generator=torch.Generator().manual_seed(202))
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), n1
    any_diff = any(not torch.equal(p1, p3) for p1, p3 in zip(m1.parameters(), m3.parameters()))
    assert any_diff
    # residual projections use the scaled std
    std = m1.blocks[0].attn.proj.weight.std().item()
    expected = cfg.init_std / math.sqrt(2 * cfg.n_layer)
    assert abs(std - expected) / expected < 0.35


def test_tied_weights_are_initialized_once():
    cfg = tiny_config(tie_weights=True)
    calls = []
    orig = torch.nn.init.normal_

    def recording_normal_(tensor, *args, **kwargs):
        calls.append(id(tensor))
        return orig(tensor, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(torch.nn.init, "normal_", recording_normal_)
        model = GPT(cfg)
        construction_calls = list(calls)
        calls.clear()  # count only the deterministic run init
        model.init_weights(generator=torch.Generator().manual_seed(0))
    assert model.lm_head.weight is model.wte.weight
    # Construction: each Embedding gets one default init plus one _init_weights_basic
    # pass. The shared LM head must not add a third pass to wte.
    assert construction_calls.count(id(model.wte.weight)) == construction_calls.count(id(model.wpe.weight))
    # Run init: the tied matrix is drawn exactly once from the seeded generator.
    assert calls.count(id(model.wte.weight)) == 1
    # The only intentional second passes are the scaled residual projections.
    allowed = {id(b.attn.proj.weight) for b in model.blocks} | {id(b.mlp.c_proj.weight) for b in model.blocks}
    duplicates = {t for t in calls if calls.count(t) > 1}
    assert duplicates <= allowed, "a non-residual weight was initialized more than once"


def test_checkpoint_roundtrip_restores_model_optimizer_sampler_and_rng(tmp_path):
    cfg = tiny_config()
    model_cfg = load_yaml(ROOT / "configs" / "model.yaml")
    training_cfg = {"optimizer": {"name": "adamw", "lr": 1e-3, "betas": [0.9, 0.95], "eps": 1e-8, "weight_decay": 0.1}}
    torch.manual_seed(0)
    model = fresh_model(cfg, seed=7)
    optimizer = build_optimizer(model, training_cfg)
    sampler = build_sampler({"type": "shuffled"}, num_examples=50, seed=11)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(ids, ids)
    loss.backward()
    optimizer.step()

    sampler.next_ids(7)
    torch.manual_seed(999)
    payload = {
        "version": 1,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "sampler": sampler.state_dict(),
        "rng": capture_rng_state(),
        "step": 1,
        "tokens_seen": 32,
    }
    path = save_checkpoint(tmp_path / "ckpt.pt", payload)
    assert path.exists() and not (tmp_path / "ckpt.pt.tmp").exists()

    model2 = fresh_model(cfg, seed=12345)
    optimizer2 = build_optimizer(model2, training_cfg)
    sampler2 = build_sampler({"type": "shuffled"}, num_examples=50, seed=999)
    ckpt = load_checkpoint(path, map_location="cpu")
    model2.load_state_dict(ckpt["model"])
    optimizer2.load_state_dict(ckpt["optimizer"])
    sampler2.load_state_dict(ckpt["sampler"])
    restore_rng_state(ckpt["rng"])
    assert ckpt["step"] == 1 and ckpt["tokens_seen"] == 32

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), model2.named_parameters()):
        assert torch.equal(p1, p2), n1
    with torch.no_grad():
        model.eval()
        model2.eval()
        a, _ = model(ids)
        b, _ = model2(ids)
    assert torch.allclose(a, b)
    # optimizer state restored (exp_avg matches)
    s1 = optimizer.state[list(model.parameters())[0]]["exp_avg"]
    s2 = optimizer2.state[list(model2.parameters())[0]]["exp_avg"]
    assert torch.equal(s1, s2)
    # restored RNG stream is reproducible
    restore_rng_state(ckpt["rng"])
    draw1 = torch.randn(5)
    restore_rng_state(ckpt["rng"])
    draw2 = torch.randn(5)
    assert torch.equal(draw1, draw2)
    # sampler stream continues identically
    assert (sampler.next_ids(30) == sampler2.next_ids(30)).all()
