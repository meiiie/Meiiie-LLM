"""CPU regressions for the Meiiie incremental decoder and a local SFT benchmark."""

import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pytest
import torch

from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2


@pytest.fixture
def make_model():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield _make_model
    finally:
        torch.set_num_threads(threads)


def _make_model(seed, **overrides):
    torch.manual_seed(seed)
    config = dict(vocab_size=113, d_model=96, n_heads=12, n_kv_heads=4,
                  n_layers=5, ffn_hidden=128, max_seq_len=32, engram_buckets=127,
                  engram_dim=24, attnres_block_size=2)
    model = MeiiieV2(MeiiieConfig(**(config | overrides))).eval()
    # At initialization several mixers are exact identities or use uniform weights.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if any(s in name for s in ("canon_", "smear.", "engram.", ".query", "val_res_lambda")):
                param.normal_(0, 0.2)
    return model


@pytest.mark.parametrize("batch,prefill", [(1, 1), (1, 7), (4, 2), (4, 6)])
@pytest.mark.parametrize("respect_docs", [True, False])
@torch.no_grad()
def test_prefill_and_decode_logits(make_model, batch, prefill, respect_docs):
    model = make_model(100 * batch + prefill)
    ids = torch.randint(4, model.cfg.vocab_size, (batch, 15))
    for row in range(batch):
        ids[row, prefill - 1] = model.cfg.eos_token_id
        ids[row, prefill + row + 1] = model.cfg.eos_token_id
    expected = model(ids)["logits"] if respect_docs else model(ids, respect_doc_boundaries=False)["logits"]
    logits, cache = model.forward_step(ids[:, :prefill], respect_doc_boundaries=respect_docs)
    pieces = [logits]
    for pos in range(prefill, ids.size(1)):
        logits, cache = model.forward_step(ids[:, pos:pos+1], cache, respect_doc_boundaries=respect_docs)
        pieces.append(logits)
        assert torch.equal(cache.prev_ids, ids[:, pos-1:pos+1])
        assert torch.equal(cache.prev_embed, model.embed(ids[:, pos:pos+1]))
        for layer in cache.layers:
            assert layer.key.shape == layer.value.shape == (batch, 4, pos + 1, 8)
            assert layer.canon_attn.shape == layer.canon_mlp.shape == (batch, 3, 96)
    diff = (expected - torch.cat(pieces, dim=1)).abs().max().item()
    assert diff < 1e-4, diff


@pytest.mark.parametrize("respect_docs", [True, False])
@torch.no_grad()
def test_cached_chunks_without_optional_mixers(make_model, respect_docs):
    model = make_model(37, use_attnres=False, use_canon=False, use_smear_gate=False,
                       use_engram=False, use_qk_norm=False, use_value_residual=False,
                       n_kv_heads=12, mlp_type="relu2", logit_softcap=0)
    ids = torch.randint(0, model.cfg.vocab_size, (4, 11))
    ids[1, 5] = model.cfg.eos_token_id
    _, cache = model.forward_step(ids[:, :3], respect_doc_boundaries=respect_docs)
    actual, _ = model.forward_step(ids[:, 3:], cache, respect_doc_boundaries=respect_docs)
    expected = model(ids, respect_doc_boundaries=respect_docs)["logits"][:, 3:]
    assert (expected - actual).abs().max().item() < 1e-4


@pytest.mark.parametrize("batch", [1, 4])
def test_greedy_stop_and_repetition_penalty(make_model, batch):
    model = make_model(16)
    prompt = torch.randint(5, model.cfg.vocab_size, (batch, 6))
    # Pick a stop ID reached by this model so the stop branch actually fires.
    options = dict(max_new_tokens=9, temperature=0, repetition_penalty=1.15, eos_token_id=0)
    baseline = model.generate(prompt, **options, use_cache=False)
    stop = baseline[0, prompt.size(1)].item()
    for stop_ids in ([], [stop]):
        expected = model.generate(prompt, **options, stop_token_ids=stop_ids, use_cache=False)
        actual = model.generate(prompt, **options, stop_token_ids=stop_ids, use_cache=True)
        assert torch.equal(actual, expected)
        if stop_ids:
            assert actual[0, prompt.size(1)] == stop
            assert (actual[0, prompt.size(1)+1:] == 0).all()


@pytest.mark.parametrize("loops,prompt_length,cached_chunks", [
    (2, 3, []), (1, 9, []), (1, 8, []), (1, 5, [5, 1, 1]),
])
def test_generate_fallback(make_model, loops, prompt_length, cached_chunks):
    model = make_model(9, max_seq_len=8, num_loops=loops)
    prompt = torch.randint(4, model.cfg.vocab_size, (1, prompt_length))
    options = dict(max_new_tokens=6, eos_token_id=-1, repetition_penalty=1.15)
    expected = model.generate(prompt, **options, use_cache=False)
    with patch.object(model, "forward_step", wraps=model.forward_step) as step:
        actual = model.generate(prompt, **options)
    assert [call.args[0].size(1) for call in step.call_args_list] == cached_chunks
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("respect_doc_boundaries", [False, True])
def test_static_preallocated_kv_cache_parity_and_zero_realloc(make_model, respect_doc_boundaries):
    """Static preallocated KVCache must match dynamic KVCache bit-for-bit with zero KV reallocation."""
    model = make_model(123, max_seq_len=32, num_loops=1)
    ids = torch.randint(4, model.cfg.vocab_size, (2, 14))
    if respect_doc_boundaries:
        ids[0, 5] = model.cfg.eos_token_id
    with torch.no_grad():
        dyn_logits, dyn_cache = model.forward_step(ids[:, :6], respect_doc_boundaries=respect_doc_boundaries)
        sta_logits, sta_cache = model.forward_step(
            ids[:, :6], respect_doc_boundaries=respect_doc_boundaries, max_cache_len=20
        )
        assert torch.allclose(sta_logits, dyn_logits, atol=1e-6, rtol=1e-5)
        k_ptrs = [lc.key.data_ptr() for lc in sta_cache.layers]
        v_ptrs = [lc.value.data_ptr() for lc in sta_cache.layers]
        for pos in range(6, ids.size(1)):
            tok = ids[:, pos : pos + 1]
            dyn_l, dyn_cache = model.forward_step(tok, dyn_cache, respect_doc_boundaries=respect_doc_boundaries)
            sta_l, sta_cache = model.forward_step(tok, sta_cache, respect_doc_boundaries=respect_doc_boundaries)
            assert torch.allclose(sta_l, dyn_l, atol=1e-6, rtol=1e-5)
            assert [lc.key.data_ptr() for lc in sta_cache.layers] == k_ptrs
            assert [lc.value.data_ptr() for lc in sta_cache.layers] == v_ptrs
            assert sta_cache.seq_len == pos + 1

    # Batched rollout parity (CISPO G=4 static KV buffer vs uncached full forward)
    prompt = ids[:1, :5]
    seeds = [11, 22, 33, 44]
    opts = dict(max_new_tokens=8, temperature=1.0, top_p=1.0, eos_token_id=-1, row_seeds=seeds)
    ref = model.generate_kv_batch(prompt, 4, use_cache=False, **opts)
    got = model.generate_kv_batch(prompt, 4, use_cache=True, **opts)
    assert torch.equal(got, ref)


def test_sft_v5_cpu_benchmark():
    """Run with pytest -s to see rates. Set MEIIIE_BENCH_REPEATS for repeated pairs."""
    root = Path(__file__).resolve().parents[1]
    checkpoint = root / "runs/meiiie_160m_v2_a100/meiiie_sft_v5.pt"
    if not checkpoint.is_file():
        pytest.skip("local SFT v5 checkpoint unavailable")
    from tokenizers import Tokenizer
    from meiiie.chat_studio import _load_model

    model, _ = _load_model(checkpoint, torch.device("cpu"))
    tokenizer = Tokenizer.from_file(str(root / f"assets/tokenizers/vn-bpe-{model.cfg.vocab_size}-v2/tokenizer.json"))
    prompt = torch.tensor([tokenizer.encode(
        "<|tanvan|>Chiều xuống, bà tôi ngồi bên cửa sổ nhìn ra vườn. "
        "Cơn mưa vừa tạnh, trên lá vẫn còn những giọt nước trong veo.",
        add_special_tokens=False,
    ).ids])
    options = dict(temperature=0, repetition_penalty=1.15, eos_token_id=-1)
    with torch.no_grad():
        expected_logits = model(prompt, respect_doc_boundaries=False)["logits"]
        prefix, cache = model.forward_step(prompt[:, :-3], respect_doc_boundaries=False)
        pieces = [prefix]
        for token in prompt[:, -3:].split(1, dim=1):
            logits, cache = model.forward_step(token, cache, respect_doc_boundaries=False)
            pieces.append(logits)
        diff = (torch.cat(pieces, dim=1) - expected_logits).abs().max().item()
        assert diff < 1e-4, diff
        print(f"Checkpoint prompt max_abs_diff={diff:.8g}", flush=True)
    rates = {False: [], True: []}
    for cached in rates:
        model.generate(prompt, max_new_tokens=2, use_cache=cached, **options)
    for _ in range(int(os.environ.get("MEIIIE_BENCH_REPEATS", 1))):
        for cached in rates:
            start = perf_counter()
            result = model.generate(prompt, max_new_tokens=64, use_cache=cached, **options)
            elapsed = perf_counter() - start
            assert result.size(1) - prompt.size(1) == 64
            rates[cached].append(64 / elapsed)
            if cached:
                assert torch.equal(expected, result)
            else:
                expected = result
            print(f"use_cache={cached} {elapsed:.3f} s, {64/elapsed:.2f} tok/s", flush=True)
    print(f"{model.count_parameters()['total']} params, {torch.get_num_threads()} CPU threads, "
          f"{prompt.size(1)} prompt + 64 generated, median speedup "
          f"{median(rates[True])/median(rates[False]):.2f}x")
