"""Stage 4 CPU integration checks, including the shipped JSONL and frozen sources."""

from collections import Counter
from dataclasses import replace
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models

from meiiie import build_multitask_rlvr as data, kaggle_train_60m as trainer, post_train as stage
from meiiie.config import MeiiieConfig
from meiiie.model import MeiiieV2, expand_engram_state_dict


@pytest.fixture(scope="module")
def rows():
    return data.read_rows(data.DATA)


def tiny(vocab=61, buckets=31):
    torch.manual_seed(73)
    cfg = MeiiieConfig(vocab_size=vocab, d_model=32, n_layers=2, n_heads=4, n_kv_heads=2,
                       ffn_hidden=48, engram_dim=8, engram_buckets=buckets, max_seq_len=64)
    model = MeiiieV2(cfg).eval()
    with torch.no_grad():
        model.engram.mem_proj.weight.normal_(0, 0.2)
    return model


def toy_policy(rows):
    selected = [next(r for r in rows if r["task_type"] == t) for t in ("luc_bat", "math", "format", "grounded")]
    tokens = ["<pad>", "<unk>", "<|end|>", "<eos>"]
    tokens.extend(stage.rlvr_prompt_text(r) for r in selected)
    tokens.extend(r["reference"] for r in selected)
    # Each gold completion is representable in a one-token rollout on the tiny vocabulary.
    vocab = {t: i for i, t in enumerate(tokens)}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    return selected, tok, tiny(len(vocab))


def test_routing_and_legacy(rows):
    selected, _, _ = toy_policy(rows)
    for r in selected:
        assert stage.rlvr_passed(r, r["reference"], stage.rlvr_reward(r, r["reference"]))
        assert stage.rlvr_reward(r, data.wrong_answer(r)) < 0
    poem = selected[0]
    legacy = {"prefix": poem["prompt"], "lines": 2}
    assert stage.rlvr_prompt_text(legacy) == stage.rlvr_prompt_text(poem)
    assert stage.rlvr_reward(legacy, poem["reference"]) == stage.rlvr_reward(poem, poem["reference"])
    for bad in (poem["prompt"].upper(), "\n".join([poem["reference"].splitlines()[0]] * 2)):
        assert stage.rlvr_reward(legacy, bad) == -1.0
    math = dict(task_type="math", prompt="Kết quả?", spec=dict(answer=3.25, tol=0.01))
    assert stage.rlvr_reward(math, "3,26") == 1.0
    assert stage.rlvr_reward(math, "3,27") < 0
    grounded = dict(task_type="grounded", prompt="Ai ký?", spec={"passage": "Dung ký giấy nhận.", "answer": "Dung"},
                    messages=[{"role": "user", "content": "Ai ký?"}])
    assert "Dung ký giấy nhận.\n\nAi ký?" in stage.rlvr_prompt_text(grounded)
    assert stage.rlvr_reward(grounded, "Dung") == 1
    assert stage.rlvr_reward(grounded, grounded["spec"]["passage"]) == -1


@pytest.mark.parametrize("constraint,good,bad", [
    ({"exact_bullets": 2}, "- Bút\n- Vở", "- Bút\nLời kết"),
    ({"exact_sentences": 2}, "Trời mưa. Bé ngủ.", "Trời mưa."),
    ({"min_words": 2, "max_words": 3}, "Hoa nở", "Hoa xưa nay đã tàn"),
    ({"required_keywords": ["sen"]}, "Bông sen trắng", "sensor"),
    ({"forbidden_words": ["lúa"]}, "Cánh đồng", "Ruộng lúa"),
])
def test_format_contracts(constraint, good, bad):
    r = dict(task_type="format", prompt="Viết theo yêu cầu.", spec=constraint)
    assert stage.rlvr_reward(r, good) == 1
    assert stage.rlvr_reward(r, bad) == -1


@pytest.mark.parametrize("seed,tasks", [(4, {"math", "format"}), (6, {"luc_bat", "grounded"})])
def test_two_real_rollout_updates(rows, seed, tasks):
    selected, tok, model = toy_policy(rows)
    before = model.embed.weight.detach().clone()
    losses = []
    compute = stage.grpo_loss

    def capture(*args, **kwargs):
        loss, metrics = compute(*args, **kwargs)
        losses.append(loss.detach())
        return loss, metrics

    with patch.object(stage, "grpo_loss", side_effect=capture), \
         patch.object(model, "forward_step", wraps=model.forward_step) as cached:
        report = stage.run_grpo(model, tok, selected, torch.device("cpu"), steps=2, group_size=96,
                                max_new_tokens=1, seed=seed, lr=0.002, kl_coef=0.1)
    assert cached.call_count == 2
    assert report["skipped_zero_adv"] == 0 and set(report["per_task"]) == tasks
    for result in report["per_task"].values():
        assert result["rollouts"] == 96 and 0 < result["pass_rate"] < 1
    assert len(losses) == 2 and torch.isfinite(torch.stack(losses)).all()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)
    assert not torch.equal(before, model.embed.weight)


def test_two_mixed_group_updates_lower_fixed_objective(rows):
    selected, tok, model = toy_policy(rows)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0)

    def objective():
        losses = []
        for r in selected:
            prompt = tok.token_to_id(stage.rlvr_prompt_text(r))
            targets = torch.tensor([[tok.token_to_id(r["reference"])], [tok.token_to_id("<unk>")]])
            rewards = torch.tensor([stage.rlvr_reward(r, r["reference"]), stage.rlvr_reward(r, "<unk>")])
            inp, mask = torch.full_like(targets, prompt), torch.ones_like(targets)
            loss, _ = stage.grpo_loss(model, inp, targets, mask, rewards)
            lp = stage.per_token_logp(model, inp, targets)
            torch.testing.assert_close(loss, -((rewards - rewards.mean()) * lp[:, 0]).mean())
            losses.append(loss)
        return torch.stack(losses).mean()

    first = objective().item()
    for _ in range(2):
        opt.zero_grad()
        objective().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    assert objective().item() < first


@pytest.mark.parametrize("flag", ["--data", "--rlvr-file", "--luc-bat-file", "--prompts-file"])
def test_grpo_cli_aliases(rows, flag, tmp_path, monkeypatch):
    selected, tok, model = toy_policy(rows)
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps(selected[1]) + "\n", encoding="utf8")
    tok.save(str(tmp_path / "tokenizer.json"))
    torch.save({"config": model.cfg.to_dict(), "model": model.state_dict()}, tmp_path / "input.pt")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["post_train", "--stage", "grpo", flag, str(source),
                                     "--tokenizer", str(tmp_path / "tokenizer.json"),
                                     "--checkpoint", str(tmp_path / "input.pt"), "--steps", "1",
                                     "--no-use-kv-cache", "--output-dir", str(tmp_path)])
    stage.main()
    report = json.loads((tmp_path / "grpo_report.json").read_text(encoding="utf8"))
    assert report["per_task"]["math"]["rollouts"] == 4 * (1 + report["dynamic_resamples"])
    assert torch.load(tmp_path / "meiiie_grpo.pt", weights_only=False)["stage"] == "grpo"


def test_nonfinite_reward_and_gradient_fail_before_update(rows):
    selected, tok, model = toy_policy(rows)
    before = model.embed.weight.detach().clone()
    for broken in ("reward", "gradient"):
        guard = (patch.object(stage, "rlvr_reward", return_value=float("nan")) if broken == "reward"
                 else model.embed.weight.register_hook(lambda g: g * float("nan")))
        with guard, pytest.raises(RuntimeError, match="(?i)non.?finite"):
            stage.run_grpo(model, tok, selected, torch.device("cpu"), steps=1, group_size=96, max_new_tokens=1)
        assert torch.equal(before, model.embed.weight)


@pytest.mark.parametrize("factor", [2, 3])
@torch.no_grad()
def test_expansion_exact_in_both_paths(factor):
    old = tiny(buckets=16384)
    new = MeiiieV2(replace(old.cfg, engram_buckets=factor * 16384)).eval()
    new.load_state_dict(expand_engram_state_dict(old.state_dict(), 16384, factor * 16384))
    ids = torch.randint(0, old.cfg.vocab_size, (3, 13))
    ids[0, 4] = old.cfg.eos_token_id
    hashes = ((ids[:, :-1] * 1000003) ^ (ids[:, 1:] * 9176)) % new.cfg.engram_buckets
    assert (hashes >= old.cfg.engram_buckets).any()
    for docs in (False, True):
        full = old(ids, respect_doc_boundaries=docs)["logits"]
        assert (full - new(ids, respect_doc_boundaries=docs)["logits"]).abs().max().item() == 0.0
        old_cache = new_cache = None
        parts = []
        for chunk in [ids[:, :5], *ids[:, 5:].split(1, dim=1)]:
            a, old_cache = old.forward_step(chunk, old_cache, respect_doc_boundaries=docs)
            b, new_cache = new.forward_step(chunk, new_cache, respect_doc_boundaries=docs)
            assert (a - b).abs().max().item() == 0.0
            parts.append(a)
        torch.testing.assert_close(torch.cat(parts, dim=1), full, atol=1e-6, rtol=1e-5)
    torch.manual_seed(1)
    expected = old.generate(ids, max_new_tokens=8, use_cache=False, temperature=1, top_p=1)
    torch.manual_seed(1)
    assert torch.equal(old.generate(ids, max_new_tokens=8, temperature=1, top_p=1), expected)


def test_bad_bucket_expansions():
    sd = tiny().state_dict()
    for old, new in ((31, 30), (31, 31), (31, 63), (30, 60), (0, 62)):
        with pytest.raises(ValueError):
            expand_engram_state_dict(sd, old, new)
    with pytest.raises(ValueError, match="no Engram"):
        expand_engram_state_dict({}, 31, 62)


def test_weights_only_cli_expansion(tmp_path, monkeypatch):
    model = tiny()
    source = tmp_path / "source.pt"
    torch.save(dict(model=model.state_dict(), config=model.cfg.to_dict()), source)
    tokens = tmp_path / "tokens.bin"
    (np.arange(256, dtype="uint16") % model.cfg.vocab_size).tofile(tokens)
    out = tmp_path / "trained"
    monkeypatch.setattr(trainer, "setup_distributed", lambda: (0, 1, 0, torch.device("cpu")))
    args = ["trainer", "--train-bin", str(tokens), "--output-dir", str(out), "--seq-len", "8",
            "--micro-batch", "1", "--grad-accum", "1", "--max-steps", "1",
            "--init-from-weights", str(source), "--expand-engram-buckets", "62"]
    monkeypatch.setattr(sys, "argv", args)
    trainer.main()
    ckpt = torch.load(out / "latest.pt", weights_only=False)
    assert ckpt["step"] == 1 and ckpt["config"]["engram_buckets"] == 62
    assert ckpt["model"]["engram.table.weight"].shape == (62, 8)
    resume_args = args[:args.index("--init-from-weights")]
    resume_args[resume_args.index("--max-steps") + 1] = "2"
    monkeypatch.setattr(sys, "argv", resume_args + ["--resume", str(out / "latest.pt")])
    trainer.main()
    resumed = torch.load(out / "latest.pt", weights_only=False)
    assert resumed["step"] == resumed["train_cursor"] == 2
    assert resumed["config"]["engram_buckets"] == 62


def test_shipped_data_against_frozen_benchmarks(rows):
    report = json.loads(data.MANIFEST.read_text(encoding="utf8"))
    assert data.sha256(data.DATA.read_bytes()).hexdigest() == report["sha256"]
    assert Counter(r["task_type"] for r in rows) == {"luc_bat": 428, "math": 275, "format": 220, "grounded": 220}
    assert Counter(r["spec"]["unanswerable"] for r in rows if r["task_type"] == "grounded") == {True: 110, False: 110}
    pool = data.read_rows(data.OUT / report["poetry_source"])
    assert [(r["source_id"], r["prompt"]) for r in rows if r["task_type"] == "luc_bat"] == [
        (r["id"], r["prefix"]) for r in pool]
    for task, filename in [("math", "math_logic_vn_v1"), ("grounded", "vn_wiki_fact_qa_v1")]:
        train = {(r["family_id"], r["messages"][0]["content"]) for r in data.read_rows(data.ASTRA / (filename + ".jsonl"))}
        sourced = [r for r in rows if r["task_type"] == task and "family_id" in r]
        assert len(sourced) == (275 if task == "math" else 110)
        assert all((r["family_id"], r["source_prompt"]) in train for r in sourced)
    suites = data.frozen_fields()
    check = data.overlap_checker(suites)
    counts = data.validate(rows, suites, check)
    # The v1 release predates these eval packs. Preserve its recorded checks
    # and require zero text and family hits for the new holdouts as well.
    from meiiie.sft_v65_audit import PACKS
    extra = {f"eval_{name}{suffix}": 0 for name in PACKS for suffix in ("", "_families")}
    expected = report["overlaps"] | extra
    assert expected.items() <= counts.items() and not any(counts.values())
    for name, frozen in suites.items():
        prompt = next(iter(frozen))
        assert name in check({"prompt": prompt, "spec": {}})
