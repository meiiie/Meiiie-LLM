"""Executable repository hygiene invariants (replaces prose rules per @poteto)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from meiiie.config import PRESETS, get_preset

ROOT = Path(__file__).resolve().parent.parent

CORE_LINT_TARGETS = [
    "meiiie/run_muloco_worker.py",
    "meiiie/muloco_drive_sync.py",
    "meiiie/model.py",
    "meiiie/elasto_canon.py",
    "meiiie/model_v5.py",
    "meiiie/dialogue_hygiene.py",
    "meiiie/optim.py",
    "meiiie/triton_ops.py",
    "meiiie/config.py",
    "meiiie/train.py",
    "meiiie/post_train.py",
    "meiiie/verifiers_vn.py",
    "meiiie/build_sft_v11.py",
    "meiiie/build_pillar23_packs.py",
    "meiiie/run_pillar23_pipeline.py",
    "meiiie/eval_cross_lab_arena.py",
    "meiiie/eval_meiiie_vs_qwen35_suite.py",
    "meiiie/kaggle_train_60m.py",
    "scripts/colab_multi.py",
    "tests/test_elasto_canon.py",
    "tests/test_model_v5.py",
    "tests/test_dialogue_hygiene.py",
    "tests/test_tokenizer_contracts.py",
    "tests/test_pstack_root_cause_fixes.py",
    "tests/test_post_train_contracts.py",
    "tests/test_repo_hygiene.py",
]


def test_raw_vietnamese_backbone_is_intact() -> None:
    """Protect read-only 132-shard VTSNLP Parquet corpus from accidental deletion."""
    raw_dir = ROOT / "data" / "vietnamese_curated_postfilter_v3_3_exact_dedup_v1" / "data"
    assert raw_dir.is_dir(), f"Missing protected raw corpus directory: {raw_dir}"
    shards = list(raw_dir.glob("*.parquet"))
    assert len(shards) >= 132, f"Expected >=132 protected Parquet shards, found {len(shards)}"


def test_root_agent_instructions_stay_concise_and_emdash_free() -> None:
    """Prevent context-window bloat and em-dash drift in root agent docs."""
    agents_md = ROOT / "AGENTS.md"
    claude_md = ROOT / "CLAUDE.md"
    assert agents_md.is_file() and claude_md.is_file()

    agents_bytes = agents_md.stat().st_size
    claude_bytes = claude_md.stat().st_size
    assert agents_bytes <= 2800, f"AGENTS.md bloated to {agents_bytes} B (budget <= 2800 B)"
    assert claude_bytes <= 900, f"CLAUDE.md bloated to {claude_bytes} B (budget <= 900 B)"

    for doc in (agents_md, claude_md):
        text = doc.read_text(encoding="utf-8")
        assert "\u2014" not in text, f"Em-dash found in {doc.name}; keep prose clean"


def test_no_duplicate_skill_trees() -> None:
    """Forbid byte-for-byte duplicate .claude/skills alongside .agents/skills."""
    claude_skills = ROOT / ".claude" / "skills"
    assert not claude_skills.exists(), (
        ".claude/skills duplicates .agents/skills; keep a single lean skill root"
    )
    agents_skills = ROOT / ".agents" / "skills"
    assert (agents_skills / "karpathy-guidelines" / "SKILL.md").is_file()
    skill_files = list(agents_skills.rglob("SKILL.md"))
    assert len(skill_files) <= 3, (
        f"Too many workspace skills ({len(skill_files)}); prune unused skills that never open"
    )


def test_claude_settings_enforces_subagent_and_raw_data_locks() -> None:
    """Subagent ban and raw-data lock must remain mechanically enforced in .claude/settings.json."""
    settings_path = ROOT / ".claude" / "settings.json"
    assert settings_path.is_file()
    text = settings_path.read_text(encoding="utf-8")
    for token in ('"Agent"', '"Task"', '"Edit(./data/**)"', '"Write(./data/**)"'):
        assert token in text, f"Missing mandatory deny rule {token} in .claude/settings.json"


def test_no_orphaned_tmp_or_stage5_smoke_clutter_in_runs() -> None:
    """Fail if temporary scratch directories accumulate under runs/."""
    runs_dir = ROOT / "runs"
    if not runs_dir.exists():
        return
    leftovers = [
        p.name
        for p in runs_dir.iterdir()
        if p.name.startswith("tmp") or "stage5_smoke" in p.name or "stage5_locked_smoke" in p.name or "stage5_parallel_smoke" in p.name
    ]
    assert not leftovers, f"Orphaned clutter found in runs/: {sorted(leftovers)}"


def test_config_presets_are_valid_executable_source_of_truth() -> None:
    """Presets in meiiie/config.py replace hand-maintained architecture tables."""
    for name in ("meiiie-micro", "meiiie-60m", "meiiie-160m", "meiiie-500m", "meiiie-1b", "meiiie-1b-v4"):
        assert name in PRESETS
        cfg = get_preset(name)
        assert cfg.d_model % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        assert cfg.engram_buckets > 0


def test_core_modules_pass_ruff_lint() -> None:
    """Enforce zero ruff lint/bug errors across core training, MuLoCo sync, eval, and test modules."""
    ruff_bin = shutil.which("ruff")
    cmd = [ruff_bin] if ruff_bin else [sys.executable, "-m", "ruff"]
    proc = subprocess.run(
        [*cmd, "check", "--config", str(ROOT / "ruff.toml"), *[str(ROOT / rel) for rel in CORE_LINT_TARGETS]],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and "No module named ruff" in proc.stderr:
        return
    assert proc.returncode == 0, f"Ruff lint failed:\n{proc.stdout}\n{proc.stderr}"


def test_sft_v14_zero_template_poison_and_no_heldout_ise_leak() -> None:
    """Lock out poisoned synthetic multi-turn templates and held-out ISE names permanently."""
    from meiiie.build_sft_v14_soul import (
        BANNED_ASSISTANT_SUBSTRINGS,
        BANNED_SOURCES,
        GOLD_COMMONSENSE_RIDDLES,
        GOLD_MULTITURN_CONVERSATIONS,
        HELD_OUT_NAME_RE,
        build_ise_role_binding_rows,
    )

    assert "vn_multiturn_natural_synth_v81" in BANNED_SOURCES
    ise_rows = build_ise_role_binding_rows()
    assert sum(1 for r in ise_rows if r["source"] == "sft_v14_ise_role_binding") == 64
    for r in ise_rows:
        joined = " ".join(m["content"] for m in r["messages"])
        assert not HELD_OUT_NAME_RE.search(joined), f"Held-out ISE name leaked: {joined[:120]}"

    for conv in (*GOLD_MULTITURN_CONVERSATIONS, *GOLD_COMMONSENSE_RIDDLES):
        for m in conv:
            if m["role"] == "assistant":
                cl = m["content"].lower()
                for bad in BANNED_ASSISTANT_SUBSTRINGS:
                    assert bad not in cl, f"Banned template leaked in gold SFT v14: {bad}"

