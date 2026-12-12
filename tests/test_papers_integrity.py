"""Deterministic Paper Integrity & Ground-Truth Cross-Check Contract (@poteto Layers 3 & 6).

Prevents LaTeX regressions, cross-paper figure contamination, broken references, missing
citations, non-ASCII/em-dash slips, or numeric drift between raw experiment JSONs and both
standalone A* manuscripts:
  - Paper 1: `paper/elastocanon_three_pillar_induction_2026.tex`
  - Paper 2: `paper/spectral_ridge_sleep_consolidation_2026.tex`
"""
from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER1 = ROOT / "paper" / "elastocanon_three_pillar_induction_2026.tex"
PAPER2 = ROOT / "paper" / "spectral_ridge_sleep_consolidation_2026.tex"


def _validate_latex_file(path: pathlib.Path) -> str:
    assert path.exists(), f"Missing manuscript: {path}"
    txt = path.read_text(encoding="utf-8")

    # 1. Pure ASCII, 0 em-dashes, 0 prose triple-dash em-dash ligatures
    non_ascii = [(i + 1, ch) for i, ch in enumerate(txt) if ord(ch) > 127]
    assert not non_ascii, f"{path.name} has non-ASCII chars: {non_ascii[:5]}"
    assert "\u2014" not in txt, f"{path.name} contains literal em-dash"
    prose_em = [ln.strip() for ln in txt.splitlines() if re.search(r"[A-Za-z}\)]---[A-Za-z\\]", ln)]
    assert not prose_em, f"{path.name} contains LaTeX prose em-dash '---': {prose_em[:3]}"

    # 2. Balanced LaTeX environments
    begins = re.findall(r"\\begin\{([^}]+)\}", txt)
    ends = re.findall(r"\\end\{([^}]+)\}", txt)
    assert sorted(begins) == sorted(ends), f"{path.name} environment mismatch: {len(begins)} vs {len(ends)}"

    # 3. Every \ref matches a \label and every \cite matches a \bibitem
    labels = set(re.findall(r"\\label\{([^}]+)\}", txt))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", txt))
    assert not (refs - labels), f"{path.name} missing labels for refs: {refs - labels}"

    bibs = set(re.findall(r"\\bibitem\{([^}]+)\}", txt))
    cites: set[str] = set()
    for grp in re.findall(r"\\cite\{([^}]+)\}", txt):
        for item in grp.split(","):
            cites.add(item.strip())
    assert not (cites - bibs), f"{path.name} missing bibitems for cites: {cites - bibs}"
    assert not (bibs - cites), f"{path.name} has uncited bibitems: {bibs - cites}"

    # 4. Every included figure exists on disk
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt)
    assert len(imgs) >= 3, f"{path.name} expected >= 3 figures, got {len(imgs)}"
    for img in imgs:
        assert (path.parent / img).exists(), f"{path.name} references missing image: {img}"

    # 5. Zero unescaped '&' outside tabular/align environments
    in_amp = False
    for ln_no, ln in enumerate(txt.splitlines(), 1):
        if re.search(r"\\begin\{(tabular|align)\*?\}", ln):
            in_amp = True
        if not in_amp:
            code_part = re.sub(r"(?<!\\)%.*$", "", ln)
            assert not re.search(r"(?<!\\)&", code_part), f"{path.name}:{ln_no} unescaped '&': {ln.strip()}"
        if re.search(r"\\end\{(tabular|align)\*?\}", ln):
            in_amp = False

    return txt


def test_both_astar_papers_latex_syntax_and_zero_cross_contamination() -> None:
    p1 = _validate_latex_file(PAPER1)
    p2 = _validate_latex_file(PAPER2)

    # Zero cross-contamination: Paper 1 embeds tokenizer Fig 9a only; Paper 2 embeds LOSRA Fig 9b only!
    assert "fig9a_vn_unified_32k_tokenizer.png" in p1
    assert "fig9b_losra" not in p1
    assert "fig9_vn_unified_32k_and_losra_proof.png" not in p1

    assert "fig9b_losra_theorem1_and_pareto.png" in p2
    assert "fig10_vn_rsa_1b_latent_pragmatics.png" in p2
    assert "fig9a_vn_unified" not in p2
    assert "fig9_vn_unified_32k_and_losra_proof.png" not in p2


def test_paper1_ground_truth_numbers_match_json() -> None:
    p1 = PAPER1.read_text(encoding="utf-8")

    # Verify exact Proposition 2 Token-SNR formula matches meiiie/model_v5.py (sigma_e * sqrt(2*d*L))
    assert r"\sigma_e \sqrt{2 d L}" in p1
    assert r"\begin{proof}" in p1

    # Verify tokenizer numbers match frozen VN-Unified-32k JSON audit
    tok_json = ROOT / "assets" / "tokenizers" / "vn-unified-32768-v5" / "tokenizer_audit_report.json"
    if tok_json.exists():
        audit = json.loads(tok_json.read_text(encoding="utf-8"))
        gen = audit["benchmarks_vs_vn_bpe_32k_v2"]["heldout_vn_general_1.16MB"]
        assert f"{gen['v5_bytes_per_tok']:.3f}" in p1  # 5.285
        assert f"+{gen['token_savings_pct']:.2f}\\%" in p1  # +9.70%
        assert f"{gen['bytes'] / 1e6:.2f}" in p1  # 1.51 MB exact UTF-8 size!

    # Verify 16L S4 KV reduction matches exact 5.08x (1024 / 201.48) if local run JSON exists
    f4b = ROOT / "runs" / "meiiie2_frontier_v4" / "blackwell_frontier4b_interleaved_fp8.json"
    if f4b.exists():
        d = json.loads(f4b.read_text(encoding="utf-8"))
        kv16 = d["part_b_s4_260m_interleaved"]["kv_32k_16l"]["kv_reduction_factor"]
        assert f"{kv16:.2f}" in p1  # 5.08


def test_paper2_ground_truth_numbers_match_json() -> None:
    p2 = PAPER2.read_text(encoding="utf-8")

    # Verify formal proofs present for both Proposition 1 and Theorem 1
    assert p2.count(r"\begin{proof}") >= 2

    # Verify Research #53 real-991M JSON matches Paper 2 verbatim
    r53_path = ROOT / "paper" / "results" / "research53_vn_rsa_1b_latent_geometry.json"
    assert r53_path.exists()
    r53 = json.loads(r53_path.read_text(encoding="utf-8"))
    base = r53["meiiie_1b_v4_base"]
    fin = r53["meiiie_ngo_1_2_final"]
    assert f"{base['peak_last_auroc']:.4f}" in p2  # 0.8967
    assert f"{base['peak_mean_auroc']:.4f}" in p2  # 0.9356
    assert f"{fin['peak_last_auroc']:.4f}" in p2   # 0.9022
    l14 = next(r for r in base["losra_real_1b_geometry"] if r["layer"] == 14)
    assert f"{l14['pass_energy_pct_slop']:.2f}\\%" in p2  # 3.35%

    # Verify 120-cycle Day-90 exact HardNull recall (69.11%) if local run JSON exists
    r45_path = ROOT / "runs" / "meiiie2_frontier_v5" / "sleep_120cycles_1200facts_results.json"
    if r45_path.exists():
        r45 = json.loads(r45_path.read_text(encoding="utf-8"))
        m4 = r45["methods"]["M4_Distributed_12L_Strict99_HardNull"]["cycles"]
        d90 = next(c for c in m4 if c["cycle"] == 90)
        assert f"{d90['cum_exact_pct']:.2f}\\%" in p2  # 69.11%
