"""Deterministic Paper Integrity & Reviewer-Audit Contract (@poteto Layers 3 & 6).

Prevents LaTeX regressions, cross-paper contamination, overclaimed theorems, invalid baseline
labels, broken references, missing citations, non-ASCII/em-dash slips, or numeric drift between
raw experiment JSONs and all three standalone A* manuscripts:
  - Paper 1: `paper/elastocanon_three_pillar_induction_2026.tex`
  - Paper 2: `paper/spectral_ridge_sleep_consolidation_2026.tex`
  - Paper 3: `paper/losra_literary_orthogonal_alignment_2026.tex`
"""
from __future__ import annotations

import json
import pathlib
import re

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
PAPER1 = ROOT / "paper" / "elastocanon_three_pillar_induction_2026.tex"
PAPER2 = ROOT / "paper" / "spectral_ridge_sleep_consolidation_2026.tex"
PAPER3 = ROOT / "paper" / "losra_literary_orthogonal_alignment_2026.tex"


def _validate_latex_file(path: pathlib.Path, *, min_imgs: int = 1) -> str:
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

    # 3. Every \ref matches a \label and every \cite matches a \bibitem (and no uncited bibitems)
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
    assert len(imgs) >= min_imgs, f"{path.name} expected >= {min_imgs} figures, got {len(imgs)}"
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


def test_all_three_astar_papers_latex_and_reviewer_integrity_guards() -> None:
    p1 = _validate_latex_file(PAPER1, min_imgs=3)
    p2 = _validate_latex_file(PAPER2, min_imgs=2)
    p3 = _validate_latex_file(PAPER3, min_imgs=3)

    # Zero figure cross-contamination across all 3 standalone papers
    assert "fig9a_vn_unified_32k_tokenizer.png" in p1
    assert "fig9b_losra" not in p1
    assert "fig9_vn_unified_32k_and_losra_proof.png" not in p1
    assert "fig9a_vn_unified" not in p2
    assert "fig9_vn_unified_32k_and_losra_proof.png" not in p2
    assert "fig14_r61_messy_multihop.png" in p2
    assert "fig13_r60_losra_isotropic_falsification.png" in p3
    assert "fig10_vn_rsa_1b_latent_pragmatics.png" in p3
    assert "fig15_r62_losra_grounded_dialogue.png" in p3
    assert "**" not in p3, "Paper 3 contains raw Markdown bold '**'"
    assert "R62_LIVE_SECTION_PLACEHOLDER" not in p3, "Paper 3 still has unpopulated R62 placeholder"

    # Paper 1 reviewer guardrails: no overclaimed Theorem 1 or unproven Token-SNR label
    assert "Fixed-Kernel Binding Horizon" not in p1
    assert "Local Convolutional Mixer Receptive-Field Horizon" in p1
    assert "Token-SNR" not in p1
    assert "SNR-fixed" not in p1
    assert "push-down automaton" not in p1
    assert "Initialization Residual-Branch Magnitude Ratio" in p1
    assert "ParallelElasto-2" in p1

    # Paper 2 reviewer guardrails: valid baseline labeling, 1.42 GiB offline memory disclosure, clean scope
    assert "B1_AlphaEdit" not in p2
    assert "B1\\_FrozenC0\\_NullProj\\_12L" in p2
    assert "cache\\_c" in p2
    assert "1.42" in p2
    assert "Scaling Law" not in p2
    assert "Repeat3x" in p2

    # Paper 3 reviewer guardrails: Theorem 1 scope caveat, matched-trace controls, candid failure disclosure
    assert "Scope Caveat" in p3
    assert "Isotropic\\_MatchedTrace" in p3
    assert "RandomBasis\\_IsoSpectrum" in p3
    assert "Candid Remaining Failures" in p3
    assert "1.418" in p3


def test_paper1_ground_truth_numbers_match_json() -> None:
    p1 = PAPER1.read_text(encoding="utf-8")
    assert r"\sigma_e \sqrt{2 d L}" in p1
    assert r"\begin{proof}" in p1
    assert "+39.21\\%" in p1

    tok_json = ROOT / "assets" / "tokenizers" / "vn-unified-32768-v5" / "tokenizer_audit_report.json"
    if tok_json.exists():
        audit = json.loads(tok_json.read_text(encoding="utf-8"))
        gen = audit["benchmarks_vs_vn_bpe_32k_v2"]["heldout_vn_general_1.16MB"]
        assert f"{gen['v5_bytes_per_tok']:.3f}" in p1
        assert f"+{gen['token_savings_pct']:.2f}\\%" in p1
        assert f"{gen['bytes'] / 1e6:.2f}" in p1

    f4b = ROOT / "runs" / "meiiie2_frontier_v4" / "blackwell_frontier4b_interleaved_fp8.json"
    if f4b.exists():
        d = json.loads(f4b.read_text(encoding="utf-8"))
        kv16 = d["part_b_s4_260m_interleaved"]["kv_32k_16l"]["kv_reduction_factor"]
        assert f"{kv16:.2f}" in p1

    p1_fals = ROOT / "paper" / "results" / "research55_paper1_falsification.json"
    if p1_fals.exists():
        pf = json.loads(p1_fals.read_text(encoding="utf-8"))
        assert f"{pf['A1_summary']['parallel']['g20']['outer_mean']:.2f}" in p1
        assert f"{pf['A1_summary']['stack']['g20']['outer_mean']:.2f}" in p1
        assert f"{pf['A2_summary']['parallel']['g20']['twin_both_mean']:.2f}" in p1
        assert f"{pf['A2_summary']['stack']['g20']['twin_both_mean']:.2f}" in p1
        assert "fig12_paper1_parallel_vs_stack_orderswap.png" in p1

    r59_path = ROOT / "paper" / "results" / "research59_paper1_nope32k_init_2x2.json"
    if r59_path.exists():
        r59 = json.loads(r59_path.read_text(encoding="utf-8"))
        c00 = next(c for c in r59["cells"] if not c["emb_scale"] and not c["post_norm_scale"])
        c10 = next(c for c in r59["cells"] if c["emb_scale"] and not c["post_norm_scale"])
        assert f"{c00['loss_curve']['s500']:.4f}" in p1
        assert f"{c10['loss_curve']['s500']:.4f}" in p1
        assert f"{c00['scores']['L32K_g12']:.2f}" in p1

    r63_path = ROOT / "paper" / "results" / "research63_meiiie2_v52_merged.json"
    if r63_path.exists():
        r63 = json.loads(r63_path.read_text(encoding="utf-8"))
        arms = r63["arms"]
        assert f"{arms['S0_Canon4_GDN1_FullPRoPE50']['macro_bpb']:.4f}" in p1
        assert f"{arms['S4_V5_Stack2_GDN2_Interleaved_Win512_NoPE']['macro_bpb']:.4f}" in p1
        assert f"{arms['S4_V5_Stack2_GDN2_Interleaved_Win512_NoPE']['py_val_bpb']:.4f}" in p1
        assert f"{arms['S5_V52_DualShiftStack_Win512_NoPE']['vn_val_bpb']:.4f}" in p1
        assert f"{arms['S6_V52_DualShiftStack_CrossLayerValRes']['macro_bpb']:.4f}" in p1

    r66_path = ROOT / "paper" / "results" / "research66_s4_r59_multiseed_260m_merged.json"
    if r66_path.exists():
        r66 = json.loads(r66_path.read_text(encoding="utf-8"))
        s60 = r66["summary_60m_3seed"]
        assert f"{s60['S0']['macro_bpb_mean']:.4f}" in p1
        assert f"{s60['S4']['macro_bpb_mean']:.4f}" in p1
        assert f"{s60['S4']['vn_bpb_mean']:.4f}" in p1
        j = r66["jobs"]
        assert f"{j['S0_260m_s42']['macro_bpb']:.4f}" in p1
        assert f"{j['S4_260m_s42']['macro_bpb']:.4f}" in p1
        assert f"{j['S4_260m_s42']['py_val_bpb']:.4f}" in p1


def test_paper2_ground_truth_numbers_match_json() -> None:
    p2 = PAPER2.read_text(encoding="utf-8")
    assert r"\begin{proof}" in p2

    r45_path = ROOT / "runs" / "meiiie2_frontier_v5" / "sleep_120cycles_1200facts_results.json"
    if r45_path.exists():
        r45 = json.loads(r45_path.read_text(encoding="utf-8"))
        m4 = r45["methods"]["M4_Distributed_12L_Strict99_HardNull"]["cycles"]
        d90 = next(c for c in m4 if c["cycle"] == 90)
        assert f"{d90['cum_exact_pct']:.2f}\\%" in p2

    r55_path = ROOT / "paper" / "results" / "research55_paper2_matched_300facts.json"
    if r55_path.exists():
        r55 = json.loads(r55_path.read_text(encoding="utf-8"))
        regs = r55["regimes"]
        assert f"{regs['C1_AlphaEdit_WithCacheC_12L']['exact_pct']:.2f}" in p2
        assert f"{regs['C2_SpectralRidge_1View_Repeat3x']['unseen_p1_pct']:.2f}" in p2
        assert f"{regs['C3_SpectralRidge_MultiView3x']['unseen_p1_pct']:.2f}" in p2
        assert f"{regs['C4_SpectralRidge_CrossFormat3x']['unseen_p1_pct']:.2f}" in p2
        assert f"{regs['C4_SpectralRidge_CrossFormat3x']['unseen_p2_pct']:.2f}" in p2
        assert "fig11_matched_300facts_crossformat_causal.png" in p2

    r61_path = ROOT / "paper" / "results" / "research61_messy_multihop_merged.json"
    if r61_path.exists():
        r61 = json.loads(r61_path.read_text(encoding="utf-8"))
        arms = r61["arms"]
        assert f"{arms['H1_AlphaEdit_WithCacheC_12L']['all60_unseen_p1_pct']:.1f}" in p2
        assert f"{arms['H2_SpectralRidge_CrossFormat_12L']['all60_unseen_p1_pct']:.1f}" in p2
        assert f"{arms['H2_SpectralRidge_CrossFormat_12L']['all60_unseen_p2_pct']:.1f}" in p2
        assert f"{arms['H2_SpectralRidge_CrossFormat_12L']['multihop20_cot_2hop_end2end_pct']:.1f}" in p2
        assert f"{arms['H2_SpectralRidge_CrossFormat_12L']['multihop20_direct_zero_shot_pct']:.1f}" in p2
        assert "fig14_r61_messy_multihop.png" in p2

    r64_path = ROOT / "paper" / "results" / "research64_rem_sleep_merged.json"
    if r64_path.exists():
        r64 = json.loads(r64_path.read_text(encoding="utf-8"))
        arms = r64["arms"]
        assert f"{arms['R0_WakeNREM_Only']['direct_2hop_r61_pct']:.1f}" in p2
        assert f"{arms['R2_REM_SpectralRidge_NoVerify']['direct_2hop_r61_pct']:.1f}" in p2
        assert f"{arms['R3_REM_SpectralRidge_Verified']['direct_2hop_r61_pct']:.1f}" in p2
        assert f"{arms['R3_REM_SpectralRidge_Verified']['direct_2hop_new_paraphrase_pct']:.1f}" in p2
        assert f"{arms['R3_REM_SpectralRidge_Verified']['dreams_decoy_rejected_pct']:.1f}" in p2
        assert f"{arms['R3_REM_SpectralRidge_Verified']['d_old_nats']:.5f}" in p2


def test_paper3_losra_ground_truth_numbers_match_json() -> None:
    p3 = PAPER3.read_text(encoding="utf-8")
    assert r"\begin{proof}" in p3

    r60_path = ROOT / "paper" / "results" / "research60_losra_isotropic_falsification_merged.json"
    if r60_path.exists():
        r60 = json.loads(r60_path.read_text(encoding="utf-8"))
        arms = r60["arms"]
        assert f"{arms['M1_Isotropic_MatchedTrace_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['M2_RandomBasis_IsoSpectrum_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['M3_LOSRA_Raw_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['M4_LOSRA_TraceNorm_PureAniso_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['M4_LOSRA_TraceNorm_PureAniso_L50']['heldout_logic_exact_pct']:.2f}" in p3

    r62_path = ROOT / "paper" / "results" / "research62_losra_grounded_blind_ab_merged.json"
    if r62_path.exists():
        r62 = json.loads(r62_path.read_text(encoding="utf-8"))
        arms = r62["arms"]
        assert f"{arms['A0_StdLoRA']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['A1_Isotropic_MatchedTrace_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['A2_LOSRA_Raw_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['A3_LOSRA_TraceNorm_PureAniso_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['A3_LOSRA_TraceNorm_PureAniso_L50']['distinct_2']:.4f}" in p3
        assert f"{arms['A3_LOSRA_TraceNorm_PureAniso_L50']['verifiable_pairwise_acc_pct']:.2f}" in p3

    r65_path = ROOT / "paper" / "results" / "research65_losra_modern_contrastive_merged.json"
    if r65_path.exists():
        r65 = json.loads(r65_path.read_text(encoding="utf-8"))
        arms = r65["arms"]
        assert f"{arms['B0_StdLoRA']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['B1_Isotropic_MatchedTrace_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['B2_LOSRA_Raw_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['B3_LOSRA_TraceNorm_PureAniso_L50']['delta_lit_80works']:.5f}" in p3
        assert f"{arms['B3_LOSRA_TraceNorm_PureAniso_L50']['distinct_2']:.4f}" in p3
        assert f"{arms['B3_LOSRA_TraceNorm_PureAniso_L50']['verifiable_pairwise_acc_pct']:.2f}" in p3


def test_parallel_elasto_vs_stack_elasto_exact_param_parity() -> None:
    """@poteto Layer 3 falsification contract: ParallelElasto-2 (cascade=False) and StackElastoCanon-2
    (cascade=True) share exact parameter count and state size while differing strictly in cascade coupling."""
    from meiiie.elasto_canon import StackElastoCanon

    torch.manual_seed(7)
    m_stack = StackElastoCanon(32, n_slots=2, rank=8, include_local=False, use_triton=False, cascade=True)
    m_par = StackElastoCanon(32, n_slots=2, rank=8, include_local=False, use_triton=False, cascade=False)
    m_par.load_state_dict(m_stack.state_dict(), strict=True)
    assert sum(p.numel() for p in m_stack.parameters()) == sum(p.numel() for p in m_par.parameters())

    x = torch.randn(2, 16, 32)
    with torch.no_grad():
        y_stack = m_stack(x)
        y_par = m_par(x)
    assert float((y_stack - y_par).abs().max().item()) > 1e-4
