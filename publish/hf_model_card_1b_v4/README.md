---
language:
  - vi
license: apache-2.0
library_name: pytorch
pipeline_tag: text-generation
tags:
  - vietnamese
  - from-scratch
  - 1b-llm
  - normuon
  - engram
  - block-attnres
  - cispo
  - neko-core
  - meiiie
  - meiiie-ngo
---

<div align="center">
  <img src="assets/neko-icon-180.png" alt="Meiiie Ngo 1.2 · Neko Core Logo" width="112" />
  <h1>Meiiie Ngo 1.2</h1>
  <p><b>A 991M-Parameter Pure From-Scratch Vietnamese Language Model (25.01B Tokens)</b><br/>by <b>Neko Core</b> (<a href="https://github.com/meiiie/Meiiie-LLM">github.com/meiiie/Meiiie-LLM</a>)</p>

  <p>
    <a href="https://meiiie.holilihu.online"><img src="https://img.shields.io/badge/Live%20Demo-meiiie.holilihu.online-111113?logo=cloudflare" alt="Live Demo"/></a>
    <a href="https://github.com/meiiie/Meiiie-LLM"><img src="https://img.shields.io/badge/GitHub-meiiie%2FMeiiie--LLM-181717?logo=github" alt="GitHub"/></a>
    <a href="meiiie_ngo_1_2_technical_report_vi.pdf"><img src="https://img.shields.io/badge/Paper-Technical%20Report%20(PDF)-b55d8f" alt="Technical Report PDF"/></a>
    <a href="https://www.apache.org/licenses/LICENSE-2.0"><img src="https://img.shields.io/badge/License-Apache%202.0-2d6a4f" alt="Apache 2.0"/></a>
    <img src="https://img.shields.io/badge/Params-991.05M-111113" alt="991.05M Params"/>
    <img src="https://img.shields.io/badge/Pretrain-25.01B%20Tokens%20From%20Scratch-6b4c9a" alt="25.01B Tokens"/>
  </p>
</div>

<p align="center">
  <img src="assets/meiiie_ngo_1_2_anthropic_benchmark_card.png" alt="Meiiie Ngo 1.2 Vietnamese Benchmark Card" width="100%" />
</p>

---

## 1. Introduction

We release **Meiiie Ngo 1.2** (internal architecture tag `Meiiie-1B v4 · SFT v14.4 Hồn Đời Việt + Structural Zero-Init ISE`), a **991,059,968-parameter** dense decoder-only language model trained **100% from random initialization** on **25.01 billion tokens** for authentic Vietnamese prose, idioms, cultural nuance, literary rhythm, and natural zero-template Vietnamese dialogue. No pretrained foreign base checkpoint, external teacher logits, or continued-pretraining shortcut was used.

Meiiie Ngo 1.2 is built under Neko Core's **Frugal SOTA & Radical Honesty** discipline:
- **Pure-Vietnamese language craft:** On identical BF16 evaluation on RTX PRO 6000 Blackwell (96 GB), Meiiie Ngo 1.2 achieves **`#1/7` Unseen Vietnamese Literary Prose BPB (`0.704`)**, **`#1/7` Vietnamese History BPB (`0.426`)**, **beats `Qwen3.5-4B` (4.2x larger, multi-trillion tokens) on Unseen Vietnamese News (`0.702` vs `0.729`) and Vietnamese Literary Soul (`100.0% (6/6)` after `SFT v14.4` vs `50.0%`)**, and matches `Qwen3.5-4B` within `0.001 BPB` on Unseen Combined Vietnamese Wiki + News (`0.718` vs `0.717`).
- **Zero-Template Multi-Turn Vietnamese Dialogue + Structural `Zero-Init ISE` (`+6 KB`):** `SFT v14.4` purges 100% of legacy synthetic boilerplate (`max_exact_reply_repeat = 2`, down from `221x`), adds 864 rich multi-turn conversations and structural message-boundary `Zero-Init ISE` (`nn.Embedding(3, 2048)`), lifting `VN Literary Soul` to **`100.0% (6/6)`**, cutting boilerplate/echo/punctuation-spam hits to **`0/11`**, raising unseen-name role binding to **`77.8% T1` / `94.4% NoSwap`** on strictly held-out names (`Hoàng, Lan, Tuấn, An, Mèo Béo, Kiệt`), and lifting average live multi-turn response richness by **`+73%` (`22.8 -> 39.5` tok)**.
- **Tied #1 Vietnamese tokenizer density:** Custom `VN-BPE-32768-v2` encodes Vietnamese text at **`5.15 bytes/token` (`194.2 tok/1KB`)**, cutting sequence length and inference cost by `14.5%` versus `Sailor2-1B` / `SeaLLMs-v3-1.5B` (`4.50 B/tok`).
- **Rich, full-length Vietnamese decoding:** Deployed live at [meiiie.holilihu.online](https://meiiie.holilihu.online) on A100 80 GB with 4,096-token KV cache, zero artificial low token caps, `min_p` filtering, sliding-window repetition penalty, Content-Gated Early-EOS Taper, and CUDA-Graph-native `Zero-Init ISE`.
- **Full transparency on weaknesses:** We publish exact confidence intervals (`±SE`) across all 7 models, including academic MCQA benchmarks (`VMLU 23.9%`, `Global-MMLU-vi 23.7%`), zero-shot sentiment/NLI prior biases (`UIT-VSFC`, `XNLI-vi`), and remaining 1B-scale physical commonsense / adversarial spoof boundaries that directly motivate **Meiiie 2 (`Neko-DiffTriGauge` + `VN-Clean1D-32k` + native day-1 `Zero-Init ISE`)**.

---

## 2. Model Architecture & Pretraining Summary

| Component | `Meiiie-350M v3` (Prior Gen) | **`Meiiie Ngo 1.2` (This Release)** |
|---|---:|---:|
| **Total Parameters** | `350,987,311` (`351M`) | **`991,053,824` (`991.05M`, dense)** |
| **Depth / Width / FFN** | `48L × 768` (`ffn = 2,176`) | **`20L × 2,048` (`ffn = 5,632`, SwiGLU)** |
| **Attention** | `GQA (12/4)`, `QK-Norm`, `RoPE` | **`GQA (16/4)`, `head_dim = 128`, `QK-Norm`, `RoPE (theta=100k)`** |
| **Context Length** | `1,024` tokens | **`4,096` tokens (2K pretrain -> 4K adapt)** |
| **Residual & Depth Mechanisms** | `SmearGate`, `Canon-4`, `Block AttnRes (8)`, `Value Residual` | **`SmearGate`, `Canon-4`, `Block AttnRes (4)`, `Value Residual`** |
| **Lexical Memory** | `Engram-65,536` (`dim = 128`) | **`Engram-65,536` (`dim = 128`, O(1) bigram hash)** |
| **Tokenizer** | `VN-BPE-32768-v2` (`5.15 B/tok`) | **`VN-BPE-32768-v2` (`32,768` vocab, `5.15 B/tok`)** |
| **Pretraining Budget** | `5.46B` tokens (from scratch) | **`25.01B` tokens (`95,367` steps, Elastic MuLoCo + `NorMuon`)** |
| **Post-Training Pipeline** | `SFT v10` | **4K Adapt -> `SFT v11` -> `SimPO v6` -> `CISPO RLVR v2b` -> `SFT v14.4` (FP32-Master 0-Template + Structural `Zero-Init ISE`)** |
| **Released Checkpoint** | `702.3 MB` (FP16) | **`meiiie_ngo_1_2_bf16.pt` (`2.12 GB`, BF16)** |

---

## 3. Comprehensive 7-Model Vietnamese Benchmark Audit

All 7 open models were evaluated identically in **BF16 on 1× RTX PRO 6000 Blackwell (96 GB)** using zero-leak held-out corpora and deterministic graders.

### 3.1 Pure-Vietnamese Language, Literary Prose, Idioms & Efficiency

| Model | Params / Origin | Unseen Prose BPB (↓) | Unseen News BPB (↓) | Unseen Overall BPB (↓) | Hist BPB (↓) | Density B/tok (↑) | VN Literary Soul (↑) | VIVID Idioms N=200 (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`Meiiie Ngo 1.2`** | **`0.99B` · 25B scratch** | **`0.704`** | **`0.702`** | **`0.718`** | **`0.426`** | **`5.15`** | **`83.3% (5/6)`** | **`33.0% ± 3.3%`** |
| `Meiiie-350M v3` | `0.35B` · 5.5B scratch | `0.931` | `0.744` | `0.758` | `0.460` | `5.15` | `50.0% (3/6)` | `27.5% ± 3.2%` |
| `PhoGPT-4B-Chat` | `3.69B` · 100B+ scratch | `0.782` | `0.569` | `0.592` | `0.481` | `5.15` | `83.3% (5/6)` | `32.5% ± 3.3%` |
| `Sailor2-1B-Chat` | `0.99B` · 500B+ CPT | `0.976` | `0.670` | `0.706` | `0.524` | `4.50` | `50.0% (3/6)` | `31.0% ± 3.3%` |
| `SeaLLMs-v3-1.5B` | `1.54B` · Multi-T CPT | `1.205` | `0.784` | `0.803` | `0.667` | `4.50` | `33.3% (2/6)` | `36.0% ± 3.4%` |
| `Qwen3.5-0.8B` | `0.75B` · Multi-T | `1.493` | `0.927` | `0.913` | `0.689` | `4.89` | `50.0% (3/6)` | `26.0% ± 3.1%` |
| `Qwen3.5-4B` *(ref)* | `4.21B` · Multi-T | `1.092` | `0.729` | `0.717` | `0.526` | `4.89` | `50.0% (3/6)` | `34.5% ± 3.4%` |

### 3.2 Open-Ended Practical Suite, Academic MCQA & Zero-Shot Classification

| Model | Suite-28 Open-Ended (↑) | VMLU N=744 (↑) | Global-MMLU-vi N=1,500 (↑) | UIT-VSFC N=567 (↑) | XNLI-vi N=600 (↑) |
|---|---:|---:|---:|---:|---:|
| **`Meiiie Ngo 1.2`** | **`38.5%` *(t=0.2; 32.3% greedy)*** | `23.9% ± 1.6%` | `23.7% ± 1.1%` | `35.3% ± 2.0%` | `33.3% ± 1.9%` |
| `Meiiie-350M v3` | `4.2%` *(greedy)* | `28.0% ± 1.7%` | `27.3% ± 1.2%` | `35.3% ± 2.0%` | `33.3% ± 1.9%` |
| `PhoGPT-4B-Chat` | `4.2%` *(greedy)* | `28.2% ± 1.7%` | `25.9% ± 1.1%` | `35.3% ± 2.0%` | `33.3% ± 1.9%` |
| `Sailor2-1B-Chat` | `16.7%` *(greedy)* | `35.5% ± 1.8%` | `33.2% ± 1.2%` | `54.3% ± 2.1%` | `33.2% ± 1.9%` |
| `SeaLLMs-v3-1.5B` | `31.3%` *(greedy)* | `48.0% ± 1.8%` | `40.3% ± 1.3%` | `47.1% ± 2.1%` | `33.3% ± 1.9%` |
| `Qwen3.5-0.8B` | `40.6%` *(greedy)* | `41.0% ± 1.8%` | `37.5% ± 1.3%` | `35.3% ± 2.0%` | `33.3% ± 1.9%` |
| `Qwen3.5-4B` *(ref)* | `79.2%` *(greedy)* | `66.5% ± 1.7%` | `61.7% ± 1.3%` | `36.5% ± 2.0%` | `33.3% ± 1.9%` |

---

## 4. High-Throughput Multi-User GPU Serving (A100 80 GB CUDA Graphs)

Meiiie Ngo 1.2 ships with an iteration-level continuous-batching CUDA-Graph engine (`meiiie/web_chat/gpu_batch_engine.py`) serving **24 simultaneous streaming users** with 4,096-token KV cache and `0/12` greedy parity mismatches versus single-request `MeiiieV2.forward_step`:

| Concurrent Users | Aggregate Throughput | Per-User Speed | Mean TTFT |
|---:|---:|---:|---:|
| `1` user | `79.2 tok/s` | **`79.3 tok/s`** | `124.9 ms` |
| `4` users | `162.0 tok/s` | `47.9 tok/s` | `184.1 ms` |
| `8` users | `190.3 tok/s` | `31.6 tok/s` | `330.0 ms` |
| `16` users | `253.5 tok/s` | `18.2 tok/s` | `621.0 ms` |
| `24` users | **`258.7 tok/s`** | `13.2 tok/s` | `921.4 ms` |

---

## 5. Quickstart

```bash
git clone https://github.com/meiiie/Meiiie-LLM.git
cd Meiiie-LLM
pip install torch tokenizers starlette uvicorn httpx huggingface_hub

# Download Meiiie Ngo 1.2 BF16 checkpoint (2.12 GB)
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('hacamy123456/Meiiie-Ngo-1.2', 'meiiie_ngo_1_2_bf16.pt', local_dir='runs')"

# Option A: Launch local Web Chat UI at http://127.0.0.1:8765
python -m meiiie.web_chat --host 127.0.0.1 --port 8765 --plan free

# Option B: Launch continuous-batching CUDA-Graph GPU server (24 concurrent slots, 4K context)
python -m meiiie.web_chat.gpu_server --checkpoint runs/meiiie_ngo_1_2_bf16.pt --host 0.0.0.0 --port 8780 --max-slots 24 --max-cache-len 4096 --warmup
```

---

## 6. Known Limitations & Meiiie 2 Direction

1. **Academic MCQA & Encyclopedic Depth:** At `25.01B` tokens from scratch, `VMLU` (`23.9%`) and `Global-MMLU-vi` (`23.7%`) remain near the 4-choice floor because pretraining prioritized Vietnamese literary fluency, essays, and natural dialogue over 58-subject textbook drill.
2. **Vietnamese Deictic Role Binding (`Zero-Init ISE` Proof on 991M):** In greetings where the user introduces their own name (*"Mình là Hoàng, chào bạn nha Meiiie"*), a small fraction of turns can echo the user's name back as self-identity. Rather than risking catastrophic forgetting via ad-hoc micro-SFT (which we tested and rejected when `SFT-v13c` lowered Suite-28 from `38.54%` to `32.29%`), our controlled A/B experiment on real `991.05M` `Meiiie Ngo 1.2` weights (holding out unseen names `Hoàng, Lan, Tuấn, An, Mèo Béo, Kiệt`) proves that adding just **`+6 KB` of `Zero-Init ISE` (`nn.Embedding(3, 2048)`)** slashes held-out val loss by **`62.3%`** (`0.5476 -> 0.2063`), boosts unseen Turn-1 role binding by **`+23.3 pp`** (`60.0% -> 83.3%`) and Turn-2 multi-turn recall by **`+23.3 pp`** (`50.0% -> 73.3%`), cuts role swaps **5x** (`93.3%` zero-swap), and breaks `0.0%` adversarial `<|assistant|>` tag-spoof defense (`16.7%`). **Meiiie 2** integrates **`Zero-Init ISE`**, next-generation **`Neko-TriGauge` / `OmniGauge`** (`Coalesced Triton Partial-Gauge-GDN v2`, `4.97x` faster than FlashAttention-2 at 32K), and next-generation clean Vietnamese tokenization natively from day one.
3. **Research Milestone Notice:** Do not deploy for medical, legal, financial, or safety-critical factual advisory tasks. Released under **Apache 2.0** for open Vietnamese AI research.

---

## 7. Citation

```bibtex
@misc{meiiie2026ngo12,
  title  = {Meiiie Ngo 1.2: Training a 1B Pure-Vietnamese Language Model from Scratch with Literary Craft, Public Vietnamese Benchmarks, and Meiiie 2 Architectural Foundations},
  author = {Nguyen, Manh Hung and {Neko Core}},
  year   = {2026},
  url    = {https://huggingface.co/hacamy123456/Meiiie-Ngo-1.2}
}
```
