<div align="center">
  <img src="publish/brand/neko-peek-icon-256.png" alt="Meiiie Ngo 1.2 · Neko Core" width="120" />
  <h1>Meiiie Ngo 1.2</h1>
  <p><b>Pure From-Scratch Vietnamese Language Models, Open Evaluation Harness &amp; Batched CUDA-Graph Web Chat</b><br/>Built by <b>Neko Core</b> (<a href="https://github.com/meiiie/Meiiie-LLM">github.com/meiiie/Meiiie-LLM</a>)</p>

  <p>
    <a href="https://meiiie.holilihu.online"><img src="https://img.shields.io/badge/Live%20Demo-meiiie.holilihu.online-111113?logo=cloudflare" alt="Live Demo"/></a>
    <a href="https://huggingface.co/hacamy123456/Meiiie-Ngo-1.2"><img src="https://img.shields.io/badge/HuggingFace-Meiiie--Ngo--1.2-ffd21e?logo=huggingface" alt="Hugging Face Weights"/></a>
    <a href="paper/meiiie_ngo_1_2_technical_report_vi.pdf"><img src="https://img.shields.io/badge/Paper-Vietnamese%20PDF%20Report-b55d8f" alt="Technical Report PDF"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-2d6a4f" alt="Apache 2.0"/></a>
    <img src="https://img.shields.io/badge/Params-991.05M-111113" alt="991.05M Params"/>
    <img src="https://img.shields.io/badge/Tokens-25.01B%20From%20Scratch-6b4c9a" alt="25.01B Tokens"/>
  </p>
</div>

<p align="center">
  <img src="publish/hf_model_card_1b_v4/assets/meiiie_ngo_1_2_anthropic_benchmark_card.png" alt="Meiiie Ngo 1.2 Vietnamese Benchmark Card" width="100%" />
</p>

---

## Overview

**Meiiie** is an open-source research and engineering effort to train compact, natural Vietnamese language models **100% from random initialization** under a frugal indie GPU budget. Every component, including our Vietnamese tokenizer (`VN-BPE-32768-v2`), architecture (`MeiiieV2`), optimizer (`NorMuon`), Elastic Persistent MuLoCo multi-GPU trainer, deterministic prosody and naturalness verifiers, 7-model public Vietnamese evaluation harness, and pure-white continuous-batching web chat interface, is engineered and audited in the open.

## Key Engineering Highlights (`Meiiie Ngo 1.2`)

1. **Pure From-Scratch 1B Architecture (`meiiie/model.py`):** `991.05M` dense parameters (`20L × 2,048`, `ffn = 5,632` SwiGLU), `GQA (16/4)`, `QK-Norm`, `SmearGate`, `Canon-4`, `Block AttnRes (block = 4)`, `Value Residual`, `Engram-65,536` O(1) bigram memory table, `4,096` context, and `NorMuon` + `AdamW` across **25.01B pretraining tokens** (`95,367` steps).
2. **Authentic Vietnamese Language Craft (7-Model Blackwell 96 GB Audit):**
   - **`#1/7` Unseen Vietnamese Literary Prose BPB (`0.704`)** and **`#1/7` Vietnamese History BPB (`0.426`)**, outperforming `PhoGPT-4B-Chat` (`0.782` / `0.481`), `Sailor2-1B-Chat` (`0.976` / `0.524`), `SeaLLMs-v3-1.5B` (`1.205` / `0.667`), and `Qwen3.5-4B` (`1.092` / `0.526`).
   - **Beats `Qwen3.5-4B` (4.2x larger, multi-trillion tokens)** on **Unseen Vietnamese News BPB (`0.702` vs `0.729`)** and **Vietnamese Literary Soul (`83.3%` vs `50.0%`)**, and matches `Qwen3.5-4B` on **Unseen Combined Vietnamese Wiki + News BPB (`0.718` vs `0.717`)**.
   - **Beats `PhoGPT-4B` (`32.5%`), `Sailor2-1B` (`31.0%`), `Meiiie-350M v3` (`27.5%`), and `Qwen3.5-0.8B` (`26.0%`)** on **VIVID Vietnamese Idioms (`N = 200`: `33.0% ± 3.3%`)**.
   - **Tied #1 Vietnamese Tokenizer Density (`5.15 bytes/token` = `194.2 tok/1KB`)**, cutting Vietnamese token count by `14.5%` versus `Sailor2-1B` / `SeaLLMs-v3-1.5B` (`4.50 B/tok`).
3. **High-Throughput Continuous-Batching CUDA-Graph Serving (`meiiie/web_chat/gpu_batch_engine.py`):**
   - Preallocates static BF16 KV and Canon/Smear/Engram state pools for **24 concurrent streaming users** at **4,096-token context** on A100 80 GB (`0/12` greedy parity mismatches vs. single-request `forward_step`).
   - Delivers **`79.3 tok/s`** for 1 user (`124.9 ms` TTFT) and scales smoothly to **`258.7 aggregate tok/s` across 24 simultaneous users** with zero serial queue waiting and unlimited rich Vietnamese decoding (`min_p` + sliding repetition penalty + Smooth Early-EOS Taper).
   - Pure editorial white UI (`#FFFFFF`), first-visit anonymized training-data consent modal, and live fallback to local CPU.
4. **Scientific Integrity & `Meiiie 2` Frontier Research (`research/36..39`):**
   - We honestly disclose where 1B from-scratch models still lag (`VMLU 23.9%`, `Global-MMLU-vi 23.7%`, zero-shot sentiment/NLI prior bias, and Vietnamese deictic role binding).
   - `Meiiie 2` advances **`Neko-TriGauge`** with **Coalesced Triton `Partial-Gauge-GDN v2`** (`4.97x` faster than FlashAttention-2 at 32K), next-gen Vietnamese tokenizers, and **`Zero-Init ISE` Role-Segment Embedding**.

---

## Honest 7-Model Public Vietnamese Evaluation Summary

Evaluated identically in BF16 on 1× NVIDIA RTX PRO 6000 Blackwell (96 GB). Full methodology, confidence intervals, and raw error analysis are published in [paper/meiiie_ngo_1_2_technical_report_vi.pdf](paper/meiiie_ngo_1_2_technical_report_vi.pdf).

| Model | Params / Origin | Prose BPB (↓) | News BPB (↓) | Overall Unseen BPB (↓) | Density (↑) | Literary Soul (↑) | VIVID Idioms (↑) | Suite-28 (↑) | VMLU (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Meiiie Ngo 1.2`** | **`0.99B` · 25B scratch** | **`0.704`** | **`0.702`** | **`0.718`** | **`5.15 B/tok`** | **`83.3%`** | **`33.0%`** | **`38.5%`* (`32.3%` greedy)** | `23.9%` |
| `Meiiie-350M v3` | `0.35B` · 5.5B scratch | `0.931` | `0.744` | `0.758` | `5.15 B/tok` | `50.0%` | `27.5%` | `4.2%` | `28.0%` |
| `PhoGPT-4B-Chat` | `3.69B` · 100B+ scratch | `0.782` | `0.569` | `0.592` | `5.15 B/tok` | `83.3%` | `32.5%` | `4.2%` | `28.2%` |
| `Sailor2-1B-Chat` | `0.99B` · 500B+ CPT | `0.976` | `0.670` | `0.706` | `4.50 B/tok` | `50.0%` | `31.0%` | `16.7%` | `35.5%` |
| `SeaLLMs-v3-1.5B` | `1.54B` · Multi-T CPT | `1.205` | `0.784` | `0.803` | `4.50 B/tok` | `33.3%` | `36.0%` | `31.3%` | `48.0%` |
| `Qwen3.5-0.8B` | `0.75B` · Multi-T | `1.493` | `0.927` | `0.913` | `4.89 B/tok` | `50.0%` | `26.0%` | `40.6%` | `41.0%` |
| `Qwen3.5-4B` *(ref)* | `4.21B` · Multi-T | `1.092` | `0.729` | `0.717` | `4.89 B/tok` | `50.0%` | `34.5%` | `79.2%` | `66.5%` |

---

## Quickstart

```bash
git clone https://github.com/meiiie/Meiiie-LLM.git
cd Meiiie-LLM
pip install torch tokenizers starlette uvicorn httpx huggingface_hub numpy psutil

# Download Meiiie Ngo 1.2 (2.12 GB BF16) from Hugging Face
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('hacamy123456/Meiiie-Ngo-1.2', 'meiiie_ngo_1_2_bf16.pt', local_dir='runs')"

# Launch pure-white Vietnamese Web Chat at http://127.0.0.1:8765
python -m meiiie.web_chat --host 127.0.0.1 --port 8765 --plan free

# Or launch the 24-slot CUDA-Graph continuous-batching GPU server (4K context)
python -m meiiie.web_chat.gpu_server --checkpoint runs/meiiie_ngo_1_2_bf16.pt --host 0.0.0.0 --port 8780 --max-slots 24 --max-cache-len 4096 --warmup
```

## Documentation & Release Artifacts

- **Vietnamese Technical Report (PDF):** [paper/meiiie_ngo_1_2_technical_report_vi.pdf](paper/meiiie_ngo_1_2_technical_report_vi.pdf)
- **Hugging Face Model Repo (`Meiiie Ngo 1.2`):** [huggingface.co/hacamy123456/Meiiie-Ngo-1.2](https://huggingface.co/hacamy123456/Meiiie-Ngo-1.2)
- **Research Library (`39` technical memos):** [research/INDEX.md](research/INDEX.md)
- **Automated Test Suite:** `py -m pytest tests/ -q`

## License

Apache License 2.0.
