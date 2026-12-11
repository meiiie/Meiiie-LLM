# Nghiên cứu #38: Đối chuẩn Thuần Việt 7 Mô hình (`Meiiie Ngo 1.2`), Phục vụ CUDA-Graph A100 24 Luồng và Chứng minh `Zero-Init ISE` trên 991M cho `Meiiie 2`

- **Ngày thực nghiệm:** 11/12/2026
- **Phần cứng kiểm chứng:** 1× NVIDIA RTX PRO 6000 Blackwell (96 GB) & 1× NVIDIA A100-SXM4-80GB (BF16)
- **Hiện vật gốc:**
  - `runs/meiiie_1b_v4_arena/pure_vn_7model_results.json`
  - `runs/meiiie_1b_v4_arena/ise_preflight_report.json`
  - `paper/meiiie_ngo_1_2_technical_report_vi.pdf` (`paper/meiiie_ngo_1_2_technical_report_vi.tex`)
  - `publish/hf_model_card_1b_v4/` (phát hành công khai tại `https://huggingface.co/hacamy123456/Meiiie-Ngo-1.2`)

## 1. Đối chuẩn Công khai 7 Mô hình Thiên về Ngôn ngữ Tiếng Việt

Toàn bộ 7 mô hình mở (`Meiiie Ngo 1.2` [mã nội bộ `1B v4`], `Meiiie-350M v3`, `PhoGPT-4B-Chat`, `Sailor2-1B-Chat`, `SeaLLMs-v3-1.5B`, `Qwen3.5-0.8B`, `Qwen3.5-4B`) được đo đồng nhất ở BF16 trên Blackwell 96 GB với 50.172 byte tiếng Việt chưa từng gặp (20 bài Wikipedia Việt, 20 bài báo chí `OpenHust`, văn xuôi văn học, lịch sử), bộ thành ngữ `VIVID-200`, cổng Hồn văn Việt 0-Slop (`t=0.2, rep=1.12`), `UIT-VSFC (N=567)`, `XNLI-vi (N=600)`, `Suite-28`, `VMLU (744)` và `Global-MMLU-vi (1500)`.

| Mô hình | Cỡ / Nguồn | Prose BPB (↓) | News BPB (↓) | Tổng BPB (↓) | Hist BPB (↓) | Mật độ (↑) | Hồn Văn (↑) | VIVID-200 (↑) | Suite-28 (↑) | VMLU (↑) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Meiiie Ngo 1.2`** | **`0.99B` · 25B từ đầu** | **`0.704`** | **`0.702`** | **`0.718`** | **`0.426`** | **`5.15 B/tok`** | **`83.3%`** | **`33.0%`** | **`38.5%`*** | `23.9%` |
| `Meiiie-350M v3` | `0.35B` · 5.5B từ đầu | `0.931` | `0.744` | `0.758` | `0.460` | `5.15 B/tok` | `50.0%` | `27.5%` | `4.2%` | `28.0%` |
| `PhoGPT-4B-Chat` | `3.69B` · 100B+ từ đầu | `0.782` | `0.569` | `0.592` | `0.481` | `5.15 B/tok` | `83.3%` | `32.5%` | `4.2%` | `28.2%` |
| `Sailor2-1B-Chat` | `0.99B` · 500B+ CPT | `0.976` | `0.670` | `0.706` | `0.524` | `4.50 B/tok` | `50.0%` | `31.0%` | `16.7%` | `35.5%` |
| `SeaLLMs-v3-1.5B` | `1.54B` · Multi-T CPT | `1.205` | `0.784` | `0.803` | `0.667` | `4.50 B/tok` | `33.3%` | `36.0%` | `31.3%` | `48.0%` |
| `Qwen3.5-0.8B` | `0.75B` · Multi-T | `1.493` | `0.927` | `0.913` | `0.689` | `4.89 B/tok` | `50.0%` | `26.0%` | `40.6%` | `41.0%` |
| `Qwen3.5-4B` *(ref)* | `4.21B` · Multi-T | `1.092` | `0.729` | `0.717` | `0.526` | `4.89 B/tok` | `50.0%` | `34.5%` | `79.2%` | `66.5%` |

- **Điểm sáng cốt lõi:** `Meiiie Ngo 1.2` xếp **#1/7** trên Văn xuôi văn học (`0.704`) và Lịch sử (`0.426`), vượt `Qwen3.5-4B` trên Báo chí Việt mới (`0.702` vs `0.729`) và Hồn văn Việt (`83.3%` vs `50.0%`), hòa `Qwen3.5-4B` trên tổng 50,2 KB tiếng Việt mới (`0.718` vs `0.717`), vượt `PhoGPT-4B`, `Sailor2-1B`, `Meiiie-350M v3` và `Qwen3.5-0.8B` trên `VIVID-200`.
- **Điểm yếu trung thực:** `VMLU` (`23.9%`) và `Global-MMLU-vi` (`23.7%`) còn quanh mức đoán ngẫu nhiên 4 lựa chọn do thiếu kho bài tập trắc nghiệm 58 môn; phân loại zero-shot `UIT-VSFC` (`35.3%`) và `XNLI-vi` (`33.3%`) chịu thiên lệch tiền nghiệm tương tự `PhoGPT-4B` và `Qwen3.5-4B` (`36.5%` / `33.3%`).

## 2. Chứng minh `Zero-Init ISE` (+6 KB) trên Trọng số Thật 991M

Thí nghiệm A/B đối chứng trực tiếp trên trọng số thật `Meiiie Ngo 1.2` (`991.05M`, 55 bước, batch 8, seed `20261211`, 64 tên huấn luyện và cách ly tuyệt đối 6 tên chưa từng gặp: `Hoàng, Lan, Tuấn, An, Mèo Béo, Kiệt`):

| Cấu hình (`991.05M`) | Tham số thêm | Val Loss (↓) | Unseen T1 (↑) | Unseen T2 (↑) | 0-Tráo vai (↑) | Chống giả thẻ (↑) |
|---|---:|---:|---:|---:|---:|---:|
| `Meiiie Ngo 1.2` Gốc (Không SFT) | `0 B` | `1.5520` | `16.7% (5/30)` | `6.7% (2/30)` | `60.0% (18/30)` | `0.0% (0/30)` |
| `Tags-Only SFT` (Đối chứng, 55 bước) | `0 B` | `0.5476` | `60.0% (18/30)` | `50.0% (15/30)` | `66.7% (20/30)` | `0.0% (0/30)` |
| **`+ Zero-Init ISE` (55 bước)** | **`+6 KB`** | **`0.2063`** | **`83.3% (25/30)`** | **`73.3% (22/30)`** | **`93.3% (28/30)`** | **`16.7% (5/30)`** |

- **Kết luận đóng băng cho `Meiiie 2`:** Thêm đúng `+6 KB` (`nn.Embedding(3, d_model)` khởi tạo 0) giảm **62,3%** loss trên tên chưa gặp, tăng **+23,3 điểm %** buộc vai ở cả Lượt 1 và Lượt 2, giảm lỗi tráo vai 5 lần (`10/30 -> 2/30`) và phá mốc 0% chống giả mạo thẻ `<|assistant|>` dù không có mẫu huấn luyện đối kháng.

## 3. Hạ tầng Phục vụ Công khai CUDA-Graph A100 80 GB & Web Chat Trắng Tinh

- Triển khai `meiiie/web_chat/gpu_batch_engine.py` & `gpu_server.py`: cấp phát tĩnh bể KV phẳng `[S, 4096, 4, 128]` + 1D `index_copy_` + `enable_gqa=True` + **36 `torch.cuda.CUDAGraph()`** (dùng chỉ **`6.06 GB / 79.25 GB` VRAM** cho 24 người dùng đồng thời ở ngữ cảnh 4K, **`0/12`** sai khác greedy).
- Thông lượng đo thực trên A100 80 GB: `1` user = **`79.3 tok/s`** (`124.9 ms` TTFT), `4` users = **`162.0 agg tok/s`** (`47.9 tok/s/user`), `8` users = **`190.3 agg tok/s`**, `16` users = **`253.5 agg tok/s`**, `24` users = **`258.7 agg tok/s`**.
- Bãi bỏ trần cắt ngắn token thấp (256/320/512) cho phép sinh trọn cửa sổ 4.096 token với chiến lược giải mã đậm chất Việt (`min_p`, cửa sổ chống lặp trượt 160 token, Smooth Early-EOS Taper).
- Giao diện Web Chat (`aurora_app/`) chuyển hoàn toàn sang nền trắng tinh (`#FFFFFF`, 0% ám xanh lá), bỏ hàng đợi nối tiếp (`PUBLIC_MAX_CONCURRENT=32`), tích hợp modal xác nhận điều khoản lưu ẩn danh dữ liệu huấn luyện (`consented_public_chats.jsonl`).
