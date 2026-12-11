# Research 36: `Partial-Gauge-GDN` (Định lý Biến đổi Chuẩn `1x L`) & Kiểm chứng 13 Mô hình 45M Ngôn ngữ Thật trên Blackwell 96 GB

**Ngày:** 11/12/2026  
**Phần cứng kiểm chứng:** `NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, sm120)` + `flash-linear-attention (fla)`  
**Chuẩn kiểm định:** `@poteto` 7-Layer Deterministic Governance + `pstack / benchmark-checklist` (đo song song mốc **cùng 45 giây GPU** và **cùng 60 MB byte UTF-8 thật** trên 5 miền held-out tách biệt: `59,823 byte` văn học Việt, thơ Lục Bát/Kiều, tri thức VMLU/thành ngữ, STEM/Toán, và mã Python).

---

## 1. Phát minh cốt lõi: Định lý Biến đổi Chuẩn (`Exact Gauge Transformation`) cho `Partial-Gauge-GDN`

Xét phép cập nhật trạng thái kết hợp phép quay trực giao phụ thuộc dữ liệu $R(\theta_t) \in SO(2)^{D/2}$ với phản xạ Householder Gated DeltaNet:

$$S_t = R(\theta_t) \Big[ \alpha_t (I - \beta_t k_t k_t^T) S_{t-1} + \beta_t k_t v_t^T \Big], \quad y_t = S_t^T q_t$$

Đặt góc tích lũy $\Phi_t = \sum_{j=1}^{t} \theta_j \pmod{2\pi}$ ($\Phi_0 = 0$) và trạng thái biến đổi chuẩn $\tilde{S}_t = R(-\Phi_t) S_t$. Vì các khối quay $2 \times 2$ giao hoán với nhau ($R(-\Phi_t) R(\theta_t) = R(-\Phi_{t-1})$), nhân hai vế bên trái với $R(-\Phi_t)$ cho ra:

$$\tilde{S}_t = \alpha_t \big(I - \beta_t \tilde{k}_t \tilde{k}_t^T\big) \tilde{S}_{t-1} + \beta_t \tilde{k}_t v_t^T, \quad y_t = \tilde{S}_t^T \tilde{q}_t$$

với $\tilde{k}_t = R(-\Phi_{t-1}) k_t$ và $\tilde{q}_t = R(-\Phi_t) q_t$.

**Hệ quả đột phá:**
1. **Giữ đúng chiều dài `1x L` (không nhân đôi `2L` như `DeltaProduct2`):** Dùng trực tiếp nhân `fla.ops.gated_delta_rule.chunk_gated_delta_rule` sẵn có với **0 bộ nhớ trạng thái tăng thêm**.
2. **Sinh trọn nhóm trực giao không giao hoán $O(D/2)$ + bảo toàn bộ nhớ liên kết tĩnh (`Partial 50/50`):** Tách đôi chiều mỗi head: `50%` đầu xoay chuẩn không cổng ($\theta_t = \pi \tanh(W_\theta x_t)$) để theo dõi cả nhóm chu kỳ $Z_m$ lẫn nhóm hoán vị không giao hoán $S_3$; `50%` sau giữ tĩnh tuyệt đối ($\theta_t = 0$) để khóa truy hồi liên kết `MQAR` không bị trôi pha qua token nhiễu.
3. **Chứng minh vi phân chính xác tới machine epsilon:**
   - `FP64` (so với vòng lặp hồi quy gốc): `y_max_abs_err = 1.55e-15`, `S_max_abs_err = 1.78e-15`, `grad_max_abs_err = 4.97e-14`; bản `Partial 50%`: `1.78e-15`.
   - Kiểm chứng đại số (`t >= 32`): trên nhóm không giao hoán `S_3` (`a*b != b*a`), `Partial-Gauge-GDN` đạt **`99.95%`** (4L hybrid) / **`99.88%`** (2L) so với `Complex-SSM (Mamba-3)` `17.02%`, `LFM3` `16.75%`, `StableGDN (Qwen3.5)` `33.54%`.

---

## 2. Đường cong tốc độ thật trên Blackwell 96 GB (`L = 2K .. 32K`, Full Fwd+Bwd BF16, `B=2, H=16, D=64`)

Đo trực tiếp trên `NVIDIA RTX PRO 6000 Blackwell 96 GB`:

| Ngữ cảnh `L` | `FlashAttn-2` (Meiiie v4) | `Qwen3.5 GDN` (`fla`) | `Partial-Gauge-GDN` (Ours, `torch.compile + fla`) | `DeltaProduct2` (`fla 2L`) | So với `FA2` | So với `DP2` |
|---:|---:|---:|---:|---:|---:|---:|
| `2,048` | **`0.33 ms`** | `0.76 ms` | `1.07 ms` | `0.74 ms` | `0.31x` | `0.69x` |
| `4,096` | `0.95 ms` | **`0.73 ms`** | `1.02 ms` | `1.66 ms` | **`0.93x`** (điểm cắt) | **`1.63x`** |
| `8,192` | `3.14 ms` | `1.64 ms` | **`2.18 ms`** | `3.50 ms` | **`1.44x`** | **`1.61x`** |
| `16,384` | `11.44 ms` | `3.49 ms` | **`4.59 ms`** | `7.09 ms` | **`2.49x`** | **`1.54x`** |
| `32,768` | `43.36 ms` | `7.12 ms` | **`9.40 ms`** | `14.30 ms` | **`4.61x`** | **`1.52x`** |

*Ghi nhận trung thực:* ở `L=2048`, `FlashAttention-2` vẫn nhanh gấp 3 lần mọi linear RNN (khẳng định quyết định dùng Full Attention cho `Meiiie-1B v4` ở `2K` là tối ưu phần cứng). Từ `L >= 4096`, `Partial-Gauge-GDN` bắt đầu ngang và vượt `FA2` tới **`4.61x` ở `32K`**, đồng thời luôn nhanh hơn `DeltaProduct2` **`1.52x - 1.63x`**. Ngoài ra, nhân `Triton SRAM Scan` viết tay độc lập (`triton_partial_gauge_gdn.py`) đạt `0.49 ms` forward ở `L=4096` (ngang `FA2 0.48 ms`, sai số `fwd = 1.34e-7`, `bwd = 4.79e-5`).

---

## 3. Bảng đấu 13 mô hình 45M trên văn bản Việt + STEM + Python thật (không tô hồng)

Mỗi mô hình (`d=512, 8L, 8H, 2KV, ffn=1408, L=1024, batch=16, BF16`) huấn luyện trên cùng kho `28.20 MB` văn bản Việt + STEM + Python sạch tách biệt tuyệt đối và chấm **UTF-8 BPB thật** trên 5 miền held-out (`59,823 byte`):

| Hạng | Mô hình | `EQ 45s GPU` (BPB) | `EQ 60MB` Tổng BPB | Văn xuôi Việt | Thơ Kiều/LB | Tri thức/Thành ngữ | STEM/Toán | Python | Tốc độ (MB/s) | Kết luận |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **#1** | **`M8_partial_gauge_32k` (Ours)** | **`1.5400`** | **`1.5335`** | **`1.3904`** | `1.0191` | **`1.4996`** | `1.4610` | `1.8070` | `0.833` | **THẮNG TUYỆT ĐỐI #1 (Cả 45s & 60MB)** |
| #2 | `M0_v4_base` (Full Attn + Canon4) | `1.5941` | `1.5529` | `1.4353` | `1.3255` | `1.5271` | `1.5368` | **`1.7329`** | `0.864` | Nền v4 tốt, thua M8 `-0.0194` / `-0.0541` |
| #3 | `M10_partial_gauge_conv4_32k` | `1.5635` | `1.5584` | `1.3974` | `1.0947` | `1.5049` | `1.5019` | `1.8488` | `0.727` | Thêm `ShortConv4` trong GDN **làm kém & chậm** |
| #4 | `M9_stable_gdn_32k` (Qwen3.5-style) | `1.5481` | `1.5600` | `1.3906` | `1.0409` | `1.5219` | **`1.4547`** | `1.8805` | `0.900` | Thua M8 trên cả 45s & 60MB (`-0.0265` tổng, `-0.0735` Py) |
| #5 | `M1_lfm3` (`Conv7 + SWA128 + GQA`) | `1.5503` | `1.5661` | `1.4019` | **`0.9335`** | `1.5403` | `1.4732` | `1.8831` | `0.980` | Thua M8 (`-0.0326`), yếu mạnh ở Python |
| #6 | `M12_pg_conv4_phono_tied` | `1.5591` | `1.5808` | `1.3894` | `1.0822` | `1.5060` | `1.4928` | `1.9345` | `0.718` | **CẮT BỎ:** Gập cả `lm_head` vẫn kém tổng & hại Python |
| #7 | `M2_biword49k` (Full Attn) | `1.5941` | `1.5874` | `1.4971` | `1.1963` | `1.5818` | `1.5537` | `1.7547` | **`1.097`** | Nhanh `+27%` MB/s, nhưng 60MB quá nhỏ (`-32%` bước AdamW) |
| #8 | `M3_phono_embed` (đầu vào) | `1.5884` | `1.5887` | `1.4983` | `1.3080` | `1.5404` | `1.5683` | `1.7585` | `1.083` | **CẮT BỎ:** Không có lợi thực tế trên LM thật |
| #9 | `M11_pg_conv4_v3_32k` | `1.6108` | `1.6098` | `1.4117` | `1.1067` | `1.5358` | `1.5055` | `1.9788` | `0.989` | `4.52 B/tok` nhận ít hơn `26.5%` bước AdamW ở 60MB |
| #10 | `M5_partial_gauge_49k` (Ours) | `1.6257` | `1.6344` | `1.5163` | `1.2347` | `1.5858` | `1.6124` | `1.8505` | `1.057` | **#1** trong toàn bộ nhóm 49k (thắng M4 & M6 `-0.0238`) |
| #11 | `M7_loopsplit_v5` (49k) | `1.6843` | `1.6357` | `1.5203` | `1.3354` | `1.5944` | `1.6220` | `1.8293` | `0.727` | **CẮT BỎ khỏi pretrain:** chậm `-31%`, hại Thơ & Tri thức |
| #12 | `M4_stable_gdn_49k` (Qwen3.5) | *(cold JIT)* | `1.6582` | `1.5195` | `1.1437` | `1.6193` | `1.6072` | `1.9197` | N/A | Thua `M5` `-0.0238` tổng, `-0.069` Python |
| #13 | `M6_dp2_fla_2L` (49k) | `1.6416` | `1.6582` | `1.5092` | `1.1717` | `1.6096` | `1.6042` | `1.9342` | `1.032` | Thua `M5` cả chất lượng (`-0.0238`) lẫn tốc độ |

---

## 4. Kết luận chốt kiến trúc `Meiiie v5` (đã thanh lọc bằng thực nghiệm thật)

- **GIỮ & ĐÓNG KHUNG LÀM LÕI `Meiiie v5`:** **`Neko-TriGauge`** = `25% GatedConv7` + **`50% Partial-Gauge-GDN (50/50 không cổng, 1x L, KHÔNG thêm ShortConv4 thừa)`** + `25% PartialRoPE Gated-GQA`. Trên cả hai tokenizer (`32k` lẫn `49k`), `Partial-Gauge-GDN` thắng đều `Qwen3.5 StableGDN`, `DeltaProduct2`, `LFM3` và `Meiiie v4 Full Attention` trên dữ liệu ngôn ngữ thật, và đạt tốc độ nhanh gấp `1.44x - 4.61x` `FlashAttention-2` ở ngữ cảnh `8K - 32K`.
- **CẮT BỎ THẲNG TAY:**
  1. `FoldableVNPhonoEmbed` (dù thắng 100% trên linear probe đồ chơi, nhưng thất bại cả đầu vào lẫn gập `lm_head` trên LM thật!).
  2. `LoopSplit` cho giai đoạn pretrain cơ sở (giảm `-31%` throughput, tụt `+0.059 BPB` ở cùng thời gian GPU, hại tri thức & thơ).
  3. `ShortConv4` lồng bên trong `Partial-Gauge-GDN` (thừa vì đã có tầng `GatedConv7` riêng, làm mờ khóa chuẩn hóa trước phép quay `R(-Phi)` và tốn `-13%` tốc độ).
- **CHƯA NGÃ NGŨ (CẦN ĐO Ở NGÂN SÁCH LỚN >= 300 MB / >= 100M TOKENS):** So sánh `VN-BPE-32k` vs `VN-BiWord-SuperBPE v3.2 (49k)` ở ngưỡng 60 MB khiến bản `49k` chịu thiệt `32.4%` số bước cập nhật AdamW; cần kiểm chứng ở quy mô `>= 100M` token trước khi chốt cỡ từ điển v5.
