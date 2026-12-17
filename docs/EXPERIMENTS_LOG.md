# Nhật ký Phiên bản Thực nghiệm — EngageCLIP-Concept

Tài liệu tổng hợp toàn bộ các phiên bản kiến trúc, thay đổi kỹ thuật và kết quả thực nghiệm trên tập **EngageNet (EmotiW 2023, 11.206 clip, 133 người học)** phục vụ báo cáo tiến độ và viết luận văn thạc sĩ.

---

## 0. Các mốc đối chiếu (Baselines)

| Mô hình / Nguồn | Giao thức | Val Acc (%) | Test Acc (%) | Test F1 | Test UAR | Test QWK | Ghi chú |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| EmotiW '23 Official (MARLIN+Transf., Dhall et al.) | Official `94/11/28` | 65.54 | 62.00 | — | — | — | Mốc chính thức EmotiW 2023 |
| EngageNet MARLIN+Transf. (Singh et al.) | Official `94/11/28` | — | 65.20 | — | — | — | Bài báo EngageNet (Sec 4.3.2) |
| EngageNet OpenFace+Transf. (Singh et al.) | Official `94/11/28` | 69.10 | 67.61 | — | — | — | Dùng đặc trưng hình học OpenFace |
| MARLIN CNN-LSTM Std (Tái lập tốt nhất, 3 seeds) | Official `94/11/28` | 64.83 ± 0.84 | 65.00 ± 0.68 | 0.5032 | 0.4990 | 0.6553 | Tốt nhất trong 12 cấu hình MARLIN tái lập |
| EngageCLIP + CPL (Seed 42) | Official `94/11/28` | — | 58.69 | — | — | — | Thử nghiệm trước đó |
| EngageCLIP Paper (Jiang et al., EAAI 2026) | CV5 `3:1:1` *(theo giới tính)* | — | 70.71 ± 1.52 | — | — | — | Số công bố trên giấy (không có mã nguồn gốc, khác phân tầng giới tính) |

---

## 1. Kiểm định Trần Khái niệm Ngoại tuyến — Tầng 1 (`sanity_check_tier1.py`)

Dùng trực tiếp đặc trưng khái niệm chuẩn offline (CLIP `S_text` + MediaPipe/FINCH `C_geo`) đưa thẳng vào đầu phân loại `MoTIF` (không qua nhánh Visual RGB) để đo **trần thông tin** của bộ khái niệm.

### 1.1. Official Split (`94/11/28`, `C_text=30`, `C_geo=50`)

| Chế độ | Val Acc (%) | Test Acc (%) | Test F1 | Test UAR | Test QWK | MAE | ECE | Lỗi `0↔3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `text_only` (30 khái niệm chữ CLIP) | 62.46 | 50.44 | 0.3677 | 0.3620 | 0.2898 | 0.8989 | 0.0991 | 317 |
| `geo_only` (50 cụm FINCH 3-ROI + Head/Eye) | 60.97 | **67.64** | **0.5220** | **0.5237** | **0.6846** | **0.5907** | 0.0443 | 99 |
| `text+geo` (30 chữ + 50 hình học) | **64.15** | 62.59 | 0.5123 | 0.5028 | 0.6723 | 0.6124 | **0.0340** | **66** |

### 1.2. 5-Fold Cross-Validation (`cv5_3_1_1.csv`, `C_text=30`, `C_geo=39–47`)

| Fold | `C_geo` | `text_only` (Acc / QWK) | `geo_only` (Acc / QWK) | `text+geo` (Acc / F1 / QWK / `0↔3`) |
| :--- | :---: | :---: | :---: | :---: |
| Fold 0 *(chứa `subject_117`)* | 47 | 49.91% / 0.3308 | 64.34% / 0.6503 | 59.38% / 0.4813 / 0.6237 / 97 |
| Fold 1 *(chứa `subject_26, 72`)* | 40 | 56.93% / 0.4429 | 62.60% / 0.5895 | 62.32% / 0.4834 / 0.5874 / 147 |
| Fold 2 | 41 | 50.50% / 0.4172 | 61.19% / 0.6090 | 58.76% / 0.4629 / 0.5795 / 78 |
| Fold 3 | 39 | 55.46% / 0.5294 | 59.21% / 0.5977 | **60.77%** / 0.4581 / **0.6254** / 120 |
| Fold 4 | 47 | 48.38% / 0.3075 | 62.17% / 0.5589 | **63.13%** / **0.4786** / **0.6357** / **60** |
| **Trung bình 5 Fold** | — | **52.24%** / 0.4056 | **61.90%** / 0.6011 | **60.87%** / **0.4729** / **0.6103** / 100.4 |

---

## 2. Tổng hợp các Phiên bản Mô hình Thuần RGB (`EngageCLIP-Concept`)

| Phiên bản | Commit | Kiến trúc & Thay đổi chính | Giao thức | Tham số khả huấn | Test Acc (%) | Test F1 | Test QWK | Lỗi `0↔3` | Trạng thái & Nhận xét |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1** | `aff27aa`..`a1dabaa` | Khởi tạo 2 giai đoạn (`Sequential CBM`, `ViT frozen`) | Official (s42) | 38.95M | 50.27 *(lỗi)* | 0.1673 | 0.0000 | 457 | **Lỗi bug `batch_first` của OpenAI CLIP** làm sụp đổ biểu diễn về hằng số (đoán 1 lớp). Đã chẩn đoán & sửa triệt để ở `v2`. |
| **v2** | `813ddf1`..`f2562f9` | Sửa `batch_first=False` + L2-norm đầu vào cổ chai (`×10`) + `proj_geo.bias=-3.0` + `λ_geo=5.0, λ_geo_cos=0.5` + `lr_temporal=2e-4` (`Sequential CBM`, `ViT frozen`) | Official (s42) | 38.95M | **65.65** *(Val 66.57)* | 0.4983 | **0.6971** | **86** | **Bước ngoặt:** Vượt EmotiW Official (`+3.65%`), EngageNet MARLIN (`+0.45%`), toàn bộ baseline MARLIN tái lập (`+0.65%`), QWK đạt kỷ lục dự án `0.6971`. |
| **v3** | `cb0fa0b` | `Sequential CBM` + Mở khóa **`last4` ViT** + Nhánh phụ **`Pose_eye` Smooth-L1** (`yaw, pitch, roll, EAR, MAR`) ở Stage 1 + **`MoTIF` Branch Gates** + **`Ordinal EMD Loss`** ở Stage 2 | CV5 `3:1:1` (Fold 0–3; Fold 4 đang chạy) | 67.70M | **60.75** *(TB 4 fold: 62.71 / 61.61 / 56.83 / 61.84)* | **0.4882** | **0.6395** | 103 *(TB)* | Thuần RGB **vượt trần Offline `text+geo` cùng 4 fold** (`60.75%` vs `60.31%`, QWK `0.6395` vs `0.6040`). Tuy nhiên bị khóa ở trần ~61–62% do nhánh Visual chưa từng học từ nhãn `y`. |
| **v4** | `7ad2e3b` | **`Joint CBM` (Stage 3, 1-view, `α=0.5`, 8 ep)** + Đưa trực tiếp **5 khái niệm `[Pose]` liên tục** vào `MoTIF` (`--motif-pose`), nạp `stage1_best.pt` từ `v3` | CV5 Fold 0 (`s42`, `best@ep5`) | 67.70M | **68.07** *(S2: 64.51; +5.36% vs v3!)* | **0.5969** *(+0.120!)* | **0.8000** *(+0.147!)* | **27** *(-82% lỗi!)* | **ĐỘT PHÁ LỚN:** Nhảy vọt toàn diện trên mọi chỉ số (`UAR=0.5836, MAE=0.4969, ECE=0.0641`), giữ độ trung thực khái niệm gần như nguyên vẹn (`cos3_txt` Val `0.5338→0.5141`, Test `0.5395`)! |
| **v4.1** | `7ad2e3b` | **`Joint CBM` 2-view an toàn (`v4.1-safe`):** bật **`--dual-train-views`** (2 view/clip giống EngageCLIP) + `8 ep` Stage 3 + `α=0.5` + `lr_s3_vision=5e-6` + `--motif-pose` | CV5 `3:1:1` *(Fold 2 & 3 xong)* | 67.70M | **65.74** *(F2: 66.28 / F3: 65.19; +6.4% vs v3)* | **0.5735** *(F2: 0.598 / F3: 0.549)* | **0.7458** *(F2: 0.778 / F3: 0.714)* | **31.5** *(F2: 7 / F3: 56)* | Tăng mạnh và nhất quán trên cả 2 fold (+9.45% ở F2, +3.35% ở F3), giữ độ trung thực khái niệm chặt (`cos3_txt` lệch `0.013–0.035`). Tính gộp 3 fold Joint (`F0, F2, F3`): TB **66.51% Acc / 0.581 F1 / 0.764 QWK / 30 lỗi 0↔3** (+6.05% Acc so với `v3`). |

---

## 3. Chi tiết từng Fold của Phiên bản `v3` (`Sequential CBM`, `last4`, CV5)

| Fold | Best Ep | Gates `(txt, geo)` | Val Acc (%) | Val F1 | Val QWK | Test Acc (%) | Test F1 | Test UAR | Test QWK | Test `0↔3` | Ghi chú |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fold 0** (`s42`) | ep 2 | `(0.95, 1.13)` | 63.64 | 0.4992 | 0.6934 | **62.71** | 0.4772 | 0.4964 | 0.6531 | 150 *(final: 90)* | Vượt Offline `text+geo` `+3.33%` Acc, `+0.029` QWK |
| **Fold 1** (`s43`) | ep 14 | — | **65.14** | **0.5496** | **0.7064** | **61.61** | **0.5148** | **0.5041** | **0.6759** | **78** | Chứa `subject_26 & 72`; vượt Offline `+0.031` F1, `+0.089` QWK, giảm 47% lỗi `0↔3` |
| **Fold 2** (`s44`) | ep 16 | `(1.11, 1.20)` | 61.32 | 0.5162 | — | 56.83 | 0.4786 | — | 0.5742 | 91 | F1 cao hơn Offline (`0.4786` vs `0.4629`), cổng chữ hơi cao |
| **Fold 3** (`s45`) | ep 6 | `(0.91, 1.03)` | 58.83 *(final)* | 0.4731 *(final)* | — | **61.84** | 0.4822 | — | 0.6548 | 93 | Vượt cả 3 chế độ Offline (`+1.07%` vs `text+geo`, `+2.63%` vs `geo_only`) |
| **Fold 4** (`s46`) | *đang chạy* | — | — | — | — | — | — | — | — | — | Cập nhật sau khi hoàn tất Bản 2 |

---

## 4. Chi tiết Thiết kế Phiên bản `v4` (`Joint CBM` + Khái niệm `[Pose]` Liên tục)

1. **5 khái niệm hình học liên tục đưa thẳng vào `MoTIF` (`--motif-pose`):**
   - `[Pose] head_yaw (quay đầu ngang)`, `[Pose] head_pitch (cúi/ngẩng đầu)`, `[Pose] head_roll (nghiêng đầu)`, `[Pose] eye_openness EAR (độ mở mắt)`, `[Pose] mouth_openness MAR (độ mở miệng)`.
   - Có cổng học riêng `g_pose ∈ [0.2, 3.0]` độc lập với `g_text` và `g_geo` (bảo toàn 100% tính không trộn chéo của `DiagonalTemporalAttention`), đồng thời xuất trực tiếp trong `test_explanations_2d.json`.
2. **Stage 3 — Huấn luyện Đồng thời (Joint End-to-End Fine-Tuning):**
   - Khởi tạo từ `stage1_best.pt` của `v3` (`--init-stage1-from`), chạy Stage 2 nhanh để lấy mốc `Stage 2 Baseline`, sau đó mở khóa đồng thời `Visual (last4 + CTA/IIA + VPLM + MIT) + Bottleneck + MoTIF`:
     $$\mathcal{L}_{\text{joint}} = \underbrace{\mathcal{L}_{\text{CE+LS}}(y) + \lambda_{\text{emd}}\mathcal{L}_{\text{EMD}}(y) + \lambda_{1}\|W_{\text{cls}}\|_{1} + \lambda_{\text{sp}}\bar{z}}_{\mathcal{L}_{\text{task}}} + \alpha_{\text{concept}}\,\mathcal{L}_{\text{concept}}(\text{text, geo, pose}) + \lambda_{\text{ortho}}\,\mathcal{L}_{\text{ortho}}$$
   - Tốc độ học nhẹ có warmup + cosine decay (`lr_s3_vision=5e-6`, `lr_s3_temporal=1e-4`, `lr_s3_prompts=2e-4`, `lr_s3_proj=1e-3`, `lr_s3_motif=2e-3`, gradient clipping `5.0`).
3. **Kiểm chứng Chống Trôi nghĩa Khái niệm (Concept Fidelity Audit):**
   - Tự động đo và lưu `cos3_txt`, `cos3_geo`, `geo_bce`, `pose_l1` **trước và sau Stage 3** vào `metrics.json` (`fidelity_before_s3`, `fidelity_after_s3`, `fidelity_test_s3`) cùng với `stage2_test` vs `test` trong `summary_per_run.csv`.

### 4.1. Kết quả kiểm chứng `v4` trên CV5 Fold 0 (`1-view`, `α=0.5`, `best@ep5`)

| Giai đoạn (cùng CV5 Fold 0) | Gates `(txt, geo, pose)` | Test Acc (%) | Test F1 | Test UAR | Test QWK | MAE | ECE | Lỗi `0↔3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Offline `text+geo` (MediaPipe + CLIP) | — | 59.38 | 0.4813 | 0.4725 | 0.6237 | 0.6692 | 0.0731 | 97 |
| Offline `geo_only` (MediaPipe trực tiếp) | — | 64.34 | 0.5144 | 0.5052 | 0.6503 | 0.6070 | 0.0231 | 128 |
| `v3` (`Sequential CBM`, thuần RGB) | `(0.95, 1.13, —)` | 62.71 | 0.4772 | 0.4964 | 0.6531 | 0.6216 | 0.0464 | 150 |
| `v4` Stage 2 Baseline *(+5 `[Pose]`)* | `(1.23, 1.04, 0.87)` | 64.51 | 0.5195 | — | 0.6808 | — | — | 114 |
| **`v4` Stage 3 Joint CBM (`best@ep5`)** | **`(1.19, 1.01, 0.84)`** | **68.07** | **0.5969** | **0.5836** | **0.8000** | **0.4969** | **0.0641** | **27** |

- **Độ trung thực khái niệm (`Concept Fidelity`) Trước vs Sau Stage 3:**
  - *Val Trước Stage 3:* `cos3_txt = 0.5338`, `cos3_geo = 0.2666`, `geo_bce = 0.1426`, `pose_l1 = 0.1987`
  - *Val Sau Stage 3 (`best@ep5`):* `cos3_txt = 0.5141` (`-0.0197`), `cos3_geo = 0.2481` (`-0.0185`), `geo_bce = 0.1453` (`+0.0027`), `pose_l1 = 0.2147` (`+0.0160`)
  - *Test Sau Stage 3 (`best@ep5`):* `cos3_txt = 0.5395`, `cos3_geo = 0.2292`, `geo_bce = 0.1468`, `pose_l1 = 0.3060`
  - **Kết luận khoa học:** Độ trung thực khái niệm chỉ dao động dưới `~0.02`, trong khi Test Acc nhảy `+5.36%`, Macro-F1 nhảy `+0.1197`, **QWK đạt `0.8000`** (`+0.1469`), và lỗi nhảy cực đoan `0↔3` giảm **82%** (`150 → 27`)!

### 4.2. Kết quả `v4.1` (`2-view`, `α=0.5`, `8 ep`) trên CV5

| Fold | Phiên bản đối chiếu (`v3` / Stage 2) | `v4.1` Best Ep | Gates `(txt, geo, pose)` | Val Acc (%) | **Test Acc (%)** | **Test F1** | **Test QWK** | Lỗi `0↔3` | Concept Fidelity Val `(Trước → Sau)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fold 2** (`s44`) | `v3`: `56.83%` / `F1 0.479` / `QWK 0.574` / `0↔3=91`<br>S2: `54.22%` / `0↔3=107` | ep 5 | `(0.98, 1.28, 0.98)` | **67.78** *(F1 0.618, QWK 0.748)* | **66.28** *(ΔS3 **+12.06%**, **+9.45%** vs v3)* | **0.5979** *(+0.119)* | **0.7780** *(+0.204)* | **7** *(-92.3%!)* | `cos3_txt`: `0.5918 → 0.5571`<br>`cos3_geo`: `0.2413 → 0.2235`<br>`geo_bce`: `0.1645 → 0.1665`<br>`pose`: `0.1803 → 0.1868` |
| **Fold 3** (`s45`) | `v3`: `61.84%` / `F1 0.482` / `QWK 0.655` / `0↔3=93`<br>S2: `Val 59.94%, Test 61.68%` / `0↔3=133` | ep 1 | `(1.00, 1.01, 0.95)` | **67.34** *(F1 0.560, QWK 0.732)* | **65.19** *(ΔS3 **+3.51%**, **+3.35%** vs v3)* | **0.5490** *(+0.067)* | **0.7135** *(+0.059)* | **56** *(-40%!)* | `cos3_txt`: `0.5430 → 0.5296`<br>`cos3_geo`: `0.2431 → 0.2321`<br>`geo_bce`: `0.1646 → 0.1686`<br>`pose`: `0.1680 → 0.2255` |
| **TB 3 fold Joint (`F0 v4, F2–F3 v4.1`)** | `v3` TB 3 fold: `60.46%` / `F1 0.479` / `QWK 0.627` / `0↔3=111.3` | — | — | **67.97** | **66.51** *(**+6.05%** vs v3)* | **0.5813** *(**+0.102**)* | **0.7638** *(**+0.137**)* | **30.0** *(**−73%** lỗi!)* | Độ trung thực khái niệm giữ ổn định (`cos3_txt` lệch chỉ `0.013–0.035`). |


