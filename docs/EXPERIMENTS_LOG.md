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

### 1.3. 5-Fold Cross-Validation V5 (`cv5_3_1_1.csv`, `C_text=43 [30 face + 13 body]`, `C_geo=32–44` Clean FINCH `delta_roi=True`)

| Fold | `C_geo` | `text_face` *(30)* (Acc / QWK) | **`text_body`** *(chỉ 13!)* (Acc / QWK) | `text_only` *(43)* (Acc / QWK) | **`geo_only` Clean** (Acc / F1 / QWK / `0↔3`) | `text+geo` (Acc / F1 / QWK / `0↔3`) | **`txt+geo+p` Pairwise** (Acc / F1 / QWK / `0↔3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 0 *(chứa `subject_117`)* | 33 | 45.12% / 0.3737 | **59.12%** / **0.6302** | 55.52% / 0.4304 | **65.03%** / 0.5136 / **0.6857** / 95 | 58.95% / 0.4635 / 0.5589 / 184 | **61.22%** / 0.4939 / **0.6490** / 120 |
| Fold 1 *(chứa `subject_26, 72`)* | 37 | 55.60% / 0.4951 | 50.17% / 0.3836 | 55.84% / 0.4892 | **65.63%** / **0.5295** / **0.6840** / 82 | 61.37% / 0.4795 / 0.6198 / 87 | **61.75%** / **0.4997** / **0.6299** / **81** |
| Fold 2 | 32 | 52.84% / 0.4234 | 50.92% / 0.4200 | 48.35% / 0.3272 | **61.38%** / 0.4930 / **0.6656** / 60 | 60.37% / **0.4988** / **0.6360** / **55** | 60.00% / 0.4725 / 0.6276 / 64 |
| Fold 3 | 33 | 59.33% / 0.5833 | 56.94% / 0.4339 | 58.65% / 0.5925 | 61.36% / 0.4527 / 0.6114 / 113 | 62.56% / **0.5138** / 0.6238 / 111 | **62.64%** / 0.5069 / **0.6248** / **107** |
| Fold 4 | 44 | 44.12% / 0.3140 | **50.85%** / **0.4646** | 49.01% / 0.3660 | **63.86%** / 0.4621 / 0.6749 / 35 | 62.12% / **0.4965** / **0.6859** / **17** | 61.88% / 0.4821 / 0.6347 / 29 |
| **Trung bình 5 Fold V5** | — | 51.40% / 0.4379 | **53.60%** / **0.4665** | **53.47%** / **0.4411** | **63.45%** / **0.4902** / **0.6643** / **77.0** | **61.07%** / **0.4904** / **0.6249** / **90.8** | **61.50%** / **0.4910** / **0.6332** / **80.2** |
| **So với bản cũ (V3/V4)** | gọn hơn | — | *13 body > 30 face (+2.20%!)* | **+1.23%** / **+0.036** | **+1.55%** / **+0.017** / **+0.063** *(thắng 5/5 fold!)* | +0.20% / +0.018 / +0.015 | **+0.63%** / **+0.018** / **+0.023** / **−20% lỗi 0↔3** |

- **3 phát hiện đắt giá từ Kiểm định Tầng 1 V5 (5-fold):**
  1. **FINCH sạch danh tính (`delta_roi=True`) thắng tuyệt đối 5/5 fold:** `geo_only` tăng từ `61.90%` → **`63.45%`** (`+1.55%`), **QWK nhảy vọt `+0.0632`** (`0.6011 → 0.6643`, riêng Fold 1 `+3.03%`, Fold 4 `+0.116` QWK), giảm 21% lỗi `0↔3` (`97.6 → 77.0`) dù số cụm gọn hơn hẳn (`stat=11–15` thay vì `17–26`).
  2. **13 khái niệm Thân trên (`text_body`) đánh bại toàn bộ 30 khái niệm Khuôn mặt (`text_face`):** TB 5 fold **`53.60%` vs `51.40%`** (`+2.20%`, Val TB `57.04% vs 55.06%`, QWK `0.4665 vs 0.4379`); riêng Fold 0 nhảy **`+14.00%`** (`45.12% → 59.12%`, QWK `0.3737 → 0.6302`) và đưa ca khó `subject_117` từ `19.7%` (`23` nhảy `0↔3`) lên **`46.1%` với `0` lần nhảy `0↔3`**!
  3. **Pairwise FM (`txt+geo+p`) vượt mọi cấu hình đa nhánh cũ:** `61.50%` / F1 `0.4910` / QWK `0.6332` / giảm **−20%** lỗi `0↔3` (`100.4 → 80.2`); đặc biệt ca khó `subject_117` tăng từ `28.9%` (`12` jumps) lên **`51.3%` (`4` jumps)**!

---

## 2. Tổng hợp các Phiên bản Mô hình Thuần RGB (`EngageCLIP-Concept`)

| Phiên bản | Commit | Kiến trúc & Thay đổi chính | Giao thức | Tham số khả huấn | Test Acc (%) | Test F1 | Test QWK | Lỗi `0↔3` | Trạng thái & Nhận xét |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **v1** | `aff27aa`..`a1dabaa` | Khởi tạo 2 giai đoạn (`Sequential CBM`, `ViT frozen`) | Official (s42) | 38.95M | 50.27 *(lỗi)* | 0.1673 | 0.0000 | 457 | **Lỗi bug `batch_first` của OpenAI CLIP** làm sụp đổ biểu diễn về hằng số (đoán 1 lớp). Đã chẩn đoán & sửa triệt để ở `v2`. |
| **v2** | `813ddf1`..`f2562f9` | Sửa `batch_first=False` + L2-norm đầu vào cổ chai (`×10`) + `proj_geo.bias=-3.0` + `λ_geo=5.0, λ_geo_cos=0.5` + `lr_temporal=2e-4` (`Sequential CBM`, `ViT frozen`) | Official (s42) | 38.95M | **65.65** *(Val 66.57)* | 0.4983 | **0.6971** | **86** | **Bước ngoặt:** Vượt EmotiW Official (`+3.65%`), EngageNet MARLIN (`+0.45%`), toàn bộ baseline MARLIN tái lập (`+0.65%`), QWK đạt kỷ lục dự án `0.6971`. |
| **v3** | `cb0fa0b` | `Sequential CBM` + Mở khóa **`last4` ViT** + Nhánh phụ **`Pose_eye` Smooth-L1** (`yaw, pitch, roll, EAR, MAR`) ở Stage 1 + **`MoTIF` Branch Gates** + **`Ordinal EMD Loss`** ở Stage 2 | CV5 `3:1:1` (Fold 0–3; Fold 4 đang chạy) | 67.70M | **60.75** *(TB 4 fold: 62.71 / 61.61 / 56.83 / 61.84)* | **0.4882** | **0.6395** | 103 *(TB)* | Thuần RGB **vượt trần Offline `text+geo` cùng 4 fold** (`60.75%` vs `60.31%`, QWK `0.6395` vs `0.6040`). Tuy nhiên bị khóa ở trần ~61–62% do nhánh Visual chưa từng học từ nhãn `y`. |
| **v4** | `7ad2e3b` | **`Joint CBM` (Stage 3, 1-view, `α=0.5`, 8 ep)** + Đưa trực tiếp **5 khái niệm `[Pose]` liên tục** vào `MoTIF` (`--motif-pose`), nạp `stage1_best.pt` từ `v3` | CV5 Fold 0 (`s42`, `best@ep5`) | 67.70M | **68.07** *(S2: 64.51; +5.36% vs v3!)* | **0.5969** *(+0.120!)* | **0.8000** *(+0.147!)* | **27** *(-82% lỗi!)* | **ĐỘT PHÁ LỚN:** Nhảy vọt toàn diện trên mọi chỉ số (`UAR=0.5836, MAE=0.4969, ECE=0.0641`), giữ độ trung thực khái niệm gần như nguyên vẹn (`cos3_txt` Val `0.5338→0.5141`, Test `0.5395`)! |
| **v4.1** | `7ad2e3b` | **`Joint CBM` 2-view an toàn (`v4.1-safe`):** bật **`--dual-train-views`** (2 view/clip giống EngageCLIP) + `8 ep` Stage 3 + `α=0.5` + `lr_s3_vision=5e-6` + `--motif-pose` | CV5 `3:1:1` *(Fold 2 & 3 xong)* | 67.70M | **65.74** *(F2: 66.28 / F3: 65.19; +6.4% vs v3)* | **0.5735** *(F2: 0.598 / F3: 0.549)* | **0.7458** *(F2: 0.778 / F3: 0.714)* | **31.5** *(F2: 7 / F3: 56)* | Tăng mạnh và nhất quán trên cả 2 fold (+9.45% ở F2, +3.35% ở F3), giữ độ trung thực khái niệm chặt (`cos3_txt` lệch `0.013–0.035`). Tính gộp 3 fold Joint (`F0, F2, F3`): TB **66.51% Acc / 0.581 F1 / 0.764 QWK / 30 lỗi 0↔3** (+6.05% Acc so với `v3`). |
| **v5** | `57bc036`..`3ecc2a5` | **End-to-End Dual-Stream Face + Upper-Body (100% thuần khái niệm, KHÔNG TTA):** (1) Khung thân trên vuông toàn chiều cao 2-view (`prepare_upper_body_crops.py`, 13 khái niệm `upper_body`); (2) **Shared-ViT Body Stream** (`body_temporal_head` 2 tầng); (3) **FINCH sạch danh tính** (`--clip-delta-roi`); (4) Cờ `[Pose] face_absent_ratio` (`R_miss` thuần RGB); (5) **MoTIF Pairwise FM thưa (`R=8`)** phân rã cặp chính xác 100%; (6) Tắt `hflip` (`0.0`) + `vis_dropout=0.20, concept_dropout=0.15` + **Stage-3 Weight EMA (`0.995`)** | **CV5 `3:1:1` (Đủ 5/5 Fold)** | ~74.0M | **66.06 ± 2.02** *(Val: **67.88 ± 2.64**; S2: 62.27 ± 2.27; Đỉnh F0: **68.32**, F3: **68.18**)* | **0.5854 ± 0.0285** *(+0.097 vs v3!)* | **0.7578 ± 0.0283** *(+0.118 vs v3!)* | **26.4 ± 18.8** *(**−74% lỗi!**)* | **HOÀN TẤT TRỌN BỘ 5-FOLD CV (7/7 chỉ số):** Vượt `v3` (`+5.31%` Acc, `+0.097` F1, `+0.118` QWK, −74% lỗi `0↔3`), vượt Offline V5 `txt+geo+p` (`+4.56%` Acc, `+0.125` QWK), vượt EmotiW '23 Official (`62.00%`) và EngageNet MARLIN (`65.20%`); `UAR = 0.5742 ± 0.0317`, `MAE = 0.5051 ± 0.0178`, `ECE = 0.0676 ± 0.0167`. |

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

---

## 5. Chi tiết Thiết kế Phiên bản `v5` (Dual-Stream Face + Upper-Body, Clean FINCH, Exact Pairwise MoTIF, EMA — KHÔNG TTA)

Phiên bản `v5` giải quyết đồng thời cả **6 nút thắt gốc rễ** được chẩn đoán từ `v4/v4.1` mà vẫn giữ **100% khái niệm giải thích nội tại (không có nhánh residual hộp đen)**, **100% đầu vào thuần RGB lúc Test (không chạy MediaPipe)**, và **1 lượt suy luận sạch (KHÔNG TTA)**:

1. **Khung ảnh Thân trên + Bàn học đồng bộ 2-view (`scripts/prepare_upper_body_crops.py`):**
   - Dùng đúng công thức lấy mẫu 20 khung tuyến tính `cap.grab()` chống lỗi WebRTC 1000-fps của `prepare_faces_mtcnn.py` để khớp từng khung với `engageclip_faces`.
   - Cắt khung vuông toàn chiều cao `min(W, H) × min(W, H)` neo ngang theo trung vị mặt (giữ nguyên tỷ lệ 1:1, không rung khung giữa các frame, thu trọn bàn học, tay, điện thoại, vở, bút, ghế trống, người thứ hai).
   - Mở khóa đầy đủ **13 khái niệm `upper_body`** trong `concepts_v2_structured.json` (`phone`, `holding phone`, `notebook`, `open book`, `pen`, `cup`, `bottle`, `empty chair`, `another person`, `posture: upright still <-> leaning back`, `head: resting on desk`, `hand: writing notes`, `body: leaning forward`). Sửa lỗi cũ ở `extract_offline_concepts.py` (chấm `pair_posture_still_restless` đúng trên nhánh thân trên `vis_ctx`).
2. **Nhánh Thị giác Hai Luồng Dùng chung `CLIP ViT-B/32` (`scripts/engageclip_visual.py`, `engageclip_concept_model.py`):**
   - **Luồng Mặt (`Face Stream`):** Giữ nguyên toàn bộ `EngageCLIPVisualBranch` (`CTA/IIA + VPLM + MIT`) → `X_face ∈ R^{B×5×512}` → chiếu ra `[Face-Text]`, `[Geo]`, `[Pose 5 chiều]`.
   - **Luồng Thân trên (`Body Stream`):** Chia sẻ **cùng 1 bộ trọng số `CLIP ViT-B/32`** (50 token chuẩn, không cộng 30 token prompt và tự động chạy `no_grad` trên 8 tầng đóng băng đầu tiên khi `vit_mode=last4` → tiết kiệm ~70% VRAM/backward!) + đầu thời gian `body_temporal_head` (2 tầng MIT) → `X_body ∈ R^{B×5×512}` → chiếu ra `[Body-Text]`.
   - **Cờ vắng mặt thuần RGB (`--use-miss-cue`):** Nhánh `proj_miss_aux` nhận `[X_face, X_body]` học dự đoán `R_miss` (tỷ lệ vắng mặt / gục đầu / che mặt) bằng `Soft-BCE` trên toàn bộ cửa sổ và đưa thành khái niệm `[Pose] face_absent_ratio` thứ 6 vào `MoTIF`.
3. **FINCH Sạch Danh tính (`--clip-delta-roi`, 0 giây MediaPipe thêm):**
   - Tái sử dụng nguyên `geom_raw_cache.pt`, trừ trung vị theo từng clip trên 184 chiều tọa độ 3-ROI (`stat[:, :, 10:]`) trước khi chuẩn hóa & chạy `FINCH 1B-Static`, đồng thời giữ nguyên tuyệt đối `yaw, pitch, roll, EAR, MAR` (trọng số `×4.0`). Triệt tiêu rò rỉ cấu trúc xương mặt theo từng người học!
4. **Sửa lỗi ngầm `RandomHorizontalFlip` phá giám sát hướng đầu & FINCH (`--hflip-prob 0.0`):**
   - Ở `v1–v4`, `RandomHorizontalFlip(p=0.5)` lật gương ảnh đầu vào nhưng giữ nguyên nhãn `yaw`, `roll`, `head: turned left/right` và cụm FINCH trái/phải chưa lật, làm nhiễu 50% tín hiệu giám sát Stage 1 & 3. Tắt lật ngang mặc định (`0.0`) làm sạch hoàn toàn giám sát hình học và hướng nhìn.
5. **Tương tác Cặp Khái niệm Thưa Chính xác (`MoTIF` Pairwise Factorization Machine, `--pairwise-rank 8`):**
   - Bổ sung ma trận nhân tử đối xứng hạng thấp $(V \in \mathbb{R}^{C \times 8}, U \in \mathbb{R}^{4 \times 8}, \sim 750$ tham số, phạt thưa $L_1$):
     $$\ell_{t,k} = b_k + \sum_{c} W_{k,c} z_{t,c} + \sum_{i < j} \left(\frac{1}{\sqrt{C}}\sum_{r=1}^{R} U_{k,r} V_{i,r} V_{j,r}\right) z_{t,i} z_{t,j}$$
   - Cho phép mô hình học luật tổ hợp AND/XOR (`cúi đầu + viết bài` vs `cúi đầu + nhắm mắt` vs `cúi đầu + cầm điện thoại`) và phân rã chính xác 100% ra `top3_concept_pairs` trong `test_explanations_2d.json` (tổng bias + đóng góp đơn + đóng góp cặp bằng chính xác logit có trọng số, sai số `< 1e-5`, **0% hộp đen**).
6. **Chống Overfitting Stage 3 & Weight EMA (`--vis-dropout 0.20 --concept-dropout 0.15 --ema-decay 0.995`):**
   - Giảm tốc độ học Stage 3 êm hơn (`lr_s3_temporal=4e-5`, `lr_s3_prompts=1e-4`, `lr_s3_proj=5e-4`, `lr_s3_motif=1.5e-3`, `α=0.35`) kèm `ModelEMA` trên các tham số khả huấn giúp đường cong Val ổn định, suy luận Test 1 lượt sạch (**KHÔNG TTA**).

### 5.1. Kết quả chính thức đủ **5-Fold Cross-Validation (`cv5_3_1_1.csv`)** của `v5` (100% thuần khái niệm, thuần RGB lúc Test, KHÔNG TTA)

| Fold (`v5`) | Best Ep | Gates `(txt, body, geo, pose)` | Val Acc (%) | **Test Acc (%)** | **Test F1** | **Test UAR** | **Test QWK** | **MAE** | **ECE** | **Lỗi `0↔3`** | Ghi chú & Stage 2 Baseline |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Fold 0** (`s42`, 2-view) | ep 5 | `(0.99, 1.01, 0.96, 1.42)` | 65.67 | **68.32** | **0.6044** | **0.5932** | **0.8018** | **0.4997** | **0.0590** | 27 | S2 Test: `65.84% / QWK 0.769 / 0↔3=39` *(chứa `subject_117`)* |
| **Fold 1** (`s43`, 1-view) | ep 2 | `(0.88, 1.11, 0.97, 1.16)` | 66.42 | **64.11** | 0.5446 | 0.5274 | 0.7309 | 0.5255 | 0.0894 | 55 | S2 Test: `62.41% / QWK 0.713 / 0↔3=48` *(chứa `subject_26, 72`)* |
| **Fold 2** (`s44`, 1-view) | ep 2 | `(0.80, 0.88, 0.98, 1.24)` | 68.26 | **64.77** | 0.5784 | 0.5757 | **0.7610** | 0.5130 | **0.0452** | **11** | S2 Test: `61.15% / QWK 0.682 / 0↔3=30` *(+7.94% vs v3!)* |
| **Fold 3** (`s45`, 1-view) | ep 3 | `(0.91, 0.96, 0.92, 1.09)` | 66.76 | **68.18** | **0.6194** | **0.6110** | **0.7606** | **0.4779** | 0.0755 | 31 | S2 Test: `62.24% / QWK 0.635 / 0↔3=100` *(+2.99% vs v4.1!)* |
| **Fold 4** (`s46`, 1-view) | ep 5 | — | **72.30** *(QWK 0.825!)* | **64.93** | 0.5805 | 0.5638 | 0.7346 | 0.5096 | 0.0690 | **8** | S2 Test: `59.70% / QWK 0.579 / 0↔3=88` *(ΔS3 **+5.23%**, −91% lỗi `0↔3`!)* |
| **V5 Stage 2 TB 5 Fold** | — | — | 64.18 ± 1.95 | 62.27 ± 2.27 | 0.5270 ± 0.0279 | 0.5287 ± 0.0206 | 0.6755 ± 0.0728 | 0.5799 ± 0.0245 | 0.0618 ± 0.0204 | 61.0 ± 31.1 | Chưa Joint đã vượt `v3` (`60.75%`) & Offline `txt+geo+p` (`61.50%`) |
| **V5 Stage 3 VAL TB 5 Fold** | — | — | **67.88 ± 2.64** | — | **0.5992 ± 0.0272** | **0.5872 ± 0.0298** | **0.7693 ± 0.0324** | **0.4903 ± 0.0306** | **0.0634 ± 0.0279** | **24.4 ± 17.8** | Đỉnh Fold 4 Val: **`72.30%` / F1 `0.6409` / QWK `0.8249`** |
| **V5 Stage 3 TEST TB 5 Fold** | — | — | **67.88 ± 2.64** | **66.06 ± 2.02** | **0.5854 ± 0.0285** | **0.5742 ± 0.0317** | **0.7578 ± 0.0283** | **0.5051 ± 0.0178** | **0.0676 ± 0.0167** | **26.4 ± 18.8** | **ΔS3 = +3.80% Acc, +0.058 F1, +0.082 QWK, −57% lỗi `0↔3`!** |

- **Tổng kết khoa học trên trọn bộ 5-Fold CV (`V5` thuần khái niệm 100%, thuần RGB lúc Test, KHÔNG TTA):**
  1. **Vượt trội toàn diện so với các bản tiền nhiệm và trần ngoại tuyến:**
     - So với **Offline Tầng 1 V5 (`txt+geo+p`, dùng trực tiếp MediaPipe + CLIP lúc Test):** thuần RGB `V5` vượt **`+4.56%` Acc** (`66.06% vs 61.50%`), **`+0.094` F1** (`0.5854 vs 0.4910`), **`+0.125` QWK** (`0.7578 vs 0.6332`), và cắt **−67% lỗi `0↔3`** (`80.2 → 26.4`).
     - So với **`v3` (`Sequential CBM`, `last4`):** vượt **`+5.31%` Acc** (`66.06% vs 60.75%`), **`+0.097` F1** (`0.5854 vs 0.4882`), **`+0.118` QWK** (`0.7578 vs 0.6395`), và cắt **−74% lỗi `0↔3`** (`103 → 26.4`).
     - **Hiệu ứng Stage 3 Joint CBM + EMA cực nhất quán trên 5/5 fold:** kéo Test Acc từ `62.27% → 66.06%` (`+3.80%`, tăng trên cả 5 fold từ `+1.70%` đến `+5.94%`), kéo QWK từ `0.6755 → 0.7578` (`+0.0823`), và cắt hơn nửa lỗi `0↔3` (`61.0 → 26.4`, riêng Fold 4 giảm từ `88 → 8`, Fold 2 giảm từ `30 → 11`).
  2. **Độ ổn định & độ trung thực khái niệm cao:**
     - Độ lệch chuẩn liên fold rất chặt trên mọi chỉ số (`Acc ±2.02%`, `F1 ±0.0285`, `QWK ±0.0283`, `MAE ±0.0178`, `ECE ±0.0167`).
     - Độ trung thực khái niệm giữ vững sau Stage 3 (`cos3_body` đạt `0.53–0.60`, `pose L1` chỉ `0.10–0.12`, `miss BCE` chỉ `0.017–0.049`), và cả 4/4 fold ghi nhận cổng đều nhất quán `pose (1.09–1.42) > body/geo > txt_face`.
  3. **Ý nghĩa đối chiếu benchmark:**
     - Đạt **`66.06 ± 2.02%` Test Acc** (Val **`67.88 ± 2.64%`**, đỉnh Fold 0 **`68.32%`** và Fold 3 **`68.18%`**), **`0.7578 ± 0.0283` QWK** bằng **100% cổ chai khái niệm giải thích nội tại (0% nhánh hộp đen)** và **0% MediaPipe lúc Test** — vượt EmotiW '23 Official (`62.00%`) và EngageNet MARLIN (`65.20%`), tiệm cận EngageNet OpenFace (`67.61%`) và thu hẹp khoảng cách với trần hộp đen EngageCLIP (`70.71 ± 1.52%`, khác phân tầng giới tính) xuống còn ~4.6% đổi lấy **giải thích chính xác 100% ở mức khái niệm đơn, cặp khái niệm và từng đoạn 2 giây**.



