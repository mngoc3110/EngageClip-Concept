# EngageCLIP-Concept

Kiến trúc **Cổ chai Khái niệm Hai Luồng Giải thích Nội tại (Dual-Stream Explainable Concept Bottleneck)** cho bài toán dự đoán mức độ tập trung của người học trên bộ dữ liệu **EngageNet (EmotiW 2023, 11.206 clip, 133 người học)**.

- **Đối chiếu 1-v-1 với EngageCLIP:** Giữ nguyên nhánh thị giác của EngageCLIP (`CLIP ViT-B/32 + CTA/IIA + VPLM + MIT`), mở rộng thêm **Luồng Thân trên + Bàn học dùng chung trọng số `ViT-B/32`**, thay toàn bộ đầu phân loại hộp đen bằng **Tầng 1 (Cổ chai Khái niệm Tách bạch)** và **Tầng 2 (`MoTIF` Thời gian + Tương tác Cặp Chính xác `Pairwise FM`)**.
- **100% thuần RGB lúc Test (không chạy MediaPipe), 100% giải thích nội tại (không nhánh ẩn hộp đen ở bản V5 chuẩn), suy luận 1 lượt sạch (KHÔNG TTA).**

![Sơ đồ kiến trúc EngageCLIP-Concept V5](docs/engageclip_concept_v5_archify.png)

---

## 1. Kết quả nổi bật (Tóm tắt đối chiếu)

### 1.1. Tiến trình các phiên bản mô hình thuần RGB (`EngageCLIP-Concept`)

| Phiên bản | Kiến trúc & Cải tiến chính | Giao thức | Test Acc (%) | Macro-F1 | QWK | Lỗi `0↔3` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| *EmotiW '23 Official* | MARLIN + Transformer *(hộp đen)* | Official `94/11/28` | 62.00 | — | — | — |
| *EngageNet MARLIN* | MARLIN + Transformer *(hộp đen)* | Official `94/11/28` | 65.20 | — | — | — |
| *EngageNet OpenFace* | OpenFace + Transformer *(cần OpenFace lúc Test)* | Official `94/11/28` | 67.61 | — | — | — |
| *EngageCLIP (EAAI 2026)* | Hộp đen RGB *(chia CV5 theo giới tính, không mở code)* | CV5 `3:1:1` | *70.71 ± 1.52* | — | — | — |
| **`v2`** | Sequential CBM (`ViT frozen`, `λ_geo=5.0`) | Official `94/11/28` | 65.65 | 0.4983 | 0.6971 | 86 |
| **`v3`** | Sequential CBM + `last4` + `Pose_eye` aux + EMD Loss | CV5 *(TB F0–F3)* | 60.75 | 0.4882 | 0.6395 | 103 |
| **`v4`** | Joint CBM Stage 3 + 5 `[Pose]` liên tục vào MoTIF | CV5 Fold 0 | 68.07 | 0.5969 | 0.8000 | 27 |
| **`v4.1`** | Joint CBM `2-view` *(TB 3 fold F0, F2, F3)* | CV5 *(3 fold)* | 66.51 | 0.5813 | 0.7638 | 30.0 |
| **`v5` (Chính thức — 5 Fold)** | **Dual-Stream Mặt + Thân trên + FINCH sạch (`ΔROI`) + `R_miss` + MoTIF Pairwise (`R=8`) + tắt `hflip` + Stage-3 EMA** | **CV5 `3:1:1` (Đủ 5/5 Fold)** | **66.06 ± 2.02** *(Val: 67.88 ± 2.64; Đỉnh: **68.32**)* | **0.5854 ± 0.0285** | **0.7578 ± 0.0283** | **26.4 ± 18.8** *(**−74% lỗi**)* |

#### Chi tiết từng Fold của `EngageCLIP-Concept V5` (100% thuần khái niệm, thuần RGB lúc Test, KHÔNG TTA)

| Fold | Val Acc (%) | **Test Acc (%)** | **Macro-F1** | **UAR** | **QWK** | **MAE** | **ECE** | **Lỗi `0↔3`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 0 (`s42`) | 65.67 | **68.32** | 0.6044 | 0.5932 | **0.8018** | 0.4997 | 0.0590 | 27 |
| Fold 1 (`s43`) | 66.42 | 64.11 | 0.5446 | 0.5274 | 0.7309 | 0.5255 | 0.0894 | 55 |
| Fold 2 (`s44`) | 68.26 | 64.77 | 0.5784 | 0.5757 | 0.7610 | 0.5130 | **0.0452** | 11 |
| Fold 3 (`s45`) | 66.76 | **68.18** | **0.6194** | **0.6110** | 0.7606 | **0.4779** | 0.0755 | 31 |
| Fold 4 (`s46`) | **72.30** | 64.93 | 0.5805 | 0.5638 | 0.7346 | 0.5096 | 0.0690 | **8** |
| **Trung bình 5 Fold (Mean ± Std)** | **67.88 ± 2.64** | **66.06 ± 2.02** | **0.5854 ± 0.0285** | **0.5742 ± 0.0317** | **0.7578 ± 0.0283** | **0.5051 ± 0.0178** | **0.0676 ± 0.0167** | **26.4 ± 18.8** |

### 1.2. Chứng cứ định lượng Tầng 1 Ngoại tuyến trên đủ 5 Fold CV5 (`V5` vs `V3/V4`)

| Chế độ (Trung bình 5 Fold Offline) | Bản cũ (`V3/V4`) | **Bản `V5`** | Điểm sáng |
| :--- | :---: | :---: | :--- |
| `text_face` (30 khái niệm mặt) | 52.24% / QWK 0.406 | 51.40% / QWK 0.438 | — |
| **`text_body` (chỉ 13 khái niệm thân trên)** | *(chưa có)* | **53.60% / QWK 0.467** | **13 khái niệm thân trên vượt toàn bộ 30 khái niệm mặt (+2.20%); Fold 0 nhảy +14.0%!** |
| **`geo_only` (FINCH sạch `ΔROI`)** | 61.90% / QWK 0.601 | **63.45% / QWK 0.664** | **Thắng 5/5 fold (+1.55% Acc, +0.063 QWK, −21% lỗi `0↔3`)** |
| **`txt+geo+p` (Pairwise FM `R=8`)** | 60.87% / QWK 0.610 | **61.50% / QWK 0.633** | **+0.63% Acc, +0.018 F1, +0.023 QWK, −20% lỗi `0↔3`** |

> Toàn bộ lịch sử chi tiết từng phiên bản, độ trung thực khái niệm trước/sau Stage 3 và từng fold được lưu tại [docs/EXPERIMENTS_LOG.md](docs/EXPERIMENTS_LOG.md).

---

## 2. Kiến trúc `EngageCLIP-Concept V5` (5 trụ cột chính)

1. **Đầu vào Hai Luồng Đồng bộ (`scripts/prepare_upper_body_crops.py`):**
   - **Luồng A (Mặt `224×224` MTCNN):** Mắt, miệng, chân mày, hướng nhìn, biểu cảm vi mô.
   - **Luồng B (Thân trên + Bàn học `224×224`):** Khung vuông toàn chiều cao `min(W, H) × min(W, H)` neo theo trung vị khuôn mặt, trích đồng bộ 2-view bằng `cap.grab()` tuyến tính chống lỗi WebRTC 1000-fps. Mở khóa toàn bộ **13 khái niệm `upper_body`** (`phone`, `holding phone`, `notebook`, `open book`, `pen`, `cup`, `bottle`, `empty chair`, `another person`, `head: resting on desk`, `hand: writing notes`, `posture: upright still <-> leaning back`, `body: leaning forward`).
   - Mặc định **tắt `RandomHorizontalFlip` (`--hflip-prob 0.0`)** để không phá dấu của `yaw`, `roll` và các cụm FINCH trái/phải.
2. **Nhánh Thị giác Hai Luồng Dùng chung `CLIP ViT-B/32` (`scripts/engageclip_visual.py`):**
   - **Luồng Mặt:** `CLIP ViT-B/32 (last4)` + `CTA/IIA` + `VPLM (20 LFP + 10 GVP)` + `MIT Head` → `X_face ∈ R^{5×512}`.
   - **Luồng Thân trên:** Chia sẻ **cùng 1 bộ trọng số `CLIP ViT-B/32`** (50 token chuẩn, tự động bật `torch.no_grad()` cho 8 tầng đầu đóng băng khi `vit_mode=last4` giúp tiết kiệm ~70% VRAM/backward) + `Body Temporal MIT` (2 tầng) → `X_body ∈ R^{5×512}`.
3. **Tầng 1 — Cổ chai Khái niệm Tách bạch (`DisentangledConceptBottleneck`):**
   - `W_text_face (512 → 30)` từ `X_face` và `W_text_body (512 → 13)` từ `X_body`: học theo nhãn mềm từ điển sạch [configs/concepts_v2_structured.json](configs/concepts_v2_structured.json) (đã lọc MPNet+CLIP & Submodular chỉ trên Train) bằng **Cosine Cubed Loss**.
   - `W_geo (512 → 32–44)`: học cụm **FINCH sạch danh tính (`--clip-delta-roi`)** — trừ trung vị từng clip trên 184 chiều tọa độ 3-ROI để loại rò rỉ cấu trúc xương mặt, giữ nguyên tuyệt đối 5 chỉ số `yaw, pitch, roll, EAR, MAR` (trọng số `×4.0`), học bằng `5.0·Soft-BCE + 0.5·Masked Cos³`.
   - `W_pose (512 → 5)` + `W_miss ([X_face; X_body] 1024 → 1)`: hồi quy thuần RGB 5 chỉ số `(yaw, pitch, roll, EAR, MAR)` (`Smooth-L1`) và tỷ lệ vắng/khuất mặt `R_miss` (`Soft-BCE`), đưa thẳng vào Tầng 2 thành **6 khái niệm `[Pose + Miss]` liên tục**.
   - Ràng buộc trực giao kép `L_ortho` (`W_text_face ⊥ W_geo` & `W_text_body ⊥ W_geo`) + chuẩn hóa Z-score từng nhánh.
4. **Tầng 2 — `MoTIF` Bảo toàn Giải thích + Tương tác Cặp Chính xác (`MoTIFTemporalHead`):**
   - **4 cổng nhánh học độc lập:** `g_text`, `g_body`, `g_geo`, `g_pose`.
   - `Diagonal Temporal Attention` (chú ý độc lập từng cột khái niệm qua $T = 5$ cửa sổ, không trộn chéo) → `Per-Concept Affine + Softplus` ($z_{t,c} \ge 0$, `concept_dropout=0.15`).
   - **Sparse Linear + Pairwise Factorization Machine thưa (`--pairwise-rank 8`, ma trận $V, U$ phạt $L_1$):** phân biệt ngữ cảnh tổ hợp (ví dụ *cúi đầu + viết bài* vs *cúi đầu + cầm điện thoại* vs *cúi đầu + nhắm mắt*) → `LSE Pooling` theo nhiệt độ $\tau$.
   - Xuất giải thích 2D chính xác 100% (`test_explanations_2d.json`): **Top-5 đơn khái niệm + Top-3 cặp khái niệm (`top3_concept_pairs`) + trọng số từng cửa sổ 2 giây (`π_t`)**.
5. **Huấn luyện 3 Giai đoạn (`Stage 1 → Stage 2 → Stage 3 Joint CBM + Weight EMA`):**
   - **Stage 1:** Căn chỉnh nhánh thị giác 2 luồng + 4 đầu chiếu khái niệm.
   - **Stage 2:** Khóa Tầng 1, cache khái niệm để làm nóng `MoTIF Pairwise` bằng `CE (Label Smoothing 0.05) + 1.0·Ordinal EMD Loss`.
   - **Stage 3:** Mở khóa đồng thời toàn mạng với `L_task + α·L_concept (α = 0.35) + L_ortho` + **`ModelEMA (decay = 0.995)`**; tự động kiểm chứng `Concept Fidelity` trước/sau Stage 3.
   - **Tùy chọn Ablation `v5.1` (`--residual-dim 64`):** Gắn nhánh Residual nhỏ `[X_face; X_body] → 64 → 4` bị phạt $L_2$ mạnh (`--lambda-res`) kèm loss phụ giữ nhánh khái niệm (`--lambda-concept-aux`), tự động báo cáo `concept_only_acc_pct` và `residual_share_pct` (mặc định `0` = tắt ở V5 thuần).

---

## 3. Cấu trúc thư mục

```text
engageclip-concept/
├── configs/
│   └── concepts_v2_structured.json           # Từ điển Text Concept v2 (52 cụm sạch, ≤ 23 ký tự)
├── docs/
│   ├── EXPERIMENTS_LOG.md                    # Nhật ký tổng hợp toàn bộ phiên bản v1 → v5 & kết quả báo cáo
│   ├── HANDOFF_SESSION_STATE.md              # Tài liệu phân tích nguyên nhân gốc & trạng thái phiên
│   ├── engageclip_concept_v5_archify.png     # Sơ đồ kiến trúc V5 vẽ bằng Archify (PNG 2x)
│   ├── engageclip_concept_v5_archify.svg     # Sơ đồ kiến trúc V5 vẽ bằng Archify (Vector SVG)
│   └── engageclip_concept_block_archify.{png,svg}  # Sơ đồ kiến trúc v1 (lưu lịch sử)
├── scripts/
│   ├── prepare_upper_body_crops.py           # Trích crop vuông thân trên + bàn học 2-view đồng bộ (224×224)
│   ├── finch.py                              # Gom cụm phân cấp FINCH + Medoid + gán mềm L1
│   ├── extract_offline_concepts.py           # Trích & lọc nhãn mềm 1A (Face+Body) + 1B (Clean FINCH ΔROI)
│   ├── sanity_check_tier1.py                 # Kiểm chứng Tầng 1 (Face / Body / Geo / Pairwise)
│   ├── engageclip_visual.py                  # Nhánh thị giác Dual-Stream Shared-ViT (Mặt + Thân trên)
│   ├── engageclip_concept_model.py           # Tầng 1 Disentangled Bottleneck + Tầng 2 MoTIF Pairwise + Residual v5.1
│   └── train_engageclip_concept.py           # Huấn luyện 3 giai đoạn (Stage 1→2→3 Joint + EMA) & xuất XAI 2D
├── requirements.txt
└── README.md
```

---

## 4. Hướng dẫn chạy toàn bộ quy trình `V5`

### Cài đặt thư viện
```bash
pip install -r requirements.txt
pip install git+https://github.com/openai/CLIP.git
```

### Bước A: Trích khung ảnh Thân trên + Bàn học 2-view (chạy 1 lần trên CPU)
```bash
python scripts/prepare_upper_body_crops.py \
  --split-csv /path/to/engageclip_faces/splits/cv5_3_1_1.csv \
  --video-root /path/to/EmotiW_2023_EngageNet \
  --out-root ./upper_body_crops \
  --num-frames 20 --num-views 2 --image-size 224 --jpeg-quality 85 --workers 4
```

### Bước B: Tạo cache khái niệm V5 (Mặt + Thân trên + FINCH sạch `ΔROI`, chỉ fit trên Train)
```bash
for FOLD in 0 1 2 3 4; do
  python scripts/extract_offline_concepts.py \
    --faces-root /path/to/engageclip_faces \
    --ctx-faces-root ./upper_body_crops \
    --concepts-json configs/concepts_v2_structured.json \
    --protocol cv5 --fold $FOLD \
    --out-dir ./cv5_v5_cache \
    --clip-cache ./cv5_v5_cache/clip_face_cache.pt \
    --ctx-clip-cache ./cv5_v5_cache/clip_body_cache.pt \
    --geom-cache ./geom_raw_cache.pt

  python scripts/sanity_check_tier1.py \
    --concepts-cache ./cv5_v5_cache/cv5_fold${FOLD}/offline_concepts.pt \
    --pairwise-rank 8 \
    --out-json ./cv5_v5_cache/cv5_fold${FOLD}/tier1_probe_v5.json
done
```

### Bước C: Huấn luyện 3 giai đoạn (`V5` thuần 100% hoặc `V5.1` Residual Ablation)
```bash
# 1) EngageCLIP-Concept V5 thuần 100% giải thích (bản chuẩn 2-view, ~10h/fold trên P100)
python scripts/train_engageclip_concept.py \
  --faces-root /path/to/engageclip_faces \
  --ctx-faces-root ./upper_body_crops \
  --concepts-cache ./cv5_v5_cache \
  --out-dir ./runs_cv5_v5_f0 \
  --protocol cv5 --folds 0 --seeds 42 \
  --mode rgb --vit-mode last4 --body-temporal-layers 2 \
  --motif-pose --use-miss-cue \
  --pairwise-rank 8 --lambda-pair 1e-4 \
  --vis-dropout 0.20 --concept-dropout 0.15 \
  --ema-decay 0.995 --hflip-prob 0.0 --alpha-concept 0.35 \
  --stage1-epochs 10 --stage2-epochs 30 --stage3-epochs 8 \
  --batch-size 8 --grad-accum 4 --num-workers 2 \
  --dual-train-views --amp --resume \
  --version-tag v5_dual_body_cleanfinch_pair_ema

# 2) Bản nhanh CV5 (~3h/fold trên P100: 1-view + 6 ep S1 + 6 ep S3, khuyến nghị --num-workers 2 trên Python 3.13)
python scripts/train_engageclip_concept.py \
  --faces-root /path/to/engageclip_faces \
  --ctx-faces-root ./upper_body_crops \
  --concepts-cache ./cv5_v5_cache \
  --out-dir ./runs_cv5_v5_f12 \
  --protocol cv5 --folds 1 2 --seeds 42 \
  --mode rgb --vit-mode last4 --body-temporal-layers 2 \
  --motif-pose --use-miss-cue \
  --pairwise-rank 8 --lambda-pair 1e-4 \
  --vis-dropout 0.20 --concept-dropout 0.15 \
  --ema-decay 0.995 --hflip-prob 0.0 --alpha-concept 0.35 \
  --stage1-epochs 6 --stage2-epochs 30 --stage3-epochs 6 \
  --batch-size 8 --grad-accum 4 --num-workers 2 \
  --no-dual-train-views --amp --resume \
  --version-tag v5_pure_fast_1view

# 3) Ablation v5.1 Residual CBM (tái dùng stage1_best.pt có sẵn -> chỉ ~1.4h/fold)
python scripts/train_engageclip_concept.py \
  --faces-root /path/to/engageclip_faces \
  --ctx-faces-root ./upper_body_crops \
  --concepts-cache ./cv5_v5_cache \
  --init-stage1-from ./runs_cv5_v5_f0 \
  --out-dir ./runs_cv5_v51_res64_f0 \
  --protocol cv5 --folds 0 --seeds 42 \
  --mode rgb --vit-mode last4 --body-temporal-layers 2 \
  --motif-pose --use-miss-cue \
  --pairwise-rank 8 --lambda-pair 1e-4 \
  --residual-dim 64 --res-dropout 0.20 --lambda-res 0.002 \
  --lambda-concept-aux 0.15 --lr-s3-res 3e-3 --res-weight-decay 1e-2 \
  --vis-dropout 0.20 --concept-dropout 0.15 \
  --ema-decay 0.995 --hflip-prob 0.0 --alpha-concept 0.20 \
  --stage1-epochs 6 --stage2-epochs 30 --stage3-epochs 6 \
  --batch-size 8 --grad-accum 4 --num-workers 2 \
  --no-dual-train-views --amp --resume \
  --version-tag v51_residual64_f0
```

Chuyển `--mode` để chạy bộ ablation nhánh:
- `rgb`: Suy luận **100% thuần RGB** qua toàn bộ cổ chai khái niệm (chế độ chính, đối chiếu 1-v-1 với EngageCLIP).
- `hybrid`: Giữ nhánh Text từ RGB, dùng trực tiếp đặc trưng hình học FINCH ở Test để đo trần thông tin.
- `text_only` / `geo_only`: Đánh giá đóng góp từng nhánh riêng biệt.

Đầu ra mỗi lượt chạy gồm: `metrics.json`, `val_predictions.csv`, `test_predictions.csv`, `test_explanations_2d.json` (Top-5 đơn khái niệm + Top-3 cặp khái niệm + trọng số cửa sổ `π_t`, kèm `concept_share_pct`/`residual_share_pct` nếu bật v5.1), `summary_per_run.csv` và `summary_mean_std.csv`.
