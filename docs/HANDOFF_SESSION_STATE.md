# HANDOFF & BỘ NHỚ PHIÊN LÀM VIỆC — LUẬN VĂN THẠC SĨ `EngageCLIP-Concept`

> **Cách dùng file này khi bắt đầu phiên trò chuyện mới (hoặc sau khi `/compact`):**
> Chỉ cần gửi file này (`@projects/01_master_thesis/02_experiments/engageclip-concept/docs/HANDOFF_SESSION_STATE.md`) kèm yêu cầu tiếp theo — trợ lý sẽ nắm lại **100% bối cảnh, số liệu, đường dẫn, lỗi đã sửa, kết quả mới nhất và lộ trình tiếp theo** mà không cần giải thích lại từ đầu.

- **Ngày cập nhật:** 17/12/2026
- **Học viên:** Nguyễn Lê Minh Ngọc (`MSHV: KHMT837026`)
- **Đề tài:** Nhận diện mức độ tập trung người học có khả năng giải thích nội tại trên **EngageNet / EmotiW 2023** (11.206 clip hợp lệ, 4 lớp `0: Not-Engaged`, `1: Barely-engaged`, `2: Engaged`, `3: Highly-Engaged`, 133 người học tách độc lập theo `subject_id`).
- **Mục tiêu cốt lõi:** Xây dựng mô hình **EngageCLIP-Concept** (tích hợp nhánh Visual của `EngageCLIP` + Khối Concept 2 nhánh tách bạch + `MoTIF` giải thích 2 chiều), hướng tới **vượt mốc `70.71 ± 1.52%` của bài báo EngageCLIP (EAAI 2026)** trên giao thức 5-fold CV (`3:1:1`) trong khi giữ khả năng giải thích nội tại (khái niệm nào + ở cửa sổ 2 giây nào).
- **Quy tắc bắt buộc (`/Users/macbook/Desktop/research/AGENTS.md`):** Mọi vòng lặp/script chạy lâu đều phải bọc `from tqdm.auto import tqdm` (có `desc` & `set_postfix`); lệnh shell chạy lâu như `pip install` KHÔNG dùng `-q`.

---

## 1. Bản đồ toàn bộ file & tài nguyên quan trọng

### 1.1. Kho mã nguồn chính (`EngageClip-Concept`)
- **Thư mục cục bộ:** `/Users/macbook/Desktop/research/projects/01_master_thesis/02_experiments/engageclip-concept`
- **GitHub Remote:** https://github.com/mngoc3110/EngageClip-Concept (nhánh `main`, commit mới nhất trước handoff: `3b77e13`)
- **Các file cốt lõi:**
  - `configs/concepts_v2_structured.json`: Bộ ứng viên Text Concept v2 (class-agnostic, ≤ 30 ký tự, có phạm vi `face`, `near_face`, `upper_body` và cặp khẳng định–phủ định không chứa `"not"`).
  - `scripts/extract_offline_concepts.py`: Trích xuất Tầng 1A (CLIP + MPNet khử trùng kiểu SemHash + lọc Activation + Submodular) và Tầng 1B (MediaPipe FaceLandmarker 92 điểm 3-ROI Mắt/Miệng/Chân mày + `yaw, pitch, roll, EAR, MAR` + FINCH `1B-Static` & `1B-Dynamic` chỉ fit trên Train), hỗ trợ `--clip-cache` và `--geom-cache`. Lưu cả `Pose_eye` `(N, 5, 5)` & `Pose_valid`.
  - `scripts/engageclip_visual.py`: Nhánh Visual EngageCLIP nguyên bản (`CLIP ViT-B/32 + CTA/IIA + VPLM 20 LFP + 10 GVP + MIT`) gộp thành `T = 5` cửa sổ 2 giây (`(B, 5, 512)`). Hỗ trợ `--vit-mode` ∈ `{frozen, last2, last4, full}`.
  - `scripts/engageclip_concept_model.py`: `DisentangledConceptBottleneck` (`W_text`, `W_geo`, `proj_pose_aux`, L2-norm đầu vào `×10`, `L_ortho`) + `MoTIFTemporalHead` (Branch gates `g_text, g_geo, g_pose`, `DiagonalTemporalAttention`, Affine+Softplus, Sparse Linear, LSE Pooling, `explain()` 2D). Hỗ trợ `set_stage(1 | 2 | 3)`.
  - `scripts/train_engageclip_concept.py`: Huấn luyện 2 hoặc 3 giai đoạn:
    - Stage 1: Visual + Bottleneck (`Cosine Cubed + λ_geo·SoftBCE + λ_geo_cos·Cosine³ + λ_pose·SmoothL1 + λ_ortho·L_ortho`).
    - Stage 2: Đóng băng Tầng 1, cache concept và train `MoTIF` (`CE + LabelSmoothing + Ordinal EMD + L1 + Sparse`).
    - Stage 3 (`--stage3-epochs > 0`): Joint CBM mở khóa đồng thời Visual + Bottleneck + MoTIF với `L_task + α·L_concept + λ_ortho·L_ortho`, tự đo & lưu `Concept Fidelity` Trước/Sau Stage 3, hỗ trợ `--motif-pose` và `--init-stage1-from` (tái sử dụng `stage1_best.pt` bỏ qua Stage 1).
  - `scripts/sanity_check_tier1.py`: Kiểm chứng nhanh trần Tầng 1 (`text_only`, `geo_only`, `text+geo`).
  - `scripts/prepare_upper_body_crops.py`: Script sẵn sàng cho **Phương án 2** (cắt khung thân trên `1.8×` từ video gốc để mở khóa 12 khái niệm `upper_body`).
  - `docs/EXPERIMENTS_LOG.md`: Nhật ký chính thức toàn bộ số liệu thực nghiệm `v1 → v4.1`.
  - `docs/engageclip_concept_block_archify.png`: Sơ đồ kiến trúc khối concept (dùng trong báo cáo).

### 1.2. Tài liệu báo cáo & bài báo đã biên soạn
- **Tài liệu ôn tập & Q&A 10 bài báo Concept (8 trang A4, vừa hoàn thành 17/12):**
  `/Users/macbook/Desktop/research/projects/01_master_thesis/01_writing/reports/PHAN_TICH_CHUYEN_SAU_XAY_DUNG_CONCEPT_10_BAI_BAO.pdf`
  *(Code sinh: `generate_concept_construction_deepdive_pdf.py`)*
- **Báo cáo tuần LaTeX Overleaf (`10/12 -- 17/12`):**
  `/Users/macbook/Desktop/research/projects/01_master_thesis/01_writing/reports/weekly_report_10_12_17_12.tex`
  *(Ảnh đi kèm tại `reports/figures/cbm3/`: `pcbear_fig2.png`, `dance_fig2.png`, `trace_fig3.png`, `ratenet_engage_sketch.png`)*
- **Tóm tắt 2 trang 3 bài báo Video CBM (`PCBEAR, DANCE, TraCE`):**
  `/Users/macbook/Desktop/research/projects/01_master_thesis/01_writing/reports/BAO_CAO_TONG_HOP_3_BAI_BAO_CONCEPT_PCBEAR_DANCE_TRACE.pdf`
- **Các repo thực nghiệm trước (tham khảo đối chiếu):**
  - `projects/01_master_thesis/02_experiments/engagenet-baselines-repro` (36 chạy MARLIN baselines)
  - `projects/01_master_thesis/02_experiments/engageclip-repro` (tái lập EngageCLIP)
  - `projects/01_master_thesis/02_experiments/engageclip-cpl` (EngageCLIP + CPL)
- **Dữ liệu cục bộ trên Mac:** `/Users/macbook/Desktop/research/results_engageCLIP/engageclip_faces` (chứa ĐỦ 11.206 file `.npz`! **LUÔN truyền `--max-clips 48` khi smoke test trên Mac để tránh chạy cả 11.206 clip!**).

### 1.3. Đường dẫn Kaggle Datasets & Quy tắc vận hành Kaggle
- **Ảnh mặt MTCNN (11.206 clip, 2 view/clip):**
  `/kaggle/input/datasets/mngochocsupham/engageclip-baseline/engageclip_faces`
- **Cache Official + MediaPipe raw (`geom_raw_cache.pt`):**
  `/kaggle/input/datasets/mngochocsupham/concept-cache/concept_cache/`
- **Cache 5-fold CV (`cv5_fold0..4/offline_concepts.pt`, đã có `Pose_eye`):**
  `/kaggle/input/datasets/bearmn/cv5-engageclip-concept`
- **Notebook Output `v3` (`stage1_best.pt` của 5 fold):**
  `bearmn/engageclip-concept` — lưu ý Version cũ chứa `runs_cv5_f01` (Fold 0, 1), Version sau chứa `runs_cv5_f234` (Fold 2, 3, 4).
- **Quy tắc sống còn trên Kaggle:**
  1. **LUÔN chạy train lâu bằng `Save Version → Save & Run All`** (KHÔNG chạy tay bằng Draft Session — dễ bị reset sau ~2.5h và mất `/kaggle/working`).
  2. **KHÔNG dùng `sys.path_importer_cache.clear()` trong Jupyter Python 3.13** (gây lỗi `RpcBackendOptions: already defined` nếu chạy lại cell sau khi hủy `torch`).
  3. **Kiểm tra Fold trước khi chạy `--init-stage1-from`** bằng `list` thật (KHÔNG dùng `any(Path(r).rglob(...))` vì generator luôn `True`!):
     `hits = [p for r in S1_ROOTS for p in Path(r).rglob(f"cv5_fold{f}/seed_*/stage1_best.pt")]`
  4. **Mẹo tránh Kaggle tự nhảy Version Input:** Tạo Kaggle Dataset trực tiếp từ mục Output của Version `runs_cv5_f01` và `runs_cv5_f234` (nút `+ New Dataset` ngay trên Kaggle, mất 5 giây, không cần tải về máy).

---

## 2. Lịch sử các lỗi kỹ thuật lớn đã chẩn đoán & sửa triệt để

1. **Lỗi sụp đổ Stage 1/2 ở `v1` (`std = 0`, Test Acc `50.27%`, UAR `0.25`, QWK `0.000`):**
   - *Nguyên nhân:* OpenAI `clip` có `block.attn.batch_first == False`, nhưng code ban đầu mặc định `True` nên attention chạy trộn chéo theo chiều batch.
   - *Đã sửa (`813ddf1`):* `_is_block_batch_first(block)` + set `clip_model.visual.transformer.batch_first = False` (`batch_diff = 1.19e-07`).
2. **Lỗi `x_vis` bùng norm & nhánh `geo` bị triệt tiêu (`geo_std = 0.00035`):**
   - *Đã sửa (`813ddf1`):* L2-norm `x_vis * 10.0` trước cổ chai, `proj_geo.bias = -3.0`, `--lambda-geo 5.0`, `--lambda-geo-cos 0.5` (masked Cosine³ chỉ tính trên cột active), `lr_temporal = 2e-4`, `proj_wd = 1e-4`.
3. **Lỗi nút thắt trần thông tin Sequential CBM ở `v3` (`~60.8%` trên CV5):**
   - *Nguyên nhân:* Stage 1 chỉ học bắt chước 77 khái niệm không giám sát (mù nhãn `y`), rồi Stage 2 khóa cứng cả 67.7M tham số nhánh Visual.
   - *Đã sửa (`7ad2e3b`, `v4`):* Đưa trực tiếp 5 khái niệm liên tục `[Pose]` vào `MoTIF` (`--motif-pose`) + thêm **Stage 3 Joint CBM** (`L_task + α·L_concept + λ_ortho·L_ortho`) với chốt `best@ep0` và kiểm toán `Concept Fidelity` Trước/Sau.

---

## 3. Toàn bộ kết quả thực nghiệm đã xác minh (tới 17/12/2026)

### 3.1. Các mốc đối chiếu
- `EmotiW '23 Official (MARLIN+Transf.)`: Official Val `65.54%`, Test **`62.00%`**
- `EngageNet MARLIN+Transf. (Singh et al.)`: Official Test **`65.20%`**
- `EngageNet OpenFace+Transf. (Singh et al.)`: Official Val `69.10%`, Test **`67.61%`**
- `MARLIN Baselines tái lập (tốt nhất CNN-LSTM Std, 3 seeds)`: Official Test **`65.00 ± 0.68%`**, F1 `0.5032`, QWK `0.6553`
- `EngageCLIP + CPL (Seed 42)`: Official Test **`58.69%`**
- `EngageCLIP Paper (Jiang et al., EAAI 2026)`: CV5 `3:1:1` *(phân tầng giới tính, không có code gốc)* Test **`70.71 ± 1.52%`**

### 3.2. Kiểm định Trần Tầng 1 Offline (`sanity_check_tier1.py`, không qua Visual RGB)
- **Official (`94/11/28`, `C_text=30, C_geo=50`):**
  - `text_only`: Val `62.46%` | Test `50.44%` | F1 `0.3677` | QWK `0.2898` | `0↔3 = 317`
  - `geo_only`: Val `60.97%` | Test **`67.64%`** | F1 **`0.5220`** | QWK **`0.6846`** | `0↔3 = 99`
  - `text+geo`: Val **`64.15%`** | Test `62.59%` | F1 `0.5123` | QWK `0.6723` | ECE `0.0340` | **`0↔3 = 66`**
- **CV5 (`cv5_3_1_1.csv`, TB 5 fold):**
  - `text_only`: **`52.24%`** (QWK `0.4056`) | `geo_only`: **`61.90%`** (QWK `0.6011`) | `text+geo`: **`60.87%`** (F1 `0.4729`, **QWK `0.6103`**)

### 3.3. Các phiên bản `EngageCLIP-Concept` thuần RGB
- **`v2` (`Sequential CBM`, `ViT frozen`, `38.95M`, Official Seed 42):**
  - Val **`66.57%`** | Test **`65.65%`** | F1 `0.4983` | **QWK `0.6971`** | `0↔3 = 86` *(vượt EmotiW `+3.65%`, vượt toàn bộ MARLIN baselines)*.
- **`v3` (`Sequential CBM`, `last4 ViT`, `67.70M`, CV5):**
  - Fold 0: `62.71%` (F1 `0.477`, QWK `0.653`, `0↔3=150`)
  - Fold 1: `61.61%` (F1 `0.515`, QWK `0.676`, `0↔3=78`)
  - Fold 2: `56.83%` (F1 `0.479`, QWK `0.574`, `0↔3=91`)
  - Fold 3: `61.84%` (F1 `0.482`, QWK `0.655`, `0↔3=93`)
  - Fold 4: *(đã chạy xong trong `runs_cv5_f234`, chờ user gửi `summary_per_run.csv` để điền)*
  - **TB 4 fold (`0–3`):** Test **`60.75%`**, F1 `0.4882`, QWK `0.6395` *(vượt trần Offline `text+geo` cùng 4 fold `60.31%` / QWK `0.6040`)*.
- **`v4 / v4.1` (`Joint CBM` Stage 3 + 5 `[Pose]` trực tiếp vào `MoTIF`, `last4`, `α=0.5`, CV5):**
  - **Fold 0** (`v4`, 1-view, `best@ep5`): Stage 2 `64.51%` → **Test `68.07%`** (`+5.36%` vs `v3`) | **F1 `0.5969`** | UAR `0.5836` | **QWK `0.8000`** | MAE `0.4969` | ECE `0.0641` | **`0↔3 = 27`** (`-82%`) | Fidelity Val `cos3_txt: 0.5338→0.5141` (Test `0.5395`), `cos3_geo: 0.2666→0.2481`.
  - **Fold 2** (`v4.1`, 2-view, `best@ep5`): Stage 2 `54.22%` → **Test `66.28%`** (`ΔS3 +12.06%`, `+9.45%` vs `v3`) | **F1 `0.5979`** | **QWK `0.7780`** | **`0↔3 = 7`** (`-92.3%` trên 2.180 clip!) | Fidelity Val `cos3_txt: 0.5918→0.5571`, `geo_bce: 0.1645→0.1665`, `pose: 0.1803→0.1868`.
  - **Fold 3** (`v4.1`, 2-view, `best@ep1`): Stage 2 `61.68%` → **Test `65.19%`** (`ΔS3 +3.51%`, `+3.35%` vs `v3`) | **F1 `0.5490`** | **QWK `0.7135`** | **`0↔3 = 56`** (`-40%`) | Fidelity Val `cos3_txt: 0.5430→0.5296`, `cos3_geo: 0.2431→0.2321`.
  - **TB 3 fold Joint (`F0, F2, F3`):** **Test `66.51%`** (`+6.05%` vs `v3` `60.46%`) | **F1 `0.5813`** (`+0.102`) | **QWK `0.7638`** (`+0.137`) | **`0↔3 = 30.0`** (`-73%`!).

---

## 4. Chẩn đoán chuyên sâu: 6 nguyên nhân kìm Accuracy ở ~66.5% (liên hệ trực tiếp PCBEAR / DANCE / TraCE / MoTIF / VLG-CBM)

1. **Mất sạch nhánh `Object / Scene` do ảnh cắt sát mặt `224×224` (DANCE / TraCE):** Trong `concepts_v2_structured.json`, 12/14 khái niệm ngữ cảnh thân trên (`phone`, `notebook`, `open book`, `pen`, `writing notes`, `resting on desk`, `empty chair`...) bị tắt. Nhánh `text_only` chỉ còn ~52%, và CLIP tĩnh vốn mù các động từ chuyển động (`nodding`, `blinking slowly`).
2. **Rò rỉ danh tính người học trong cụm `FINCH` (`cos3_geo ≈ 0.22–0.26`, PCBEAR / DANCE / TraCE):** Khác với động tác toàn thân biên độ lớn, 184 tọa độ 3-ROI mặt mang mạnh **hình dáng giải phẫu cá nhân** của từng người học vì mới chuẩn hóa trong từng khung (chưa trừ đường nền trung vị theo clip/người). Do đó 75% biến thiên của cụm `1B-Static` không tổng quát sang khuôn mặt người mới.
3. **Suy hao độ phân giải thời gian (`20 khung = 2 FPS` rồi gộp thành `T = 5` cửa sổ, TraCE / DANCE):** Chớp mắt (`0.2–0.3s`) và vi biểu cảm bị trượt giữa các khung và bị làm nhòe khi mean-pool 4 khung/cửa sổ.
4. **Hạn chế biểu diễn tuyến tính của `DiagonalTemporalAttention` + `cls_head` (MoTIF Sec 3.2.1):** Cấm trộn chéo khái niệm giúp giải thích rõ nhưng **không thể biểu diễn luật tổ hợp AND/XOR** (ví dụ `cúi đầu + mắt mở = chép bài (Engaged)` vs `cúi đầu + nhắm mắt = ngủ gục (Not-Engaged)`).
5. **Overfitting nhanh theo danh tính ~80 người học Train ở Stage 3 `2-view`:** `67.7M` tham số với `lr_s3_temporal = 1e-4` trên 80 người học làm `tr_task` tụt từ `0.806 → 0.433`, khiến Fold 3 đạt đỉnh quá sớm ở `best@ep1` rồi tụt Val.
6. **Cấu trúc nhãn lệch & mờ ở ranh giới `2 ↔ 3` (Engaged vs Highly-Engaged):** `QWK = 0.76–0.80` và `0↔3 = 7–27` chứng minh mô hình phân tách cực chuẩn *tập trung vs mất tập trung*; phần mất điểm Accuracy nằm chủ yếu ở ranh giới kề `2 ↔ 3` và `1 ↔ 2` (kèm khác biệt giao thức phân tầng giới tính với bài báo EngageCLIP).

---

## 5. Phiên bản `v5` đã cài đặt hoàn chỉnh (17/12/2026) — Sẵn sàng chạy sạch trên Kaggle

Theo yêu cầu của học viên (*sẵn sàng train sạch từ Stage 1 → Stage 2 → Stage 3, **KHÔNG TTA**, **100% thuần khái niệm giải thích nội tại**, **CÓ nhánh Upper-Body** cho Object & Action*), toàn bộ mã nguồn `v5` đã được xây dựng và kiểm định đầy đủ:

1. **`scripts/prepare_upper_body_crops.py` (V5 2-View Synchronized Upper-Body Extractor):**
   - Dùng `read_sampled_rgb_frames()` (tuyến tính `cap.grab()` chống lỗi WebRTC 1000-fps) khớp từng khung hình với `engageclip_faces`.
   - Cắt khung vuông toàn chiều cao `min(W, H)` neo ngang theo trung vị mặt (`--num-views 2`, `--workers 4`, `--jpeg-quality 85`, `--resume`), giữ nguyên tỷ lệ 1:1 và thu trọn bàn học, tay, điện thoại, vở, bút, ghế trống, người thứ hai.
2. **`scripts/extract_offline_concepts.py` (V5 Clean FINCH + Dual-Scope Text Routing):**
   - Thêm `--ctx-clip-cache` (dùng chung cache CLIP thân trên giữa 5 fold), sửa lỗi định tuyến `pair_posture_still_restless` sang nhánh thân trên, lưu `concept_scopes_text` (`face` vs `upper_body`).
   - Thêm `--clip-delta-roi` (mặc định bật): trừ trung vị theo từng clip trên 184 tọa độ 3-ROI trước khi chạy `FINCH 1B-Static` (**0 giây MediaPipe thêm**, tái sử dụng `geom_raw_cache.pt` sẵn có!) để triệt rò rỉ danh tính người học.
3. **`scripts/engageclip_visual.py` (V5 Shared-ViT Dual-Stream):**
   - Thêm `use_body=True` + `body_temporal_head` (2 tầng MIT), chia sẻ **cùng 1 mạng `CLIP ViT-B/32`** (50 token/khung, tự động chạy `no_grad` trên 8 tầng đóng băng đầu tiên khi `vit_mode=last4` → tiết kiệm ~70% VRAM/backward!).
4. **`scripts/engageclip_concept_model.py` & `scripts/train_engageclip_concept.py`:**
   - **Dual-Stream Bottleneck:** tách `proj_text_face` (từ `X_face`) + `proj_text_body` (từ `X_body`) + `proj_geo` + `proj_pose_aux` (5 chiều) + **`proj_miss_aux`** (`R_miss` thuần RGB, `--use-miss-cue`) + `vis_dropout=0.20`.
   - **MoTIF Pairwise Factorization Machine thưa (`--pairwise-rank 8`, `--lambda-pair 1e-4`, ~750 tham số):** học tổ hợp cặp AND/XOR (`cúi đầu + viết bài` vs `cúi đầu + cầm điện thoại` vs `cúi đầu + nhắm mắt`), phân rã chính xác 100% ra `top3_concept_pairs` trong `test_explanations_2d.json` (không có residual hộp đen!).
   - **Sửa lỗi ngầm `RandomHorizontalFlip` (`--hflip-prob 0.0`):** ngăn lật gương làm sai dấu `yaw`, `roll`, `turned left/right` và cụm FINCH trái–phải.
   - **Stage-3 Anti-Overfit + Weight EMA (`--concept-dropout 0.15 --ema-decay 0.995`):** suy luận Test 1 lượt sạch (**KHÔNG TTA**).

### Lộ trình 3 bước chạy `v5` trên Kaggle (`Save Version → Save & Run All`):
- **Bước A (~15 phút):** Chạy `prepare_upper_body_crops.py` từ `EmotiW_2023_EngageNet` → lưu làm Kaggle Dataset `upper-body-crops`.
- **Bước B (~25 phút):** Chạy `extract_offline_concepts.py` 5 fold (dùng `--ctx-faces-root`, `--clip-cache`, `--ctx-clip-cache`, `--geom-cache` tái sử dụng `geom_raw_cache.pt`) + `sanity_check_tier1.py --pairwise-rank 8` để kiểm chứng ngay bước nhảy `text_body`, `geo_only` (sạch danh tính) và `txt+geo+p` trước khi train → lưu làm Kaggle Dataset `cv5-v5-concepts`.
- **Bước C (~6.5 giờ / fold):** Train sạch từ đầu đến cuối Stage 1 (10 ep) → Stage 2 (30 ep) → Stage 3 (8 ep, EMA, KHÔNG TTA) cho từng Fold (bắt đầu từ Fold 0 để đối chiếu trực tiếp với mốc `68.07%` của `v4`!).
