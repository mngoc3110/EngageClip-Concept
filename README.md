# EngageCLIP-Concept

Kết hợp **Nhánh Visual của EngageCLIP** (`CLIP ViT-B/32 + CTA/IIA + VPLM + MIT`) với **Khối Khái niệm Hai Nhánh Tách bạch (Tầng 1)** và **Bộ Tổng hợp Thời gian Bảo toàn Giải thích MoTIF (Tầng 2)** trên bộ dữ liệu **EngageNet** (EmotiW 2023).

![Sơ đồ kiến trúc EngageCLIP-Concept](docs/engageclip_concept_block_archify.png)

## 1. Động lực thiết kế

1. **Giữ nguyên trục đối chiếu 1-v-1 với EngageCLIP baseline:** Giữ nguyên toàn bộ nhánh thị giác của EngageCLIP (`20 khung 224×224`, `CTA/IIA`, `VPLM 20 LFP + 10 GVP`, `MIT`), chỉ gom chuỗi đầu ra thành **$T = 5$ cửa sổ thời gian** (mỗi cửa sổ 4 khung = 2 giây) và thay khối `VTPLM + 4 class prompt` bằng khối khái niệm giải thích nội tại.
2. **Tầng 1 — Hai nhánh khái niệm tách bạch (`class-agnostic`):**
   - **Nhánh 1A (`Text` — OA-CBM + MoTIF + TraCE + Micro-AU CLIP):** Dùng bộ từ điển sạch [concepts_v2_structured.json](configs/concepts_v2_structured.json) (độ dài ≤ 30 ký tự, không chứa tên 4 lớp hay thuật ngữ y khoa). Chạy lọc **MPNet + CLIP** khử trùng nghĩa, lọc **Activation + Submodular** trên tập Train, học bằng **Cosine Cubed Loss**.
   - **Nhánh 1B (`Hình học / Động học` — TraCE + đầu vào RATE-Net):** Trích 92 điểm mốc 3 vùng ROI (Mắt 32, Miệng 40, Chân mày 20) bằng MediaPipe FaceLandmarker, kèm hướng đầu `(yaw, pitch, roll)`, độ mở mắt `EAR`, độ mở miệng `MAR` và cờ mất mặt `r_miss`. Tách riêng 2 bộ cụm **FINCH** trên tập Train: `1B-Static` (trị lỗi mặt tĩnh nhắm mắt `Not → Highly`) và `1B-Dynamic` (bắt ngáp, gật gù, bồn chồn), gán nhãn mềm tần suất L1 và học bằng **Soft-BCE**.
   - Cộng thêm ràng buộc trực giao theo hàng `L_ortho` (TraCE) giữa hai ma trận chiếu `W_text` và `W_geo`.
3. **Tầng 2 — Thời gian bảo toàn giải thích (`MoTIF`):** Dùng `Diagonal Temporal Attention` (chú ý độc lập từng cột khái niệm, không trộn chéo) → `Per-Concept Affine + Softplus` → `Sparse Linear (L1)` → `LSE Pooling` theo nhiệt độ `τ` để chống bẫy quay đầu thoáng qua 1–2 giây và xuất giải thích 2 chiều (`khái niệm nào` + `giây thứ mấy`).

---

## 2. Phương án 1 (thuần ảnh mặt) vs Phiên bản `v5` (Dual-Stream Mặt + Thân trên)

- **Phương án 1 (ảnh mặt `224×224` MTCNN sẵn có — `v1 → v4.1`):** Khóa `object_context` về nhóm `near_face` (`glasses`, `headphones`, `hand on chin`, `hand covering face`, `hand near mouth`) cộng toàn bộ các cặp và hành vi vùng mặt (`face`).
- **Phiên bản `v5` (Dual-Stream Mặt + Thân trên — truyền `--ctx-faces-root`, KHÔNG TTA, 100% giải thích nội tại):** Chạy `scripts/prepare_upper_body_crops.py` để trích khung vuông thân trên + bàn học đồng bộ 2-view từ video gốc; mở khóa toàn bộ 13 khái niệm `upper_body` (`phone`, `holding phone`, `notebook`, `open book`, `pen`, `cup`, `bottle`, `empty chair`, `another person`, `head: resting on desk`, `hand: writing notes`, `posture: upright still <-> leaning back`, `body: leaning forward`); tích hợp **Shared-ViT Body Stream**, **FINCH sạch danh tính (`--clip-delta-roi`)**, cờ `[Pose] face_absent_ratio` (`--use-miss-cue`), **MoTIF Pairwise Factorization Machine thưa (`--pairwise-rank 8`)** xuất `top3_concept_pairs`, và **Stage-3 Weight EMA (`--ema-decay 0.995`)**.

---

## 3. Cấu trúc thư mục

```text
engageclip-concept/
├── configs/
│   └── concepts_v2_structured.json      # Từ điển Text Concept v2 (52 cụm sạch, ≤ 23 ký tự)
├── docs/
│   ├── EXPERIMENTS_LOG.md               # Nhật ký tổng hợp toàn bộ phiên bản v1 → v4 & kết quả báo cáo
│   ├── engageclip_concept_block_archify.png
│   └── engageclip_concept_block_archify.svg
├── scripts/
│   ├── finch.py                         # Gom cụm phân cấp FINCH + Medoid + gán mềm L1
│   ├── engageclip_visual.py             # Nhánh Visual EngageCLIP (20 khung → 5 cửa sổ × 512)
│   ├── extract_offline_concepts.py      # Trích & lọc nhãn mềm 1A (CLIP/MPNet) + 1B (FaceLandmarker/FINCH) chỉ trên Train
│   ├── engageclip_concept_model.py      # Tầng 1 (W_text, W_geo, L_ortho) + Tầng 2 (MoTIF Diagonal Attn + LSE)
│   ├── train_engageclip_concept.py      # Huấn luyện 2 giai đoạn + đo 6 chỉ số + xuất prediction/giải thích 2D
│   ├── sanity_check_tier1.py            # Kiểm chứng nhanh Tầng 1 (Text vs Geo vs Combined) trên Mac/CPU
│   └── prepare_upper_body_crops.py      # Hỗ trợ Phương án 2 (trích crop thân trên 1,8x từ video gốc)
├── requirements.txt
└── README.md
```

---

## 4. Hướng dẫn chạy

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Chạy nhanh trên Kaggle Notebook (khuyên dùng — hiện thanh tiến trình HTML)
```python
!git -C /kaggle/working/EngageClip-Concept pull || git clone https://github.com/mngoc3110/EngageClip-Concept.git /kaggle/working/EngageClip-Concept

import importlib, sys
from pathlib import Path

REPO = Path("/kaggle/working/EngageClip-Concept")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CANDIDATES = [
    Path("/kaggle/input/datasets/mngochocsupham/engageclip-baseline/engageclip_faces"),
    Path("/kaggle/input/engageclip-baseline/engageclip_faces"),
    Path("/kaggle/input/engageclip-faces"),
]
FACES_ROOT = next((p for p in CANDIDATES if (p / "splits/official_94_11_28.csv").is_file()), None)
if FACES_ROOT is None:
    hit = next(Path("/kaggle/input").rglob("official_94_11_28.csv"), None)
    assert hit is not None, "Không tìm thấy splits/official_94_11_28.csv trong /kaggle/input!"
    FACES_ROOT = hit.parent.parent

CACHE_DIR = Path("/kaggle/working/concept_cache")
from scripts import finch, extract_offline_concepts, sanity_check_tier1, train_engageclip_concept
for m in (finch, extract_offline_concepts, sanity_check_tier1, train_engageclip_concept):
    importlib.reload(m)

extract_offline_concepts.main([
    "--faces-root", str(FACES_ROOT),
    "--concepts-json", str(REPO / "configs/concepts_v2_structured.json"),
    "--protocol", "official",
    "--out-dir", str(CACHE_DIR),
    "--geom-cache", str(CACHE_DIR / "geom_raw_cache.pt"),
])
sanity_check_tier1.main([
    "--concepts-cache", str(CACHE_DIR / "official/offline_concepts.pt"),
    "--out-json", str(CACHE_DIR / "official/tier1_probe.json"),
])
train_engageclip_concept.main([
    "--faces-root", str(FACES_ROOT),
    "--concepts-cache", str(CACHE_DIR),
    "--out-dir", "/kaggle/working/runs_official_rgb_v2",
    "--protocol", "official",
    "--seeds", "42", "123", "2024",
    "--mode", "rgb", "--vit-mode", "frozen",
    "--lambda-geo", "5.0",
    "--batch-size", "8", "--grad-accum", "4",
    "--amp", "--resume",
    "--time-budget-hours", "11.0",
])
```
*(Ghi chú: Stage 2 mặc định bật `--cache-stage2` — trích xuất 1 lượt vector concept sau Stage 1 rồi train MoTIF trực tiếp trong ~15 giây/seed mà không thay đổi kết quả toán học; tắt bằng `--no-cache-stage2` nếu cần. Nếu đã chạy xong trích xuất trước đó và lưu `concept_cache` thành Kaggle Dataset, có thể bỏ qua bước `extract_offline_concepts` và trỏ `CACHE_DIR` thẳng tới thư mục dataset vừa gắn. Stage 1 mặc định dùng `--lambda-geo 5.0` để cân bằng thang đo giữa `soft_bce_loss` của nhánh hình học 50 chiều và `cosine_cubed_loss` của nhánh văn bản.)*

### Bước 1: Tạo cache khái niệm ngoại tuyến (chỉ fit lọc và FINCH trên Train)
```bash
python scripts/extract_offline_concepts.py \
  --faces-root /path/to/engageclip_faces \
  --concepts-json configs/concepts_v2_structured.json \
  --protocol official \
  --out-dir ./cache
```
*(Với CV5: chạy `--protocol cv5 --fold 0..4 --geom-cache ./cache/geom_raw_cache.pt` để dùng chung bước trích MediaPipe giữa các fold. Nếu chạy Phương án 2, truyền thêm `--ctx-faces-root /path/to/upper_body_crops`.)*

### Bước 2: Kiểm chứng nhanh Tầng 1 (tùy chọn, chạy vài phút trên CPU/Mac)
```bash
python scripts/sanity_check_tier1.py \
  --concepts-cache ./cache/official/offline_concepts.pt \
  --out-json ./cache/official/tier1_probe.json
```

### Bước 3: Huấn luyện 2 giai đoạn (`Sequential CBM`) hoặc 3 giai đoạn (`Joint CBM` — v4)
```bash
# Sequential CBM (v2/v3: Stage 1 -> Stage 2)
python scripts/train_engageclip_concept.py \
  --faces-root /path/to/engageclip_faces \
  --concepts-cache ./cache \
  --out-dir ./runs_official_rgb \
  --protocol official --seeds 42 123 2024 \
  --mode rgb --vit-mode frozen \
  --stage1-epochs 12 --stage2-epochs 30 \
  --batch-size 8 --grad-accum 4 --amp --resume

# Joint CBM + 5 khái niệm [Pose] liên tục (v4: nạp thẳng stage1_best.pt từ v3 -> Stage 2 -> Stage 3)
python scripts/train_engageclip_concept.py \
  --faces-root /path/to/engageclip_faces \
  --concepts-cache ./cv5_cache \
  --init-stage1-from ./runs_cv5_f01 ./runs_cv5_f234 \
  --out-dir ./runs_cv5_v4_joint \
  --protocol cv5 --folds 0 --seeds 42 \
  --mode rgb --vit-mode last4 --motif-pose \
  --stage1-epochs 10 --stage2-epochs 30 --stage3-epochs 8 --alpha-concept 0.5 \
  --batch-size 8 --grad-accum 4 --no-dual-train-views --amp --resume \
  --version-tag v4_joint_cbm_pose
# EngageCLIP-Concept v5 (Dual-Stream Face + Upper-Body, Clean FINCH, Exact Pairwise MoTIF, EMA, KHÔNG TTA)
python scripts/train_engageclip_concept.py \
  --faces-root /path/to/engageclip_faces \
  --ctx-faces-root /path/to/upper_body_crops \
  --concepts-cache ./cv5_v5_cache \
  --out-dir ./runs_cv5_v5_f0 \
  --protocol cv5 --folds 0 --seeds 42 \
  --mode rgb --vit-mode last4 \
  --motif-pose --use-miss-cue \
  --pairwise-rank 8 --lambda-pair 1e-4 \
  --vis-dropout 0.20 --concept-dropout 0.15 \
  --ema-decay 0.995 --alpha-concept 0.35 \
  --stage1-epochs 10 --stage2-epochs 30 --stage3-epochs 8 \
  --batch-size 8 --grad-accum 4 --dual-train-views --amp --resume \
  --version-tag v5_dual_body_cleanfinch_pair_ema
```

Toàn bộ lịch sử thay đổi và kết quả đối chiếu từ `v1` → `v5` được lưu đầy đủ tại [docs/EXPERIMENTS_LOG.md](docs/EXPERIMENTS_LOG.md).

Chuyển `--mode` để chạy đầy đủ bộ ablation:
- `rgb`: Suy luận thuần RGB qua `(W_text, W_geo)` — so sánh 1-v-1 với EngageCLIP gốc.
- `hybrid`: Giữ nhánh Text từ RGB, dùng trực tiếp đặc trưng hình học FaceLandmarker/FINCH ở Test để kiểm tra trần hiệu năng.
- `text_only` / `geo_only`: Đánh giá đóng góp từng nhánh riêng biệt.

Đầu ra mỗi lượt chạy gồm: `metrics.json`, `val_predictions.csv`, `test_predictions.csv`, `test_explanations_2d.json` (Top-5 khái niệm + trọng số cửa sổ `π_t`), `summary_per_run.csv` và `summary_mean_std.csv`.
