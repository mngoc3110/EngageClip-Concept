"""Offline Train-only Extraction & Filtering for Tier 1A (Text) and Tier 1B (Geometric/FINCH).

Strictly fits all vocabulary filters, MPNet+CLIP deduplication, activation/submodular
audits, MediaPipe 3-ROI + Head/Eye FINCH clustering, and normalization statistics ONLY
on the Train partition of the selected protocol/fold, saving `offline_concepts.pt`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

try:
    from scripts.engageclip_visual import load_clip_backbone
    from scripts.finch import (
        compute_centroids_and_medoids,
        finch_cluster,
        select_partition,
        soft_assign_l1,
    )
except ImportError:
    from engageclip_visual import load_clip_backbone
    from finch import (
        compute_centroids_and_medoids,
        finch_cluster,
        select_partition,
        soft_assign_l1,
    )

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Exact MediaPipe 3-ROI landmark indices (Eyes 32, Mouth 40, Eyebrows 20 = 92 points)
EYES_IDX = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246, 249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
MOUTH_IDX = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415]
BROWS_IDX = [46, 52, 53, 55, 63, 65, 66, 70, 105, 107, 276, 282, 283, 285, 293, 295, 296, 300, 334, 336]
ROI_IDX = EYES_IDX + MOUTH_IDX + BROWS_IDX  # 92 landmarks

LEFT_EAR_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EAR_IDX = (362, 385, 387, 263, 373, 380)
PNP_IDX = [1, 152, 33, 263, 61, 291]
PNP_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Nose tip
        (0.0, -330.0, -65.0),     # Chin
        (-225.0, 170.0, -135.0),  # Left eye outer corner
        (225.0, 170.0, -135.0),   # Right eye outer corner
        (-150.0, -150.0, -125.0), # Left mouth corner
        (150.0, -150.0, -125.0),  # Right mouth corner
    ],
    dtype=np.float64,
)

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)


def _select_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _scan_existing_npz(faces_dir: Path, expected_total: int | None = None) -> set[str]:
    existing: set[str] = set()
    with os.scandir(faces_dir) as it:
        for entry in tqdm(it, total=expected_total, desc="Quét danh sách faces_npz", leave=False):
            if entry.name.endswith(".npz") and entry.is_file():
                existing.add(entry.name[:-4])
    return existing


def _load_split_df(faces_root: Path, protocol: str, fold: int) -> tuple[pd.DataFrame, str]:
    splits_dir = faces_root / "splits"
    if protocol == "official":
        df = pd.read_csv(splits_dir / "official_94_11_28.csv")
        df["split"] = df["official_split"]
        tag = "official"
    elif protocol == "cv5":
        df = pd.read_csv(splits_dir / "cv5_3_1_1.csv")
        col = f"fold_{fold}_split"
        if col not in df.columns:
            raise ValueError(f"Missing fold column {col} in {splits_dir / 'cv5_3_1_1.csv'}")
        df["split"] = df[col]
        tag = f"cv5_fold{fold}"
    else:
        raise ValueError(f"Unknown protocol: {protocol}")

    faces_dir = faces_root / "faces_npz"
    existing = _scan_existing_npz(faces_dir, expected_total=len(df))
    keep_mask = df["clip_id"].astype(str).isin(existing)
    return df.loc[keep_mask].reset_index(drop=True), tag


def _stratified_cap(df: pd.DataFrame, max_clips: int, seed: int = 42) -> pd.DataFrame:
    if max_clips <= 0 or len(df) <= max_clips:
        return df
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for sp in ["Train", "Validation", "Test"]:
        sub = df[df["split"] == sp]
        if len(sub) == 0:
            continue
        k = max(4, round(max_clips * len(sub) / len(df)))
        k = min(k, len(sub))
        # Try to cover all present labels
        per_lbl = []
        for _, g in sub.groupby("label_id"):
            take = max(1, round(k * len(g) / len(sub)))
            idx = rng.choice(g.index.to_numpy(), size=min(take, len(g)), replace=False).tolist()
            per_lbl.extend(idx)
        chosen.extend(per_lbl[:k])
    out = df.loc[sorted(set(chosen))].reset_index(drop=True)
    return out


def _read_npz_frames(npz_path: Path) -> np.ndarray:
    with np.load(npz_path, allow_pickle=True) as data:
        if "view_0_jpg" in data:
            frames = [
                cv2.cvtColor(cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                for b in data["view_0_jpg"]
            ]
            return np.stack(frames, axis=0)
        return np.asarray(data["view_0"])


# ---------------------------------------------------------------------------
# Stage 1A: Text Concept Deduplication, Activation/Submodular Filter & CLIP
# ---------------------------------------------------------------------------

def _clip_prompt_text(phrase: str) -> str:
    return "student webcam, " + phrase.replace(": ", " ")


@torch.no_grad()
def _encode_clip_texts(
    clip_model: Any,
    tokenize_fn: Any,
    phrases: list[str],
    device: torch.device,
    with_prompt: bool = True,
) -> torch.Tensor:
    prompts = [_clip_prompt_text(p) if with_prompt else p.replace(": ", " ") for p in phrases]
    tokens = tokenize_fn(prompts, truncate=True).to(device)
    emb = clip_model.encode_text(tokens).float()
    return F.normalize(emb, dim=-1).cpu()


@torch.no_grad()
def _encode_mpnet_texts(phrases: list[str], device: torch.device) -> torch.Tensor | None:
    try:
        from transformers import AutoModel, AutoTokenizer

        model_id = "sentence-transformers/all-mpnet-base-v2"
        tok = AutoTokenizer.from_pretrained(model_id)
        mod = AutoModel.from_pretrained(model_id).to(device).eval()
        enc = tok([p.replace(": ", " ") for p in phrases], padding=True, truncation=True, return_tensors="pt").to(device)
        out = mod(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
        return F.normalize(pooled.float(), dim=-1).cpu()
    except Exception as exc:
        print(f"[Warn] MPNet unavailable ({type(exc).__name__}); using CLIP similarity only for Filter 1.")
        return None


def _dedup_singles(
    singles: list[dict[str, str]],
    clip_emb: torch.Tensor,
    mpnet_emb: torch.Tensor | None,
    dup_threshold: float,
) -> tuple[list[dict[str, str]], list[str]]:
    if len(singles) <= 1:
        return singles, []
    sim_clip = (clip_emb @ clip_emb.t()).numpy()
    if mpnet_emb is not None:
        sim = 0.5 * (mpnet_emb @ mpnet_emb.t()).numpy() + 0.5 * sim_clip
    else:
        sim = sim_clip

    kept_idx: list[int] = []
    dropped: list[str] = []
    for i, item in enumerate(singles):
        if any(sim[i, j] > dup_threshold for j in kept_idx):
            dropped.append(item["phrase"])
        else:
            kept_idx.append(i)
    return [singles[i] for i in kept_idx], dropped


@torch.no_grad()
def _extract_clip_window_embeddings(
    clip_model: Any,
    clip_ids: list[str],
    faces_dir: Path,
    num_windows: int,
    device: torch.device,
    batch_size: int = 32,
    desc: str = "CLIP embeddings",
    cache_path: Path | None = None,
    fallback_dir: Path | None = None,
) -> torch.Tensor:
    cached: dict[str, torch.Tensor] = {}
    if cache_path is not None and cache_path.is_file():
        print(f"[CLIP] Đọc cache CLIP từ {cache_path} ...")
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if int(loaded.get("num_windows", -1)) == num_windows:
            cached = loaded.get("clips", {})

    missing_ids = [cid for cid in clip_ids if cid not in cached]
    fallback_cnt = 0
    if missing_ids:
        mean_t = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        std_t = torch.tensor(CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)

        for start in tqdm(range(0, len(missing_ids), batch_size), desc=desc):
            batch_ids = missing_ids[start : start + batch_size]
            arrs = []
            for cid in batch_ids:
                p = faces_dir / f"{cid}.npz"
                if not p.is_file() and fallback_dir is not None:
                    p = fallback_dir / f"{cid}.npz"
                    fallback_cnt += 1
                arrs.append(_read_npz_frames(p))
            vids = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 1, 4, 2, 3)  # (B, T_f, 3, H, W)
            B, T_f, C, H, W = vids.shape
            x = vids.reshape(B * T_f, C, H, W).to(device, dtype=torch.float32).div_(255.0)
            if (H, W) != (224, 224):
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - mean_t) / std_t

            feats = F.normalize(clip_model.encode_image(x).float(), dim=-1).reshape(B, T_f, -1)
            if T_f % num_windows == 0:
                win = feats.reshape(B, num_windows, T_f // num_windows, -1).mean(dim=2)
            else:
                win = F.adaptive_avg_pool1d(feats.permute(0, 2, 1), output_size=num_windows).permute(0, 2, 1)
            win = F.normalize(win, dim=-1).half().cpu()
            for idx_b, cid in enumerate(batch_ids):
                cached[cid] = win[idx_b]

        if fallback_cnt > 0:
            print(f"[CLIP][Warn] {fallback_cnt} clip thiếu file trong {faces_dir}, đã fallback sang {fallback_dir}.")

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[CLIP] Lưu cache CLIP ra {cache_path} ...")
            torch.save({"num_windows": num_windows, "clips": cached}, cache_path)

    return torch.stack([cached[cid].float() for cid in clip_ids], dim=0)  # (N, T_win, 512)


def _submodular_scores(scores_tr: np.ndarray, labels_tr: np.ndarray, kappa: float = 0.05) -> np.ndarray:
    """Compute LaBo-style negative entropy discriminability D(c) across classes (0 best, -log(K) worst)."""
    # scores_tr: (N_tr, T, C)
    mean_per_clip = scores_tr.mean(axis=1)  # (N_tr, C)
    c_num = mean_per_clip.shape[1]
    class_means = np.zeros((4, c_num), dtype=np.float64)
    for y in range(4):
        m = labels_tr == y
        if np.any(m):
            class_means[y] = mean_per_clip[m].mean(axis=0)
        else:
            class_means[y] = mean_per_clip.mean(axis=0)
    scaled = class_means / kappa
    scaled -= scaled.max(axis=0, keepdims=True)
    probs = np.exp(scaled)
    probs /= np.maximum(probs.sum(axis=0, keepdims=True), 1e-12)
    return (probs * np.log(np.maximum(probs, 1e-12))).sum(axis=0)


# ---------------------------------------------------------------------------
# Stage 1B: MediaPipe FaceLandmarker 3-ROI + Head Pose + EAR/MAR + FINCH
# ---------------------------------------------------------------------------

def _ensure_face_landmarker_task(custom_path: Path | None) -> Path:
    if custom_path is not None and custom_path.is_file():
        return custom_path
    default_p = Path.home() / ".cache" / "mediapipe" / "face_landmarker.task"
    if default_p.is_file():
        return default_p
    default_p.parent.mkdir(parents=True, exist_ok=True)
    pbar = tqdm(unit="B", unit_scale=True, desc="Tải face_landmarker.task (MediaPipe)")

    def _hook(count: int, block_size: int, total_size: int) -> None:
        if total_size > 0 and pbar.total != total_size:
            pbar.total = total_size
        pbar.update(block_size)

    urllib.request.urlretrieve(FACE_LANDMARKER_URL, default_p, reporthook=_hook)
    pbar.close()
    return default_p


def _rotation_to_euler_deg(rmat: np.ndarray) -> tuple[float, float, float]:
    sy = math.sqrt(float(rmat[0, 0] * rmat[0, 0] + rmat[1, 0] * rmat[1, 0]))
    if sy > 1e-6:
        pitch = math.atan2(float(rmat[2, 1]), float(rmat[2, 2]))
        yaw = math.atan2(float(-rmat[2, 0]), sy)
        roll = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
    else:
        pitch = math.atan2(float(-rmat[1, 2]), float(rmat[1, 1]))
        yaw = math.atan2(float(-rmat[2, 0]), sy)
        roll = 0.0
    return (math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def _solve_pnp_euler(pts_px: np.ndarray, width: int, height: int) -> tuple[float, float, float]:
    img_pts = pts_px[PNP_IDX].astype(np.float64)
    cam_mat = np.array([[width, 0.0, width / 2.0], [0.0, width, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(PNP_3D, img_pts, cam_mat, np.zeros((4, 1), dtype=np.float64), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return (0.0, 0.0, 0.0)
    rmat, _ = cv2.Rodrigues(rvec)
    return _rotation_to_euler_deg(rmat)


def _eye_aspect_ratio(pts: np.ndarray, idx: tuple[int, ...]) -> float:
    p1, p2, p3, p4, p5, p6 = [pts[i] for i in idx]
    vert = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    horiz = np.linalg.norm(p1 - p4)
    return float(vert / (2.0 * horiz + 1e-5))


def _mouth_aspect_ratio(pts: np.ndarray) -> float:
    vert = np.linalg.norm(pts[13] - pts[14])
    horiz = np.linalg.norm(pts[78] - pts[308])
    return float(vert / (horiz + 1e-5))


def _extract_raw_geometry(
    clip_ids: list[str],
    faces_dir: Path,
    num_windows: int,
    task_path: Path | None,
    cache_path: Path | None,
) -> dict[str, np.ndarray]:
    cached: dict[str, dict[str, np.ndarray]] = {}
    if cache_path is not None and cache_path.is_file():
        print(f"[Geom] Đọc cache hình học từ {cache_path} ...")
        loaded = torch.load(cache_path, map_location="cpu", weights_only=False)
        if int(loaded.get("num_windows", -1)) == num_windows:
            cached = loaded.get("clips", {})

    missing_ids = [cid for cid in clip_ids if cid not in cached]
    if missing_ids:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_file = _ensure_face_landmarker_task(task_path)
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
            min_tracking_confidence=0.35,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=True,
        )
        landmarker = vision.FaceLandmarker.create_from_options(opts)
        det_frames = 0
        tot_frames = 0
        try:
            pbar = tqdm(missing_ids, desc="MediaPipe 3-ROI + Head/Eye")
            for cid in pbar:
                frames = _read_npz_frames(faces_dir / f"{cid}.npz")
                T_f, H, W, _ = frames.shape
                f_per_w = max(T_f // num_windows, 1)

                roi_seq = np.zeros((T_f, len(ROI_IDX) * 2), dtype=np.float32)
                q_seq = np.zeros((T_f, 5), dtype=np.float32)
                det_seq = np.zeros(T_f, dtype=np.float32)

                for t in range(T_f):
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frames[t]))
                    res = landmarker.detect(mp_img)
                    if not res.face_landmarks:
                        continue
                    lms = res.face_landmarks[0]
                    pts_norm = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float32)
                    pts_px = pts_norm * np.array([[W, H]], dtype=np.float32)

                    d_eye = float(np.linalg.norm(pts_px[33] - pts_px[263]))
                    if d_eye < 2.0:
                        continue
                    nose = pts_px[1 : 2]
                    roi_norm = (pts_px[ROI_IDX] - nose) / (d_eye + 1e-4)

                    if res.facial_transformation_matrixes:
                        yaw, pitch, roll = _rotation_to_euler_deg(res.facial_transformation_matrixes[0][:3, :3])
                    else:
                        yaw, pitch, roll = _solve_pnp_euler(pts_px, W, H)

                    ear = 0.5 * (_eye_aspect_ratio(pts_px, LEFT_EAR_IDX) + _eye_aspect_ratio(pts_px, RIGHT_EAR_IDX))
                    mar = _mouth_aspect_ratio(pts_px)

                    roi_seq[t] = roi_norm.reshape(-1)
                    q_seq[t] = np.array([yaw, pitch, roll, ear, mar], dtype=np.float32)
                    det_seq[t] = 1.0

                # Aggregate per window (T_win, ...)
                stat_dim = 5 + 5 + len(ROI_IDX) * 2
                dyn_steps = max(f_per_w - 1, 1)
                dyn_dim = dyn_steps * (5 + len(ROI_IDX) * 2)

                w_stat = np.zeros((num_windows, stat_dim), dtype=np.float32)
                w_dyn = np.zeros((num_windows, dyn_dim), dtype=np.float32)
                w_mag = np.zeros(num_windows, dtype=np.float32)
                w_miss = np.zeros((num_windows, 1), dtype=np.float32)
                w_valid = np.zeros(num_windows, dtype=np.bool_)

                for w in range(num_windows):
                    s0 = w * f_per_w
                    s1 = (w + 1) * f_per_w if w < num_windows - 1 else T_f
                    det_w = det_seq[s0:s1]
                    w_miss[w, 0] = float(1.0 - det_w.mean())
                    v_idx = np.flatnonzero(det_w > 0.5)
                    if len(v_idx) == 0:
                        continue
                    w_valid[w] = True
                    qw = q_seq[s0:s1][v_idx]
                    rw = roi_seq[s0:s1][v_idx]
                    w_stat[w] = np.concatenate([qw.mean(axis=0), qw.std(axis=0), rw.mean(axis=0)], axis=0)

                    # Velocity transitions across consecutive valid frames (guarded against big discontinuities)
                    full_feat = np.concatenate([q_seq[s0:s1], roi_seq[s0:s1]], axis=1)
                    deltas: list[np.ndarray] = []
                    for k in range(len(v_idx) - 1):
                        dt = v_idx[k + 1] - v_idx[k]
                        diff = (full_feat[v_idx[k + 1]] - full_feat[v_idx[k]]) / float(dt)
                        # Guard extreme landmark jump (>1.5 inter-ocular per frame step)
                        if np.linalg.norm(diff[5:]) < 3.0 * np.sqrt(len(ROI_IDX)):
                            deltas.append(diff)
                    if deltas:
                        d_arr = np.stack(deltas[:dyn_steps], axis=0)
                        if len(d_arr) < dyn_steps:
                            pad = np.repeat(d_arr[-1:], dyn_steps - len(d_arr), axis=0)
                            d_arr = np.concatenate([d_arr, pad], axis=0)
                        w_dyn[w] = d_arr.reshape(-1)
                        w_mag[w] = float(np.linalg.norm(d_arr[:, 5:], axis=1).sum())

                cached[cid] = {
                    "stat": w_stat,
                    "dyn": w_dyn,
                    "mag": w_mag,
                    "miss": w_miss,
                    "valid": w_valid,
                }
                det_frames += int(det_seq.sum())
                tot_frames += int(T_f)
                pbar.set_postfix(det=f"{100.0 * det_frames / max(tot_frames, 1):.1f}%")
        finally:
            landmarker.close()

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"[Geom] Lưu cache hình học ra {cache_path} ...")
            torch.save({"num_windows": num_windows, "clips": cached}, cache_path)

    stat_list, dyn_list, mag_list, miss_list, valid_list = [], [], [], [], []
    for cid in tqdm(clip_ids, desc="Tổng hợp tensor hình học", leave=False):
        item = cached[cid]
        stat_list.append(item["stat"])
        dyn_list.append(item["dyn"])
        mag_list.append(item["mag"])
        miss_list.append(item["miss"])
        valid_list.append(item["valid"])

    return {
        "stat": np.stack(stat_list, axis=0),
        "dyn": np.stack(dyn_list, axis=0),
        "mag": np.stack(mag_list, axis=0),
        "miss": np.stack(miss_list, axis=0),
        "valid": np.stack(valid_list, axis=0),
    }


def _describe_geo_cluster(stat_vec: np.ndarray, is_dyn: bool, idx: int) -> str:
    if is_dyn:
        return f"geo_dyn_{idx:02d}"
    yaw, pitch, _roll, ear, mar = stat_vec[:5]
    parts = []
    parts.append("eyes_low_ear" if ear < 0.21 else "eyes_open")
    if pitch < -8.0:
        parts.append("head_down")
    elif pitch > 8.0:
        parts.append("head_up")
    if abs(yaw) > 12.0:
        parts.append("head_turned")
    if mar > 0.35:
        parts.append("mouth_open")
    return f"geo_stat_{idx:02d}:{'_'.join(parts)}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Extract Train-only Text (1A) and FINCH Geometric (1B) concept cache")
    ap.add_argument("--faces-root", type=Path, required=True, help="Root containing faces_npz/ and splits/")
    ap.add_argument("--ctx-faces-root", type=Path, default=None, help="Optional Phương án 2 1.8x upper-body faces_npz/ root")
    ap.add_argument("--concepts-json", type=Path, required=True, help="Path to concepts_v2_structured.json")
    ap.add_argument("--protocol", choices=["official", "cv5"], default="official")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-windows", type=int, default=5)
    ap.add_argument("--dup-threshold", type=float, default=0.88)
    ap.add_argument("--dedup-encoder", choices=["mpnet_clip", "clip"], default="mpnet_clip")
    ap.add_argument("--act-threshold", type=float, default=0.14)
    ap.add_argument("--target-static-k", type=int, default=24)
    ap.add_argument("--target-dynamic-k", type=int, default=20)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--clip-cache", type=Path, default=None, help="Shared clip_face_cache.pt across CV5 folds (fp16)")
    ap.add_argument("--ctx-clip-cache", type=Path, default=None, help="Shared clip_body_cache.pt across CV5 folds (fp16) when --ctx-faces-root is set")
    ap.add_argument("--geom-cache", type=Path, default=None, help="Shared geom_raw_cache.pt across folds")
    ap.add_argument("--clip-delta-roi", action="store_true", default=True, help="Subtract per-clip median 3-ROI coords before FINCH 1B-Static to remove subject bone-structure identity leakage")
    ap.add_argument("--no-clip-delta-roi", action="store_false", dest="clip_delta_roi")
    ap.add_argument("--face-landmarker-task", type=Path, default=None)
    args = ap.parse_args(argv)

    device = _select_device(args.device)
    stage_bar = tqdm(total=9, desc="Tổng tiến trình Trích xuất Tầng 1")
    try:
        stage_bar.set_postfix_str("1/9 Đọc split & quét faces_npz")
        df, split_tag = _load_split_df(args.faces_root, args.protocol, args.fold)
        df = _stratified_cap(df, args.max_clips)

        out_split_dir = args.out_dir / split_tag
        out_split_dir.mkdir(parents=True, exist_ok=True)

        clip_ids = df["clip_id"].astype(str).tolist()
        splits = df["split"].astype(str).to_numpy()
        labels = df["label_id"].astype(int).to_numpy()
        subjects = df["subject_id"].astype(str).to_numpy()
        tr_mask = splits == "Train"
        if not np.any(tr_mask):
            raise RuntimeError("No Train clips found in split!")

        print(f"[Offline] Protocol={split_tag} | clips={len(df)} (Train={tr_mask.sum()}, Val={(splits=='Validation').sum()}, Test={(splits=='Test').sum()}) | ctx={'YES (Phuong an 2)' if args.ctx_faces_root else 'NO (Phuong an 1: face+near_face)'}")
        stage_bar.update(1)

        # ---------------- STAGE 1A: TEXT CONCEPTS ----------------
        cfg = json.loads(args.concepts_json.read_text(encoding="utf-8"))
        allowed_scopes = {"face", "near_face", "upper_body"} if args.ctx_faces_root is not None else {"face", "near_face"}

        pairs = [p for p in cfg["action_state_pairs"] if p.get("scope", "face") in allowed_scopes]
        raw_singles = [
            {**item, "group": "object_context"}
            for item in cfg["object_context"]
            if item.get("scope", "upper_body") in allowed_scopes
        ] + [
            {**item, "group": "action_state_single"}
            for item in cfg["action_state_single"]
            if item.get("scope", "face") in allowed_scopes
        ]

        stage_bar.set_postfix_str("2/9 Tải CLIP ViT-B/32")
        clip_model, tokenize_fn = load_clip_backbone("ViT-B-32", "openai", device=device)
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False
        stage_bar.update(1)

        # Filter 1: MPNet + CLIP deduplication on bare phrases (no shared prompt prefix)
        stage_bar.set_postfix_str("3/9 Lọc trùng nghĩa 1A (MPNet+CLIP)")
        single_phrases = [s["phrase"] for s in raw_singles]
        s_clip_emb = _encode_clip_texts(clip_model, tokenize_fn, single_phrases, device, with_prompt=False)
        s_mpnet_emb = _encode_mpnet_texts(single_phrases, device) if args.dedup_encoder == "mpnet_clip" else None
        kept_singles, dropped_dup = _dedup_singles(raw_singles, s_clip_emb, s_mpnet_emb, args.dup_threshold)
        stage_bar.update(1)

        # Encode video window features with frozen CLIP
        stage_bar.set_postfix_str("4/9 Trích CLIP Embeddings")
        vis_face = _extract_clip_window_embeddings(
            clip_model,
            clip_ids,
            args.faces_root / "faces_npz",
            args.num_windows,
            device,
            args.batch_size,
            desc="CLIP Face Embeddings",
            cache_path=args.clip_cache,
        )
        if args.ctx_faces_root is not None:
            vis_ctx = _extract_clip_window_embeddings(
                clip_model,
                clip_ids,
                args.ctx_faces_root / "faces_npz",
                args.num_windows,
                device,
                args.batch_size,
                desc="CLIP Upper-Body Embeddings",
                cache_path=args.ctx_clip_cache,
                fallback_dir=args.faces_root / "faces_npz",
            )
        else:
            vis_ctx = vis_face
        stage_bar.update(1)

        # Score pairs: cos(c+) - cos(c-) routed by scope (`upper_body` -> vis_ctx, else vis_face)
        stage_bar.set_postfix_str("5/9 Chấm điểm & lọc Activation/Submodular")
        pos_emb = _encode_clip_texts(clip_model, tokenize_fn, [p["positive"] for p in pairs], device)
        neg_emb = _encode_clip_texts(clip_model, tokenize_fn, [p["negative"] for p in pairs], device)
        s_pair_list = []
        pair_scopes: list[str] = []
        for j, p_item in enumerate(pairs):
            is_body = args.ctx_faces_root is not None and p_item.get("scope", "face") == "upper_body"
            v = vis_ctx if is_body else vis_face
            diff = torch.einsum("ntd,d->nt", v, pos_emb[j] - neg_emb[j]).numpy()
            s_pair_list.append(diff)
            pair_scopes.append("upper_body" if is_body else "face")
        s_pairs = np.stack(s_pair_list, axis=-1) if s_pair_list else np.zeros((len(df), args.num_windows, 0), dtype=np.float32)
        pair_names = [f"{p['positive']} <-> {p['negative']}" for p in pairs]

        # Score surviving singles (routing upper_body items to vis_ctx, others to vis_face)
        kept_emb = _encode_clip_texts(clip_model, tokenize_fn, [s["phrase"] for s in kept_singles], device)
        s_single_list = []
        for j, item in enumerate(tqdm(kept_singles, desc="Chấm điểm khái niệm Text đơn", leave=False)):
            v = vis_ctx if (args.ctx_faces_root is not None and item.get("scope") == "upper_body") else vis_face
            s_single_list.append(torch.einsum("ntd,d->nt", v, kept_emb[j]).numpy())
        s_singles = np.stack(s_single_list, axis=-1) if s_single_list else np.zeros((len(df), args.num_windows, 0), dtype=np.float32)

        # Filter 2 (Train-only): Activation filter on singles/objects + Submodular audit
        dropped_low_act: list[str] = []
        keep_s_mask: list[int] = []
        if s_singles.shape[-1] > 0:
            tr_act_mean = s_singles[tr_mask].mean(axis=(0, 1))
            for j, item in enumerate(kept_singles):
                if float(tr_act_mean[j]) >= args.act_threshold:
                    keep_s_mask.append(j)
                else:
                    dropped_low_act.append(f"{item['phrase']} (act={tr_act_mean[j]:.3f})")
            if not keep_s_mask:
                keep_s_mask = list(range(len(kept_singles)))

        final_singles = [kept_singles[j] for j in keep_s_mask]
        s_singles_final = s_singles[:, :, keep_s_mask] if keep_s_mask else s_singles[:, :, :0]
        single_names = [item["phrase"] for item in final_singles]
        single_scopes = [
            "upper_body" if (args.ctx_faces_root is not None and item.get("scope") == "upper_body") else "face"
            for item in final_singles
        ]

        s_text_all = np.concatenate([s_pairs, s_singles_final], axis=-1).astype(np.float32)
        text_names = pair_names + single_names
        text_scopes = pair_scopes + single_scopes
        n_text_body = sum(1 for sc in text_scopes if sc == "upper_body")
        n_text_face = len(text_scopes) - n_text_body

        d_scores = _submodular_scores(s_text_all[tr_mask], labels[tr_mask])
        text_mean = s_text_all[tr_mask].mean(axis=(0, 1)).astype(np.float32)
        text_std = np.maximum(s_text_all[tr_mask].std(axis=(0, 1)), 1e-4).astype(np.float32)

        audit = {
            "protocol": split_tag,
            "ctx_enabled": args.ctx_faces_root is not None,
            "clip_delta_roi": bool(args.clip_delta_roi),
            "counts": {
                "pairs": len(pair_names),
                "raw_singles": len(raw_singles),
                "dropped_dup": len(dropped_dup),
                "dropped_low_act": len(dropped_low_act),
                "final_text_concepts": len(text_names),
                "face_text_concepts": n_text_face,
                "body_text_concepts": n_text_body,
            },
            "dropped_dup": dropped_dup,
            "dropped_low_act": dropped_low_act,
            "submodular_discriminability_top10": [
                {"concept": text_names[i], "scope": text_scopes[i], "D": round(float(d_scores[i]), 4)}
                for i in np.argsort(-d_scores)[:10]
            ],
        }
        (out_split_dir / "concept_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
        stage_bar.update(1)

        # ---------------- STAGE 1B: GEOMETRIC / FINCH CONCEPTS ----------------
        stage_bar.set_postfix_str("6/9 MediaPipe 3-ROI + Head/Eye")
        geom_cache_path = args.geom_cache if args.geom_cache is not None else (args.out_dir / "geom_raw_cache.pt")
        raw_geom = _extract_raw_geometry(
            clip_ids=clip_ids,
            faces_dir=args.faces_root / "faces_npz",
            num_windows=args.num_windows,
            task_path=args.face_landmarker_task,
            cache_path=geom_cache_path,
        )
        stage_bar.update(1)

        N, T_w, _ = raw_geom["stat"].shape
        valid_flat = raw_geom["valid"].reshape(-1)
        tr_win_mask = np.repeat(tr_mask[:, None], T_w, axis=1).reshape(-1)

        # 1B-Static FINCH (fit strictly on Train valid windows)
        stage_bar.set_postfix_str("7/9 FINCH 1B-Static + Soft-Assign L1")
        stat_for_finch = raw_geom["stat"].copy()
        if args.clip_delta_roi and stat_for_finch.shape[-1] > 10:
            # Remove subject bone-structure identity from 184-dim 3-ROI coords by subtracting
            # each clip's valid-window median, while keeping absolute Head Pose + EAR + MAR intact!
            for ci in range(N):
                v_w = raw_geom["valid"][ci]
                if np.any(v_w):
                    roi_med = np.median(stat_for_finch[ci, v_w, 10:], axis=0, keepdims=True)
                    stat_for_finch[ci, v_w, 10:] -= roi_med

        stat_raw_flat = raw_geom["stat"].reshape(-1, raw_geom["stat"].shape[-1])
        stat_flat = stat_for_finch.reshape(-1, stat_for_finch.shape[-1])
        stat_tr_idx = np.flatnonzero(valid_flat & tr_win_mask)
        stat_mu = stat_flat[stat_tr_idx].mean(axis=0, keepdims=True)
        stat_sd = np.maximum(stat_flat[stat_tr_idx].std(axis=0, keepdims=True), 1e-4)
        stat_z = (stat_flat - stat_mu) / stat_sd
        # Weight scalar head/eye cues (first 10 dims) higher relative to 184 ROI coords so pose+EAR stay sharp
        stat_z[:, :10] *= 4.0 if args.clip_delta_roi else 3.0

        parts_s, ks_s = finch_cluster(stat_z[stat_tr_idx], metric="cosine", desc="FINCH 1B-Static (Train)")
        lbl_s, k_stat = select_partition(parts_s, ks_s, target_k=min(args.target_static_k, max(len(stat_tr_idx) // 3, 2)), min_k=2)
        cent_s, med_s = compute_centroids_and_medoids(stat_z[stat_tr_idx], lbl_s, k_stat, desc="Medoids 1B-Static")

        probs_s_flat = np.zeros((N * T_w, k_stat), dtype=np.float32)
        valid_all_idx = np.flatnonzero(valid_flat)
        probs_s_valid, gamma_s = soft_assign_l1(stat_z[valid_all_idx], cent_s, metric="cosine", desc="Soft-Assign 1B-Static")
        probs_s_flat[valid_all_idx] = probs_s_valid
        stage_bar.update(1)

        # 1B-Dynamic FINCH (fit strictly on Train moving windows)
        stage_bar.set_postfix_str("8/9 FINCH 1B-Dynamic + Soft-Assign L1")
        dyn_flat = raw_geom["dyn"].reshape(-1, raw_geom["dyn"].shape[-1])
        mag_flat = raw_geom["mag"].reshape(-1)
        tau_dyn = float(np.percentile(mag_flat[stat_tr_idx], 25)) if len(stat_tr_idx) > 0 else 0.0
        dyn_valid_flat = valid_flat & (mag_flat > tau_dyn)
        dyn_tr_idx = np.flatnonzero(dyn_valid_flat & tr_win_mask)
        if len(dyn_tr_idx) < 4:
            dyn_valid_flat = valid_flat
            dyn_tr_idx = stat_tr_idx

        dyn_mu = dyn_flat[dyn_tr_idx].mean(axis=0, keepdims=True)
        dyn_sd = np.maximum(dyn_flat[dyn_tr_idx].std(axis=0, keepdims=True), 1e-4)
        dyn_z = (dyn_flat - dyn_mu) / dyn_sd
        dyn_z[:, :5] *= 3.0

        parts_d, ks_d = finch_cluster(dyn_z[dyn_tr_idx], metric="cosine", desc="FINCH 1B-Dynamic (Train)")
        lbl_d, k_dyn = select_partition(parts_d, ks_d, target_k=min(args.target_dynamic_k, max(len(dyn_tr_idx) // 3, 2)), min_k=2)
        cent_d, med_d = compute_centroids_and_medoids(dyn_z[dyn_tr_idx], lbl_d, k_dyn, desc="Medoids 1B-Dynamic")

        probs_d_flat = np.zeros((N * T_w, k_dyn), dtype=np.float32)
        dyn_all_idx = np.flatnonzero(dyn_valid_flat)
        probs_d_valid, gamma_d = soft_assign_l1(dyn_z[dyn_all_idx], cent_d, metric="cosine", desc="Soft-Assign 1B-Dynamic")
        probs_d_flat[dyn_all_idx] = probs_d_valid
        stage_bar.update(1)

        stage_bar.set_postfix_str("9/9 Lưu offline_concepts.pt & audit")
        c_geo_all = np.concatenate([probs_s_flat.reshape(N, T_w, k_stat), probs_d_flat.reshape(N, T_w, k_dyn)], axis=-1).astype(np.float32)
        geo_names = [
            _describe_geo_cluster(stat_raw_flat[stat_tr_idx[med_s[k]]], is_dyn=False, idx=k) for k in range(k_stat)
        ] + [
            _describe_geo_cluster(np.zeros(5), is_dyn=True, idx=k) for k in range(k_dyn)
        ]

        medoid_summary = {
            "clip_delta_roi": bool(args.clip_delta_roi),
            "k_static": k_stat,
            "k_dynamic": k_dyn,
            "tau_dyn": round(tau_dyn, 4),
            "static_medoids": [
                {
                    "name": geo_names[k],
                    "clip_id": clip_ids[int(stat_tr_idx[med_s[k]] // T_w)],
                    "window": int(stat_tr_idx[med_s[k]] % T_w),
                    "yaw": round(float(stat_raw_flat[stat_tr_idx[med_s[k]], 0]), 2),
                    "pitch": round(float(stat_raw_flat[stat_tr_idx[med_s[k]], 1]), 2),
                    "ear": round(float(stat_raw_flat[stat_tr_idx[med_s[k]], 3]), 3),
                    "mar": round(float(stat_raw_flat[stat_tr_idx[med_s[k]], 4]), 3),
                }
                for k in range(k_stat)
            ],
            "dynamic_medoids": [
                {
                    "name": geo_names[k_stat + k],
                    "clip_id": clip_ids[int(dyn_tr_idx[med_d[k]] // T_w)],
                    "window": int(dyn_tr_idx[med_d[k]] % T_w),
                    "mag": round(float(mag_flat[dyn_tr_idx[med_d[k]]]), 3),
                }
                for k in range(k_dyn)
            ],
        }
        (out_split_dir / "medoids_summary.json").write_text(json.dumps(medoid_summary, indent=2, ensure_ascii=False), encoding="utf-8")

        geo_mean = c_geo_all[tr_mask].mean(axis=(0, 1)).astype(np.float32)
        geo_std = np.maximum(c_geo_all[tr_mask].std(axis=(0, 1)), 1e-4).astype(np.float32)
        pose_eye_all = np.clip((raw_geom["stat"][:, :, :5] - stat_mu[0, :5]) / stat_sd[0, :5], -5.0, 5.0).astype(np.float32)

        bundle = {
            "protocol": split_tag,
            "num_windows": args.num_windows,
            "clip_ids": clip_ids,
            "splits": splits.tolist(),
            "labels": labels.tolist(),
            "subjects": subjects.tolist(),
            "S_text": torch.from_numpy(s_text_all),
            "C_geo": torch.from_numpy(c_geo_all),
            "Pose_eye": torch.from_numpy(pose_eye_all),
            "Pose_valid": torch.from_numpy(raw_geom["valid"].astype(np.float32)),
            "R_miss": torch.from_numpy(raw_geom["miss"].astype(np.float32)),
            "concept_names_text": text_names,
            "concept_scopes_text": text_scopes,
            "concept_names_geo": geo_names,
            "clip_delta_roi": bool(args.clip_delta_roi),
            "ctx_enabled": args.ctx_faces_root is not None,
            "text_mean": torch.from_numpy(text_mean),
            "text_std": torch.from_numpy(text_std),
            "geo_mean": torch.from_numpy(geo_mean),
            "geo_std": torch.from_numpy(geo_std),
            "geo_static_k": k_stat,
            "geo_dynamic_k": k_dyn,
            "gamma_static": gamma_s,
            "gamma_dynamic": gamma_d,
        }
        out_pt = out_split_dir / "offline_concepts.pt"
        torch.save(bundle, out_pt)
        stage_bar.update(1)
        print(
            f"[Saved] {out_pt} | C_text={len(text_names)} (pairs={len(pair_names)}, singles={len(single_names)}; face={n_text_face}, body={n_text_body}) | "
            f"C_geo={len(geo_names)} (stat={k_stat}, dyn={k_dyn}, delta_roi={args.clip_delta_roi})"
        )
    finally:
        stage_bar.close()


if __name__ == "__main__":
    main()
