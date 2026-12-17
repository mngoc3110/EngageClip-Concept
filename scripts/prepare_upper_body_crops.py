"""V5 Upper-Body + Desk Context Crop Extractor (2-View Synchronized with `engageclip_faces`).

Extracts temporally stable, distortion-free 224x224 square upper-body + desk context
sequences (`view_0_jpg`, `view_1_jpg`) from raw EmotiW 2023 / EngageNet videos using
the EXACT same linear `cap.grab()` frame sampling & WebRTC 1000-fps guard as
`engageclip-repro/scripts/prepare_faces_mtcnn.py`.

Why full-height face-anchored square crop instead of tight per-frame 1.8x face box:
  1. Preserves 1:1 aspect ratio (zero squashing of 16:9 webcams).
  2. One fixed clip-level anchor box eliminates artificial bounding-box jitter across
     frames so the Body Temporal Head sees pure hand/object/posture motion.
  3. Cleanly captures `phone`, `holding phone`, `notebook`, `open book`, `pen`, `cup`,
     `bottle`, `empty chair`, `another person`, `hand: writing notes`, `head: resting
     on desk`, and `posture: upright still <-> leaning back`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import threading
from typing import Any

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

_THREAD_LOCAL = threading.local()
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def _get_haar_cascade() -> Any | None:
    if hasattr(_THREAD_LOCAL, "cascade_checked"):
        return _THREAD_LOCAL.cascade
    cascade = None
    try:
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            xml_p = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            if xml_p.is_file():
                c = cv2.CascadeClassifier(str(xml_p))
                if not c.empty():
                    cascade = c
    except Exception:
        cascade = None
    _THREAD_LOCAL.cascade = cascade
    _THREAD_LOCAL.cascade_checked = True
    return cascade


def _sample_indices(total_frames: int, num_frames: int, view_idx: int, num_views: int) -> np.ndarray:
    """Exact EngageCLIP Sec 4.2 uniform frame indices matching `prepare_faces_mtcnn.py`."""
    if total_frames <= 0:
        return np.zeros(num_frames, dtype=int)
    if total_frames < num_frames:
        return np.linspace(0, max(total_frames - 1, 0), num=num_frames).round().astype(int)
    step = total_frames / float(num_frames)
    offset = (step / float(max(num_views, 1))) * view_idx
    idx = np.floor(offset + np.arange(num_frames) * step).astype(int)
    return np.clip(idx, 0, total_frames - 1)


def read_sampled_rgb_frames(video_path: Path, num_frames: int, num_views: int) -> list[list[np.ndarray]]:
    """Read `num_views` sequences of `num_frames` RGB frames via 1 fast linear `cap.grab()` pass."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {video_path}")

    reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    # Guard broken WebRTC 1000-fps / <=0 headers identically to prepare_faces_mtcnn.py
    if reported <= 0 or fps > 60.0 or reported > 1500:
        all_frames: list[np.ndarray] = []
        max_scan = 2500
        stride = max(1, reported // 120) if reported > 120 else 1
        i = 0
        while i < max_scan:
            if not cap.grab():
                break
            if i % stride == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
        if not all_frames:
            raise RuntimeError(f"Video không có frame đọc được: {video_path}")
        return [[all_frames[j] for j in _sample_indices(len(all_frames), num_frames, v, num_views)] for v in range(num_views)]

    view_indices = [_sample_indices(reported, num_frames, v, num_views) for v in range(num_views)]
    needed = {int(x) for idxs in view_indices for x in idxs}
    max_needed = max(needed)

    frame_cache: dict[int, np.ndarray] = {}
    last_good: np.ndarray | None = None
    cur = 0
    while cur <= max_needed:
        if not cap.grab():
            break
        if cur in needed:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_cache[cur] = rgb
                last_good = rgb
            elif last_good is not None:
                frame_cache[cur] = last_good
        cur += 1
    cap.release()

    if not frame_cache:
        raise RuntimeError(f"Không đọc được frame nào từ: {video_path}")
    first_valid = next(iter(frame_cache.values()))
    return [[frame_cache.get(int(j), last_good if last_good is not None else first_valid) for j in idxs] for idxs in view_indices]


def compute_upper_body_square_box(frames_v0: list[np.ndarray]) -> tuple[int, int, int, int]:
    """Compute one stable full-height (landscape) or full-width (portrait) square crop box.

    Horizontally anchors to median face center across 3 probe frames (start/mid/end) so
    off-center webcams stay centered on the learner + hands + desk, while gracefully
    falling back to frame center when the learner is absent (`empty chair`) or buried on desk.
    """
    h, w = frames_v0[0].shape[:2]
    side = min(h, w)
    if h == w:
        return (0, 0, w, h)

    cascade = _get_haar_cascade()
    probe_idxs = sorted({0, len(frames_v0) // 2, len(frames_v0) - 1})
    face_cxs: list[float] = []
    face_cys: list[float] = []

    if cascade is not None:
        scale_det = min(1.0, 320.0 / float(max(w, h)))
        for idx in probe_idxs:
            rgb = frames_v0[idx]
            if scale_det < 1.0:
                small = cv2.resize(rgb, (max(int(round(w * scale_det)), 1), max(int(round(h * scale_det)), 1)), interpolation=cv2.INTER_AREA)
            else:
                small = rgb
            gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                face_cxs.append((fx + 0.5 * fw) / scale_det)
                face_cys.append((fy + 0.5 * fh) / scale_det)

    if w > h:
        # Landscape webcam (typical 16:9 / 4:3): keep FULL height (head + torso + hands + desk)
        cx = float(np.median(face_cxs)) if face_cxs else (0.5 * w)
        x1 = int(round(cx - 0.5 * side))
        x1 = max(0, min(x1, w - side))
        return (x1, 0, x1 + side, side)

    # Portrait webcam (H > W): keep full width, anchor slightly below face center for torso + desk
    if face_cys:
        cy_target = float(np.median(face_cys)) + 0.22 * side
    else:
        cy_target = 0.5 * h
    y1 = int(round(cy_target - 0.5 * side))
    y1 = max(0, min(y1, h - side))
    return (0, y1, side, y1 + side)


def _encode_view_jpgs(
    frames: list[np.ndarray],
    box: tuple[int, int, int, int],
    image_size: int,
    jpeg_quality: int,
) -> np.ndarray:
    x1, y1, x2, y2 = box
    blobs: list[bytes] = []
    enc_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    for rgb in frames:
        h, w = rgb.shape[:2]
        cx1, cy1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
        cx2, cy2 = max(cx1 + 1, min(x2, w)), max(cy1 + 1, min(y2, h))
        crop = cv2.resize(rgb[cy1:cy2, cx1:cx2], (image_size, image_size), interpolation=cv2.INTER_AREA)
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), enc_params)
        blobs.append(buf.tobytes())
    return np.array(blobs, dtype=object)


def _is_valid_npz(npz_path: Path, num_views: int) -> bool:
    if not npz_path.is_file() or npz_path.stat().st_size < 1024:
        return False
    try:
        with np.load(npz_path, allow_pickle=True) as data:
            for v in range(num_views):
                if f"view_{v}_jpg" not in data:
                    return False
        return True
    except Exception:
        return False


def _build_stem_indices(video_root: Path) -> dict[str, dict[str, Path]]:
    indices: dict[str, dict[str, Path]] = {}
    for split_name in ("Train", "Validation", "Test"):
        sub = video_root / split_name
        if sub.is_dir():
            indices[split_name] = {
                p.stem: p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in _VIDEO_EXTS
            }
        else:
            indices[split_name] = {}
    return indices


def _resolve_video_path(
    row: Any,
    video_root: Path,
    stem_indices: dict[str, dict[str, Path]],
) -> Path | None:
    rel_split = str(getattr(row, "official_split", "Train"))
    chunk = str(getattr(row, "chunk", ""))
    direct = video_root / rel_split / chunk
    if direct.is_file():
        return direct
    stem = str(getattr(row, "stem", Path(chunk).stem))
    hit = stem_indices.get(rel_split, {}).get(stem)
    if hit is not None and hit.is_file():
        return hit
    raw_vp = getattr(row, "video_path", "")
    if raw_vp and Path(str(raw_vp)).is_file():
        return Path(str(raw_vp))
    # Final fallback across all split directories
    for idx_map in stem_indices.values():
        if stem in idx_map:
            return idx_map[stem]
    return None


def _process_one_clip(
    clip_id: str,
    vpath: Path,
    out_p: Path,
    num_frames: int,
    num_views: int,
    image_size: int,
    jpeg_quality: int,
) -> tuple[str, str]:
    try:
        views_rgb = read_sampled_rgb_frames(vpath, num_frames=num_frames, num_views=num_views)
        box = compute_upper_body_square_box(views_rgb[0])
        save_dict: dict[str, Any] = {
            "format": "jpg",
            "crop_box": np.array(box, dtype=np.int32),
        }
        for v_idx, frames_v in enumerate(views_rgb):
            save_dict[f"view_{v_idx}_jpg"] = _encode_view_jpgs(frames_v, box, image_size, jpeg_quality)

        tmp_p = out_p.with_name(f"{out_p.stem}.tmp.npz")
        # JPEG bytes are already compressed; uncompressed np.savez is ~3x faster with near-identical size
        np.savez(tmp_p, **save_dict)
        os.replace(tmp_p, out_p)
        return clip_id, "ok"
    except Exception as exc:
        return clip_id, f"err:{type(exc).__name__}:{exc}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Prepare 2-view synchronized 224x224 upper-body + desk crops (.npz)")
    ap.add_argument("--split-csv", type=Path, required=True, help="official_94_11_28.csv or cv5_3_1_1.csv")
    ap.add_argument("--video-root", type=Path, required=True, help="Root of EmotiW_2023_EngageNet (Train/Validation/Test)")
    ap.add_argument("--out-root", type=Path, required=True, help="Output directory (writes faces_npz/<clip_id>.npz)")
    ap.add_argument("--num-frames", type=int, default=20)
    ap.add_argument("--num-views", type=int, default=2, help="Number of phase-shifted views (2 matches engageclip_faces)")
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-clips", type=int, default=0, help="Optional cap for quick smoke test (0 = all)")
    ap.add_argument("--no-resume", action="store_true", default=False)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.split_csv)
    if args.max_clips > 0 and len(df) > args.max_clips:
        df = df.iloc[: args.max_clips].reset_index(drop=True)

    out_npz_dir = args.out_root / "faces_npz"
    out_npz_dir.mkdir(parents=True, exist_ok=True)

    print(f"[UpperBody] Đang lập chỉ mục video trong {args.video_root} ...")
    stem_indices = _build_stem_indices(args.video_root)

    tasks: list[tuple[str, Path, Path]] = []
    skipped = 0
    missing = 0
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Chuẩn bị danh sách clip thân trên", leave=False):
        cid = str(row.clip_id)
        out_p = out_npz_dir / f"{cid}.npz"
        if not args.no_resume and _is_valid_npz(out_p, args.num_views):
            skipped += 1
            continue
        vpath = _resolve_video_path(row, args.video_root, stem_indices)
        if vpath is None:
            missing += 1
            continue
        tasks.append((cid, vpath, out_p))

    print(
        f"[UpperBody] Tổng={len(df)} | Đã có (skip)={skipped} | Cần trích={len(tasks)} | Thiếu video={missing} | "
        f"views={args.num_views}, workers={args.workers}, Q={args.jpeg_quality}"
    )

    ok_cnt = skipped
    err_cnt = 0
    err_samples: list[str] = []

    if tasks:
        if args.workers <= 1:
            pbar = tqdm(tasks, desc=f"Trích crop thân trên ({args.num_views} views)")
            for cid, vpath, out_p in pbar:
                _, status = _process_one_clip(cid, vpath, out_p, args.num_frames, args.num_views, args.image_size, args.jpeg_quality)
                if status == "ok":
                    ok_cnt += 1
                else:
                    err_cnt += 1
                    if len(err_samples) < 10:
                        err_samples.append(f"{cid}: {status}")
                pbar.set_postfix(ok=ok_cnt, err=err_cnt)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = [
                    pool.submit(
                        _process_one_clip,
                        cid,
                        vpath,
                        out_p,
                        args.num_frames,
                        args.num_views,
                        args.image_size,
                        args.jpeg_quality,
                    )
                    for cid, vpath, out_p in tasks
                ]
                pbar = tqdm(as_completed(futs), total=len(futs), desc=f"Trích crop thân trên ({args.num_views} views, {args.workers}T)")
                for fut in pbar:
                    cid, status = fut.result()
                    if status == "ok":
                        ok_cnt += 1
                    else:
                        err_cnt += 1
                        if len(err_samples) < 10:
                            err_samples.append(f"{cid}: {status}")
                    pbar.set_postfix(ok=ok_cnt, err=err_cnt)

    print(f"[UpperBody] DONE: {ok_cnt}/{len(df)} clips sẵn sàng tại {out_npz_dir} (err={err_cnt}, missing={missing})")
    if err_samples:
        print("[UpperBody] Một số lỗi mẫu:")
        for s in err_samples:
            print("  -", s)


if __name__ == "__main__":
    main()
