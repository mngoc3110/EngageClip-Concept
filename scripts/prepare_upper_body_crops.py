"""Optional Phương án 2 Helper: Extract 1.8x expanded upper-body crops from raw videos.

Allows Tier 1A Object/Context concepts (`phone`, `notebook`, `pen`, `hand on chin`,
`empty chair`, `another person`) to be scored cleanly without altering the aligned
224x224 MTCNN face sequence fed into EngageCLIP's Visual Branch.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


def _expand_box(x1: float, y1: float, x2: float, y2: float, w_img: int, h_img: int, scale: float = 1.8) -> tuple[int, int, int, int]:
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bw, bh = (x2 - x1) * scale, (y2 - y1) * scale
    side = max(bw, bh)
    # Shift slightly downward to keep desk/hands/notebook in frame
    cy_shifted = cy + 0.18 * side
    nx1 = max(int(round(cx - side * 0.5)), 0)
    ny1 = max(int(round(cy_shifted - side * 0.5)), 0)
    nx2 = min(int(round(cx + side * 0.5)), w_img)
    ny2 = min(int(round(cy_shifted + side * 0.5)), h_img)
    return nx1, ny1, max(nx2, nx1 + 1), max(ny2, ny1 + 1)


def _sample_video_frames(video_path: Path, num_frames: int = 20) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: list[np.ndarray] = []
    if total > 0:
        idxs = np.linspace(0, max(total - 1, 0), num=num_frames, dtype=int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok and bgr is not None:
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    else:
        raw = []
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            raw.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if raw:
            idxs = np.linspace(0, len(raw) - 1, num=num_frames, dtype=int)
            frames = [raw[i] for i in idxs]
    cap.release()
    while frames and len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Prepare 1.8x expanded upper-body crops (.npz) from raw EngageNet videos")
    ap.add_argument("--split-csv", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, required=True, help="Root replacing /kaggle/... or relative video_path")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--num-frames", type=int, default=20)
    ap.add_argument("--scale", type=float, default=1.8)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--jpeg-quality", type=int, default=90)
    args = ap.parse_args(argv)

    df = pd.read_csv(args.split_csv)
    out_npz_dir = args.out_root / "faces_npz"
    out_npz_dir.mkdir(parents=True, exist_ok=True)

    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    ok_cnt = 0
    pbar = tqdm(df.itertuples(index=False), total=len(df), desc="Trích crop thân trên (1.8x)")
    for row in pbar:
        out_p = out_npz_dir / f"{row.clip_id}.npz"
        if out_p.is_file():
            ok_cnt += 1
            pbar.set_postfix(ok=ok_cnt)
            continue
        rel_split = getattr(row, "official_split", "Train")
        vpath = args.video_root / rel_split / row.chunk
        if not vpath.is_file() and hasattr(row, "video_path") and Path(str(row.video_path)).is_file():
            vpath = Path(str(row.video_path))
        if not vpath.is_file():
            continue

        frames = _sample_video_frames(vpath, args.num_frames)
        if not frames:
            continue

        jpg_blobs = []
        last_box = None
        for rgb in frames:
            h, w, _ = rgb.shape
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda b: b[2] * b[3])
                last_box = _expand_box(fx, fy, fx + fw, fy + fh, w, h, scale=args.scale)
            box = last_box if last_box is not None else (0, 0, w, h)
            crop = cv2.resize(rgb[box[1] : box[3], box[0] : box[2]], (args.image_size, args.image_size), interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode(".jpg", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
            jpg_blobs.append(buf.tobytes())

        np.savez_compressed(out_p, view_0_jpg=np.array(jpg_blobs, dtype=object), format="jpg")
        ok_cnt += 1
        pbar.set_postfix(ok=ok_cnt)
    print(f"Done: {ok_cnt}/{len(df)} upper-body clips saved under {out_npz_dir}")


if __name__ == "__main__":
    main()
