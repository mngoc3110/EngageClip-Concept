"""Two-Stage Training & Evaluation for EngageCLIP + Disentangled Concept Bottleneck + MoTIF.

Stage 1: Train EngageCLIP Visual Branch (`CLIP ViT-B/32 + CTA/IIA + VPLM + MIT`) and
         disentangled projections (`W_text`, `W_geo`) against Train-only offline soft
         targets using `Cosine Cubed Loss + Soft-BCE + λ_ortho * L_ortho`.
Stage 2: Freeze Visual Branch and Tier-1 Bottleneck, train Tier-2 MoTIF (`Diagonal
         Temporal Attention + Affine/Softplus + Sparse Linear Head L1 + LSE Pooling`).

Outputs 6 standard metrics + `extreme_jumps_0_3`, per-clip `val_predictions.csv` and
`test_predictions.csv`, and 2D ante-hoc explanations (`test_explanations_2d.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision.transforms.v2 as T
from tqdm.auto import tqdm as _tqdm_auto

try:
    from scripts.engageclip_concept_model import (
        EngageCLIPConceptConfig,
        EngageCLIPConceptModel,
        cosine_cubed_loss,
        soft_bce_loss,
    )
    from scripts.engageclip_visual import EngageCLIPVisualConfig
except ImportError:
    from engageclip_concept_model import (
        EngageCLIPConceptConfig,
        EngageCLIPConceptModel,
        cosine_cubed_loss,
        soft_bce_loss,
    )
    from engageclip_visual import EngageCLIPVisualConfig

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLASS_NAMES = ("Not-Engaged", "Barely-engaged", "Engaged", "Highly-Engaged")


def tqdm(*args: Any, **kwargs: Any):
    """Kaggle-safe tqdm avoiding line spam under non-TTY pipes."""
    in_nb = "ipykernel" in sys.modules
    if not in_nb and not sys.stderr.isatty():
        kwargs.setdefault("mininterval", float(os.environ.get("TQDM_PIPE_INTERVAL", "30")))
    return _tqdm_auto(*args, **kwargs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    corr = (preds == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(targets), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (confs > lo) & (confs <= hi) if lo > 0 else (confs >= lo) & (confs <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(corr[m].mean() - confs[m].mean())
    return float(ece)


def compute_all_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, Any]:
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(targets, preds) * 100.0)
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    uar = float(recall_score(targets, preds, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(targets, preds, weights="quadratic"))
    exp_score = (probs * np.arange(probs.shape[1], dtype=np.float64)[None, :]).sum(axis=1)
    mae = float(np.abs(exp_score - targets).mean())
    ece = compute_ece(probs, targets)
    cm = confusion_matrix(targets, preds, labels=list(range(probs.shape[1])))
    jumps = int(cm[0, 3] + cm[3, 0]) if cm.shape == (4, 4) else 0
    return {
        "acc_pct": round(acc, 4),
        "macro_f1": round(f1, 6),
        "uar": round(uar, 6),
        "qwk": round(qwk, 6),
        "mae_expected": round(mae, 6),
        "ece": round(ece, 6),
        "extreme_jumps_0_3": jumps,
        "confusion_matrix": cm.tolist(),
    }


def _scan_existing_npz(faces_dir: Path, expected_total: int | None = None) -> set[str]:
    existing: set[str] = set()
    with os.scandir(faces_dir) as it:
        for entry in tqdm(it, total=expected_total, desc="Quét danh sách faces_npz", leave=False):
            if entry.name.endswith(".npz") and entry.is_file():
                existing.add(entry.name[:-4])
    return existing


def ordinal_emd_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Squared Earth Mover's Distance over ordinal classes 0 < 1 < 2 < 3."""
    probs = torch.softmax(logits.float(), dim=-1)
    y_onehot = F.one_hot(targets.long(), num_classes=probs.shape[-1]).float()
    cdf_p = torch.cumsum(probs, dim=-1)
    cdf_y = torch.cumsum(y_onehot, dim=-1)
    return (cdf_p - cdf_y).pow(2).mean(dim=-1).mean()


def masked_smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Masked Smooth-L1 loss on normalized continuous `(yaw, pitch, roll, EAR, MAR)` cues."""
    mask = valid_mask.float().unsqueeze(-1)
    denom = (mask.sum() * pred.shape[-1]).clamp_min(1.0)
    loss_elem = F.smooth_l1_loss(pred.float(), target.float(), reduction="none") * mask
    return loss_elem.sum() / denom


class ConceptVideoDataset(Dataset):
    """Loads `.npz` face clips paired with cached offline soft concept targets `(S_text, C_geo, Pose_eye)`."""

    def __init__(
        self,
        clip_ids: list[str],
        labels: list[int],
        subjects: list[str],
        s_text: torch.Tensor,
        c_geo: torch.Tensor,
        pose_eye: torch.Tensor,
        pose_valid: torch.Tensor,
        faces_dir: Path,
        is_train: bool,
        dual_train_views: bool = True,
        image_size: int = 224,
        existing_ids: set[str] | None = None,
    ) -> None:
        self.faces_dir = faces_dir
        self.is_train = is_train
        self.s_text = s_text
        self.c_geo = c_geo
        self.pose_eye = pose_eye
        self.pose_valid = pose_valid
        self.samples: list[tuple[int, str, int, str, str]] = []

        for orig_i, (cid, lbl, subj) in enumerate(zip(clip_ids, labels, subjects)):
            if existing_ids is not None:
                if cid not in existing_ids:
                    continue
            elif not (faces_dir / f"{cid}.npz").is_file():
                continue
            self.samples.append((orig_i, cid, int(lbl), subj, "view_0"))
            if is_train and dual_train_views:
                self.samples.append((orig_i, cid, int(lbl), subj, "view_1"))

        if is_train:
            self.transform = T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.8, 1.0), antialias=True),
                    T.RandomHorizontalFlip(p=0.5),
                    T.RandomRotation(degrees=10),
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )
        else:
            self.transform = T.Compose(
                [
                    T.Resize((image_size, image_size), antialias=True),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        orig_i, cid, lbl, subj, view_key = self.samples[idx]
        with np.load(self.faces_dir / f"{cid}.npz", allow_pickle=True) as data:
            jpg_key = f"{view_key}_jpg"
            if jpg_key in data or "view_0_jpg" in data:
                blobs = data[jpg_key] if jpg_key in data else data["view_0_jpg"]
                frames = [
                    cv2.cvtColor(cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    for b in blobs
                ]
                arr = np.stack(frames, axis=0)
            else:
                arr = np.asarray(data[view_key] if view_key in data else data["view_0"])
        vid = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)
        vid = self.transform(vid)
        return {
            "frames": vid,
            "label": lbl,
            "s_text": self.s_text[orig_i],
            "c_geo": self.c_geo[orig_i],
            "pose_eye": self.pose_eye[orig_i],
            "pose_valid": self.pose_valid[orig_i],
            "clip_id": cid,
            "subject": subj,
        }


def _set_warmup_cosine_lr(
    optimizer: torch.optim.Optimizer,
    cur_step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.01,
) -> None:
    if warmup_steps > 0 and cur_step <= warmup_steps:
        factor = 0.1 + 0.9 * (float(cur_step) / float(warmup_steps))
    else:
        denom = max(total_steps - warmup_steps, 1)
        prog = min(max(float(cur_step - warmup_steps) / float(denom), 0.0), 1.0)
        factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))
    for pg in optimizer.param_groups:
        pg["lr"] = float(pg["base_lr"]) * factor


def _trainable_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    keys = {k for k, p in model.named_parameters() if p.requires_grad}
    bufs = {k for k, _ in model.named_buffers()}
    keep = keys | bufs
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keep}


@torch.no_grad()
def _eval_stage1(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    mode: str,
    lambda_geo: float,
    lambda_geo_cos: float,
    lambda_pose: float,
    lambda_ortho: float,
    use_pose_aux: bool,
    use_amp: bool,
    desc: str,
) -> dict[str, float]:
    model.eval()
    totals, txts, geos, geo_coss, poses, orthos = [], [], [], [], [], []
    use_txt = mode in ("rgb", "hybrid", "text_only")
    use_geo = mode in ("rgb", "geo_only")
    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        s_text = batch["s_text"].to(device, non_blocking=True)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        pose_eye = batch["pose_eye"].to(device, non_blocking=True)
        pose_valid = batch["pose_valid"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, run_stage2=False)
            l_txt = cosine_cubed_loss(out["text_raw"], s_text) if (use_txt and out["text_raw"] is not None) else torch.tensor(0.0, device=device)
            l_geo = soft_bce_loss(out["geo_logits"], c_geo) if (use_geo and out["geo_logits"] is not None) else torch.tensor(0.0, device=device)
            l_geo_cos = cosine_cubed_loss(out["geo_logits"], c_geo) if (use_geo and lambda_geo_cos > 0 and out["geo_logits"] is not None) else torch.tensor(0.0, device=device)
            l_pose = (
                masked_smooth_l1_loss(out["pose_aux"], pose_eye, pose_valid)
                if (use_pose_aux and use_geo and lambda_pose > 0 and out["pose_aux"] is not None)
                else torch.tensor(0.0, device=device)
            )
            l_ort = model.bottleneck.ortho_loss() if mode == "rgb" else torch.tensor(0.0, device=device)
            loss = l_txt + lambda_geo * l_geo + lambda_geo_cos * l_geo_cos + lambda_pose * l_pose + lambda_ortho * l_ort
        totals.append(float(loss.item()))
        txts.append(float(l_txt.item()))
        geos.append(float(l_geo.item()))
        geo_coss.append(float(l_geo_cos.item()))
        poses.append(float(l_pose.item()))
        orthos.append(float(l_ort.item()))
    mean_txt = float(np.mean(txts)) if txts else 0.0
    mean_geo_cos = float(np.mean(geo_coss)) if geo_coss else 0.0
    return {
        "total": float(np.mean(totals)) if totals else 0.0,
        "l_text": mean_txt,
        "l_geo": float(np.mean(geos)) if geos else 0.0,
        "l_geo_cos": mean_geo_cos,
        "l_pose": float(np.mean(poses)) if poses else 0.0,
        "l_ortho": float(np.mean(orthos)) if orthos else 0.0,
        "cos3": (1.0 - mean_txt) if (txts and use_txt) else 0.0,
        "cos3_geo": (1.0 - mean_geo_cos) if (geo_coss and use_geo and lambda_geo_cos > 0) else 0.0,
    }


@torch.no_grad()
def _fit_stage1_scale_stats(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> None:
    """Compute Train mean/std of Stage-1 concept outputs to balance scales entering MoTIF."""
    model.eval()
    t_list: list[torch.Tensor] = []
    g_list: list[torch.Tensor] = []
    p_list: list[torch.Tensor] = []
    for batch in tqdm(loader, desc="Đồng bộ thang đo Stage 1 → Stage 2", leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, run_stage2=False)
        if out["text_raw"] is not None:
            t_list.append(out["text_raw"].detach().float().cpu())
        if out.get("pose_aux") is not None:
            p_list.append(out["pose_aux"].detach().float().cpu())
        if model.cfg.mode == "hybrid":
            g_list.append(batch["c_geo"].float().cpu())
        elif out["geo_probs"] is not None:
            g_list.append(out["geo_probs"].detach().float().cpu())

    if t_list:
        tall = torch.cat(t_list, dim=0)
        model.bottleneck.set_text_stats(tall.mean(dim=(0, 1)), tall.std(dim=(0, 1), unbiased=False))
    if g_list:
        gall = torch.cat(g_list, dim=0)
        model.bottleneck.set_geo_stats(gall.mean(dim=(0, 1)), gall.std(dim=(0, 1), unbiased=False))
    if p_list:
        pall = torch.cat(p_list, dim=0)
        model.bottleneck.set_pose_stats(pall.mean(dim=(0, 1)), pall.std(dim=(0, 1), unbiased=False))


def _append_eval_details(
    model: EngageCLIPConceptModel,
    out: dict[str, Any],
    logits_np: np.ndarray,
    labels_np: np.ndarray,
    clip_ids: list[str],
    subjects: list[str],
    device: torch.device,
    concept_names: list[str] | None,
    rows_pred: list[dict[str, Any]],
    explanations: list[dict[str, Any]],
) -> None:
    probs = torch.softmax(torch.from_numpy(logits_np), dim=-1).numpy()
    preds = probs.argmax(axis=1)
    pred_t = torch.from_numpy(preds).to(device)
    exp = model.motif_head.explain(out["z"], out["pi_t"], pred_t)
    g_attr = exp["global_attr"].cpu().numpy()
    pi_sel = exp["pi_t_sel"].cpu().numpy()

    for i in range(len(preds)):
        cid = str(clip_ids[i])
        subj = str(subjects[i])
        p = probs[i]
        exp_score = float((p * np.arange(4, dtype=np.float64)).sum())
        rows_pred.append(
            {
                "clip_id": cid,
                "subject": subj,
                "y_true": int(labels_np[i]),
                "y_pred": int(preds[i]),
                "correct": int(preds[i] == labels_np[i]),
                "confidence": round(float(p.max()), 6),
                "expected_score": round(exp_score, 6),
                "p_0": round(float(p[0]), 6),
                "p_1": round(float(p[1]), 6),
                "p_2": round(float(p[2]), 6),
                "p_3": round(float(p[3]), 6),
            }
        )
        if concept_names is not None:
            top_idx = np.argsort(-np.abs(g_attr[i]))[:5]
            explanations.append(
                {
                    "clip_id": cid,
                    "subject": subj,
                    "y_true": int(labels_np[i]),
                    "y_pred": int(preds[i]),
                    "pi_t": [round(float(x), 4) for x in pi_sel[i]],
                    "top5_concepts": [
                        {"concept": concept_names[int(j)], "attr": round(float(g_attr[i, int(j)]), 4)}
                        for j in top_idx
                    ],
                }
            )


@torch.no_grad()
def _extract_stage2_concept_cache(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
) -> dict[str, Any]:
    """Run frozen Visual + Tier-1 Bottleneck once to cache `(N, T_win, C)` concept tensors for fast Stage-2."""
    model.eval()
    c_seqs: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    clip_ids: list[str] = []
    subjects: list[str] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            x_vis = model.visual_branch.encode_video_windows(frames, num_windows=model.cfg.visual.num_windows)
            bn_out = model.bottleneck(x_vis)
            c_seq = model._assemble_concept_sequence(bn_out, geo_direct=c_geo)
        c_seqs.append(c_seq.detach().float().cpu())
        labels_list.append(batch["label"].long().cpu())
        clip_ids.extend(str(x) for x in batch["clip_id"])
        subjects.extend(str(x) for x in batch["subject"])

    return {
        "c_seq": torch.cat(c_seqs, dim=0),
        "labels": torch.cat(labels_list, dim=0),
        "clip_ids": clip_ids,
        "subjects": subjects,
    }


@torch.no_grad()
def _evaluate_stage2_cached(
    model: EngageCLIPConceptModel,
    cache: dict[str, Any],
    device: torch.device,
    concept_names: list[str] | None = None,
    collect_details: bool = False,
    batch_size: int = 256,
) -> tuple[dict[str, Any], pd.DataFrame | None, list[dict[str, Any]] | None]:
    model.eval()
    c_seq_all: torch.Tensor = cache["c_seq"]
    labels_all: torch.Tensor = cache["labels"]
    clip_ids: list[str] = cache["clip_ids"]
    subjects: list[str] = cache["subjects"]

    logits_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    rows_pred: list[dict[str, Any]] = []
    explanations: list[dict[str, Any]] = []

    n = len(c_seq_all)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        c_b = c_seq_all[start:end].to(device)
        y_b = labels_all[start:end].numpy()
        out = model.motif_head(c_b)
        logits_np = out["logits"].detach().float().cpu().numpy()
        logits_all.append(logits_np)
        targets_all.append(y_b)

        if collect_details:
            _append_eval_details(
                model=model,
                out=out,
                logits_np=logits_np,
                labels_np=y_b,
                clip_ids=clip_ids[start:end],
                subjects=subjects[start:end],
                device=device,
                concept_names=concept_names,
                rows_pred=rows_pred,
                explanations=explanations,
            )

    metrics = compute_all_metrics(np.concatenate(logits_all, axis=0), np.concatenate(targets_all, axis=0))
    df_pred = pd.DataFrame(rows_pred) if collect_details else None
    return metrics, df_pred, (explanations if collect_details else None)


@torch.no_grad()
def evaluate_stage2(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    desc: str,
    concept_names: list[str] | None = None,
    collect_details: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame | None, list[dict[str, Any]] | None]:
    model.eval()
    logits_all, targets_all = [], []
    rows_pred: list[dict[str, Any]] = []
    explanations: list[dict[str, Any]] = []

    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, geo_direct=c_geo, run_stage2=True)
        logits_np = out["logits"].detach().float().cpu().numpy()
        logits_all.append(logits_np)
        targets_all.append(labels)

        if collect_details:
            _append_eval_details(
                model=model,
                out=out,
                logits_np=logits_np,
                labels_np=labels,
                clip_ids=[str(x) for x in batch["clip_id"]],
                subjects=[str(x) for x in batch["subject"]],
                device=device,
                concept_names=concept_names,
                rows_pred=rows_pred,
                explanations=explanations,
            )

    logits_np = np.concatenate(logits_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    metrics = compute_all_metrics(logits_np, targets_np)
    df_pred = pd.DataFrame(rows_pred) if collect_details else None
    return metrics, df_pred, (explanations if collect_details else None)


def _resolve_cache_path(cache_arg: Path, split_tag: str) -> Path:
    if cache_arg.is_file():
        return cache_arg
    cand = cache_arg / split_tag / "offline_concepts.pt"
    if cand.is_file():
        return cand
    direct = cache_arg / "offline_concepts.pt"
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"Could not find offline_concepts.pt under {cache_arg} (for {split_tag}).")


POSE_CONCEPT_NAMES = (
    "[Pose] head_yaw (quay đầu ngang)",
    "[Pose] head_pitch (cúi/ngẩng đầu)",
    "[Pose] head_roll (nghiêng đầu)",
    "[Pose] eye_openness EAR (độ mở mắt)",
    "[Pose] mouth_openness MAR (độ mở miệng)",
)


def _active_concept_names(bundle: dict[str, Any], mode: str, motif_pose: bool = False) -> list[str]:
    t_names = [f"[Text] {n}" for n in bundle["concept_names_text"]]
    g_names = [f"[Geo] {n}" for n in bundle["concept_names_geo"]]
    p_names = list(POSE_CONCEPT_NAMES) if motif_pose else []
    if mode == "text_only":
        return t_names + p_names
    if mode == "geo_only":
        return g_names + p_names
    return t_names + g_names + p_names


def _resolve_init_stage1(roots: list[Path] | None, split_tag: str, seed: int) -> Path | None:
    """Find a previously trained `stage1_best.pt` for `split_tag` (direct file, exact seed, or recursive glob)."""
    if not roots:
        return None
    for r in roots:
        p = Path(r)
        if p.is_file():
            return p
        cand = p / split_tag / f"seed_{seed}" / "stage1_best.pt"
        if cand.is_file():
            return cand
    for r in roots:
        p = Path(r)
        if p.is_dir():
            hits = sorted(p.glob(f"**/{split_tag}/seed_*/stage1_best.pt"))
            if hits:
                return hits[0]
    return None


def _joint_concept_losses(
    model: EngageCLIPConceptModel,
    out: dict[str, Any],
    s_text: torch.Tensor,
    c_geo: torch.Tensor,
    pose_eye: torch.Tensor,
    pose_valid: torch.Tensor,
    args: argparse.Namespace,
    has_pose_aux: bool,
) -> dict[str, torch.Tensor]:
    """Concept-anchoring losses shared by Stage 1 and Stage 3 (Joint CBM)."""
    dev = s_text.device
    zero = torch.tensor(0.0, device=dev)
    use_txt = args.mode in ("rgb", "hybrid", "text_only") and out["text_raw"] is not None
    use_geo = args.mode in ("rgb", "geo_only") and out["geo_logits"] is not None
    l_txt = cosine_cubed_loss(out["text_raw"], s_text) if use_txt else zero
    l_geo = soft_bce_loss(out["geo_logits"], c_geo) if use_geo else zero
    l_geo_cos = cosine_cubed_loss(out["geo_logits"], c_geo) if (use_geo and args.lambda_geo_cos > 0) else zero
    l_pose = (
        masked_smooth_l1_loss(out["pose_aux"], pose_eye, pose_valid)
        if (has_pose_aux and use_geo and args.lambda_pose > 0 and out["pose_aux"] is not None)
        else zero
    )
    l_ort = model.bottleneck.ortho_loss() if args.mode == "rgb" else zero
    l_concept = l_txt + args.lambda_geo * l_geo + args.lambda_geo_cos * l_geo_cos + args.lambda_pose * l_pose
    return {"l_txt": l_txt, "l_geo": l_geo, "l_geo_cos": l_geo_cos, "l_pose": l_pose, "l_ort": l_ort, "l_concept": l_concept}


@torch.no_grad()
def _eval_joint(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    has_pose_aux: bool,
    desc: str,
    concept_names: list[str] | None = None,
    collect_details: bool = False,
) -> tuple[dict[str, Any], dict[str, float], pd.DataFrame | None, list[dict[str, Any]] | None]:
    """One pass: classification metrics + concept fidelity (`cos3_txt`, `cos3_geo`, `geo_bce`, `pose`)."""
    model.eval()
    logits_all, targets_all = [], []
    rows_pred: list[dict[str, Any]] = []
    explanations: list[dict[str, Any]] = []
    acc_l: dict[str, list[float]] = {"l_txt": [], "l_geo": [], "l_geo_cos": [], "l_pose": []}
    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        s_text = batch["s_text"].to(device, non_blocking=True)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        pose_eye = batch["pose_eye"].to(device, non_blocking=True)
        pose_valid = batch["pose_valid"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            out = model(frames, geo_direct=c_geo, run_stage2=True)
            ls = _joint_concept_losses(model, out, s_text, c_geo, pose_eye, pose_valid, args, has_pose_aux)
        for k in acc_l:
            acc_l[k].append(float(ls[k].item()))
        logits_np = out["logits"].detach().float().cpu().numpy()
        logits_all.append(logits_np)
        targets_all.append(labels)
        if collect_details:
            _append_eval_details(
                model=model, out=out, logits_np=logits_np, labels_np=labels,
                clip_ids=[str(x) for x in batch["clip_id"]], subjects=[str(x) for x in batch["subject"]],
                device=device, concept_names=concept_names, rows_pred=rows_pred, explanations=explanations,
            )
    metrics = compute_all_metrics(np.concatenate(logits_all, axis=0), np.concatenate(targets_all, axis=0))
    mean = {k: (float(np.mean(v)) if v else 0.0) for k, v in acc_l.items()}
    fidelity = {
        "cos3_txt": round(1.0 - mean["l_txt"], 4),
        "cos3_geo": round(1.0 - mean["l_geo_cos"], 4) if args.lambda_geo_cos > 0 else 0.0,
        "geo_bce": round(mean["l_geo"], 4),
        "pose_l1": round(mean["l_pose"], 4),
    }
    df_pred = pd.DataFrame(rows_pred) if collect_details else None
    return metrics, fidelity, df_pred, (explanations if collect_details else None)


def _fmt_fid(f: dict[str, float]) -> str:
    return f"cos3_txt={f['cos3_txt']:.4f}, cos3_geo={f['cos3_geo']:.4f}, geo_bce={f['geo_bce']:.4f}, pose={f['pose_l1']:.4f}"


def _run_one(
    args: argparse.Namespace,
    split_tag: str,
    seed: int,
    run_dir: Path,
    device: torch.device,
    t_start: float,
) -> dict[str, Any] | None:
    cache_path = _resolve_cache_path(args.concepts_cache, split_tag)
    bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
    splits = np.array(bundle["splits"])
    clip_ids = np.array(bundle["clip_ids"])
    labels = np.array(bundle["labels"], dtype=np.int64)
    subjects = np.array(bundle["subjects"])
    s_text = bundle["S_text"].float()
    c_geo = bundle["C_geo"].float()
    has_pose_aux = ("Pose_eye" in bundle) and ("Pose_valid" in bundle)
    if has_pose_aux:
        pose_eye = bundle["Pose_eye"].float()
        pose_valid = bundle["Pose_valid"].float()
    else:
        pose_eye = torch.zeros((len(clip_ids), s_text.shape[1], 5), dtype=torch.float32)
        pose_valid = torch.zeros((len(clip_ids), s_text.shape[1]), dtype=torch.float32)
    use_motif_pose = bool(args.motif_pose and has_pose_aux)

    run_prefix = "ec_jcbm" if args.stage3_epochs > 0 else "ec_cbm"
    if use_motif_pose:
        run_prefix += "p"
    run_name = f"{run_prefix}_{args.mode}_{split_tag}_s{seed}"
    done_file = run_dir / "metrics.json"
    if args.resume and done_file.is_file():
        print(f"[Skip] {run_name} đã xong trước đó.")
        return json.loads(done_file.read_text(encoding="utf-8"))
    if args.motif_pose and not has_pose_aux:
        print(f"[WARNING] {run_name}: --motif-pose được bật nhưng cache không có Pose_eye → tự động tắt motif_pose.")

    if args.max_clips > 0 and len(clip_ids) > args.max_clips:
        keep = np.arange(len(clip_ids))[: args.max_clips]
        splits, clip_ids, labels, subjects = splits[keep], clip_ids[keep], labels[keep], subjects[keep]
        s_text, c_geo = s_text[keep], c_geo[keep]
        pose_eye, pose_valid = pose_eye[keep], pose_valid[keep]

    tr_m = splits == "Train"
    va_m = splits == "Validation"
    te_m = splits == "Test"

    faces_dir = args.faces_root / "faces_npz"
    existing_ids = _scan_existing_npz(faces_dir, expected_total=len(clip_ids))
    ds_tr = ConceptVideoDataset(clip_ids[tr_m].tolist(), labels[tr_m].tolist(), subjects[tr_m].tolist(), s_text[tr_m], c_geo[tr_m], pose_eye[tr_m], pose_valid[tr_m], faces_dir, is_train=True, dual_train_views=args.dual_train_views, existing_ids=existing_ids)
    ds_tr_eval = ConceptVideoDataset(clip_ids[tr_m].tolist(), labels[tr_m].tolist(), subjects[tr_m].tolist(), s_text[tr_m], c_geo[tr_m], pose_eye[tr_m], pose_valid[tr_m], faces_dir, is_train=False, existing_ids=existing_ids)
    ds_va = ConceptVideoDataset(clip_ids[va_m].tolist(), labels[va_m].tolist(), subjects[va_m].tolist(), s_text[va_m], c_geo[va_m], pose_eye[va_m], pose_valid[va_m], faces_dir, is_train=False, existing_ids=existing_ids)
    ds_te = ConceptVideoDataset(clip_ids[te_m].tolist(), labels[te_m].tolist(), subjects[te_m].tolist(), s_text[te_m], c_geo[te_m], pose_eye[te_m], pose_valid[te_m], faces_dir, is_train=False, existing_ids=existing_ids)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"), drop_last=False)
    dl_tr_eval = DataLoader(ds_tr_eval, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    set_seed(seed)
    vis_cfg = EngageCLIPVisualConfig(num_windows=int(bundle.get("num_windows", 5)), vit_mode=args.vit_mode)
    cfg = EngageCLIPConceptConfig(
        visual=vis_cfg, num_text=s_text.shape[-1], num_geo=c_geo.shape[-1], mode=args.mode, motif_pose=use_motif_pose
    )
    model = EngageCLIPConceptModel(cfg).to(device)
    if args.init_engageclip_ckpt is not None and args.init_engageclip_ckpt.is_file():
        matched = model.visual_branch.load_from_engageclip_checkpoint(args.init_engageclip_ckpt)
        print(f"[WarmStart] Loaded {len(matched)} visual tensors from {args.init_engageclip_ckpt}")

    concept_names = _active_concept_names(bundle, args.mode, motif_pose=use_motif_pose)
    run_dir.mkdir(parents=True, exist_ok=True)
    s1_best_p = run_dir / "stage1_best.pt"
    s2_best_p = run_dir / "stage2_best.pt"
    s3_best_p = run_dir / "stage3_best.pt"
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    model.set_stage(1)
    stage1_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Reuse a Stage-1 checkpoint trained in an earlier run (e.g. Sequential CBM outputs) to skip Stage 1
    s1_load_p = s1_best_p
    if not s1_best_p.is_file():
        init_p = _resolve_init_stage1(args.init_stage1_from, split_tag, seed)
        if init_p is not None:
            s1_load_p = init_p
            print(f"[InitStage1] {run_name}: nạp Stage 1 có sẵn từ {init_p} → bỏ qua huấn luyện Stage 1")
        elif args.init_stage1_from:
            print(f"[InitStage1][WARNING] Không tìm thấy stage1_best.pt cho {split_tag} trong {args.init_stage1_from} → sẽ train Stage 1 từ đầu")

    # -------------------- STAGE 1: Visual + Disentangled Bottleneck --------------------
    if args.stage1_epochs > 0 and not s1_load_p.is_file() and not (args.resume and s1_best_p.is_file()):
        model.set_stage(1)
        opt1 = torch.optim.AdamW(
            model.get_stage1_param_groups(
                lr_vision=args.lr_vision, lr_temporal=args.lr_temporal, lr_prompts=args.lr_prompts, lr_proj=args.lr_proj
            )
        )
        total_steps = max(args.stage1_epochs * max(len(dl_tr) // max(args.grad_accum, 1), 1), 1)
        warmup_steps = max(int(0.1 * total_steps), 1)
        step = 0
        best_s1 = float("inf")

        ep1_bar = tqdm(range(1, args.stage1_epochs + 1), desc=f"{run_name} | Stage 1 (Epochs)")
        for ep in ep1_bar:
            model.train()
            opt1.zero_grad()
            ep_losses, ep_txts, ep_geos, ep_geo_coss, ep_poses = [], [], [], [], []
            pbar = tqdm(dl_tr, desc=f"{run_name} | S1 Ep {ep:02d}/{args.stage1_epochs}", leave=False)
            for bi, batch in enumerate(pbar):
                frames = batch["frames"].to(device, non_blocking=True)
                s_txt_b = batch["s_text"].to(device, non_blocking=True)
                c_geo_b = batch["c_geo"].to(device, non_blocking=True)
                pose_b = batch["pose_eye"].to(device, non_blocking=True)
                pvalid_b = batch["pose_valid"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    out = model(frames, run_stage2=False)
                    l_txt = (
                        cosine_cubed_loss(out["text_raw"], s_txt_b)
                        if (args.mode in ("rgb", "hybrid", "text_only") and out["text_raw"] is not None)
                        else torch.tensor(0.0, device=device)
                    )
                    use_geo_b = args.mode in ("rgb", "geo_only") and out["geo_logits"] is not None
                    l_geo = soft_bce_loss(out["geo_logits"], c_geo_b) if use_geo_b else torch.tensor(0.0, device=device)
                    l_geo_cos = (
                        cosine_cubed_loss(out["geo_logits"], c_geo_b)
                        if (use_geo_b and args.lambda_geo_cos > 0)
                        else torch.tensor(0.0, device=device)
                    )
                    l_pose = (
                        masked_smooth_l1_loss(out["pose_aux"], pose_b, pvalid_b)
                        if (has_pose_aux and use_geo_b and args.lambda_pose > 0 and out["pose_aux"] is not None)
                        else torch.tensor(0.0, device=device)
                    )
                    l_ort = model.bottleneck.ortho_loss() if args.mode == "rgb" else torch.tensor(0.0, device=device)
                    loss = l_txt + args.lambda_geo * l_geo + args.lambda_geo_cos * l_geo_cos + args.lambda_pose * l_pose + args.lambda_ortho * l_ort
                    loss_scaled = loss / max(args.grad_accum, 1)

                scaler.scale(loss_scaled).backward()
                ep_losses.append(float(loss.item()))
                ep_txts.append(float(l_txt.item()))
                ep_geos.append(float(l_geo.item()))
                ep_geo_coss.append(float(l_geo_cos.item()))
                ep_poses.append(float(l_pose.item()))
                if (bi + 1) % args.grad_accum == 0 or (bi + 1) == len(dl_tr):
                    scaler.step(opt1)
                    scaler.update()
                    opt1.zero_grad()
                    step += 1
                    _set_warmup_cosine_lr(opt1, step, total_steps, warmup_steps)
                pbar.set_postfix(loss=f"{loss.item():.4f}", txt=f"{l_txt.item():.4f}", g_cos=f"{l_geo_cos.item():.4f}")

            tr_loss = float(np.mean(ep_losses))
            tr_l_text = float(np.mean(ep_txts))
            tr_l_geo = float(np.mean(ep_geos))
            tr_l_geo_cos = float(np.mean(ep_geo_coss))
            tr_l_pose = float(np.mean(ep_poses))
            val_s1 = _eval_stage1(
                model,
                dl_va,
                device,
                args.mode,
                args.lambda_geo,
                args.lambda_geo_cos,
                args.lambda_pose,
                args.lambda_ortho,
                has_pose_aux,
                args.amp,
                desc=f"{run_name} | S1 Val",
            )
            if val_s1["total"] <= best_s1:
                best_s1 = val_s1["total"]
                torch.save({"epoch": ep, "model": _trainable_state_dict(model), "val_loss": val_s1["total"], "val_stats": val_s1}, s1_best_p)
            ep1_bar.set_postfix(
                tr=f"{tr_loss:.4f}",
                val=f"{val_s1['total']:.4f}",
                cos_t=f"{val_s1['cos3']:.3f}",
                cos_g=f"{val_s1['cos3_geo']:.3f}",
                best=f"{best_s1:.4f}",
            )
            pose_str = f", pose={tr_l_pose:.4f}" if has_pose_aux else ""
            val_pose_str = f", pose={val_s1['l_pose']:.4f}" if has_pose_aux else ""
            print(
                f"[{run_name}] Stage 1 Ep {ep:02d}/{args.stage1_epochs} | "
                f"tr={tr_loss:.4f} (txt={tr_l_text:.4f}, geo_bce={tr_l_geo:.4f}, geo_cos={tr_l_geo_cos:.4f}{pose_str}) | "
                f"val={val_s1['total']:.4f} (cos3_txt={val_s1['cos3']:.4f}, cos3_geo={val_s1['cos3_geo']:.4f}, geo_bce={val_s1['l_geo']:.4f}{val_pose_str}, ortho={val_s1['l_ortho']:.4f})"
            )

            if args.time_budget_hours > 0 and (time.time() - t_start) / 3600.0 >= args.time_budget_hours:
                print(f"[Pause] Đạt giới hạn --time-budget-hours={args.time_budget_hours}h tại Stage 1.")
                return None

    s1_val_stats: dict[str, Any] = {}
    if s1_load_p.is_file():
        s1_ckpt = torch.load(s1_load_p, map_location="cpu", weights_only=False)
        model.load_state_dict(s1_ckpt["model"], strict=False)
        s1_val_stats = dict(s1_ckpt.get("val_stats", {}) or {})
        del s1_ckpt
    elif s1_best_p.is_file():
        s1_ckpt = torch.load(s1_best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(s1_ckpt["model"], strict=False)
        s1_val_stats = dict(s1_ckpt.get("val_stats", {}) or {})
        del s1_ckpt

    _fit_stage1_scale_stats(model, dl_tr_eval, device, use_amp=args.amp)
    txt_std_mean = float(model.bottleneck.text_std.mean().item()) if model.bottleneck.num_text > 0 else 0.0
    geo_std_mean = float(model.bottleneck.geo_std.mean().item()) if model.bottleneck.num_geo > 0 else 0.0
    pose_std_mean = float(model.bottleneck.pose_std.mean().item()) if use_motif_pose else 0.0
    pose_std_str = f" | pose_std_mean={pose_std_mean:.5f}" if use_motif_pose else ""
    print(f"[{run_name}] Stage 1 Concept Std | text_std_mean={txt_std_mean:.5f} | geo_std_mean={geo_std_mean:.5f}{pose_std_str}")
    if (args.mode in ("rgb", "hybrid", "text_only") and txt_std_mean < 1e-3) or (args.mode in ("rgb", "geo_only") and geo_std_mean < 1e-3):
        print(f"[WARNING] [{run_name}] Concept bottleneck variance near zero (text={txt_std_mean:.5f}, geo={geo_std_mean:.5f}); check visual backbone / learning rate!")

    # Optional logit adjustment prior from Train labels
    cls_counts = np.bincount(labels[tr_m], minlength=4).astype(np.float64)
    priors = np.maximum(cls_counts / max(cls_counts.sum(), 1.0), 1e-6)
    prior_bias = torch.tensor(args.logit_adjust * np.log(priors), dtype=torch.float32, device=device)

    # -------------------- STAGE 2: Freeze Tier 1, Train MoTIF Tier 2 --------------------
    model.set_stage(2)
    opt2 = torch.optim.AdamW(model.get_stage2_param_groups(lr_motif=args.lr_motif))
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(args.stage2_epochs, 1))
    best_score = -1.0
    best_ep = 0

    if args.cache_stage2:
        tr_cache = _extract_stage2_concept_cache(model, dl_tr, device, args.amp, desc=f"{run_name} | Cache S2 Train")
        va_cache = _extract_stage2_concept_cache(model, dl_va, device, args.amp, desc=f"{run_name} | Cache S2 Val")
        te_cache = _extract_stage2_concept_cache(model, dl_te, device, args.amp, desc=f"{run_name} | Cache S2 Test")
        dl_s2_tr = DataLoader(TensorDataset(tr_cache["c_seq"], tr_cache["labels"]), batch_size=args.stage2_batch_size, shuffle=True)

        ep2_bar = tqdm(range(1, args.stage2_epochs + 1), desc=f"{run_name} | Stage 2 Cached (Epochs)")
        for ep in ep2_bar:
            model.eval()
            model.motif_head.train()
            ep_losses = []
            for c_b, yb in dl_s2_tr:
                c_b = c_b.to(device)
                yb = yb.to(device)
                opt2.zero_grad()
                m_out = model.motif_head(c_b)
                logits = m_out["logits"] + prior_bias
                loss = (
                    F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                    + args.lambda_emd * ordinal_emd_loss(logits, yb)
                    + args.lambda_l1 * model.motif_head.l1_weight_penalty()
                    + args.lambda_sparse * model.motif_head.sparse_act_penalty(m_out["z"])
                )
                loss.backward()
                opt2.step()
                ep_losses.append(float(loss.item()))
            sched2.step()

            tr_loss = float(np.mean(ep_losses))
            val_m, _, _ = _evaluate_stage2_cached(model, va_cache, device)
            sel_score = val_m["acc_pct"] + 15.0 * val_m["macro_f1"] + 10.0 * val_m["qwk"]
            if sel_score >= best_score:
                best_score = sel_score
                best_ep = ep
                torch.save({"epoch": ep, "model": model.state_dict(), "val_metrics": val_m}, s2_best_p)
            ep2_bar.set_postfix(loss=f"{tr_loss:.4f}", val_acc=f"{val_m['acc_pct']:.2f}%", f1=f"{val_m['macro_f1']:.4f}", best=f"ep{best_ep}")
            print(
                f"[{run_name}] Stage 2 Ep {ep:02d}/{args.stage2_epochs} | loss={tr_loss:.4f} | "
                f"val_acc={val_m['acc_pct']:.2f}% | val_f1={val_m['macro_f1']:.4f} | "
                f"val_uar={val_m['uar']:.4f} | best@{best_ep}"
            )

        val_final_m, _, _ = _evaluate_stage2_cached(model, va_cache, device)
        test_final_m, _, _ = _evaluate_stage2_cached(model, te_cache, device)

        if s2_best_p.is_file():
            best_ckpt = torch.load(s2_best_p, map_location="cpu", weights_only=False)
            model.load_state_dict(best_ckpt["model"], strict=True)

        val_m, df_val, _ = _evaluate_stage2_cached(model, va_cache, device, concept_names=concept_names, collect_details=True)
        test_m, df_test, te_exp = _evaluate_stage2_cached(model, te_cache, device, concept_names=concept_names, collect_details=True)
    else:
        ep2_bar = tqdm(range(1, args.stage2_epochs + 1), desc=f"{run_name} | Stage 2 (Epochs)")
        for ep in ep2_bar:
            model.eval()          # keep dropout/BN (if any) deterministic for frozen visual branch
            model.motif_head.train()
            ep_losses = []
            pbar = tqdm(dl_tr, desc=f"{run_name} | S2 Ep {ep:02d}/{args.stage2_epochs}", leave=False)
            for batch in pbar:
                frames = batch["frames"].to(device, non_blocking=True)
                c_geo_b = batch["c_geo"].to(device, non_blocking=True)
                yb = batch["label"].to(device, non_blocking=True)
                opt2.zero_grad()
                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    with torch.no_grad():
                        x_vis = model.visual_branch.encode_video_windows(frames, num_windows=model.cfg.visual.num_windows)
                        bn_out = model.bottleneck(x_vis)
                        c_seq = model._assemble_concept_sequence(bn_out, geo_direct=c_geo_b)
                    m_out = model.motif_head(c_seq.detach())
                    logits = m_out["logits"] + prior_bias
                    loss = (
                        F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                        + args.lambda_emd * ordinal_emd_loss(logits, yb)
                        + args.lambda_l1 * model.motif_head.l1_weight_penalty()
                        + args.lambda_sparse * model.motif_head.sparse_act_penalty(m_out["z"])
                    )
                scaler.scale(loss).backward()
                scaler.step(opt2)
                scaler.update()
                ep_losses.append(float(loss.item()))
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            sched2.step()

            tr_loss = float(np.mean(ep_losses))
            val_m, _, _ = evaluate_stage2(model, dl_va, device, use_amp=args.amp, desc=f"{run_name} | S2 Val")
            sel_score = val_m["acc_pct"] + 15.0 * val_m["macro_f1"] + 10.0 * val_m["qwk"]
            if sel_score >= best_score:
                best_score = sel_score
                best_ep = ep
                torch.save({"epoch": ep, "model": model.state_dict(), "val_metrics": val_m}, s2_best_p)
            ep2_bar.set_postfix(loss=f"{tr_loss:.4f}", val_acc=f"{val_m['acc_pct']:.2f}%", f1=f"{val_m['macro_f1']:.4f}", best=f"ep{best_ep}")
            print(
                f"[{run_name}] Stage 2 Ep {ep:02d}/{args.stage2_epochs} | loss={tr_loss:.4f} | "
                f"val_acc={val_m['acc_pct']:.2f}% | val_f1={val_m['macro_f1']:.4f} | "
                f"val_uar={val_m['uar']:.4f} | best@{best_ep}"
            )

        # Final epoch eval ("at convergence") + Best checkpoint eval
        val_final_m, _, _ = evaluate_stage2(model, dl_va, device, use_amp=args.amp, desc=f"{run_name} | Final Val")
        test_final_m, _, _ = evaluate_stage2(model, dl_te, device, use_amp=args.amp, desc=f"{run_name} | Final Test")

        if s2_best_p.is_file():
            best_ckpt = torch.load(s2_best_p, map_location="cpu", weights_only=False)
            model.load_state_dict(best_ckpt["model"], strict=True)

        val_m, df_val, _ = evaluate_stage2(model, dl_va, device, use_amp=args.amp, desc=f"{run_name} | Best Val", concept_names=concept_names, collect_details=True)
        test_m, df_test, te_exp = evaluate_stage2(model, dl_te, device, use_amp=args.amp, desc=f"{run_name} | Best Test", concept_names=concept_names, collect_details=True)

    stage2_val_m = val_m
    stage2_test_m = test_m
    stage2_best_ep = best_ep
    fid_before_s3: dict[str, float] | None = None
    fid_after_s3: dict[str, float] | None = None
    fid_test_s3: dict[str, float] | None = None

    # -------------------- STAGE 3 (Optional): Joint CBM End-to-End Fine-Tuning --------------------
    if args.stage3_epochs > 0:
        g_txt_s2, g_geo_s2 = model.motif_head.branch_gates()
        g_pose_s2 = model.motif_head.pose_gate()
        gp_s2_str = f", pose:{g_pose_s2:.2f}" if g_pose_s2 is not None else ""
        print(
            f"[{run_name}] Stage 2 Baseline | best@ep{stage2_best_ep} | gates=(txt:{g_txt_s2:.2f}, geo:{g_geo_s2:.2f}{gp_s2_str}) | "
            f"Val Acc={stage2_val_m['acc_pct']:.2f}% | Test Acc={stage2_test_m['acc_pct']:.2f}% | "
            f"F1={stage2_test_m['macro_f1']:.4f} | QWK={stage2_test_m['qwk']:.4f} | 0<->3={stage2_test_m['extreme_jumps_0_3']}"
        )

        # Measure exact Concept Fidelity BEFORE Stage 3 on Val for before-vs-after thesis audit
        _, fid_before_s3, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, desc=f"{run_name} | S3 Pre-Fidelity")
        print(f"[{run_name}] Stage 3 Pre-Fidelity (Val) | {_fmt_fid(fid_before_s3)}")

        model.set_stage(3)
        best_s3_score = stage2_val_m["acc_pct"] + 15.0 * stage2_val_m["macro_f1"] + 10.0 * stage2_val_m["qwk"]
        best_s3_ep = 0
        # Seed Stage-3 best checkpoint with Stage-2 best so Stage 3 never regresses on Val
        torch.save(
            {"epoch": 0, "model": _trainable_state_dict(model), "val_metrics": stage2_val_m, "val_fidelity": fid_before_s3},
            s3_best_p,
        )

        opt3 = torch.optim.AdamW(
            model.get_stage3_param_groups(
                lr_vision=args.lr_s3_vision,
                lr_temporal=args.lr_s3_temporal,
                lr_prompts=args.lr_s3_prompts,
                lr_proj=args.lr_s3_proj,
                lr_motif=args.lr_s3_motif,
            )
        )
        total_s3_steps = max(args.stage3_epochs * max(len(dl_tr) // max(args.grad_accum, 1), 1), 1)
        warmup_s3_steps = max(int(0.1 * total_s3_steps), 1)
        s3_step = 0
        trainable_s3_params = [p for p in model.parameters() if p.requires_grad]

        ep3_bar = tqdm(range(1, args.stage3_epochs + 1), desc=f"{run_name} | Stage 3 Joint (Epochs)")
        for ep in ep3_bar:
            model.train()
            opt3.zero_grad()
            ep_tot, ep_task, ep_con = [], [], []
            pbar = tqdm(dl_tr, desc=f"{run_name} | S3 Ep {ep:02d}/{args.stage3_epochs}", leave=False)
            for bi, batch in enumerate(pbar):
                frames = batch["frames"].to(device, non_blocking=True)
                s_txt_b = batch["s_text"].to(device, non_blocking=True)
                c_geo_b = batch["c_geo"].to(device, non_blocking=True)
                pose_b = batch["pose_eye"].to(device, non_blocking=True)
                pvalid_b = batch["pose_valid"].to(device, non_blocking=True)
                yb = batch["label"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    out = model(frames, geo_direct=c_geo_b, run_stage2=True)
                    logits = out["logits"] + prior_bias
                    l_task = (
                        F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                        + args.lambda_emd * ordinal_emd_loss(logits, yb)
                        + args.lambda_l1 * model.motif_head.l1_weight_penalty()
                        + args.lambda_sparse * model.motif_head.sparse_act_penalty(out["z"])
                    )
                    ls = _joint_concept_losses(model, out, s_txt_b, c_geo_b, pose_b, pvalid_b, args, has_pose_aux)
                    loss = l_task + args.alpha_concept * ls["l_concept"] + args.lambda_ortho * ls["l_ort"]
                    loss_scaled = loss / max(args.grad_accum, 1)

                scaler.scale(loss_scaled).backward()
                ep_tot.append(float(loss.item()))
                ep_task.append(float(l_task.item()))
                ep_con.append(float(ls["l_concept"].item()))
                if (bi + 1) % args.grad_accum == 0 or (bi + 1) == len(dl_tr):
                    if args.max_grad_norm > 0:
                        scaler.unscale_(opt3)
                        torch.nn.utils.clip_grad_norm_(trainable_s3_params, max_norm=args.max_grad_norm)
                    scaler.step(opt3)
                    scaler.update()
                    opt3.zero_grad()
                    s3_step += 1
                    _set_warmup_cosine_lr(opt3, s3_step, total_s3_steps, warmup_s3_steps)
                pbar.set_postfix(loss=f"{loss.item():.4f}", task=f"{l_task.item():.4f}", con=f"{ls['l_concept'].item():.4f}")

            val_s3, fid_s3, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, desc=f"{run_name} | S3 Val")
            sel_score = val_s3["acc_pct"] + 15.0 * val_s3["macro_f1"] + 10.0 * val_s3["qwk"]
            if sel_score >= best_s3_score:
                best_s3_score = sel_score
                best_s3_ep = ep
                torch.save(
                    {"epoch": ep, "model": _trainable_state_dict(model), "val_metrics": val_s3, "val_fidelity": fid_s3},
                    s3_best_p,
                )
            tr_tot = float(np.mean(ep_tot))
            tr_task = float(np.mean(ep_task))
            tr_con = float(np.mean(ep_con))
            ep3_bar.set_postfix(
                val_acc=f"{val_s3['acc_pct']:.2f}%",
                f1=f"{val_s3['macro_f1']:.4f}",
                qwk=f"{val_s3['qwk']:.3f}",
                best=f"ep{best_s3_ep}",
            )
            print(
                f"[{run_name}] Stage 3 Ep {ep:02d}/{args.stage3_epochs} | "
                f"tr={tr_tot:.4f} (task={tr_task:.4f}, con={tr_con:.4f}) | "
                f"val_acc={val_s3['acc_pct']:.2f}% | val_f1={val_s3['macro_f1']:.4f} | val_qwk={val_s3['qwk']:.4f} | "
                f"fid=({_fmt_fid(fid_s3)}) | best@{best_s3_ep}"
            )

            if args.time_budget_hours > 0 and (time.time() - t_start) / 3600.0 >= args.time_budget_hours:
                print(f"[Pause] Đạt giới hạn --time-budget-hours={args.time_budget_hours}h tại Stage 3 Ep {ep}.")
                break

        val_final_m, _, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, desc=f"{run_name} | S3 Final Val")
        test_final_m, _, _, _ = _eval_joint(model, dl_te, device, args, has_pose_aux, desc=f"{run_name} | S3 Final Test")

        if s3_best_p.is_file():
            s3_ckpt = torch.load(s3_best_p, map_location="cpu", weights_only=False)
            model.load_state_dict(s3_ckpt["model"], strict=False)
            best_ep = int(s3_ckpt.get("epoch", best_s3_ep))
        else:
            best_ep = best_s3_ep

        val_m, fid_after_s3, df_val, _ = _eval_joint(
            model, dl_va, device, args, has_pose_aux, desc=f"{run_name} | S3 Best Val", concept_names=concept_names, collect_details=True
        )
        test_m, fid_test_s3, df_test, te_exp = _eval_joint(
            model, dl_te, device, args, has_pose_aux, desc=f"{run_name} | S3 Best Test", concept_names=concept_names, collect_details=True
        )
        print(
            f"[{run_name}] Stage 3 Concept Fidelity (Val) | "
            f"BEFORE: ({_fmt_fid(fid_before_s3)}) -> AFTER: ({_fmt_fid(fid_after_s3)})"
        )

    if df_val is not None:
        df_val.to_csv(run_dir / "val_predictions.csv", index=False)
    if df_test is not None:
        df_test.to_csv(run_dir / "test_predictions.csv", index=False)
    if te_exp is not None:
        (run_dir / "test_explanations_2d.json").write_text(json.dumps(te_exp, indent=2, ensure_ascii=False), encoding="utf-8")

    trainable_params = int(stage1_trainable_params + sum(p.numel() for p in model.motif_head.parameters()))
    g_txt, g_geo = model.motif_head.branch_gates()
    g_pose = model.motif_head.pose_gate()
    gates_dict: dict[str, float] = {"g_text": round(g_txt, 4), "g_geo": round(g_geo, 4)}
    if g_pose is not None:
        gates_dict["g_pose"] = round(g_pose, 4)
    summary = {
        "run_name": run_name,
        "version_tag": args.version_tag,
        "protocol": split_tag,
        "mode": args.mode,
        "vit_mode": args.vit_mode,
        "motif_pose": use_motif_pose,
        "stage3_epochs": int(args.stage3_epochs),
        "alpha_concept": float(args.alpha_concept),
        "seed": seed,
        "best_epoch": best_ep,
        "stage2_best_epoch": stage2_best_ep,
        "trainable_params": trainable_params,
        "branch_gates": gates_dict,
        "stage2_val": stage2_val_m,
        "stage2_test": stage2_test_m,
        "fidelity_before_s3": fid_before_s3,
        "fidelity_after_s3": fid_after_s3,
        "fidelity_test_s3": fid_test_s3,
        "val": val_m,
        "test": test_m,
        "val_final": val_final_m,
        "test_final": test_final_m,
    }
    done_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    gp_str = f", pose:{g_pose:.2f}" if g_pose is not None else ""
    delta_s3 = f" (ΔS3={test_m['acc_pct'] - stage2_test_m['acc_pct']:+.2f}%)" if args.stage3_epochs > 0 else ""
    print(
        f"[{run_name}] DONE | best@ep{best_ep} | gates=(txt:{g_txt:.2f}, geo:{g_geo:.2f}{gp_str}) | "
        f"Test Acc={test_m['acc_pct']:.2f}%{delta_s3} | F1={test_m['macro_f1']:.4f} | QWK={test_m['qwk']:.4f} | 0<->3={test_m['extreme_jumps_0_3']}"
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train EngageCLIP + Disentangled Concept Bottleneck + MoTIF")
    ap.add_argument("--faces-root", type=Path, required=True)
    ap.add_argument("--concepts-cache", type=Path, required=True, help="Path to offline_concepts.pt or directory containing <split>/offline_concepts.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--protocol", choices=["official", "cv5"], default="official")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--mode", choices=["rgb", "hybrid", "text_only", "geo_only"], default="rgb")
    ap.add_argument("--vit-mode", choices=["frozen", "last2", "last4", "full"], default="frozen")
    ap.add_argument("--stage1-epochs", type=int, default=12)
    ap.add_argument("--stage2-epochs", type=int, default=30)
    ap.add_argument("--stage3-epochs", type=int, default=0, help="If >0, run Stage 3 Joint CBM end-to-end fine-tuning (Visual + Bottleneck + MoTIF)")
    ap.add_argument("--motif-pose", action="store_true", default=False, help="Include 5 continuous RGB-predicted [Pose] concepts (yaw, pitch, roll, EAR, MAR) directly in MoTIF")
    ap.add_argument("--alpha-concept", type=float, default=0.5, help="Concept-anchoring loss weight in Stage 3 Joint CBM (prevents concept drift)")
    ap.add_argument("--lr-s3-vision", type=float, default=5e-6)
    ap.add_argument("--lr-s3-temporal", type=float, default=1e-4)
    ap.add_argument("--lr-s3-prompts", type=float, default=2e-4)
    ap.add_argument("--lr-s3-proj", type=float, default=1e-3)
    ap.add_argument("--lr-s3-motif", type=float, default=2e-3)
    ap.add_argument("--max-grad-norm", type=float, default=5.0)
    ap.add_argument("--init-stage1-from", type=Path, nargs="+", default=None, help="Directory(ies) of prior runs to reuse stage1_best.pt and skip Stage 1")
    ap.add_argument("--version-tag", type=str, default="", help="Optional version label saved in metrics.json / summary CSV for thesis tracking")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--cache-stage2", action="store_true", default=True)
    ap.add_argument("--no-cache-stage2", action="store_false", dest="cache_stage2")
    ap.add_argument("--stage2-batch-size", type=int, default=64)
    ap.add_argument("--lr-vision", type=float, default=1e-5)
    ap.add_argument("--lr-temporal", type=float, default=2e-4)
    ap.add_argument("--lr-prompts", type=float, default=5e-4)
    ap.add_argument("--lr-proj", type=float, default=5e-3)
    ap.add_argument("--lr-motif", type=float, default=5e-3)
    ap.add_argument("--lambda-geo", type=float, default=5.0, help="Weight for Stage-1 soft_bce_loss so sparse 50-dim FINCH soft-BCE (~0.12) balances cosine_cubed_loss (~1.0)")
    ap.add_argument("--lambda-geo-cos", type=float, default=0.5, help="Auxiliary masked cosine-cubed weight on geo_logits to align clip-to-clip geometric variance under sparse targets")
    ap.add_argument("--lambda-pose", type=float, default=0.3, help="Train-only Stage-1 Smooth-L1 weight for continuous Head-Pose/EAR/MAR regression when Pose_eye is cached")
    ap.add_argument("--lambda-ortho", type=float, default=0.1)
    ap.add_argument("--lambda-emd", type=float, default=1.0, help="Stage-2 Ordinal EMD loss weight over ordered classes 0 < 1 < 2 < 3")
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--lambda-l1", type=float, default=2e-4)
    ap.add_argument("--lambda-sparse", type=float, default=1e-4)
    ap.add_argument("--logit-adjust", type=float, default=0.0)
    ap.add_argument("--dual-train-views", action="store_true", default=True)
    ap.add_argument("--no-dual-train-views", action="store_false", dest="dual_train_views")
    ap.add_argument("--amp", action="store_true", default=False)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--time-budget-hours", type=float, default=0.0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--max-clips", type=int, default=0)
    ap.add_argument("--init-engageclip-ckpt", type=Path, default=None)
    args = ap.parse_args(argv)

    device = _select_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    jobs: list[tuple[str, int]] = []
    if args.protocol == "official":
        for s in args.seeds:
            jobs.append(("official", s))
    else:
        for f in args.folds:
            jobs.append((f"cv5_fold{f}", args.seeds[0] + f))

    results: list[dict[str, Any]] = []
    for split_tag, seed in tqdm(jobs, desc=f"EngageCLIP-Concept ({args.protocol}, {args.mode})"):
        rdir = args.out_dir / split_tag / f"seed_{seed}"
        res = _run_one(args, split_tag, seed, rdir, device, t_start)
        if res is None:
            break
        results.append(res)

    if results:
        rows = []
        for r in results:
            split_keys = ["val", "test", "val_final", "test_final"]
            if int(r.get("stage3_epochs", 0)) > 0 and "stage2_test" in r:
                split_keys = ["stage2_val", "stage2_test"] + split_keys
            for sp in split_keys:
                m = r[sp]
                rows.append(
                    {
                        "version_tag": r.get("version_tag", ""),
                        "run_name": r["run_name"],
                        "protocol": r["protocol"],
                        "mode": r["mode"],
                        "vit_mode": r.get("vit_mode", ""),
                        "motif_pose": r.get("motif_pose", False),
                        "stage3_epochs": r.get("stage3_epochs", 0),
                        "seed": r["seed"],
                        "split": sp,
                        "best_epoch": r["stage2_best_epoch"] if sp.startswith("stage2_") else r["best_epoch"],
                        "trainable_params": r["trainable_params"],
                        "acc_pct": m["acc_pct"],
                        "macro_f1": m["macro_f1"],
                        "uar": m["uar"],
                        "qwk": m["qwk"],
                        "mae_expected": m["mae_expected"],
                        "ece": m["ece"],
                        "extreme_jumps_0_3": m["extreme_jumps_0_3"],
                    }
                )
        df_runs = pd.DataFrame(rows)
        df_runs.to_csv(args.out_dir / "summary_per_run.csv", index=False)

        cols = ["acc_pct", "macro_f1", "uar", "qwk", "mae_expected", "ece", "extreme_jumps_0_3"]
        stat_rows = []
        for sp, grp in df_runs.groupby("split", sort=False):
            row = {
                "version_tag": args.version_tag,
                "protocol": args.protocol,
                "mode": args.mode,
                "split": sp,
                "n": len(grp),
            }
            for c in cols:
                row[f"{c}_mean"] = round(float(grp[c].mean()), 4)
                row[f"{c}_std"] = round(float(grp[c].std(ddof=1)) if len(grp) > 1 else 0.0, 4)
            stat_rows.append(row)
        pd.DataFrame(stat_rows).to_csv(args.out_dir / "summary_mean_std.csv", index=False)


if __name__ == "__main__":
    main()
