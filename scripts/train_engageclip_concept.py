"""Three-Stage Training & Evaluation for EngageCLIP-Concept (v1–v5).

Stage 1: Train EngageCLIP Visual Branch (`CLIP ViT-B/32 + CTA/IIA + VPLM + MIT`, plus
         optional V5 Shared-ViT Upper-Body Stream) and disentangled projections
         (`W_face_text`, `W_body_text`, `W_geo`, `W_pose`, `W_miss`) against Train-only
         offline targets (`Cosine Cubed + Soft-BCE + Smooth-L1 + λ_ortho * L_ortho`).
Stage 2: Freeze Visual Branch & Tier-1 Bottleneck, train Tier-2 MoTIF (`Diagonal
         Temporal Attention + Affine/Softplus + Sparse Linear + Optional Exact Pairwise
         Factorization Machine + LSE Pooling`).
Stage 3: Optional Joint CBM end-to-end fine-tuning (`L_task + α * L_concept + L_ortho`)
         with optional Stage-3 Weight EMA (single-pass clean eval, NO TTA).

Outputs 6 standard metrics + `extreme_jumps_0_3`, per-clip `val_predictions.csv` and
`test_predictions.csv`, Concept Fidelity Before/After audit, and exact 2D ante-hoc
explanations (`test_explanations_2d.json`, including `top3_concept_pairs` when enabled).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision.transforms.v2 as T
import torchvision.transforms.v2.functional as TF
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


class ModelEMA:
    """Exponential Moving Average over trainable parameters only (zero inference/TTA cost)."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            k: p.detach().float().clone() for k, p in model.named_parameters() if p.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for k, p in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    @contextmanager
    def applied(self, model: nn.Module) -> Iterator[None]:
        backup: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for k, p in model.named_parameters():
                    if k in self.shadow:
                        backup[k] = p.detach().clone()
                        p.data.copy_(self.shadow[k].to(device=p.device, dtype=p.dtype))
            yield
        finally:
            with torch.no_grad():
                for k, p in model.named_parameters():
                    if k in backup:
                        p.data.copy_(backup[k])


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
        for entry in tqdm(it, total=expected_total, desc=f"Quét {faces_dir.name}", leave=False):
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


def _load_npz_view(npz_path: Path, view_key: str) -> np.ndarray:
    with np.load(npz_path, allow_pickle=True) as data:
        jpg_key = f"{view_key}_jpg"
        if jpg_key in data or "view_0_jpg" in data:
            blobs = data[jpg_key] if jpg_key in data else data["view_0_jpg"]
            frames = [
                cv2.cvtColor(cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                for b in blobs
            ]
            return np.stack(frames, axis=0)
        return np.asarray(data[view_key] if view_key in data else data["view_0"])


class ConceptVideoDataset(Dataset):
    """Loads `.npz` face (+ optional upper-body) clips paired with cached offline concept targets."""

    def __init__(
        self,
        clip_ids: list[str],
        labels: list[int],
        subjects: list[str],
        s_text: torch.Tensor,
        c_geo: torch.Tensor,
        pose_eye: torch.Tensor,
        pose_valid: torch.Tensor,
        r_miss: torch.Tensor,
        faces_dir: Path,
        is_train: bool,
        dual_train_views: bool = True,
        image_size: int = 224,
        existing_ids: set[str] | None = None,
        ctx_faces_dir: Path | None = None,
        ctx_existing_ids: set[str] | None = None,
        hflip_prob: float = 0.0,
    ) -> None:
        self.faces_dir = faces_dir
        self.ctx_faces_dir = ctx_faces_dir
        self.ctx_existing_ids = ctx_existing_ids
        self.is_train = is_train
        self.hflip_prob = float(hflip_prob) if is_train else 0.0
        self.s_text = s_text
        self.c_geo = c_geo
        self.pose_eye = pose_eye
        self.pose_valid = pose_valid
        self.r_miss = r_miss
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
            # Horizontal flip is intentionally controlled separately (default 0.0) so signed
            # directional targets (yaw, roll, head turned left/right, asymmetric FINCH clusters)
            # are never corrupted during Stage 1/3 supervision.
            self.transform = T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.85, 1.0), antialias=True),
                    T.RandomRotation(degrees=8),
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )
            self.body_transform = T.Compose(
                [
                    T.RandomResizedCrop(image_size, scale=(0.88, 1.0), ratio=(0.92, 1.08), antialias=True),
                    T.RandomRotation(degrees=6),
                    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )
        else:
            eval_tf = T.Compose(
                [
                    T.Resize((image_size, image_size), antialias=True),
                    T.ToDtype(torch.float32, scale=True),
                    T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
                ]
            )
            self.transform = eval_tf
            self.body_transform = eval_tf

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        orig_i, cid, lbl, subj, view_key = self.samples[idx]
        arr = _load_npz_view(self.faces_dir / f"{cid}.npz", view_key)
        vid = torch.from_numpy(np.ascontiguousarray(arr)).permute(0, 3, 1, 2)

        do_flip = self.hflip_prob > 0.0 and (random.random() < self.hflip_prob)
        if do_flip:
            vid = TF.horizontal_flip(vid)
        vid = self.transform(vid)

        item: dict[str, Any] = {
            "frames": vid,
            "label": lbl,
            "s_text": self.s_text[orig_i],
            "c_geo": self.c_geo[orig_i],
            "pose_eye": self.pose_eye[orig_i],
            "pose_valid": self.pose_valid[orig_i],
            "r_miss": self.r_miss[orig_i],
            "clip_id": cid,
            "subject": subj,
        }

        if self.ctx_faces_dir is not None:
            has_ctx = (
                (cid in self.ctx_existing_ids)
                if self.ctx_existing_ids is not None
                else (self.ctx_faces_dir / f"{cid}.npz").is_file()
            )
            ctx_p = (self.ctx_faces_dir / f"{cid}.npz") if has_ctx else (self.faces_dir / f"{cid}.npz")
            arr_b = _load_npz_view(ctx_p, view_key)
            vid_b = torch.from_numpy(np.ascontiguousarray(arr_b)).permute(0, 3, 1, 2)
            if do_flip:
                vid_b = TF.horizontal_flip(vid_b)
            item["frames_body"] = self.body_transform(vid_b)

        return item


def _get_frames_body(batch: dict[str, Any], device: torch.device) -> torch.Tensor | None:
    if "frames_body" not in batch:
        return None
    return batch["frames_body"].to(device, non_blocking=True)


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


def _joint_concept_losses(
    model: EngageCLIPConceptModel,
    out: dict[str, Any],
    s_text: torch.Tensor,
    c_geo: torch.Tensor,
    pose_eye: torch.Tensor,
    pose_valid: torch.Tensor,
    r_miss: torch.Tensor,
    args: argparse.Namespace,
    has_pose_aux: bool,
    has_r_miss: bool,
) -> dict[str, torch.Tensor]:
    """Concept-anchoring losses shared by Stage 1 and Stage 3 (Joint CBM)."""
    dev = s_text.device
    zero = torch.tensor(0.0, device=dev)
    use_txt = args.mode in ("rgb", "hybrid", "text_only") and out["text_raw"] is not None
    use_geo = args.mode in ("rgb", "geo_only") and out["geo_logits"] is not None

    l_txt = cosine_cubed_loss(out["text_raw"], s_text) if use_txt else zero
    if use_txt and model.bottleneck.dual_text:
        f_idx = model.bottleneck.text_face_idx
        b_idx = model.bottleneck.text_body_idx
        l_face_txt = cosine_cubed_loss(out["text_raw"].index_select(-1, f_idx), s_text.index_select(-1, f_idx)) if len(f_idx) > 0 else zero
        l_body_txt = cosine_cubed_loss(out["text_raw"].index_select(-1, b_idx), s_text.index_select(-1, b_idx)) if len(b_idx) > 0 else zero
    else:
        l_face_txt = l_txt
        l_body_txt = zero

    l_geo = soft_bce_loss(out["geo_logits"], c_geo) if use_geo else zero
    l_geo_cos = cosine_cubed_loss(out["geo_logits"], c_geo) if (use_geo and args.lambda_geo_cos > 0) else zero
    l_pose = (
        masked_smooth_l1_loss(out["pose_aux"], pose_eye, pose_valid)
        if (has_pose_aux and use_geo and args.lambda_pose > 0 and out["pose_aux"] is not None)
        else zero
    )
    l_miss = (
        soft_bce_loss(out["miss_logits"], r_miss)
        if (args.use_miss_cue and has_r_miss and args.lambda_miss > 0 and out.get("miss_logits") is not None)
        else zero
    )
    l_ort = model.bottleneck.ortho_loss() if args.mode == "rgb" else zero
    l_concept = (
        l_txt
        + args.lambda_geo * l_geo
        + args.lambda_geo_cos * l_geo_cos
        + args.lambda_pose * l_pose
        + args.lambda_miss * l_miss
    )
    return {
        "l_txt": l_txt,
        "l_face_txt": l_face_txt,
        "l_body_txt": l_body_txt,
        "l_geo": l_geo,
        "l_geo_cos": l_geo_cos,
        "l_pose": l_pose,
        "l_miss": l_miss,
        "l_ort": l_ort,
        "l_concept": l_concept,
    }


@torch.no_grad()
def _eval_stage1(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    has_pose_aux: bool,
    has_r_miss: bool,
    desc: str,
) -> dict[str, float]:
    model.eval()
    keys = ("total", "l_txt", "l_face_txt", "l_body_txt", "l_geo", "l_geo_cos", "l_pose", "l_miss", "l_ort")
    acc: dict[str, list[float]] = {k: [] for k in keys}
    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        frames_body = _get_frames_body(batch, device)
        s_text = batch["s_text"].to(device, non_blocking=True)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        pose_eye = batch["pose_eye"].to(device, non_blocking=True)
        pose_valid = batch["pose_valid"].to(device, non_blocking=True)
        r_miss = batch["r_miss"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            out = model(frames, frames_body=frames_body, run_stage2=False)
            ls = _joint_concept_losses(model, out, s_text, c_geo, pose_eye, pose_valid, r_miss, args, has_pose_aux, has_r_miss)
            total = ls["l_concept"] + args.lambda_ortho * ls["l_ort"]
        acc["total"].append(float(total.item()))
        for k in keys[1:]:
            acc[k].append(float(ls[k].item()))

    m = {k: (float(np.mean(v)) if v else 0.0) for k, v in acc.items()}
    use_txt = args.mode in ("rgb", "hybrid", "text_only")
    use_geo = args.mode in ("rgb", "geo_only")
    return {
        "total": m["total"],
        "l_text": m["l_txt"],
        "l_geo": m["l_geo"],
        "l_geo_cos": m["l_geo_cos"],
        "l_pose": m["l_pose"],
        "l_miss": m["l_miss"],
        "l_ortho": m["l_ort"],
        "cos3": (1.0 - m["l_txt"]) if use_txt else 0.0,
        "cos3_face": (1.0 - m["l_face_txt"]) if use_txt else 0.0,
        "cos3_body": (1.0 - m["l_body_txt"]) if (use_txt and model.bottleneck.dual_text) else 0.0,
        "cos3_geo": (1.0 - m["l_geo_cos"]) if (use_geo and args.lambda_geo_cos > 0) else 0.0,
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
    m_list: list[torch.Tensor] = []
    for batch in tqdm(loader, desc="Đồng bộ thang đo Stage 1 → Stage 2", leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        frames_body = _get_frames_body(batch, device)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, frames_body=frames_body, run_stage2=False)
        if out["text_raw"] is not None:
            t_list.append(out["text_raw"].detach().float().cpu())
        if out.get("pose_aux") is not None:
            p_list.append(out["pose_aux"].detach().float().cpu())
        if out.get("miss_probs") is not None:
            m_list.append(out["miss_probs"].detach().float().cpu())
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
    if m_list:
        mall = torch.cat(m_list, dim=0)
        model.bottleneck.set_miss_stats(mall.mean(dim=(0, 1)), mall.std(dim=(0, 1), unbiased=False))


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
    pair_attr_np = exp["pair_attr"].cpu().numpy() if "pair_attr" in exp else None
    con_logits_np = (
        out["concept_logits"].detach().float().cpu().numpy()
        if out.get("concept_logits") is not None
        else None
    )
    res_logits_np = (
        out["residual_logits"].detach().float().cpu().numpy()
        if out.get("residual_logits") is not None
        else None
    )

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
            rec: dict[str, Any] = {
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
            if pair_attr_np is not None:
                mat = pair_attr_np[i]
                c_dim = mat.shape[0]
                flat_abs = np.abs(mat).reshape(-1)
                top_flat = np.argsort(-flat_abs)[:3]
                pairs_out = []
                for f_idx in top_flat:
                    val = float(mat.reshape(-1)[int(f_idx)])
                    if abs(val) < 1e-6:
                        continue
                    a_i, b_i = divmod(int(f_idx), c_dim)
                    pairs_out.append(
                        {
                            "concept_a": concept_names[a_i],
                            "concept_b": concept_names[b_i],
                            "attr": round(val, 4),
                        }
                    )
                rec["top3_concept_pairs"] = pairs_out
            if res_logits_np is not None and con_logits_np is not None:
                c_vec = con_logits_np[i]
                r_vec = res_logits_np[i]
                c_mag = float(np.abs(c_vec).sum())
                r_mag = float(np.abs(r_vec).sum())
                denom = max(c_mag + r_mag, 1e-8)
                rec["concept_share_pct"] = round(100.0 * c_mag / denom, 2)
                rec["residual_share_pct"] = round(100.0 * r_mag / denom, 2)
                rec["concept_logits"] = [round(float(x), 4) for x in c_vec]
                rec["residual_logits"] = [round(float(x), 4) for x in r_vec]
            explanations.append(rec)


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
        frames_body = _get_frames_body(batch, device)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, frames_body=frames_body, geo_direct=c_geo, run_stage2=False)
            c_seq = model._assemble_concept_sequence(out, geo_direct=c_geo)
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
        frames_body = _get_frames_body(batch, device)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            out = model(frames, frames_body=frames_body, geo_direct=c_geo, run_stage2=True, use_residual=False)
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
MISS_CONCEPT_NAME = "[Pose] face_absent_ratio (vắng mặt / khuất mặt)"


def _active_concept_names(
    bundle: dict[str, Any],
    mode: str,
    motif_pose: bool = False,
    use_miss_cue: bool = False,
) -> list[str]:
    scopes = list(bundle.get("concept_scopes_text", ["face"] * len(bundle["concept_names_text"])))
    t_names = [
        f"[Text-Body] {n}" if sc == "upper_body" else f"[Text] {n}"
        for n, sc in zip(bundle["concept_names_text"], scopes)
    ]
    g_names = [f"[Geo] {n}" for n in bundle["concept_names_geo"]]
    p_names = (list(POSE_CONCEPT_NAMES) if motif_pose else []) + ([MISS_CONCEPT_NAME] if use_miss_cue else [])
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


@torch.no_grad()
def _eval_joint(
    model: EngageCLIPConceptModel,
    loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    has_pose_aux: bool,
    has_r_miss: bool,
    desc: str,
    concept_names: list[str] | None = None,
    collect_details: bool = False,
    use_residual: bool = True,
) -> tuple[dict[str, Any], dict[str, float], pd.DataFrame | None, list[dict[str, Any]] | None]:
    """One deterministic pass (NO TTA): classification metrics + concept fidelity (+ optional residual audit)."""
    model.eval()
    logits_all, targets_all = [], []
    con_logits_all: list[np.ndarray] = []
    res_logits_all: list[np.ndarray] = []
    rows_pred: list[dict[str, Any]] = []
    explanations: list[dict[str, Any]] = []
    acc_l: dict[str, list[float]] = {
        "l_txt": [], "l_face_txt": [], "l_body_txt": [], "l_geo": [], "l_geo_cos": [], "l_pose": [], "l_miss": []
    }
    for batch in tqdm(loader, desc=desc, leave=False):
        frames = batch["frames"].to(device, non_blocking=True)
        frames_body = _get_frames_body(batch, device)
        s_text = batch["s_text"].to(device, non_blocking=True)
        c_geo = batch["c_geo"].to(device, non_blocking=True)
        pose_eye = batch["pose_eye"].to(device, non_blocking=True)
        pose_valid = batch["pose_valid"].to(device, non_blocking=True)
        r_miss = batch["r_miss"].to(device, non_blocking=True)
        labels = batch["label"].numpy()
        with torch.amp.autocast("cuda", enabled=args.amp and device.type == "cuda"):
            out = model(frames, frames_body=frames_body, geo_direct=c_geo, run_stage2=True, use_residual=use_residual)
            ls = _joint_concept_losses(model, out, s_text, c_geo, pose_eye, pose_valid, r_miss, args, has_pose_aux, has_r_miss)
        for k in acc_l:
            acc_l[k].append(float(ls[k].item()))
        logits_np = out["logits"].detach().float().cpu().numpy()
        logits_all.append(logits_np)
        targets_all.append(labels)
        if out.get("residual_logits") is not None and out.get("concept_logits") is not None:
            con_logits_all.append(out["concept_logits"].detach().float().cpu().numpy())
            res_logits_all.append(out["residual_logits"].detach().float().cpu().numpy())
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
    targets_cat = np.concatenate(targets_all, axis=0)
    metrics = compute_all_metrics(np.concatenate(logits_all, axis=0), targets_cat)
    if res_logits_all and con_logits_all:
        con_cat = np.concatenate(con_logits_all, axis=0)
        res_cat = np.concatenate(res_logits_all, axis=0)
        con_m = compute_all_metrics(con_cat, targets_cat)
        c_mag = np.abs(con_cat).sum(axis=1)
        r_mag = np.abs(res_cat).sum(axis=1)
        res_share = float(100.0 * np.mean(r_mag / np.maximum(c_mag + r_mag, 1e-8)))
        metrics["concept_only_acc_pct"] = con_m["acc_pct"]
        metrics["concept_only_f1"] = con_m["macro_f1"]
        metrics["concept_only_qwk"] = con_m["qwk"]
        metrics["residual_share_pct"] = round(res_share, 2)
    mean = {k: (float(np.mean(v)) if v else 0.0) for k, v in acc_l.items()}
    fidelity: dict[str, float] = {
        "cos3_txt": round(1.0 - mean["l_txt"], 4),
        "cos3_geo": round(1.0 - mean["l_geo_cos"], 4) if args.lambda_geo_cos > 0 else 0.0,
        "geo_bce": round(mean["l_geo"], 4),
        "pose_l1": round(mean["l_pose"], 4),
    }
    if model.bottleneck.dual_text:
        fidelity["cos3_face"] = round(1.0 - mean["l_face_txt"], 4)
        fidelity["cos3_body"] = round(1.0 - mean["l_body_txt"], 4)
    if args.use_miss_cue and has_r_miss:
        fidelity["miss_bce"] = round(mean["l_miss"], 4)
    df_pred = pd.DataFrame(rows_pred) if collect_details else None
    return metrics, fidelity, df_pred, (explanations if collect_details else None)


def _fmt_fid(f: dict[str, float]) -> str:
    parts = [f"cos3_txt={f['cos3_txt']:.4f}"]
    if "cos3_body" in f:
        parts.append(f"face={f['cos3_face']:.4f}")
        parts.append(f"body={f['cos3_body']:.4f}")
    parts.extend([f"cos3_geo={f['cos3_geo']:.4f}", f"geo_bce={f['geo_bce']:.4f}", f"pose={f['pose_l1']:.4f}"])
    if "miss_bce" in f:
        parts.append(f"miss={f['miss_bce']:.4f}")
    return ", ".join(parts)


def _fmt_gates(gates: dict[str, float]) -> str:
    parts = [f"txt:{gates['g_text']:.2f}"]
    if "g_body" in gates:
        parts.append(f"body:{gates['g_body']:.2f}")
    parts.append(f"geo:{gates['g_geo']:.2f}")
    if "g_pose" in gates:
        parts.append(f"pose:{gates['g_pose']:.2f}")
    return ", ".join(parts)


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

    has_r_miss = "R_miss" in bundle
    if has_r_miss:
        r_miss = bundle["R_miss"].float()
        if r_miss.ndim == 2:
            r_miss = r_miss.unsqueeze(-1)
    else:
        r_miss = torch.zeros((len(clip_ids), s_text.shape[1], 1), dtype=torch.float32)

    use_motif_pose = bool(args.motif_pose and has_pose_aux)
    use_miss_cue = bool(args.use_miss_cue and has_r_miss)

    text_scopes = list(bundle.get("concept_scopes_text", ["face"] * s_text.shape[-1]))
    raw_body_mask = tuple(sc == "upper_body" for sc in text_scopes)
    has_body_concepts = any(raw_body_mask)
    use_body = bool(args.ctx_faces_root is not None)
    if has_body_concepts and not use_body:
        print(f"[WARNING] Cache có {sum(raw_body_mask)} khái niệm upper_body nhưng thiếu --ctx-faces-root → sẽ chiếu từ nhánh mặt!")
    if use_body and not has_body_concepts:
        print("[WARNING] Đã truyền --ctx-faces-root nhưng cache không có khái niệm upper_body nào → tắt nhánh body!")
        use_body = False

    run_prefix = "ec_jcbm" if args.stage3_epochs > 0 else "ec_cbm"
    if use_motif_pose or use_miss_cue:
        run_prefix += "p"
    if use_body:
        run_prefix += "_fb"
    if args.residual_dim > 0:
        run_prefix += f"_res{args.residual_dim}"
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
        pose_eye, pose_valid, r_miss = pose_eye[keep], pose_valid[keep], r_miss[keep]

    tr_m = splits == "Train"
    va_m = splits == "Validation"
    te_m = splits == "Test"

    faces_dir = args.faces_root / "faces_npz"
    existing_ids = _scan_existing_npz(faces_dir, expected_total=len(clip_ids))
    ctx_faces_dir = (args.ctx_faces_root / "faces_npz") if use_body and args.ctx_faces_root is not None else None
    ctx_existing_ids = _scan_existing_npz(ctx_faces_dir, expected_total=len(clip_ids)) if ctx_faces_dir is not None else None
    if ctx_existing_ids is not None:
        matched_ctx = len(existing_ids & ctx_existing_ids)
        print(f"[Data] Face clips={len(existing_ids)} | Upper-Body matched={matched_ctx}/{len(existing_ids)} | hflip_prob={args.hflip_prob}")

    ds_tr = ConceptVideoDataset(
        clip_ids[tr_m].tolist(), labels[tr_m].tolist(), subjects[tr_m].tolist(),
        s_text[tr_m], c_geo[tr_m], pose_eye[tr_m], pose_valid[tr_m], r_miss[tr_m],
        faces_dir, is_train=True, dual_train_views=args.dual_train_views,
        existing_ids=existing_ids, ctx_faces_dir=ctx_faces_dir, ctx_existing_ids=ctx_existing_ids,
        hflip_prob=args.hflip_prob,
    )
    ds_tr_eval = ConceptVideoDataset(
        clip_ids[tr_m].tolist(), labels[tr_m].tolist(), subjects[tr_m].tolist(),
        s_text[tr_m], c_geo[tr_m], pose_eye[tr_m], pose_valid[tr_m], r_miss[tr_m],
        faces_dir, is_train=False, existing_ids=existing_ids, ctx_faces_dir=ctx_faces_dir, ctx_existing_ids=ctx_existing_ids,
    )
    ds_va = ConceptVideoDataset(
        clip_ids[va_m].tolist(), labels[va_m].tolist(), subjects[va_m].tolist(),
        s_text[va_m], c_geo[va_m], pose_eye[va_m], pose_valid[va_m], r_miss[va_m],
        faces_dir, is_train=False, existing_ids=existing_ids, ctx_faces_dir=ctx_faces_dir, ctx_existing_ids=ctx_existing_ids,
    )
    ds_te = ConceptVideoDataset(
        clip_ids[te_m].tolist(), labels[te_m].tolist(), subjects[te_m].tolist(),
        s_text[te_m], c_geo[te_m], pose_eye[te_m], pose_valid[te_m], r_miss[te_m],
        faces_dir, is_train=False, existing_ids=existing_ids, ctx_faces_dir=ctx_faces_dir, ctx_existing_ids=ctx_existing_ids,
    )

    # Use persistent workers only on dl_tr (fork once per fold) and num_workers=0 on eval loaders
    # to avoid Python 3.13 + PyTorch nested-fork `_MultiProcessingDataLoaderIter.__del__` AssertionErrors & RAM leaks.
    dl_tr = DataLoader(
        ds_tr,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    dl_tr_eval = DataLoader(ds_tr_eval, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    set_seed(seed)
    vis_cfg = EngageCLIPVisualConfig(
        num_windows=int(bundle.get("num_windows", 5)),
        vit_mode=args.vit_mode,
        use_body=use_body,
        body_temporal_layers=args.body_temporal_layers,
    )
    cfg = EngageCLIPConceptConfig(
        visual=vis_cfg,
        num_text=s_text.shape[-1],
        num_geo=c_geo.shape[-1],
        mode=args.mode,
        motif_pose=use_motif_pose,
        use_miss_cue=use_miss_cue,
        text_body_mask=raw_body_mask if use_body else None,
        vis_dropout=args.vis_dropout,
        concept_dropout=args.concept_dropout,
        pairwise_rank=args.pairwise_rank,
        residual_dim=args.residual_dim,
        res_dropout=args.res_dropout,
    )
    model = EngageCLIPConceptModel(cfg).to(device)
    if args.init_engageclip_ckpt is not None and args.init_engageclip_ckpt.is_file():
        matched = model.visual_branch.load_from_engageclip_checkpoint(args.init_engageclip_ckpt)
        print(f"[WarmStart] Loaded {len(matched)} visual tensors from {args.init_engageclip_ckpt}")

    concept_names = _active_concept_names(bundle, args.mode, motif_pose=use_motif_pose, use_miss_cue=use_miss_cue)
    run_dir.mkdir(parents=True, exist_ok=True)
    s1_best_p = run_dir / "stage1_best.pt"
    s2_best_p = run_dir / "stage2_best.pt"
    s3_best_p = run_dir / "stage3_best.pt"
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    model.set_stage(1)
    stage1_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    s1_load_p = s1_best_p
    if not s1_best_p.is_file():
        init_p = _resolve_init_stage1(args.init_stage1_from, split_tag, seed)
        if init_p is not None:
            s1_load_p = init_p
            print(f"[InitStage1] {run_name}: nạp Stage 1 có sẵn từ {init_p} → bỏ qua huấn luyện Stage 1")
        elif args.init_stage1_from:
            print(f"[InitStage1][WARNING] Không tìm thấy stage1_best.pt cho {split_tag} trong {args.init_stage1_from} → sẽ train Stage 1 từ đầu")

    # -------------------- STAGE 1: Visual (+ Optional Body) + Disentangled Bottleneck --------------------
    if args.stage1_epochs > 0 and not s1_load_p.is_file() and not (args.resume and s1_best_p.is_file()):
        model.set_stage(1)
        opt1 = torch.optim.AdamW(
            model.get_stage1_param_groups(
                lr_vision=args.lr_vision, lr_temporal=args.lr_temporal, lr_prompts=args.lr_prompts, lr_proj=args.lr_proj
            )
        )
        trainable_s1_params = [p for p in model.parameters() if p.requires_grad]
        total_steps = max(args.stage1_epochs * max(len(dl_tr) // max(args.grad_accum, 1), 1), 1)
        warmup_steps = max(int(0.1 * total_steps), 1)
        step = 0
        best_s1 = float("inf")

        ep1_bar = tqdm(range(1, args.stage1_epochs + 1), desc=f"{run_name} | Stage 1 (Epochs)")
        for ep in ep1_bar:
            model.train()
            opt1.zero_grad()
            ep_losses, ep_txts, ep_geos, ep_geo_coss, ep_poses, ep_miss = [], [], [], [], [], []
            pbar = tqdm(dl_tr, desc=f"{run_name} | S1 Ep {ep:02d}/{args.stage1_epochs}", leave=False)
            for bi, batch in enumerate(pbar):
                frames = batch["frames"].to(device, non_blocking=True)
                frames_body = _get_frames_body(batch, device)
                s_txt_b = batch["s_text"].to(device, non_blocking=True)
                c_geo_b = batch["c_geo"].to(device, non_blocking=True)
                pose_b = batch["pose_eye"].to(device, non_blocking=True)
                pvalid_b = batch["pose_valid"].to(device, non_blocking=True)
                rmiss_b = batch["r_miss"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    out = model(frames, frames_body=frames_body, run_stage2=False)
                    ls = _joint_concept_losses(model, out, s_txt_b, c_geo_b, pose_b, pvalid_b, rmiss_b, args, has_pose_aux, has_r_miss)
                    loss = ls["l_concept"] + args.lambda_ortho * ls["l_ort"]
                    loss_scaled = loss / max(args.grad_accum, 1)

                scaler.scale(loss_scaled).backward()
                ep_losses.append(float(loss.item()))
                ep_txts.append(float(ls["l_txt"].item()))
                ep_geos.append(float(ls["l_geo"].item()))
                ep_geo_coss.append(float(ls["l_geo_cos"].item()))
                ep_poses.append(float(ls["l_pose"].item()))
                ep_miss.append(float(ls["l_miss"].item()))
                if (bi + 1) % args.grad_accum == 0 or (bi + 1) == len(dl_tr):
                    if args.max_grad_norm > 0:
                        scaler.unscale_(opt1)
                        torch.nn.utils.clip_grad_norm_(trainable_s1_params, max_norm=args.max_grad_norm)
                    scaler.step(opt1)
                    scaler.update()
                    opt1.zero_grad()
                    step += 1
                    _set_warmup_cosine_lr(opt1, step, total_steps, warmup_steps)
                pbar.set_postfix(loss=f"{loss.item():.4f}", txt=f"{ls['l_txt'].item():.4f}", g_cos=f"{ls['l_geo_cos'].item():.4f}")

            tr_loss = float(np.mean(ep_losses))
            tr_l_text = float(np.mean(ep_txts))
            tr_l_geo = float(np.mean(ep_geos))
            tr_l_geo_cos = float(np.mean(ep_geo_coss))
            tr_l_pose = float(np.mean(ep_poses))
            tr_l_miss = float(np.mean(ep_miss))
            val_s1 = _eval_stage1(model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S1 Val")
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
            miss_str = f", miss={tr_l_miss:.4f}" if use_miss_cue else ""
            body_val_str = f", face={val_s1['cos3_face']:.4f}, body={val_s1['cos3_body']:.4f}" if model.bottleneck.dual_text else ""
            val_pose_str = f", pose={val_s1['l_pose']:.4f}" if has_pose_aux else ""
            val_miss_str = f", miss={val_s1['l_miss']:.4f}" if use_miss_cue else ""
            print(
                f"[{run_name}] Stage 1 Ep {ep:02d}/{args.stage1_epochs} | "
                f"tr={tr_loss:.4f} (txt={tr_l_text:.4f}, geo_bce={tr_l_geo:.4f}, geo_cos={tr_l_geo_cos:.4f}{pose_str}{miss_str}) | "
                f"val={val_s1['total']:.4f} (cos3_txt={val_s1['cos3']:.4f}{body_val_str}, cos3_geo={val_s1['cos3_geo']:.4f}, geo_bce={val_s1['l_geo']:.4f}{val_pose_str}{val_miss_str}, ortho={val_s1['l_ortho']:.4f})"
            )

            if args.time_budget_hours > 0 and (time.time() - t_start) / 3600.0 >= args.time_budget_hours:
                print(f"[Pause] Đạt giới hạn --time-budget-hours={args.time_budget_hours}h tại Stage 1.")
                return None

    if s1_load_p.is_file():
        s1_ckpt = torch.load(s1_load_p, map_location="cpu", weights_only=False)
        model.load_state_dict(s1_ckpt["model"], strict=False)
        del s1_ckpt
    elif s1_best_p.is_file():
        s1_ckpt = torch.load(s1_best_p, map_location="cpu", weights_only=False)
        model.load_state_dict(s1_ckpt["model"], strict=False)
        del s1_ckpt

    _fit_stage1_scale_stats(model, dl_tr_eval, device, use_amp=args.amp)
    txt_std_mean = float(model.bottleneck.text_std.mean().item()) if model.bottleneck.num_text > 0 else 0.0
    geo_std_mean = float(model.bottleneck.geo_std.mean().item()) if model.bottleneck.num_geo > 0 else 0.0
    pose_std_mean = float(model.bottleneck.pose_std.mean().item()) if use_motif_pose else 0.0
    miss_std_val = float(model.bottleneck.miss_std.mean().item()) if use_miss_cue else 0.0
    extra_std = (f" | pose_std={pose_std_mean:.5f}" if use_motif_pose else "") + (f" | miss_std={miss_std_val:.5f}" if use_miss_cue else "")
    print(f"[{run_name}] Stage 1 Concept Std | text_std_mean={txt_std_mean:.5f} | geo_std_mean={geo_std_mean:.5f}{extra_std}")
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
                    + args.lambda_pair * model.motif_head.l1_pair_penalty()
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
            model.eval()
            model.motif_head.train()
            ep_losses = []
            pbar = tqdm(dl_tr, desc=f"{run_name} | S2 Ep {ep:02d}/{args.stage2_epochs}", leave=False)
            for batch in pbar:
                frames = batch["frames"].to(device, non_blocking=True)
                frames_body = _get_frames_body(batch, device)
                c_geo_b = batch["c_geo"].to(device, non_blocking=True)
                yb = batch["label"].to(device, non_blocking=True)
                opt2.zero_grad()
                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    with torch.no_grad():
                        bn_all = model(frames, frames_body=frames_body, geo_direct=c_geo_b, run_stage2=False)
                        c_seq = model._assemble_concept_sequence(bn_all, geo_direct=c_geo_b)
                    m_out = model.motif_head(c_seq.detach())
                    logits = m_out["logits"] + prior_bias
                    loss = (
                        F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                        + args.lambda_emd * ordinal_emd_loss(logits, yb)
                        + args.lambda_l1 * model.motif_head.l1_weight_penalty()
                        + args.lambda_pair * model.motif_head.l1_pair_penalty()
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

    # -------------------- STAGE 3 (Optional): Joint CBM End-to-End Fine-Tuning (+ EMA, NO TTA) --------------------
    if args.stage3_epochs > 0:
        gates_s2 = model.motif_head.all_gates()
        print(
            f"[{run_name}] Stage 2 Baseline | best@ep{stage2_best_ep} | gates=({_fmt_gates(gates_s2)}) | "
            f"Val Acc={stage2_val_m['acc_pct']:.2f}% | Test Acc={stage2_test_m['acc_pct']:.2f}% | "
            f"F1={stage2_test_m['macro_f1']:.4f} | QWK={stage2_test_m['qwk']:.4f} | 0<->3={stage2_test_m['extreme_jumps_0_3']}"
        )

        _, fid_before_s3, _, _ = _eval_joint(
            model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Pre-Fidelity", use_residual=False
        )
        print(f"[{run_name}] Stage 3 Pre-Fidelity (Val) | {_fmt_fid(fid_before_s3)}")

        model.set_stage(3)
        best_s3_score = stage2_val_m["acc_pct"] + 15.0 * stage2_val_m["macro_f1"] + 10.0 * stage2_val_m["qwk"]
        best_s3_ep = 0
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
                lr_res=args.lr_s3_res,
                res_weight_decay=args.res_weight_decay,
            )
        )
        ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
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
                frames_body = _get_frames_body(batch, device)
                s_txt_b = batch["s_text"].to(device, non_blocking=True)
                c_geo_b = batch["c_geo"].to(device, non_blocking=True)
                pose_b = batch["pose_eye"].to(device, non_blocking=True)
                pvalid_b = batch["pose_valid"].to(device, non_blocking=True)
                rmiss_b = batch["r_miss"].to(device, non_blocking=True)
                yb = batch["label"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                    out = model(frames, frames_body=frames_body, geo_direct=c_geo_b, run_stage2=True)
                    logits = out["logits"] + prior_bias
                    l_task = (
                        F.cross_entropy(logits, yb, label_smoothing=args.label_smoothing)
                        + args.lambda_emd * ordinal_emd_loss(logits, yb)
                        + args.lambda_l1 * model.motif_head.l1_weight_penalty()
                        + args.lambda_pair * model.motif_head.l1_pair_penalty()
                        + args.lambda_sparse * model.motif_head.sparse_act_penalty(out["z"])
                    )
                    ls = _joint_concept_losses(model, out, s_txt_b, c_geo_b, pose_b, pvalid_b, rmiss_b, args, has_pose_aux, has_r_miss)
                    loss = l_task + args.alpha_concept * ls["l_concept"] + args.lambda_ortho * ls["l_ort"]
                    if model.residual_head is not None and out.get("residual_logits") is not None:
                        l_res = args.lambda_res * model.residual_head.l2_activation_penalty(out["residual_logits"])
                        c_logits_b = out["concept_logits"] + prior_bias
                        l_caux = args.lambda_concept_aux * (
                            F.cross_entropy(c_logits_b, yb, label_smoothing=args.label_smoothing)
                            + args.lambda_emd * ordinal_emd_loss(c_logits_b, yb)
                        )
                        loss = loss + l_res + l_caux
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
                    if ema is not None:
                        ema.update(model)
                    s3_step += 1
                    _set_warmup_cosine_lr(opt3, s3_step, total_s3_steps, warmup_s3_steps)
                pbar.set_postfix(loss=f"{loss.item():.4f}", task=f"{l_task.item():.4f}", con=f"{ls['l_concept'].item():.4f}")

            if ema is not None:
                with ema.applied(model):
                    val_s3, fid_s3, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Val (EMA)")
                    sel_score = val_s3["acc_pct"] + 15.0 * val_s3["macro_f1"] + 10.0 * val_s3["qwk"]
                    if sel_score >= best_s3_score:
                        best_s3_score = sel_score
                        best_s3_ep = ep
                        torch.save(
                            {"epoch": ep, "model": _trainable_state_dict(model), "val_metrics": val_s3, "val_fidelity": fid_s3, "ema": True},
                            s3_best_p,
                        )
            else:
                val_s3, fid_s3, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Val")
                sel_score = val_s3["acc_pct"] + 15.0 * val_s3["macro_f1"] + 10.0 * val_s3["qwk"]
                if sel_score >= best_s3_score:
                    best_s3_score = sel_score
                    best_s3_ep = ep
                    torch.save(
                        {"epoch": ep, "model": _trainable_state_dict(model), "val_metrics": val_s3, "val_fidelity": fid_s3, "ema": False},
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
            ema_tag = " [EMA]" if ema is not None else ""
            res_tag = (
                f" | con_only={val_s3['concept_only_acc_pct']:.2f}%, res_share={val_s3['residual_share_pct']:.1f}%"
                if "residual_share_pct" in val_s3
                else ""
            )
            print(
                f"[{run_name}] Stage 3 Ep {ep:02d}/{args.stage3_epochs}{ema_tag} | "
                f"tr={tr_tot:.4f} (task={tr_task:.4f}, con={tr_con:.4f}) | "
                f"val_acc={val_s3['acc_pct']:.2f}% | val_f1={val_s3['macro_f1']:.4f} | val_qwk={val_s3['qwk']:.4f}{res_tag} | "
                f"fid=({_fmt_fid(fid_s3)}) | best@{best_s3_ep}"
            )

            if args.time_budget_hours > 0 and (time.time() - t_start) / 3600.0 >= args.time_budget_hours:
                print(f"[Pause] Đạt giới hạn --time-budget-hours={args.time_budget_hours}h tại Stage 3 Ep {ep}.")
                break

        if ema is not None:
            with ema.applied(model):
                val_final_m, _, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Final Val (EMA)")
                test_final_m, _, _, _ = _eval_joint(model, dl_te, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Final Test (EMA)")
        else:
            val_final_m, _, _, _ = _eval_joint(model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Final Val")
            test_final_m, _, _, _ = _eval_joint(model, dl_te, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Final Test")

        if s3_best_p.is_file():
            s3_ckpt = torch.load(s3_best_p, map_location="cpu", weights_only=False)
            model.load_state_dict(s3_ckpt["model"], strict=False)
            best_ep = int(s3_ckpt.get("epoch", best_s3_ep))
        else:
            best_ep = best_s3_ep

        val_m, fid_after_s3, df_val, _ = _eval_joint(
            model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Best Val", concept_names=concept_names, collect_details=True
        )
        test_m, fid_test_s3, df_test, te_exp = _eval_joint(
            model, dl_te, device, args, has_pose_aux, has_r_miss, desc=f"{run_name} | S3 Best Test", concept_names=concept_names, collect_details=True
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

    res_params = sum(p.numel() for p in model.residual_head.parameters()) if model.residual_head is not None else 0
    trainable_params = int(stage1_trainable_params + sum(p.numel() for p in model.motif_head.parameters()) + res_params)
    gates_dict = model.motif_head.all_gates()
    summary = {
        "run_name": run_name,
        "version_tag": args.version_tag,
        "protocol": split_tag,
        "mode": args.mode,
        "vit_mode": args.vit_mode,
        "use_body": use_body,
        "motif_pose": use_motif_pose,
        "use_miss_cue": use_miss_cue,
        "pairwise_rank": int(args.pairwise_rank),
        "residual_dim": int(args.residual_dim),
        "lambda_res": float(args.lambda_res) if args.residual_dim > 0 else 0.0,
        "ema_decay": float(args.ema_decay),
        "vis_dropout": float(args.vis_dropout),
        "concept_dropout": float(args.concept_dropout),
        "hflip_prob": float(args.hflip_prob),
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
    delta_s3 = f" (ΔS3={test_m['acc_pct'] - stage2_test_m['acc_pct']:+.2f}%)" if args.stage3_epochs > 0 else ""
    res_done = (
        f" | con_only={test_m['concept_only_acc_pct']:.2f}%, res_share={test_m['residual_share_pct']:.1f}%"
        if "residual_share_pct" in test_m
        else ""
    )
    print(
        f"[{run_name}] DONE | best@ep{best_ep} | gates=({_fmt_gates(gates_dict)}) | "
        f"Test Acc={test_m['acc_pct']:.2f}%{delta_s3}{res_done} | F1={test_m['macro_f1']:.4f} | QWK={test_m['qwk']:.4f} | 0<->3={test_m['extreme_jumps_0_3']}"
    )
    # Release DataLoader persistent workers, model & CUDA cache cleanly between folds
    del dl_tr, dl_tr_eval, dl_va, dl_te, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train EngageCLIP-Concept (v1–v5: Dual-Stream Face+Body, Clean FINCH, Exact Pairwise MoTIF, EMA, NO TTA)")
    ap.add_argument("--faces-root", type=Path, required=True)
    ap.add_argument("--ctx-faces-root", type=Path, default=None, help="Optional V5 upper-body crops root (faces_npz/) to activate Shared-ViT Dual-Stream")
    ap.add_argument("--concepts-cache", type=Path, required=True, help="Path to offline_concepts.pt or directory containing <split>/offline_concepts.pt")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--protocol", choices=["official", "cv5"], default="official")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    ap.add_argument("--mode", choices=["rgb", "hybrid", "text_only", "geo_only"], default="rgb")
    ap.add_argument("--vit-mode", choices=["frozen", "last2", "last4", "full"], default="frozen")
    ap.add_argument("--body-temporal-layers", type=int, default=2, help="MIT layers for the shared-ViT upper-body stream")
    ap.add_argument("--stage1-epochs", type=int, default=12)
    ap.add_argument("--stage2-epochs", type=int, default=30)
    ap.add_argument("--stage3-epochs", type=int, default=0, help="If >0, run Stage 3 Joint CBM end-to-end fine-tuning (Visual + Bottleneck + MoTIF)")
    ap.add_argument("--motif-pose", action="store_true", default=False, help="Include 5 continuous RGB-predicted [Pose] concepts (yaw, pitch, roll, EAR, MAR) directly in MoTIF")
    ap.add_argument("--use-miss-cue", action="store_true", default=False, help="Include 6th continuous RGB-predicted [Pose] face_absent_ratio (R_miss) supervised via Soft-BCE across all windows")
    ap.add_argument("--pairwise-rank", type=int, default=0, help="V5 Sparse Low-Rank Symmetric Pairwise Factorization Machine rank in MoTIF (0=linear, 8=V5 exact pairwise)")
    ap.add_argument("--lambda-pair", type=float, default=1e-4, help="L1 sparsity penalty on pairwise factor matrices (V, U)")
    ap.add_argument("--residual-dim", type=int, default=0, help="v5.1 Principled L2-regularized Residual CBM hidden dim (0=100% pure concepts, 64=Hybrid Residual CBM)")
    ap.add_argument("--res-dropout", type=float, default=0.30, help="Dropout inside ResidualVisualHead")
    ap.add_argument("--lambda-res", type=float, default=0.05, help="L2 activation energy penalty on residual logits so concepts carry primary explanation")
    ap.add_argument("--lambda-concept-aux", type=float, default=0.30, help="Auxiliary pure-concept CE+EMD task loss weight during Stage 3 when residual is enabled")
    ap.add_argument("--lr-s3-res", type=float, default=1e-3, help="Stage 3 learning rate for ResidualVisualHead")
    ap.add_argument("--res-weight-decay", type=float, default=5e-2, help="Strong weight decay on ResidualVisualHead weights")
    ap.add_argument("--vis-dropout", type=float, default=0.0, help="Dropout on normalized visual window embeddings before concept projection (0.20 in V5)")
    ap.add_argument("--concept-dropout", type=float, default=0.0, help="Dropout on MoTIF non-negative concept activations z during training (0.15 in V5)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Stage-3 Weight EMA decay (0=off, 0.995 in V5; single-pass clean eval, NO TTA)")
    ap.add_argument("--hflip-prob", type=float, default=0.0, help="Horizontal flip probability (default 0.0 to avoid corrupting signed yaw/roll/left-right FINCH supervision)")
    ap.add_argument("--alpha-concept", type=float, default=0.35, help="Concept-anchoring loss weight in Stage 3 Joint CBM (prevents concept drift)")
    ap.add_argument("--lr-s3-vision", type=float, default=5e-6)
    ap.add_argument("--lr-s3-temporal", type=float, default=4e-5)
    ap.add_argument("--lr-s3-prompts", type=float, default=1e-4)
    ap.add_argument("--lr-s3-proj", type=float, default=5e-4)
    ap.add_argument("--lr-s3-motif", type=float, default=1.5e-3)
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
    ap.add_argument("--lambda-geo", type=float, default=5.0, help="Weight for Stage-1 soft_bce_loss so sparse FINCH soft-BCE balances cosine_cubed_loss")
    ap.add_argument("--lambda-geo-cos", type=float, default=0.5, help="Auxiliary masked cosine-cubed weight on geo_logits")
    ap.add_argument("--lambda-pose", type=float, default=0.3, help="Train-only Smooth-L1 weight for continuous Head-Pose/EAR/MAR regression")
    ap.add_argument("--lambda-miss", type=float, default=0.5, help="Train-only Soft-BCE weight for face_absent_ratio (R_miss) regression across all windows")
    ap.add_argument("--lambda-ortho", type=float, default=0.1)
    ap.add_argument("--lambda-emd", type=float, default=1.0, help="Ordinal EMD loss weight over ordered classes 0 < 1 < 2 < 3")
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
                        "use_body": r.get("use_body", False),
                        "motif_pose": r.get("motif_pose", False),
                        "use_miss_cue": r.get("use_miss_cue", False),
                        "pairwise_rank": r.get("pairwise_rank", 0),
                        "residual_dim": r.get("residual_dim", 0),
                        "ema_decay": r.get("ema_decay", 0.0),
                        "stage3_epochs": r.get("stage3_epochs", 0),
                        "seed": r["seed"],
                        "split": sp,
                        "best_epoch": r["stage2_best_epoch"] if sp.startswith("stage2_") else r["best_epoch"],
                        "trainable_params": r["trainable_params"],
                        "acc_pct": m["acc_pct"],
                        "concept_only_acc_pct": m.get("concept_only_acc_pct", m["acc_pct"]),
                        "residual_share_pct": m.get("residual_share_pct", 0.0),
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
