"""Disentangled Concept Bottleneck (Tier 1) + MoTIF Temporal Head (Tier 2).

Combines:
- Tier 0 (Visual Backbone): `EngageCLIPVisualBranch` (`CLIP ViT-B/32 + CTA/IIA + VPLM + MIT`)
  pooled into `T = 5` temporal windows (`X_face ∈ R^{B × T × 512}`), plus optional V5
  Shared-ViT Upper-Body Stream (`X_body ∈ R^{B × T × 512}`) for object/hand/posture cues.
- Tier 1 (Disentangled Concept Projection — DANCE / TraCE):
  * Branch 1A (`W_text` or split `W_face_text` + `W_body_text`): learns text concepts
    (Object/Context + Action/State pairs/singles) via LF-CBM/TraCE cosine-cubed loss.
  * Branch 1B (`W_geo`): learns identity-free geometric/motion FINCH concepts via
    TraCE soft-label BCE + cosine-cubed loss, plus continuous `[Pose]` (yaw, pitch, roll,
    EAR, MAR) and optional `[Pose] face_absent_ratio` (`R_miss`, pure RGB at test time).
  * Row-orthogonality penalty `L_ortho` between `W_text` and `W_geo` (TraCE Table 14).
- Tier 2 (Temporal Explainable Aggregation — MoTIF Eq. 2–6 + V5 Sparse Exact Pairwise):
  * Learnable per-branch gates (`face_txt`, optional `body_txt`, `geo`, optional `pose`).
  * Per-channel `DiagonalTemporalAttention` (strictly no cross-concept mixing).
  * Per-concept affine scale/shift + `Softplus` (>= 0) + optional `concept_dropout`.
  * Sparse linear classifier (`L1` regularized) + optional V5 Sparse Low-Rank Symmetric
    Pairwise Factorization Machine (`R = 8`, L1 regularized, zero black-box residual!)
    + temperature `LSE` pooling (`log-sum-exp`).
  * Exact 2D ante-hoc explanation: per-concept (`a_c^{(k)}`), per-pair (`a_{i,j}^{(k)}`),
    and per-window (`π_t^{(k)}`) attributions summing exactly to weighted logits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scripts.engageclip_visual import EngageCLIPVisualBranch, EngageCLIPVisualConfig
except ImportError:
    from engageclip_visual import EngageCLIPVisualBranch, EngageCLIPVisualConfig


def cosine_cubed_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """LF-CBM / DANCE / TraCE cosine cubed loss over active `(B*T, C)` columns."""
    p = pred.reshape(-1, pred.shape[-1]).float()
    t = target.reshape(-1, target.shape[-1]).float()

    t_std = t.std(dim=0, unbiased=False)
    active = t_std > eps
    if not torch.any(active):
        return pred.sum() * 0.0

    p = p[:, active]
    t = t[:, active]
    p = (p - p.mean(dim=0, keepdim=True)) / (p.std(dim=0, unbiased=False, keepdim=True) + eps)
    t = (t - t.mean(dim=0, keepdim=True)) / (t_std[active].unsqueeze(0) + eps)

    p3 = p.pow(3)
    t3 = t.pow(3)
    p_norm = p3 / (p3.norm(dim=0, keepdim=True) + eps)
    t_norm = t3 / (t3.norm(dim=0, keepdim=True) + eps)
    cos_per_concept = (p_norm * t_norm).sum(dim=0)
    return 1.0 - cos_per_concept.mean()


def soft_bce_loss(logits: torch.Tensor, soft_target: torch.Tensor) -> torch.Tensor:
    """Soft-label binary cross-entropy loss (TraCE Eq. 8) for L1-normalized FINCH / R_miss targets."""
    return F.binary_cross_entropy_with_logits(logits.float(), soft_target.float().clamp(0.0, 1.0))


def row_orthogonality_loss(w_a: torch.Tensor, w_b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """TraCE Table 14 row-normalized orthogonality penalty `||W_a_hat @ W_b_hat^T||_F^2 / (C_a*C_b)`."""
    wa = w_a.float() / (w_a.float().norm(dim=1, keepdim=True) + eps)
    wb = w_b.float() / (w_b.float().norm(dim=1, keepdim=True) + eps)
    gram = wa @ wb.t()
    return gram.pow(2).mean()


class DisentangledConceptBottleneck(nn.Module):
    """Dual linear concept projections (`W_text` or `W_face_text`+`W_body_text`, `W_geo`) + Pose/Miss aux."""

    def __init__(
        self,
        embed_dim: int,
        num_text: int,
        num_geo: int,
        vis_scale: float = 10.0,
        num_pose_aux: int = 5,
        text_body_mask: list[bool] | tuple[bool, ...] | None = None,
        use_miss_aux: bool = False,
        vis_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_text = int(num_text)
        self.num_geo = int(num_geo)
        self.vis_scale = float(vis_scale)
        self.num_pose_aux = int(num_pose_aux)
        self.use_miss_aux = bool(use_miss_aux)
        self.vis_drop = nn.Dropout(float(vis_dropout)) if float(vis_dropout) > 0.0 else None

        body_flags = [bool(b) for b in text_body_mask] if text_body_mask is not None else []
        self.dual_text = self.num_text > 0 and len(body_flags) == self.num_text and any(body_flags)

        if self.dual_text:
            face_idx = [i for i, b in enumerate(body_flags) if not b]
            body_idx = [i for i, b in enumerate(body_flags) if b]
            order = face_idx + body_idx
            inv_perm = [0] * self.num_text
            for cat_pos, orig_pos in enumerate(order):
                inv_perm[orig_pos] = cat_pos
            self.register_buffer("text_inv_perm", torch.tensor(inv_perm, dtype=torch.long))
            self.register_buffer("text_face_idx", torch.tensor(face_idx, dtype=torch.long))
            self.register_buffer("text_body_idx", torch.tensor(body_idx, dtype=torch.long))
            self.proj_text = None
            self.proj_text_face = nn.Linear(self.embed_dim, len(face_idx)) if face_idx else None
            self.proj_text_body = nn.Linear(self.embed_dim, len(body_idx)) if body_idx else None
        else:
            self.proj_text = nn.Linear(self.embed_dim, self.num_text) if self.num_text > 0 else None
            self.proj_text_face = None
            self.proj_text_body = None

        self.proj_geo = nn.Linear(self.embed_dim, self.num_geo) if self.num_geo > 0 else None
        self.proj_pose_aux = nn.Linear(self.embed_dim, self.num_pose_aux) if self.num_pose_aux > 0 else None
        if self.use_miss_aux:
            miss_in_dim = self.embed_dim * (2 if self.dual_text else 1)
            self.proj_miss_aux: nn.Linear | None = nn.Linear(miss_in_dim, 1)
        else:
            self.proj_miss_aux = None

        # Fitted Train scale statistics for aligning concept branches entering MoTIF
        self.register_buffer("text_mean", torch.zeros(max(self.num_text, 1)))
        self.register_buffer("text_std", torch.ones(max(self.num_text, 1)))
        self.register_buffer("geo_mean", torch.zeros(max(self.num_geo, 1)))
        self.register_buffer("geo_std", torch.ones(max(self.num_geo, 1)))
        self.register_buffer("pose_mean", torch.zeros(max(self.num_pose_aux, 1)))
        self.register_buffer("pose_std", torch.ones(max(self.num_pose_aux, 1)))
        if self.use_miss_aux:
            self.register_buffer("miss_mean", torch.zeros(1))
            self.register_buffer("miss_std", torch.ones(1))

        for lin in (self.proj_text, self.proj_text_face, self.proj_text_body, self.proj_pose_aux):
            if lin is not None:
                nn.init.trunc_normal_(lin.weight, std=0.02)
                nn.init.zeros_(lin.bias)
        if self.proj_geo is not None:
            nn.init.trunc_normal_(self.proj_geo.weight, std=0.02)
            nn.init.constant_(self.proj_geo.bias, -3.0)
        if self.proj_miss_aux is not None:
            nn.init.trunc_normal_(self.proj_miss_aux.weight, std=0.02)
            nn.init.constant_(self.proj_miss_aux.bias, -2.0)

    @torch.no_grad()
    def set_text_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.num_text > 0:
            self.text_mean.copy_(mean.to(self.text_mean.device, dtype=self.text_mean.dtype))
            self.text_std.copy_(std.clamp_min(1e-4).to(self.text_std.device, dtype=self.text_std.dtype))

    @torch.no_grad()
    def set_geo_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.num_geo > 0:
            self.geo_mean.copy_(mean.to(self.geo_mean.device, dtype=self.geo_mean.dtype))
            self.geo_std.copy_(std.clamp_min(1e-4).to(self.geo_std.device, dtype=self.geo_std.dtype))

    @torch.no_grad()
    def set_pose_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.num_pose_aux > 0:
            self.pose_mean.copy_(mean.to(self.pose_mean.device, dtype=self.pose_mean.dtype))
            self.pose_std.copy_(std.clamp_min(1e-4).to(self.pose_std.device, dtype=self.pose_std.dtype))

    @torch.no_grad()
    def set_miss_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.use_miss_aux:
            self.miss_mean.copy_(mean.to(self.miss_mean.device, dtype=self.miss_mean.dtype))
            self.miss_std.copy_(std.clamp_min(1e-4).to(self.miss_std.device, dtype=self.miss_std.dtype))

    def _norm_and_drop(self, x: torch.Tensor) -> torch.Tensor:
        out = F.normalize(x.float(), dim=-1).to(x.dtype) * self.vis_scale
        if self.vis_drop is not None:
            out = self.vis_drop(out)
        return out

    def forward(self, x_vis: torch.Tensor, x_body: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        x_f = self._norm_and_drop(x_vis)
        x_b = self._norm_and_drop(x_body) if x_body is not None else None

        if self.dual_text:
            body_src = x_b if x_b is not None else x_f
            parts: list[torch.Tensor] = []
            if self.proj_text_face is not None:
                parts.append(self.proj_text_face(x_f))
            if self.proj_text_body is not None:
                parts.append(self.proj_text_body(body_src))
            text_raw: torch.Tensor | None = torch.cat(parts, dim=-1).index_select(-1, self.text_inv_perm)
        else:
            text_raw = self.proj_text(x_f) if self.proj_text is not None else None

        geo_logits = self.proj_geo(x_f) if self.proj_geo is not None else None
        geo_probs = torch.sigmoid(geo_logits) if geo_logits is not None else None
        pose_aux = self.proj_pose_aux(x_f) if self.proj_pose_aux is not None else None

        if self.proj_miss_aux is not None:
            miss_in = torch.cat([x_f, x_b if x_b is not None else x_f], dim=-1) if self.dual_text else x_f
            miss_logits: torch.Tensor | None = self.proj_miss_aux(miss_in)
            miss_probs: torch.Tensor | None = torch.sigmoid(miss_logits)
        else:
            miss_logits = None
            miss_probs = None

        return {
            "text_raw": text_raw,
            "geo_logits": geo_logits,
            "geo_probs": geo_probs,
            "pose_aux": pose_aux,
            "miss_logits": miss_logits,
            "miss_probs": miss_probs,
        }

    def ortho_loss(self) -> torch.Tensor:
        if self.proj_geo is None:
            return torch.tensor(0.0, device=self.text_mean.device)
        if self.dual_text:
            loss = torch.tensor(0.0, device=self.proj_geo.weight.device)
            if self.proj_text_face is not None:
                loss = loss + row_orthogonality_loss(self.proj_text_face.weight, self.proj_geo.weight)
            if self.proj_text_body is not None:
                loss = loss + 0.5 * row_orthogonality_loss(self.proj_text_body.weight, self.proj_geo.weight)
            return loss
        if self.proj_text is None:
            return torch.tensor(0.0, device=self.text_mean.device)
        return row_orthogonality_loss(self.proj_text.weight, self.proj_geo.weight)


class DiagonalTemporalAttention(nn.Module):
    """MoTIF Eq. 2–3: Per-channel temporal self-attention without cross-concept mixing."""

    def __init__(self, num_concepts: int) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.theta_q = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.theta_k = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.theta_v = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.norm = nn.LayerNorm(self.num_concepts)

    @staticmethod
    def sinusoidal_pe(t_len: int, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(t_len, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, channels, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(channels, 2)))
        pe = torch.zeros(t_len, channels, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div[: (channels + 1) // 2])
        if channels > 1:
            pe[:, 1::2] = torch.cos(pos * div[: channels // 2])
        return pe.unsqueeze(0).to(dtype=dtype)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        x_pos = x + self.sinusoidal_pe(T, C, x.device, x.dtype)
        q = x_pos * self.theta_q
        k = x_pos * self.theta_k
        v = x_pos * self.theta_v

        scores = torch.einsum("btc,buc->bctu", q, k)
        if mask is not None:
            scores = scores.masked_fill(mask[:, None, None, :] == 0, -1e4)
        attn = F.softmax(scores, dim=-1)  # (B, C, T, T)
        out = torch.einsum("bctu,buc->btc", attn, v)
        return self.norm(out + x), attn


class MoTIFTemporalHead(nn.Module):
    """MoTIF Tier 2 Head: Diagonal Attention + Affine/Softplus + Sparse Linear + Optional Exact Pairwise FM + LSE."""

    def __init__(
        self,
        num_concepts: int,
        num_classes: int = 4,
        init_tau: float = 1.0,
        learn_tau: bool = True,
        split_idx: int | None = None,
        num_pose: int = 0,
        text_body_mask: list[bool] | tuple[bool, ...] | None = None,
        concept_dropout: float = 0.0,
        pairwise_rank: int = 0,
    ) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.num_classes = int(num_classes)
        self.num_pose = int(num_pose) if 0 < int(num_pose) < self.num_concepts else 0
        self.pose_start = self.num_concepts - self.num_pose
        self.split_idx = int(split_idx) if (split_idx is not None and 0 < int(split_idx) < self.pose_start) else None
        self.pairwise_rank = max(int(pairwise_rank), 0)
        self._pair_scale = math.sqrt(float(max(self.num_concepts, 1)))
        self.concept_drop = nn.Dropout(float(concept_dropout)) if float(concept_dropout) > 0.0 else None

        if self.split_idx is not None:
            self.log_gate_text: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.log_gate_geo: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.log_gate_text = None
            self.log_gate_geo = None

        text_len = self.split_idx if self.split_idx is not None else self.pose_start
        body_flags = [bool(b) for b in text_body_mask] if text_body_mask is not None else []
        self.has_body_gate = len(body_flags) == text_len and any(body_flags) and not all(body_flags)
        if self.has_body_gate:
            self.register_buffer("text_body_mask_buf", torch.tensor(body_flags, dtype=torch.bool))
            self.log_gate_body: nn.Parameter | None = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            if self.log_gate_text is None:
                self.log_gate_text = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.log_gate_body = None

        self.log_gate_pose: nn.Parameter | None = (
            nn.Parameter(torch.tensor(0.0, dtype=torch.float32)) if self.num_pose > 0 else None
        )
        self.attn = DiagonalTemporalAttention(self.num_concepts)
        self.gamma = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.delta = nn.Parameter(torch.zeros(1, 1, self.num_concepts))
        self.cls_head = nn.Linear(self.num_concepts, self.num_classes)

        if self.pairwise_rank > 0:
            self.pair_V: nn.Parameter | None = nn.Parameter(torch.empty(self.num_concepts, self.pairwise_rank))
            self.pair_U: nn.Parameter | None = nn.Parameter(torch.empty(self.num_classes, self.pairwise_rank))
            nn.init.trunc_normal_(self.pair_V, std=0.15)
            nn.init.trunc_normal_(self.pair_U, std=0.02)
        else:
            self.pair_V = None
            self.pair_U = None

        if learn_tau:
            self.log_tau = nn.Parameter(torch.tensor(math.log(max(init_tau, 1e-3)), dtype=torch.float32))
        else:
            self.register_buffer("log_tau", torch.tensor(math.log(max(init_tau, 1e-3)), dtype=torch.float32))

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(0.1, 10.0)

    def branch_gates(self) -> tuple[float, float]:
        g_t = float(self.log_gate_text.exp().clamp(0.2, 3.0).item()) if self.log_gate_text is not None else 1.0
        g_g = float(self.log_gate_geo.exp().clamp(0.2, 3.0).item()) if self.log_gate_geo is not None else 1.0
        return (g_t, g_g)

    def body_gate(self) -> float | None:
        if self.log_gate_body is None:
            return None
        return float(self.log_gate_body.exp().clamp(0.2, 3.0).item())

    def pose_gate(self) -> float | None:
        if self.log_gate_pose is None:
            return None
        return float(self.log_gate_pose.exp().clamp(0.2, 3.0).item())

    def all_gates(self) -> dict[str, float]:
        g_t, g_g = self.branch_gates()
        out = {"g_text": round(g_t, 4), "g_geo": round(g_g, 4)}
        g_b = self.body_gate()
        if g_b is not None:
            out["g_body"] = round(g_b, 4)
        g_p = self.pose_gate()
        if g_p is not None:
            out["g_pose"] = round(g_p, 4)
        return out

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # x: (B, T, C)
        B, T, _ = x.shape
        if mask is None:
            mask = torch.ones((B, T), device=x.device, dtype=x.dtype)

        # Apply learnable per-branch scalar gates cleanly without in-place mutation
        text_end = self.split_idx if self.split_idx is not None else self.pose_start
        parts: list[torch.Tensor] = []
        if self.has_body_gate and self.log_gate_body is not None and self.log_gate_text is not None:
            g_f = self.log_gate_text.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            g_b = self.log_gate_body.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            scale_t = torch.where(self.text_body_mask_buf, g_b, g_f).view(1, 1, -1)
            parts.append(x[..., :text_end] * scale_t)
        elif self.split_idx is not None and self.log_gate_text is not None:
            g_t = self.log_gate_text.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            parts.append(x[..., :text_end] * g_t)
        else:
            parts.append(x[..., :text_end])

        if self.split_idx is not None and self.log_gate_geo is not None:
            g_g = self.log_gate_geo.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            parts.append(x[..., self.split_idx : self.pose_start] * g_g)
        elif text_end < self.pose_start:
            parts.append(x[..., text_end : self.pose_start])

        if self.num_pose > 0:
            if self.log_gate_pose is not None:
                g_p = self.log_gate_pose.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
                parts.append(x[..., self.pose_start :] * g_p)
            else:
                parts.append(x[..., self.pose_start :])

        x_gated = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]

        h, attn = self.attn(x_gated, mask=mask)
        z = F.softplus(self.gamma * h + self.delta) * mask.unsqueeze(-1)  # (B, T, C) >= 0
        z_cls = self.concept_drop(z) if self.concept_drop is not None else z

        logits_t = self.cls_head(z_cls)  # (B, T, K)
        if self.pairwise_rank > 0 and self.pair_V is not None and self.pair_U is not None:
            z_f = z_cls.float()
            v_f = self.pair_V.float()
            u_f = self.pair_U.float()
            zv = torch.matmul(z_f, v_f)
            z2v2 = torch.matmul(z_f.pow(2), v_f.pow(2))
            phi = 0.5 * (zv.pow(2) - z2v2) / self._pair_scale  # exact sum_{i<j} V_{ir} V_{jr} z_i z_j / sqrt(C)
            logits_pair_t = torch.matmul(phi, u_f.t())
            logits_t = logits_t + logits_pair_t.to(dtype=logits_t.dtype)

        tau = self.tau
        masked_logits_t = logits_t.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        logits = tau * torch.logsumexp(masked_logits_t / tau, dim=1)  # (B, K)
        pi_t = F.softmax(masked_logits_t / tau, dim=1)  # (B, T, K)
        return {
            "logits": logits,
            "logits_t": logits_t,
            "z": z,
            "pi_t": pi_t,
            "attn": attn,
            "tau": tau,
        }

    def l1_weight_penalty(self) -> torch.Tensor:
        return self.cls_head.weight.abs().sum()

    def l1_pair_penalty(self) -> torch.Tensor:
        if self.pairwise_rank <= 0 or self.pair_V is None or self.pair_U is None:
            return torch.tensor(0.0, device=self.cls_head.weight.device)
        return self.pair_V.abs().sum() + self.pair_U.abs().sum()

    def sparse_act_penalty(self, z: torch.Tensor) -> torch.Tensor:
        return z.abs().mean()

    @torch.no_grad()
    def explain(
        self,
        z: torch.Tensor,
        pi_t: torch.Tensor,
        target_classes: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute exact local `a_{t,c}^{(k)}`, global `a_c^{(k)}`, and (if enabled) exact pairwise `a_{i,j}^{(k)}`."""
        w = self.cls_head.weight[target_classes]  # (B, C)
        local_attr = z * w.unsqueeze(1)           # (B, T, C)
        idx = target_classes.view(-1, 1, 1).expand(-1, pi_t.shape[1], 1)
        pi_sel = pi_t.gather(dim=2, index=idx)    # (B, T, 1)
        global_attr = (local_attr * pi_sel).sum(dim=1)  # (B, C)
        res: dict[str, torch.Tensor] = {
            "local_attr": local_attr,
            "global_attr": global_attr,
            "pi_t_sel": pi_sel.squeeze(-1),
        }
        if self.pairwise_rank > 0 and self.pair_V is not None and self.pair_U is not None:
            u_sel = self.pair_U[target_classes].float()  # (B, R)
            v_f = self.pair_V.float()                    # (C, R)
            m_mat = torch.einsum("br,ir,jr->bij", u_sel, v_f, v_f) / self._pair_scale  # (B, C, C)
            q_mat = torch.einsum("bt,bti,btj->bij", pi_sel.squeeze(-1).float(), z.float(), z.float())  # (B, C, C)
            res["pair_attr"] = torch.triu(m_mat * q_mat, diagonal=1)  # (B, C, C) strictly i < j
        return res


class ResidualVisualHead(nn.Module):
    """Compact, strongly L2-regularized Residual Head (PCBM-h / Residual CBM) over visual embeddings.

    Starts near-zero at Stage 3 init so predictions remain anchored on the interpretable Concept Bottleneck,
    using the residual stream strictly to capture irreducible micro-visual cues beyond the concept vocabulary.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        num_classes: int = 4,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.proj = nn.Linear(self.in_dim, self.hidden_dim)
        self.norm = nn.LayerNorm(self.hidden_dim)
        self.drop = nn.Dropout(float(dropout)) if dropout > 0.0 else nn.Identity()
        self.attn = nn.Linear(self.hidden_dim, 1)
        self.out = nn.Linear(self.hidden_dim, self.num_classes, bias=False)
        # Near-zero init so Stage 3 begins cleanly at the pure-concept Stage 2 operating point
        nn.init.normal_(self.out.weight, mean=0.0, std=1e-3)

    def forward(self, x_vis: torch.Tensor, x_body: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        xf = F.normalize(x_vis.float(), dim=-1, eps=1e-6)
        if x_body is not None:
            xb = F.normalize(x_body.float(), dim=-1, eps=1e-6)
            h_in = torch.cat([xf, xb], dim=-1)
        else:
            h_in = xf
        h = self.drop(F.gelu(self.norm(self.proj(h_in))))  # (B, T_w, R)
        w_t = torch.softmax(self.attn(h), dim=1)           # (B, T_w, 1)
        h_pool = (h * w_t).sum(dim=1)                      # (B, R)
        res_logits = self.out(h_pool)                      # (B, num_classes)
        return {
            "residual_logits": res_logits,
            "residual_attn": w_t.squeeze(-1),
        }

    def l2_activation_penalty(self, residual_logits: torch.Tensor) -> torch.Tensor:
        """Mean squared L2 norm of residual logits to keep explanation anchored in concepts."""
        return residual_logits.float().pow(2).mean()


@dataclass
class EngageCLIPConceptConfig:
    visual: EngageCLIPVisualConfig
    num_text: int
    num_geo: int
    num_classes: int = 4
    mode: str = "rgb"             # "rgb" | "hybrid" | "text_only" | "geo_only"
    init_tau: float = 1.0
    learn_tau: bool = True
    motif_pose: bool = False      # append 5 continuous `[Pose]` concepts (RGB-predicted yaw/pitch/roll/EAR/MAR) to MoTIF
    num_pose: int = 5
    use_miss_cue: bool = False    # append 6th continuous `[Pose] face_absent_ratio` (RGB-predicted R_miss) to MoTIF
    text_body_mask: tuple[bool, ...] | None = None
    vis_dropout: float = 0.0
    concept_dropout: float = 0.0
    pairwise_rank: int = 0
    residual_dim: int = 0         # >0 enables principled L2-regularized Residual CBM head (v5.1)
    res_dropout: float = 0.30


class EngageCLIPConceptModel(nn.Module):
    """Full pipeline: EngageCLIP Visual Branch (+ optional Body Stream) -> Disentangled Bottleneck -> MoTIF Head."""

    def __init__(self, cfg: EngageCLIPConceptConfig, clip_model: Any | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_body = bool(cfg.visual.use_body)
        self.visual_branch = EngageCLIPVisualBranch(cfg.visual, clip_model=clip_model)

        active_body_mask = cfg.text_body_mask if self.use_body else None
        self.use_miss_cue = bool(cfg.use_miss_cue)
        self.bottleneck = DisentangledConceptBottleneck(
            embed_dim=self.visual_branch.embed_dim,
            num_text=cfg.num_text,
            num_geo=cfg.num_geo,
            num_pose_aux=cfg.num_pose,
            text_body_mask=active_body_mask,
            use_miss_aux=self.use_miss_cue,
            vis_dropout=cfg.vis_dropout,
        )

        if cfg.mode == "text_only":
            c_total = cfg.num_text
            split_idx = None
        elif cfg.mode == "geo_only":
            c_total = cfg.num_geo
            split_idx = None
        else:  # "rgb" or "hybrid"
            c_total = cfg.num_text + cfg.num_geo
            split_idx = cfg.num_text if (cfg.num_text > 0 and cfg.num_geo > 0) else None

        self.use_motif_pose = bool(cfg.motif_pose) and cfg.num_pose > 0
        n_pose = (int(cfg.num_pose) if self.use_motif_pose else 0) + (1 if self.use_miss_cue else 0)
        motif_body_mask = active_body_mask if (cfg.mode in ("rgb", "hybrid", "text_only")) else None
        self.motif_head = MoTIFTemporalHead(
            num_concepts=c_total + n_pose,
            num_classes=cfg.num_classes,
            init_tau=cfg.init_tau,
            learn_tau=cfg.learn_tau,
            split_idx=split_idx,
            num_pose=n_pose,
            text_body_mask=motif_body_mask,
            concept_dropout=cfg.concept_dropout,
            pairwise_rank=cfg.pairwise_rank,
        )
        self.residual_dim = int(cfg.residual_dim)
        res_in_dim = self.visual_branch.embed_dim * (2 if self.use_body else 1)
        self.residual_head: ResidualVisualHead | None = (
            ResidualVisualHead(
                in_dim=res_in_dim,
                hidden_dim=self.residual_dim,
                num_classes=cfg.num_classes,
                dropout=cfg.res_dropout,
            )
            if self.residual_dim > 0
            else None
        )

    def _assemble_concept_sequence(
        self,
        bn_out: dict[str, torch.Tensor | None],
        geo_direct: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.cfg.mode in ("rgb", "hybrid", "text_only") and self.cfg.num_text > 0:
            t_raw = bn_out["text_raw"]
            assert t_raw is not None
            t_norm = (t_raw - self.bottleneck.text_mean) / self.bottleneck.text_std
            parts.append(t_norm)

        if self.cfg.mode in ("rgb", "hybrid", "geo_only") and self.cfg.num_geo > 0:
            if self.cfg.mode == "hybrid" and geo_direct is not None:
                g_src = geo_direct
            else:
                g_src = bn_out["geo_probs"]
                assert g_src is not None
            g_norm = (g_src - self.bottleneck.geo_mean) / self.bottleneck.geo_std
            parts.append(g_norm)

        if self.use_motif_pose:
            p_raw = bn_out["pose_aux"]
            assert p_raw is not None
            parts.append((p_raw - self.bottleneck.pose_mean) / self.bottleneck.pose_std)

        if self.use_miss_cue:
            m_prob = bn_out["miss_probs"]
            assert m_prob is not None
            parts.append((m_prob - self.bottleneck.miss_mean) / self.bottleneck.miss_std)

        return torch.cat(parts, dim=-1)

    def forward(
        self,
        frames: torch.Tensor,
        frames_body: torch.Tensor | None = None,
        geo_direct: torch.Tensor | None = None,
        run_stage2: bool = True,
        use_residual: bool = True,
    ) -> dict[str, Any]:
        x_vis = self.visual_branch.encode_video_windows(frames, num_windows=self.cfg.visual.num_windows)
        if self.use_body and frames_body is not None:
            x_body: torch.Tensor | None = self.visual_branch.encode_body_windows(
                frames_body, num_windows=self.cfg.visual.num_windows
            )
        else:
            x_body = None
        bn_out = self.bottleneck(x_vis, x_body=x_body)
        out: dict[str, Any] = {
            "x_vis": x_vis,
            "x_body": x_body,
            "text_raw": bn_out["text_raw"],
            "geo_logits": bn_out["geo_logits"],
            "geo_probs": bn_out["geo_probs"],
            "pose_aux": bn_out["pose_aux"],
            "miss_logits": bn_out["miss_logits"],
            "miss_probs": bn_out["miss_probs"],
        }
        if run_stage2:
            c_seq = self._assemble_concept_sequence(bn_out, geo_direct=geo_direct)
            m_out = self.motif_head(c_seq)
            out.update(m_out)
            out["concept_seq"] = c_seq
            out["concept_logits"] = m_out["logits"]
            if self.residual_head is not None and use_residual:
                r_out = self.residual_head(x_vis, x_body=x_body)
                out["residual_logits"] = r_out["residual_logits"]
                out["residual_attn"] = r_out["residual_attn"]
                out["logits"] = m_out["logits"] + r_out["residual_logits"]
            else:
                out["residual_logits"] = None
        return out

    def set_stage(self, stage: int) -> None:
        """Toggle trainable params: Stage 1 (Visual+Bottleneck), Stage 2 (MoTIF only), Stage 3 (Joint + optional Residual)."""
        if stage == 3:
            self.visual_branch.apply_vit_freeze_policy()
            for p in self.bottleneck.parameters():
                p.requires_grad = True
            for p in self.motif_head.parameters():
                p.requires_grad = True
            if self.residual_head is not None:
                for p in self.residual_head.parameters():
                    p.requires_grad = True
            return
        if stage == 1:
            self.visual_branch.apply_vit_freeze_policy()
            for p in self.bottleneck.parameters():
                p.requires_grad = True
            for p in self.motif_head.parameters():
                p.requires_grad = False
            if self.residual_head is not None:
                for p in self.residual_head.parameters():
                    p.requires_grad = False
        elif stage == 2:
            for p in self.visual_branch.parameters():
                p.requires_grad = False
            for p in self.bottleneck.parameters():
                p.requires_grad = False
            for p in self.motif_head.parameters():
                p.requires_grad = True
            if self.residual_head is not None:
                for p in self.residual_head.parameters():
                    p.requires_grad = False
        else:
            raise ValueError(f"stage must be 1, 2 or 3, got {stage}")

    def _is_vit_param(self, target_p: nn.Parameter) -> bool:
        for vp in self.visual_branch.visual.parameters():
            if vp is target_p:
                return True
        return False

    def get_stage1_param_groups(
        self,
        lr_vision: float = 1e-5,
        lr_temporal: float = 1e-3,
        lr_prompts: float = 1e-3,
        lr_proj: float = 1e-3,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        groups = self.visual_branch.get_param_groups(
            lr_vision=lr_vision,
            lr_temporal=lr_temporal,
            lr_prompts=lr_prompts,
            weight_decay=weight_decay,
        )
        proj_wd = [p for n, p in self.bottleneck.named_parameters() if p.requires_grad and "bias" not in n]
        proj_nowd = [p for n, p in self.bottleneck.named_parameters() if p.requires_grad and "bias" in n]
        if proj_wd:
            groups.append({"params": proj_wd, "lr": lr_proj, "base_lr": lr_proj, "weight_decay": min(weight_decay, 1e-4), "group": "proj_wd"})
        if proj_nowd:
            groups.append({"params": proj_nowd, "lr": lr_proj, "base_lr": lr_proj, "weight_decay": 0.0, "group": "proj_nowd"})
        return groups

    def get_stage3_param_groups(
        self,
        lr_vision: float = 5e-6,
        lr_temporal: float = 4e-5,
        lr_prompts: float = 1e-4,
        lr_proj: float = 5e-4,
        lr_motif: float = 1.5e-3,
        lr_res: float = 1e-3,
        weight_decay: float = 1e-2,
        res_weight_decay: float = 5e-2,
    ) -> list[dict[str, Any]]:
        """Joint CBM fine-tuning groups (Visual + Bottleneck + MoTIF + optional Residual) with gentle learning rates."""
        groups = self.get_stage1_param_groups(
            lr_vision=lr_vision, lr_temporal=lr_temporal, lr_prompts=lr_prompts, lr_proj=lr_proj, weight_decay=weight_decay
        )
        groups.extend(self.get_stage2_param_groups(lr_motif=lr_motif))
        if self.residual_head is not None:
            res_wd = [
                p for n, p in self.residual_head.named_parameters()
                if p.requires_grad and "bias" not in n and "norm" not in n
            ]
            res_nowd = [
                p for n, p in self.residual_head.named_parameters()
                if p.requires_grad and ("bias" in n or "norm" in n)
            ]
            if res_wd:
                groups.append({"params": res_wd, "lr": lr_res, "base_lr": lr_res, "weight_decay": res_weight_decay, "group": "res_wd"})
            if res_nowd:
                groups.append({"params": res_nowd, "lr": lr_res, "base_lr": lr_res, "weight_decay": 0.0, "group": "res_nowd"})
        return groups

    def get_stage2_param_groups(self, lr_motif: float = 5e-3, weight_decay: float = 1e-4) -> list[dict[str, Any]]:
        wd_p = [p for n, p in self.motif_head.named_parameters() if p.requires_grad and "weight" in n]
        nowd_p = [p for n, p in self.motif_head.named_parameters() if p.requires_grad and "weight" not in n]
        groups: list[dict[str, Any]] = []
        if wd_p:
            groups.append({"params": wd_p, "lr": lr_motif, "base_lr": lr_motif, "weight_decay": weight_decay, "group": "motif_wd"})
        if nowd_p:
            groups.append({"params": nowd_p, "lr": lr_motif, "base_lr": lr_motif, "weight_decay": 0.0, "group": "motif_nowd"})
        return groups
