"""Disentangled Concept Bottleneck (Tier 1) + MoTIF Temporal Head (Tier 2).

Combines:
- Tier 0 (Visual Backbone): `EngageCLIPVisualBranch` (`CLIP ViT-B/32 + CTA/IIA + VPLM + MIT`)
  pooled into `T = 5` temporal windows (`X_vis ∈ R^{B × T × 512}`).
- Tier 1 (Disentangled Concept Projection — DANCE / TraCE):
  * Branch 1A (`W_text`): learns text concepts (Object/Context + Action/State pairs/singles)
    via LF-CBM/TraCE cosine-cubed loss against offline CLIP soft targets.
  * Branch 1B (`W_geo`): learns geometric/motion concepts (3-ROI + Head/Eye FINCH clusters)
    via TraCE soft-label BCE against L1-normalized FINCH cluster frequencies.
  * Row-orthogonality penalty `L_ortho` between `W_text` and `W_geo` (TraCE Table 14).
- Tier 2 (Temporal Explainable Aggregation — MoTIF Eq. 2–6):
  * Per-channel `DiagonalTemporalAttention` (strictly no cross-concept mixing).
  * Per-concept affine scale/shift + `Softplus` (>= 0).
  * Sparse linear classifier (`L1` regularized) + temperature `LSE` pooling (`log-sum-exp`).
  * 2D ante-hoc explanation: which concept (`a_{t,c}`) and which 2s window (`π_t`).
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
    # Cosine similarity per active concept vector across batch/windows
    p_norm = p3 / (p3.norm(dim=0, keepdim=True) + eps)
    t_norm = t3 / (t3.norm(dim=0, keepdim=True) + eps)
    cos_per_concept = (p_norm * t_norm).sum(dim=0)
    return 1.0 - cos_per_concept.mean()


def soft_bce_loss(logits: torch.Tensor, soft_target: torch.Tensor) -> torch.Tensor:
    """Soft-label binary cross-entropy loss (TraCE Eq. 8) for L1-normalized FINCH concepts."""
    return F.binary_cross_entropy_with_logits(logits.float(), soft_target.float().clamp(0.0, 1.0))


def row_orthogonality_loss(w_a: torch.Tensor, w_b: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """TraCE Table 14 row-normalized orthogonality penalty `||W_a_hat @ W_b_hat^T||_F^2 / (C_a*C_b)`."""
    wa = w_a.float() / (w_a.float().norm(dim=1, keepdim=True) + eps)
    wb = w_b.float() / (w_b.float().norm(dim=1, keepdim=True) + eps)
    gram = wa @ wb.t()
    return gram.pow(2).mean()


class DisentangledConceptBottleneck(nn.Module):
    """Dual linear concept projections (`W_text`, `W_geo`) + train-only pose aux & scale buffers."""

    def __init__(self, embed_dim: int, num_text: int, num_geo: int, vis_scale: float = 10.0, num_pose_aux: int = 5) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_text = int(num_text)
        self.num_geo = int(num_geo)
        self.vis_scale = float(vis_scale)
        self.num_pose_aux = int(num_pose_aux)

        self.proj_text = nn.Linear(self.embed_dim, self.num_text) if self.num_text > 0 else None
        self.proj_geo = nn.Linear(self.embed_dim, self.num_geo) if self.num_geo > 0 else None
        self.proj_pose_aux = nn.Linear(self.embed_dim, self.num_pose_aux) if self.num_pose_aux > 0 else None

        # Running/fitted Train scale statistics for aligning Z_text and Z_geo into MoTIF
        self.register_buffer("text_mean", torch.zeros(max(self.num_text, 1)))
        self.register_buffer("text_std", torch.ones(max(self.num_text, 1)))
        self.register_buffer("geo_mean", torch.zeros(max(self.num_geo, 1)))
        self.register_buffer("geo_std", torch.ones(max(self.num_geo, 1)))
        self.register_buffer("pose_mean", torch.zeros(max(self.num_pose_aux, 1)))
        self.register_buffer("pose_std", torch.ones(max(self.num_pose_aux, 1)))

        if self.proj_text is not None:
            nn.init.trunc_normal_(self.proj_text.weight, std=0.02)
            nn.init.zeros_(self.proj_text.bias)
        if self.proj_geo is not None:
            nn.init.trunc_normal_(self.proj_geo.weight, std=0.02)
            nn.init.constant_(self.proj_geo.bias, -3.0)
        if self.proj_pose_aux is not None:
            nn.init.trunc_normal_(self.proj_pose_aux.weight, std=0.02)
            nn.init.zeros_(self.proj_pose_aux.bias)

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

    def forward(self, x_vis: torch.Tensor) -> dict[str, torch.Tensor | None]:
        # x_vis: (B, T, D) -> L2-normalize to CLIP unit-sphere before concept projections
        x_norm = F.normalize(x_vis.float(), dim=-1).to(x_vis.dtype) * self.vis_scale
        text_raw = self.proj_text(x_norm) if self.proj_text is not None else None
        geo_logits = self.proj_geo(x_norm) if self.proj_geo is not None else None
        geo_probs = torch.sigmoid(geo_logits) if geo_logits is not None else None
        pose_aux = self.proj_pose_aux(x_norm) if self.proj_pose_aux is not None else None
        return {
            "text_raw": text_raw,
            "geo_logits": geo_logits,
            "geo_probs": geo_probs,
            "pose_aux": pose_aux,
        }

    def ortho_loss(self) -> torch.Tensor:
        if self.proj_text is None or self.proj_geo is None:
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
        # x: (B, T, C)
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
    """MoTIF Tier 2 Head: Diagonal Attention + Affine/Softplus + Sparse Linear + LSE Pooling."""

    def __init__(
        self,
        num_concepts: int,
        num_classes: int = 4,
        init_tau: float = 1.0,
        learn_tau: bool = True,
        split_idx: int | None = None,
        num_pose: int = 0,
    ) -> None:
        super().__init__()
        self.num_concepts = int(num_concepts)
        self.num_classes = int(num_classes)
        # Optional trailing block of continuous `[Pose]` concepts (yaw, pitch, roll, EAR, MAR)
        self.num_pose = int(num_pose) if 0 < int(num_pose) < self.num_concepts else 0
        self.pose_start = self.num_concepts - self.num_pose
        self.split_idx = int(split_idx) if (split_idx is not None and 0 < int(split_idx) < self.pose_start) else None
        if self.split_idx is not None:
            self.log_gate_text = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.log_gate_geo = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        else:
            self.log_gate_text = None
            self.log_gate_geo = None
        self.log_gate_pose = nn.Parameter(torch.tensor(0.0, dtype=torch.float32)) if self.num_pose > 0 else None
        self.attn = DiagonalTemporalAttention(self.num_concepts)
        self.gamma = nn.Parameter(torch.ones(1, 1, self.num_concepts))
        self.delta = nn.Parameter(torch.zeros(1, 1, self.num_concepts))
        self.cls_head = nn.Linear(self.num_concepts, self.num_classes)
        if learn_tau:
            self.log_tau = nn.Parameter(torch.tensor(math.log(max(init_tau, 1e-3)), dtype=torch.float32))
        else:
            self.register_buffer("log_tau", torch.tensor(math.log(max(init_tau, 1e-3)), dtype=torch.float32))

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(0.1, 10.0)

    def branch_gates(self) -> tuple[float, float]:
        if self.split_idx is None or self.log_gate_text is None or self.log_gate_geo is None:
            return (1.0, 1.0)
        return (
            float(self.log_gate_text.exp().clamp(0.2, 3.0).item()),
            float(self.log_gate_geo.exp().clamp(0.2, 3.0).item()),
        )

    def pose_gate(self) -> float | None:
        if self.log_gate_pose is None:
            return None
        return float(self.log_gate_pose.exp().clamp(0.2, 3.0).item())

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # x: (B, T, C)
        B, T, _ = x.shape
        if mask is None:
            mask = torch.ones((B, T), device=x.device, dtype=x.dtype)

        if self.split_idx is not None and self.log_gate_text is not None and self.log_gate_geo is not None:
            g_t = self.log_gate_text.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            g_g = self.log_gate_geo.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            x = torch.cat([x[..., : self.split_idx] * g_t, x[..., self.split_idx : self.pose_start] * g_g, x[..., self.pose_start :]], dim=-1)
        if self.log_gate_pose is not None:
            g_p = self.log_gate_pose.exp().clamp(0.2, 3.0).to(dtype=x.dtype)
            x = torch.cat([x[..., : self.pose_start], x[..., self.pose_start :] * g_p], dim=-1)

        h, attn = self.attn(x, mask=mask)
        z = F.softplus(self.gamma * h + self.delta) * mask.unsqueeze(-1)  # (B, T, C) >= 0

        logits_t = self.cls_head(z)  # (B, T, K)
        tau = self.tau
        masked_logits_t = logits_t.masked_fill(mask.unsqueeze(-1) == 0, -1e4)
        logits = tau * torch.logsumexp(masked_logits_t / tau, dim=1)  # (B, K)

        # Temporal importance weights for explanation (Eq. 6)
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

    def sparse_act_penalty(self, z: torch.Tensor) -> torch.Tensor:
        return z.abs().mean()

    @torch.no_grad()
    def explain(
        self,
        z: torch.Tensor,
        pi_t: torch.Tensor,
        target_classes: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute exact local `a_{t,c}^{(k)}` and global `a_c^{(k)}` attributions (MoTIF Eq. 6)."""
        # z: (B, T, C), pi_t: (B, T, K), cls_head.weight: (K, C)
        w = self.cls_head.weight[target_classes]  # (B, C)
        local_attr = z * w.unsqueeze(1)           # (B, T, C)
        idx = target_classes.view(-1, 1, 1).expand(-1, pi_t.shape[1], 1)
        pi_sel = pi_t.gather(dim=2, index=idx)    # (B, T, 1)
        global_attr = (local_attr * pi_sel).sum(dim=1)  # (B, C)
        return {
            "local_attr": local_attr,
            "global_attr": global_attr,
            "pi_t_sel": pi_sel.squeeze(-1),
        }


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


class EngageCLIPConceptModel(nn.Module):
    """Full pipeline: EngageCLIP Visual Branch -> Disentangled Concept Bottleneck -> MoTIF Head."""

    def __init__(self, cfg: EngageCLIPConceptConfig, clip_model: Any | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.visual_branch = EngageCLIPVisualBranch(cfg.visual, clip_model=clip_model)
        self.bottleneck = DisentangledConceptBottleneck(
            embed_dim=self.visual_branch.embed_dim,
            num_text=cfg.num_text,
            num_geo=cfg.num_geo,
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
        n_pose = int(cfg.num_pose) if self.use_motif_pose else 0
        self.motif_head = MoTIFTemporalHead(
            num_concepts=c_total + n_pose,
            num_classes=cfg.num_classes,
            init_tau=cfg.init_tau,
            learn_tau=cfg.learn_tau,
            split_idx=split_idx,
            num_pose=n_pose,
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

        return torch.cat(parts, dim=-1)

    def forward(
        self,
        frames: torch.Tensor,
        geo_direct: torch.Tensor | None = None,
        run_stage2: bool = True,
    ) -> dict[str, Any]:
        x_vis = self.visual_branch.encode_video_windows(frames, num_windows=self.cfg.visual.num_windows)
        bn_out = self.bottleneck(x_vis)
        out: dict[str, Any] = {
            "x_vis": x_vis,
            "text_raw": bn_out["text_raw"],
            "geo_logits": bn_out["geo_logits"],
            "geo_probs": bn_out["geo_probs"],
            "pose_aux": bn_out["pose_aux"],
        }
        if run_stage2:
            c_seq = self._assemble_concept_sequence(bn_out, geo_direct=geo_direct)
            m_out = self.motif_head(c_seq)
            out.update(m_out)
            out["concept_seq"] = c_seq
        return out

    def set_stage(self, stage: int) -> None:
        """Toggle trainable params: Stage 1 (Visual+Bottleneck), Stage 2 (MoTIF only), Stage 3 (Joint: all)."""
        if stage == 3:
            self.visual_branch.apply_vit_freeze_policy()
            for p in self.bottleneck.parameters():
                p.requires_grad = True
            for p in self.motif_head.parameters():
                p.requires_grad = True
            return
        if stage == 1:
            self.visual_branch.apply_vit_freeze_policy()
            for p in self.bottleneck.parameters():
                p.requires_grad = True
            for p in self.motif_head.parameters():
                p.requires_grad = False
        elif stage == 2:
            for p in self.visual_branch.parameters():
                p.requires_grad = False
            for p in self.bottleneck.parameters():
                p.requires_grad = False
            for p in self.motif_head.parameters():
                p.requires_grad = True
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
        lr_temporal: float = 5e-5,
        lr_prompts: float = 1e-4,
        lr_proj: float = 5e-4,
        lr_motif: float = 1e-3,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        """Joint CBM fine-tuning groups (Visual + Bottleneck + MoTIF) with smaller learning rates."""
        groups = self.get_stage1_param_groups(
            lr_vision=lr_vision, lr_temporal=lr_temporal, lr_prompts=lr_prompts, lr_proj=lr_proj, weight_decay=weight_decay
        )
        groups.extend(self.get_stage2_param_groups(lr_motif=lr_motif))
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
