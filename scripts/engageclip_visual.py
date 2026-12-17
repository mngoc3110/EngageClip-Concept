"""EngageCLIP Visual Backbone (CLIP ViT-B/32 + CTA/IIA + VPLM + MIT).

Adapted cleanly from `engageclip-repro/scripts/engageclip_model.py` so the
proposed Concept Bottleneck preserves 100% of EngageCLIP's visual architecture,
differing only by pooling into `T = 5` temporal windows (`X_vis ∈ R^{B×5×512}`)
instead of collapsing the full clip before concept projection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import clip as openai_clip
except ImportError as exc:  # pragma: no cover
    openai_clip = None
    _CLIP_IMPORT_ERR = exc
else:
    _CLIP_IMPORT_ERR = None


def load_clip_backbone(
    backbone: str = "ViT-B-32",
    pretrained: str = "openai",
    device: str | torch.device = "cpu",
) -> tuple[Any, Any]:
    """Load CLIP ViT backbone and tokenizer cleanly across naming variants."""
    if openai_clip is None:
        raise ImportError(
            "OpenAI `clip` package is required (`pip install git+https://github.com/openai/CLIP.git`)."
        ) from _CLIP_IMPORT_ERR
    model_name = backbone.replace("ViT-B-32", "ViT-B/32").replace("ViT-B-16", "ViT-B/16").replace("ViT-L-14", "ViT-L/14")
    clip_model, _ = openai_clip.load(model_name, device=device, jit=False)
    clip_model = clip_model.float()
    if not hasattr(clip_model.visual.transformer, "batch_first"):
        clip_model.visual.transformer.batch_first = False
    return clip_model, openai_clip.tokenize


def _interpolate_temporal_param(param: torch.Tensor, target_t: int, dim: int) -> torch.Tensor:
    cur_t = param.shape[dim]
    if cur_t == target_t:
        return param
    perm = [i for i in range(param.ndim) if i != dim] + [dim]
    flat = param.permute(*perm).reshape(-1, 1, cur_t)
    resized = F.interpolate(flat, size=target_t, mode="linear", align_corners=False)
    out_shape = [param.shape[i] for i in perm[:-1]] + [target_t]
    inv_perm = [perm.index(i) for i in range(param.ndim)]
    return resized.reshape(*out_shape).permute(*inv_perm)


@dataclass
class EngageCLIPVisualConfig:
    backbone: str = "ViT-B-32"
    pretrained: str = "openai"
    num_frames: int = 20
    num_windows: int = 5
    num_global_prompts: int = 10
    vit_mode: str = "frozen"       # "frozen" | "last2" | "last4" | "full" (unfrozen layers use lr_vision=1e-5)
    local_cond: str = "proj"       # "proj" (Vita-CLIP cls_proj) or "raw"
    use_temporal: bool = True      # Multiframe Integration Transformer (MIT)
    use_vplm: bool = True          # LFP + GVP
    use_local_prompts: bool = True
    use_global_prompts: bool = True
    cta_heads: int = 12
    temporal_heads: int = 8
    temporal_layers: int = 1
    use_body: bool = False         # V5 Dual-Stream: shared CLIP ViT-B/32 + lightweight body MIT head
    body_temporal_layers: int = 2


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class CrossFrameMessageBlock(nn.Module):
    """CTA (EngageCLIP Eq. 5): `m_hat = m + MHSA(LN(m))`."""

    def __init__(self, width: int, num_heads: int = 12) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(width)
        self.cta = nn.MultiheadAttention(width, num_heads, batch_first=True)

    def forward(self, msg: torch.Tensor) -> torch.Tensor:
        m = self.ln(msg)
        return msg + self.cta(m, m, m, need_weights=False)[0]


class _MITBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ln_2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = QuickGELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n1 = self.ln_1(x)
        x = x + self.attn(n1, n1, n1, need_weights=False)[0]
        return x + self.fc2(self.act(self.fc1(self.ln_2(x))))


class MultiframeIntegrationTransformer(nn.Module):
    """MIT (Eq. 4) returning either sequence `(B, T, D')` or clip-mean `(B, D')`."""

    def __init__(
        self,
        embed_dim: int = 512,
        num_frames: int = 20,
        num_heads: int = 8,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.empty(1, num_frames, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([_MITBlock(embed_dim, num_heads) for _ in range(num_layers)])
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_seq: bool = False) -> torch.Tensor:
        ori_x = x
        pos = _interpolate_temporal_param(self.pos_embed, x.shape[1], dim=1).to(dtype=x.dtype, device=x.device)
        h = x + pos
        for blk in self.blocks:
            h = blk(h)
        seq = h + ori_x
        return seq if return_seq else seq.mean(dim=1)


class EngageCLIPVisualBranch(nn.Module):
    """EngageCLIP video encoder returning `T` temporal window features `(B, T_win, D')`."""

    def __init__(self, cfg: EngageCLIPVisualConfig | None = None, clip_model: Any | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EngageCLIPVisualConfig()
        if clip_model is None:
            clip_model, _ = load_clip_backbone(self.cfg.backbone, self.cfg.pretrained, device="cpu")

        self.visual = clip_model.visual
        self.vision_width = int(self.visual.conv1.out_channels)
        self.embed_dim = int(self.visual.proj.shape[1]) if self.visual.proj is not None else self.vision_width
        self.num_layers = len(self.visual.transformer.resblocks)

        # Temporal embedding across frames
        if self.cfg.use_temporal:
            self.time_embed = nn.Parameter(torch.empty(1, self.cfg.num_frames, 1, self.vision_width))
            nn.init.normal_(self.time_embed, std=0.02)
            self.temporal_head: MultiframeIntegrationTransformer | None = MultiframeIntegrationTransformer(
                embed_dim=self.embed_dim,
                num_frames=self.cfg.num_frames,
                num_heads=self.cfg.temporal_heads,
                num_layers=self.cfg.temporal_layers,
            )
        else:
            self.time_embed = None
            self.temporal_head = None

        # Optional V5 Upper-Body temporal head (shares `self.visual` ViT-B/32 without extra CTA/VPLM tokens)
        if self.cfg.use_body:
            self.body_temporal_head: MultiframeIntegrationTransformer | None = MultiframeIntegrationTransformer(
                embed_dim=self.embed_dim,
                num_frames=self.cfg.num_frames,
                num_heads=self.cfg.temporal_heads,
                num_layers=max(int(self.cfg.body_temporal_layers), 1),
            )
        else:
            self.body_temporal_head = None

        # Cross-frame message token + VPLM (LFP + GVP)
        self.cta_blocks: nn.ModuleList | None = None
        self.cls_proj: nn.ModuleList | None = None
        self.local_prompts: nn.ParameterList | None = None
        self.global_prompts: nn.ParameterList | None = None

        if self.cfg.use_vplm:
            need_proj = self.cfg.use_temporal or (self.cfg.use_local_prompts and self.cfg.local_cond == "proj")
            if need_proj:
                self.cls_proj = nn.ModuleList([
                    nn.Linear(self.vision_width, self.vision_width) for _ in range(self.num_layers)
                ])
                for m in self.cls_proj:
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    nn.init.zeros_(m.bias)
            if self.cfg.use_temporal:
                self.cta_blocks = nn.ModuleList([
                    CrossFrameMessageBlock(self.vision_width, num_heads=self.cfg.cta_heads)
                    for _ in range(self.num_layers)
                ])
            if self.cfg.use_local_prompts:
                self.local_prompts = nn.ParameterList([
                    nn.Parameter(torch.empty(self.cfg.num_frames, self.vision_width))
                    for _ in range(self.num_layers)
                ])
                for p in self.local_prompts:
                    nn.init.trunc_normal_(p, std=0.02)
            if self.cfg.use_global_prompts and self.cfg.num_global_prompts > 0:
                self.global_prompts = nn.ParameterList([
                    nn.Parameter(torch.empty(self.cfg.num_global_prompts, self.vision_width))
                    for _ in range(self.num_layers)
                ])
                for p in self.global_prompts:
                    nn.init.trunc_normal_(p, std=0.02)

        self.apply_vit_freeze_policy()

    def apply_vit_freeze_policy(self) -> None:
        """Apply `vit_mode` ('frozen', 'last2', 'last4', 'last<k>', 'full') cleanly."""
        for p in self.parameters():
            p.requires_grad = True

        mode = str(self.cfg.vit_mode).strip().lower()
        if mode == "frozen":
            for p in self.visual.parameters():
                p.requires_grad = False
        elif mode == "full":
            for p in self.visual.parameters():
                p.requires_grad = True
        elif mode.startswith("last"):
            try:
                k = int(mode[4:])
            except ValueError as exc:
                raise ValueError(f"Unsupported vit_mode={self.cfg.vit_mode!r}") from exc
            if k <= 0 or k > self.num_layers:
                raise ValueError(f"Invalid last<k> vit_mode={self.cfg.vit_mode!r} for num_layers={self.num_layers}")
            for p in self.visual.parameters():
                p.requires_grad = False
            for blk in self.visual.transformer.resblocks[-k:]:
                for p in blk.parameters():
                    p.requires_grad = True
            if hasattr(self.visual, "ln_post") and self.visual.ln_post is not None:
                for p in self.visual.ln_post.parameters():
                    p.requires_grad = True
            if getattr(self.visual, "proj", None) is not None:
                if isinstance(self.visual.proj, nn.Parameter):
                    self.visual.proj.requires_grad = True
                elif isinstance(self.visual.proj, nn.Module):
                    for p in self.visual.proj.parameters():
                        p.requires_grad = True
        else:
            raise ValueError(f"Unsupported vit_mode={self.cfg.vit_mode!r}; expected 'frozen', 'last2', 'last4', or 'full'.")

    def _is_block_batch_first(self, block: nn.Module) -> bool:
        attn = getattr(block, "attn", None)
        if attn is not None and hasattr(attn, "batch_first"):
            return bool(attn.batch_first)
        return bool(getattr(self.visual.transformer, "batch_first", False))

    def _run_resblock_attn(self, block: nn.Module, x_nld: torch.Tensor) -> torch.Tensor:
        batch_first = self._is_block_batch_first(block)
        x_in = x_nld if batch_first else x_nld.permute(1, 0, 2)
        n1 = block.ln_1(x_in)
        attn_out = block.attn(n1, n1, n1, need_weights=False)[0]
        if hasattr(block, "ls_1"):
            attn_out = block.ls_1(attn_out)
        out = x_in + attn_out
        return out if batch_first else out.permute(1, 0, 2)

    def _run_resblock_mlp(self, block: nn.Module, x_nld: torch.Tensor) -> torch.Tensor:
        batch_first = self._is_block_batch_first(block)
        x_in = x_nld if batch_first else x_nld.permute(1, 0, 2)
        mlp_out = block.mlp(block.ln_2(x_in))
        if hasattr(block, "ls_2"):
            mlp_out = block.ls_2(mlp_out)
        out = x_in + mlp_out
        return out if batch_first else out.permute(1, 0, 2)

    def encode_frame_sequence(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode `(B, T_f, 3, H, W)` -> contextualized frame embeddings `(B, T_f, D')`."""
        B, T, C, H, W = frames.shape
        x = frames.reshape(B * T, C, H, W)
        x = self.visual.conv1(x)
        x = x.reshape(B * T, self.vision_width, -1).permute(0, 2, 1)
        cls_tok = self.visual.class_embedding.to(x.dtype).view(1, 1, -1).expand(B * T, 1, -1)
        x = torch.cat([cls_tok, x], dim=1)
        x = x + self.visual.positional_embedding.to(x.dtype).unsqueeze(0)
        if self.time_embed is not None:
            te = _interpolate_temporal_param(self.time_embed, T, dim=1).to(dtype=x.dtype, device=x.device)
            x = (x.reshape(B, T, -1, self.vision_width) + te).reshape(B * T, -1, self.vision_width)
        x = self.visual.ln_pre(x)

        num_base_tokens = x.shape[1]
        for l_idx, block in enumerate(self.visual.transformer.resblocks):
            cls_prev = x[:, 0, :].reshape(B, T, self.vision_width)
            extras: list[torch.Tensor] = []

            msg = self.cls_proj[l_idx](cls_prev) if self.cls_proj is not None else None
            if self.cta_blocks is not None and msg is not None:
                msg_hat = self.cta_blocks[l_idx](msg)
                extras.append(msg_hat.reshape(B * T, 1, self.vision_width))

            if self.local_prompts is not None:
                l_base = _interpolate_temporal_param(self.local_prompts[l_idx], T, dim=0)
                cond = msg if (self.cfg.local_cond == "proj" and msg is not None) else cls_prev
                l_all = l_base.unsqueeze(0) + cond
                l_tok = l_all.unsqueeze(1).expand(B, T, T, self.vision_width).reshape(B * T, T, self.vision_width)
                extras.append(l_tok)

            if self.global_prompts is not None:
                g_tok = self.global_prompts[l_idx].unsqueeze(0).expand(B * T, -1, -1)
                extras.append(g_tok)

            if extras:
                x_cat = torch.cat([x, *extras], dim=1)
                x_cat = self._run_resblock_attn(block, x_cat)
                x = x_cat[:, :num_base_tokens, :]
            else:
                x = self._run_resblock_attn(block, x)
            x = self._run_resblock_mlp(block, x)

        cls_post = self.visual.ln_post(x[:, 0, :])
        if self.visual.proj is not None:
            h_cls = cls_post @ self.visual.proj.to(cls_post.dtype)
        else:
            h_cls = cls_post
        h_cls = h_cls.reshape(B, T, self.embed_dim)

        if self.temporal_head is not None:
            return self.temporal_head(h_cls, return_seq=True)
        return h_cls

    def _first_trainable_vit_block(self) -> int:
        stem_params = [
            self.visual.conv1.weight,
            self.visual.class_embedding,
            self.visual.positional_embedding,
            *self.visual.ln_pre.parameters(),
        ]
        if any(p.requires_grad for p in stem_params):
            return 0
        for idx, blk in enumerate(self.visual.transformer.resblocks):
            if any(p.requires_grad for p in blk.parameters()):
                return idx
        return self.num_layers

    def encode_body_sequence(self, frames_body: torch.Tensor) -> torch.Tensor:
        """Encode upper-body `(B, T_f, 3, H, W)` through shared ViT-B/32 (50 tokens/frame) + body MIT head."""
        B, T, C, H, W = frames_body.shape
        first_grad_idx = self._first_trainable_vit_block()
        use_prefix_nograd = (not frames_body.requires_grad) and (first_grad_idx > 0)

        def _run_stem_and_prefix(inp: torch.Tensor) -> torch.Tensor:
            x0 = inp.reshape(B * T, C, H, W)
            x0 = self.visual.conv1(x0)
            x0 = x0.reshape(B * T, self.vision_width, -1).permute(0, 2, 1)
            cls_tok = self.visual.class_embedding.to(x0.dtype).view(1, 1, -1).expand(B * T, 1, -1)
            x0 = torch.cat([cls_tok, x0], dim=1)
            x0 = x0 + self.visual.positional_embedding.to(x0.dtype).unsqueeze(0)
            x0 = self.visual.ln_pre(x0)
            for l_idx in range(first_grad_idx):
                blk = self.visual.transformer.resblocks[l_idx]
                x0 = self._run_resblock_attn(blk, x0)
                x0 = self._run_resblock_mlp(blk, x0)
            return x0

        if use_prefix_nograd:
            with torch.no_grad():
                x = _run_stem_and_prefix(frames_body)
            x = x.detach()
        else:
            x = _run_stem_and_prefix(frames_body)

        for l_idx in range(first_grad_idx, self.num_layers):
            blk = self.visual.transformer.resblocks[l_idx]
            x = self._run_resblock_attn(blk, x)
            x = self._run_resblock_mlp(blk, x)

        cls_post = self.visual.ln_post(x[:, 0, :])
        if self.visual.proj is not None:
            h_cls = cls_post @ self.visual.proj.to(cls_post.dtype)
        else:
            h_cls = cls_post
        h_cls = h_cls.reshape(B, T, self.embed_dim)

        if self.body_temporal_head is not None:
            return self.body_temporal_head(h_cls, return_seq=True)
        return h_cls

    def encode_body_windows(self, frames_body: torch.Tensor, num_windows: int | None = None) -> torch.Tensor:
        """Pool upper-body frame embeddings `(B, T_f, D')` into `(B, num_windows, D')`."""
        w = int(num_windows or self.cfg.num_windows)
        seq = self.encode_body_sequence(frames_body)  # (B, T_f, D')
        B, T_f, D = seq.shape
        if T_f % w == 0:
            return seq.reshape(B, w, T_f // w, D).mean(dim=2)
        pooled = F.adaptive_avg_pool1d(seq.permute(0, 2, 1), output_size=w)
        return pooled.permute(0, 2, 1)

    def encode_video_windows(self, frames: torch.Tensor, num_windows: int | None = None) -> torch.Tensor:
        """Pool frame embeddings `(B, T_f, D')` into `(B, num_windows, D')`."""
        w = int(num_windows or self.cfg.num_windows)
        seq = self.encode_frame_sequence(frames)  # (B, T_f, D')
        B, T_f, D = seq.shape
        if T_f % w == 0:
            return seq.reshape(B, w, T_f // w, D).mean(dim=2)
        pooled = F.adaptive_avg_pool1d(seq.permute(0, 2, 1), output_size=w)
        return pooled.permute(0, 2, 1)

    def load_from_engageclip_checkpoint(self, ckpt_path: str | Path) -> list[str]:
        """Optionally warm-start visual weights from an `engageclip-repro` checkpoint."""
        ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt.get("model", ckpt)
        own_keys = set(self.state_dict().keys())
        matched = {k: v for k, v in sd.items() if k in own_keys and sd[k].shape == self.state_dict()[k].shape}
        self.load_state_dict(matched, strict=False)
        return sorted(matched.keys())

    def get_param_groups(
        self,
        lr_vision: float = 1e-5,
        lr_temporal: float = 1e-3,
        lr_prompts: float = 1e-3,
        weight_decay: float = 1e-2,
    ) -> list[dict[str, Any]]:
        buckets: dict[tuple[str, bool], list[nn.Parameter]] = {
            ("vision", True): [], ("vision", False): [],
            ("temporal", True): [], ("temporal", False): [],
            ("prompts", True): [], ("prompts", False): [],
        }
        no_decay_kw = ("bias", "ln", "norm", "prompts", "embed", "pos")
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            tier = "vision" if name.startswith("visual.") else ("prompts" if ("prompts" in name or "cls_proj" in name or "cta" in name) else "temporal")
            use_decay = not any(kw in name.lower() for kw in no_decay_kw)
            buckets[(tier, use_decay)].append(p)
        lr_map = {"vision": lr_vision, "temporal": lr_temporal, "prompts": lr_prompts}
        return [
            {"params": params, "lr": lr_map[tier], "base_lr": lr_map[tier], "weight_decay": weight_decay if decay else 0.0, "group": f"{tier}_{'wd' if decay else 'nowd'}"}
            for (tier, decay), params in buckets.items()
            if params
        ]
