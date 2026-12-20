"""Standalone 1-pass deterministic evaluator (NO TTA) for any saved EngageCLIP-Concept checkpoint.

Automatically infers architecture flags (`use_body`, `motif_pose`, `use_miss_cue`, `pairwise_rank`,
`residual_dim`, `vit_mode`) from the checkpoint state_dict, evaluates Validation and/or Test, and
writes full `metrics.json`, `test_predictions.csv`, and `test_explanations_2d.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.engageclip_concept_model import EngageCLIPConceptConfig, EngageCLIPConceptModel
from scripts.engageclip_visual import EngageCLIPVisualConfig
from scripts.train_engageclip_concept import (
    ConceptVideoDataset,
    _active_concept_names,
    _eval_joint,
    _fmt_fid,
    _fmt_gates,
    _resolve_cache_path,
    _scan_existing_npz,
    _select_device,
)


def _infer_arch_from_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    use_body = any(k.startswith("bottleneck.proj_text_body.") or k.startswith("visual_branch.body_temporal_head.") for k in sd)
    use_miss_cue = any(k.startswith("bottleneck.proj_miss_aux.") for k in sd)
    pairwise_rank = int(sd["motif_head.pair_V"].shape[1]) if "motif_head.pair_V" in sd else 0
    residual_dim = int(sd["residual_head.proj.weight"].shape[0]) if "residual_head.proj.weight" in sd else 0
    body_layers = 0
    if use_body:
        layer_ids = {
            int(k.split(".")[3])
            for k in sd
            if k.startswith("visual_branch.body_temporal_head.blocks.") and len(k.split(".")) > 3 and k.split(".")[3].isdigit()
        }
        body_layers = (max(layer_ids) + 1) if layer_ids else 2
    num_text = int(sd["bottleneck.text_mean"].shape[0]) if "bottleneck.text_mean" in sd else 0
    num_geo = int(sd["bottleneck.geo_mean"].shape[0]) if "bottleneck.geo_mean" in sd else 0
    c_motif = int(sd["motif_head.cls_head.weight"].shape[1])
    extra = c_motif - (num_text + num_geo)
    use_motif_pose = extra >= 5
    return {
        "use_body": use_body,
        "body_temporal_layers": body_layers or 2,
        "use_motif_pose": use_motif_pose,
        "use_miss_cue": use_miss_cue,
        "pairwise_rank": pairwise_rank,
        "residual_dim": residual_dim,
        "num_text": num_text,
        "num_geo": num_geo,
        "c_motif": c_motif,
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description="Evaluate a saved EngageCLIP-Concept stage3_best.pt checkpoint (NO TTA)")
    ap.add_argument("--ckpt", type=Path, required=True, help="Path to stage3_best.pt (or stage2_best.pt)")
    ap.add_argument("--faces-root", type=Path, required=True)
    ap.add_argument("--ctx-faces-root", type=Path, default=None)
    ap.add_argument("--concepts-cache", type=Path, required=True)
    ap.add_argument("--split-tag", type=str, required=True, help="e.g. cv5_fold1 or official")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["rgb", "hybrid", "text_only", "geo_only"], default="rgb")
    ap.add_argument("--vit-mode", choices=["frozen", "last2", "last4", "full"], default="last4")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--amp", action="store_true", default=False)
    ap.add_argument("--eval-val", action="store_true", default=False, help="Also re-run Validation split (default: reuse saved val_metrics if present)")
    args = ap.parse_args(argv)

    # Provide default loss-weight attributes expected by _eval_joint
    args.lambda_geo = 5.0
    args.lambda_geo_cos = 0.5
    args.lambda_pose = 0.3
    args.lambda_miss = 0.5
    args.lambda_ortho = 0.1

    device = _select_device()
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    inferred = _infer_arch_from_state_dict(sd)
    args.use_miss_cue = inferred["use_miss_cue"]
    print(f"[EvalCkpt] Loaded {args.ckpt} (ep={ckpt.get('epoch')}, ema={ckpt.get('ema')}) | inferred={inferred}")

    cache_path = _resolve_cache_path(args.concepts_cache, args.split_tag)
    bundle = torch.load(cache_path, map_location="cpu", weights_only=False)
    splits = np.array(bundle["splits"])
    clip_ids = np.array(bundle["clip_ids"])
    labels = np.array(bundle["labels"], dtype=np.int64)
    subjects = np.array(bundle["subjects"])
    s_text = bundle["S_text"].float()
    c_geo = bundle["C_geo"].float()

    has_pose_aux = ("Pose_eye" in bundle) and ("Pose_valid" in bundle)
    pose_eye = bundle["Pose_eye"].float() if has_pose_aux else torch.zeros((len(clip_ids), s_text.shape[1], 5), dtype=torch.float32)
    pose_valid = bundle["Pose_valid"].float() if has_pose_aux else torch.zeros((len(clip_ids), s_text.shape[1]), dtype=torch.float32)
    has_r_miss = "R_miss" in bundle
    r_miss = bundle["R_miss"].float() if has_r_miss else torch.zeros((len(clip_ids), s_text.shape[1]), dtype=torch.float32)

    assert s_text.shape[-1] == inferred["num_text"], f"C_text mismatch: cache={s_text.shape[-1]} vs ckpt={inferred['num_text']}"
    assert c_geo.shape[-1] == inferred["num_geo"], f"C_geo mismatch: cache={c_geo.shape[-1]} vs ckpt={inferred['num_geo']}"

    scopes = list(bundle.get("concept_scopes_text", ["face"] * s_text.shape[-1]))
    raw_body_mask = tuple(sc == "upper_body" for sc in scopes)
    use_body = inferred["use_body"]
    if use_body and args.ctx_faces_root is None:
        raise ValueError("Checkpoint requires Upper-Body stream — pass --ctx-faces-root!")

    faces_dir = args.faces_root / "faces_npz"
    existing_ids = _scan_existing_npz(faces_dir, expected_total=len(clip_ids))
    ctx_faces_dir = (args.ctx_faces_root / "faces_npz") if use_body and args.ctx_faces_root is not None else None
    ctx_existing_ids = _scan_existing_npz(ctx_faces_dir, expected_total=len(clip_ids)) if ctx_faces_dir is not None else None

    vis_cfg = EngageCLIPVisualConfig(
        num_windows=int(bundle.get("num_windows", 5)),
        vit_mode=args.vit_mode,
        use_body=use_body,
        body_temporal_layers=inferred["body_temporal_layers"],
    )
    cfg = EngageCLIPConceptConfig(
        visual=vis_cfg,
        num_text=s_text.shape[-1],
        num_geo=c_geo.shape[-1],
        mode=args.mode,
        motif_pose=inferred["use_motif_pose"],
        use_miss_cue=inferred["use_miss_cue"],
        text_body_mask=raw_body_mask if use_body else None,
        pairwise_rank=inferred["pairwise_rank"],
        residual_dim=inferred["residual_dim"],
    )
    model = EngageCLIPConceptModel(cfg).to(device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Ignore frozen CLIP backbone keys (visual_branch.visual.*) intentionally omitted from _trainable_state_dict
    bad_missing = [k for k in missing if not k.startswith("visual_branch.visual.")]
    assert not bad_missing, f"Unexpected missing keys: {bad_missing}"
    assert not unexpected, f"Unexpected extra keys: {unexpected}"

    concept_names = _active_concept_names(bundle, args.mode, motif_pose=inferred["use_motif_pose"], use_miss_cue=inferred["use_miss_cue"])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    va_m = splits == "Validation"
    te_m = splits == "Test"

    val_m = ckpt.get("val_metrics")
    fid_val = ckpt.get("val_fidelity")
    if args.eval_val or val_m is None:
        ds_va = ConceptVideoDataset(
            clip_ids[va_m].tolist(), labels[va_m].tolist(), subjects[va_m].tolist(),
            s_text[va_m], c_geo[va_m], pose_eye[va_m], pose_valid[va_m], r_miss[va_m],
            faces_dir, is_train=False, existing_ids=existing_ids, ctx_faces_dir=ctx_faces_dir, ctx_existing_ids=ctx_existing_ids,
        )
        dl_va = DataLoader(ds_va, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        val_m, fid_val, df_val, _ = _eval_joint(
            model, dl_va, device, args, has_pose_aux, has_r_miss, desc=f"Eval Val ({args.split_tag})", concept_names=concept_names, collect_details=True
        )
        if df_val is not None:
            df_val.to_csv(args.out_dir / "val_predictions.csv", index=False)

    ds_te = ConceptVideoDataset(
        clip_ids[te_m].tolist(), labels[te_m].tolist(), subjects[te_m].tolist(),
        s_text[te_m], c_geo[te_m], pose_eye[te_m], pose_valid[te_m], r_miss[te_m],
        faces_dir, is_train=False, existing_ids=existing_ids, ctx_faces_dir=ctx_faces_dir, ctx_existing_ids=ctx_existing_ids,
    )
    dl_te = DataLoader(ds_te, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_m, fid_test, df_test, te_exp = _eval_joint(
        model, dl_te, device, args, has_pose_aux, has_r_miss, desc=f"Eval Test ({args.split_tag})", concept_names=concept_names, collect_details=True
    )

    if df_test is not None:
        df_test.to_csv(args.out_dir / "test_predictions.csv", index=False)
    if te_exp is not None:
        (args.out_dir / "test_explanations_2d.json").write_text(json.dumps(te_exp, indent=2, ensure_ascii=False), encoding="utf-8")

    gates = model.motif_head.all_gates()
    summary = {
        "ckpt": str(args.ckpt),
        "protocol": args.split_tag,
        "epoch": ckpt.get("epoch"),
        "ema": ckpt.get("ema"),
        "inferred": inferred,
        "branch_gates": gates,
        "val": val_m,
        "val_fidelity": fid_val,
        "test": test_m,
        "test_fidelity": fid_test,
    }
    (args.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    res_str = (
        f" | con_only={test_m['concept_only_acc_pct']:.2f}%, res_share={test_m['residual_share_pct']:.1f}%"
        if "residual_share_pct" in test_m
        else ""
    )
    print(f"\n=== [{args.split_tag} | ep={ckpt.get('epoch')} | gates=({_fmt_gates(gates)})] ===")
    if val_m is not None:
        print(f"VAL  | Acc={val_m['acc_pct']:.2f}% | F1={val_m['macro_f1']:.4f} | UAR={val_m['uar']:.4f} | QWK={val_m['qwk']:.4f} | MAE={val_m['mae_expected']:.4f} | ECE={val_m['ece']:.4f} | 0<->3={val_m['extreme_jumps_0_3']}")
    print(f"TEST | Acc={test_m['acc_pct']:.2f}%{res_str} | F1={test_m['macro_f1']:.4f} | UAR={test_m['uar']:.4f} | QWK={test_m['qwk']:.4f} | MAE={test_m['mae_expected']:.4f} | ECE={test_m['ece']:.4f} | 0<->3={test_m['extreme_jumps_0_3']}")
    print(f"Test Fidelity: {_fmt_fid(fid_test)}")
    return summary


if __name__ == "__main__":
    main()
