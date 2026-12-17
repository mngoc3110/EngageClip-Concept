"""Fast Mac/CPU Tier-1 sanity probe on cached `offline_concepts.pt`.

Trains lightweight MoTIF Temporal Head directly on cached `(S_text, C_geo, R_miss)`
concepts under `text_only`, `geo_only`, and `text+geo`, reporting all 6 metrics,
`extreme_jumps_0_3`, and per-subject error reduction on known hard subjects
(`subject_26`, `subject_72`, `subject_117`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

try:
    from scripts.engageclip_concept_model import MoTIFTemporalHead
except ImportError:
    from engageclip_concept_model import MoTIFTemporalHead


def _compute_metrics(logits: np.ndarray, targets: np.ndarray) -> dict[str, float | int]:
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    preds = probs.argmax(axis=1)
    acc = float(accuracy_score(targets, preds) * 100.0)
    f1 = float(f1_score(targets, preds, average="macro", zero_division=0))
    uar = float(recall_score(targets, preds, average="macro", zero_division=0))
    qwk = float(cohen_kappa_score(targets, preds, weights="quadratic"))
    exp_score = (probs * np.arange(probs.shape[1])[None, :]).sum(axis=1)
    mae = float(np.abs(exp_score - targets).mean())

    conf = probs.max(axis=1)
    corr = (preds == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    n = max(len(targets), 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += (m.sum() / n) * abs(corr[m].mean() - conf[m].mean())

    cm = confusion_matrix(targets, preds, labels=list(range(probs.shape[1])))
    jumps = int(cm[0, 3] + cm[3, 0]) if cm.shape == (4, 4) else 0
    return {
        "acc_pct": round(acc, 2),
        "macro_f1": round(f1, 4),
        "uar": round(uar, 4),
        "qwk": round(qwk, 4),
        "mae": round(mae, 4),
        "ece": round(float(ece), 4),
        "jumps_0_3": jumps,
        "cm": cm.tolist(),
    }


def _run_probe(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_va: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    subj_te: np.ndarray,
    concept_names: list[str],
    epochs: int,
    lr: float,
    l1_w: float,
    tag: str,
    seed: int,
    pairwise_rank: int = 0,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    head = MoTIFTemporalHead(
        num_concepts=x_tr.shape[-1],
        num_classes=4,
        init_tau=1.0,
        learn_tau=True,
        pairwise_rank=pairwise_rank,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    dl_tr = DataLoader(TensorDataset(x_tr, y_tr), batch_size=64, shuffle=True)
    best_val_score = -1.0
    best_state = None

    pbar = tqdm(range(1, epochs + 1), desc=f"Probe [{tag}]", leave=False)
    for _ in pbar:
        head.train()
        tot_loss = 0.0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = head(xb)
            loss = (
                F.cross_entropy(out["logits"], yb)
                + l1_w * head.l1_weight_penalty()
                + l1_w * head.l1_pair_penalty()
                + 1e-4 * head.sparse_act_penalty(out["z"])
            )
            loss.backward()
            opt.step()
            tot_loss += float(loss.item()) * len(yb)

        head.eval()
        with torch.no_grad():
            va_logits = head(x_va.to(device))["logits"].cpu().numpy()
        vm = _compute_metrics(va_logits, y_va.numpy())
        score = vm["acc_pct"] + 20.0 * vm["macro_f1"]
        if score > best_val_score:
            best_val_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        pbar.set_postfix(loss=f"{tot_loss/max(len(y_tr),1):.3f}", val_acc=f"{vm['acc_pct']:.1f}%", f1=f"{vm['macro_f1']:.3f}")

    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        va_out = head(x_va.to(device))
        te_out = head(x_te.to(device))
        te_logits = te_out["logits"].cpu().numpy()
        te_preds = te_logits.argmax(axis=1)
        te_y = y_te.numpy()

    val_m = _compute_metrics(va_out["logits"].cpu().numpy(), y_va.numpy())
    test_m = _compute_metrics(te_logits, te_y)

    # Hard subjects diagnostic
    hard_stats = {}
    for prefix in ("subject_26", "subject_72", "subject_117"):
        mask = np.array([str(s).startswith(prefix) for s in subj_te])
        if np.any(mask):
            jumps = int(np.sum(((te_y[mask] == 0) & (te_preds[mask] == 3)) | ((te_y[mask] == 3) & (te_preds[mask] == 0))))
            acc_s = float(np.mean(te_y[mask] == te_preds[mask]) * 100.0)
            hard_stats[prefix] = {"n": int(mask.sum()), "acc_pct": round(acc_s, 1), "jumps_0_3": jumps}

    # Global top weighted concepts per class 0 (Not) & 3 (Highly)
    w = head.cls_head.weight.detach().cpu().numpy()
    top_not = [concept_names[i] for i in np.argsort(-w[0])[:5]] if len(concept_names) >= 5 else concept_names
    top_high = [concept_names[i] for i in np.argsort(-w[3])[:5]] if len(concept_names) >= 5 else concept_names

    return {
        "mode": tag,
        "val": val_m,
        "test": test_m,
        "hard_subjects": hard_stats,
        "top_concepts_not_engaged": top_not,
        "top_concepts_highly_engaged": top_high,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Tier-1 concept ablation probe (Text vs Geo vs Combined)")
    ap.add_argument("--concepts-cache", type=Path, required=True, help="Path to offline_concepts.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=8e-3)
    ap.add_argument("--l1-w", type=float, default=5e-4)
    ap.add_argument("--pairwise-rank", type=int, default=0, help="Optional pairwise FM rank for probe (e.g. 8 for V5)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    print(f"[Sanity] Đang nạp cache {args.concepts_cache} ...")
    bundle = torch.load(args.concepts_cache, map_location="cpu", weights_only=False)
    splits = np.array(bundle["splits"])
    labels = torch.tensor(bundle["labels"], dtype=torch.long)
    subjects = np.array(bundle["subjects"])

    s_text = bundle["S_text"].float()
    c_geo = bundle["C_geo"].float()
    r_miss = bundle["R_miss"].float()
    if r_miss.ndim == 2:
        r_miss = r_miss.unsqueeze(-1)
    geo_all = torch.cat([c_geo, r_miss], dim=-1)

    tr = splits == "Train"
    va = splits == "Validation"
    te = splits == "Test"
    if not (np.any(tr) and np.any(va) and np.any(te)):
        raise RuntimeError(f"Expected Train/Validation/Test splits in cache; got counts={ {k: int((splits==k).sum()) for k in np.unique(splits)} }")

    # Standardize strictly using Train stats
    def norm_split(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_tr = tensor[tr]
        mu = x_tr.mean(dim=(0, 1), keepdim=True)
        sd = x_tr.std(dim=(0, 1), unbiased=False, keepdim=True).clamp_min(1e-4)
        return (x_tr - mu) / sd, (tensor[va] - mu) / sd, (tensor[te] - mu) / sd

    xt_tr, xt_va, xt_te = norm_split(s_text)
    xg_tr, xg_va, xg_te = norm_split(geo_all)
    xc_tr = torch.cat([xt_tr, xg_tr], dim=-1)
    xc_va = torch.cat([xt_va, xg_va], dim=-1)
    xc_te = torch.cat([xt_te, xg_te], dim=-1)

    t_names = list(bundle["concept_names_text"])
    t_scopes = list(bundle.get("concept_scopes_text", ["face"] * len(t_names)))
    g_names = list(bundle["concept_names_geo"]) + ["geo:missing_face_ratio"]

    mode_specs: list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]] = []
    body_idx = [i for i, sc in enumerate(t_scopes) if sc == "upper_body"]
    face_idx = [i for i, sc in enumerate(t_scopes) if sc != "upper_body"]
    if body_idx and face_idx:
        mode_specs.append(("text_face", xt_tr[:, :, face_idx], xt_va[:, :, face_idx], xt_te[:, :, face_idx], [t_names[i] for i in face_idx]))
        mode_specs.append(("text_body", xt_tr[:, :, body_idx], xt_va[:, :, body_idx], xt_te[:, :, body_idx], [t_names[i] for i in body_idx]))
    mode_specs.extend(
        [
            ("text_only", xt_tr, xt_va, xt_te, t_names),
            ("geo_only", xg_tr, xg_va, xg_te, g_names),
            ("text+geo", xc_tr, xc_va, xc_te, t_names + g_names),
        ]
    )
    if "Pose_eye" in bundle:
        xp_tr, xp_va, xp_te = norm_split(bundle["Pose_eye"].float())
        p_names = ["pose:yaw", "pose:pitch", "pose:roll", "pose:EAR", "pose:MAR"]
        mode_specs.append(
            (
                "txt+geo+p",
                torch.cat([xc_tr, xp_tr], dim=-1),
                torch.cat([xc_va, xp_va], dim=-1),
                torch.cat([xc_te, xp_te], dim=-1),
                t_names + g_names + p_names,
            )
        )

    results = []
    modes_bar = tqdm(mode_specs, desc=f"Kiểm định Tầng 1 ({len(mode_specs)} chế độ)")
    for tag, x_tr, x_va, x_te, names in modes_bar:
        res = _run_probe(
            x_tr, labels[tr], x_va, labels[va], x_te, labels[te],
            subj_te=subjects[te], concept_names=names,
            epochs=args.epochs, lr=args.lr, l1_w=args.l1_w, tag=tag, seed=args.seed,
            pairwise_rank=args.pairwise_rank,
        )
        results.append(res)
        tm = res["test"]
        modes_bar.set_postfix(mode=tag, acc=f"{tm['acc_pct']:.2f}%", f1=f"{tm['macro_f1']:.3f}")
        print(
            f"[{tag:9s}] Val={res['val']['acc_pct']:5.2f}% | "
            f"Test Acc={tm['acc_pct']:5.2f}% | F1={tm['macro_f1']:.4f} | "
            f"UAR={tm['uar']:.4f} | QWK={tm['qwk']:.4f} | MAE={tm['mae']:.4f} | "
            f"ECE={tm['ece']:.4f} | 0<->3={tm['jumps_0_3']}"
        )
        if res["hard_subjects"]:
            print(f"           Hard subjects: {res['hard_subjects']}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
