"""FINCH hierarchical parameter-free clustering utilities (Sarfraz et al., CVPR 2019).

Used in Tier 1B to discover Static and Dynamic geometric concept clusters without
manual cluster counts, compute cluster medoids for visualization, and produce
L1-normalized soft presence targets (TraCE Eq. 16-17).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from tqdm.auto import tqdm


def _first_neighbor_indices(
    feats: np.ndarray,
    metric: str = "cosine",
    batch_size: int = 2048,
    desc: str | None = None,
) -> np.ndarray:
    """Compute exact 1-nearest-neighbor index (excluding self) in chunked batches."""
    n = feats.shape[0]
    if n <= 1:
        return np.zeros(n, dtype=np.int64)

    x = feats.astype(np.float32, copy=False)
    if metric == "cosine":
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.maximum(norms, 1e-8)

    nn_idx = np.empty(n, dtype=np.int64)
    x_sq = np.sum(x * x, axis=1) if metric == "euclidean" else None

    starts = range(0, n, batch_size)
    if n > batch_size:
        starts = tqdm(starts, desc=desc or f"FINCH 1-NN (N={n})", leave=False)

    for start in starts:
        end = min(start + batch_size, n)
        xb = x[start:end]
        if metric == "cosine":
            # Maximize cosine similarity
            sim = xb @ x.T
            row_idx = np.arange(end - start)
            col_idx = np.arange(start, end)
            sim[row_idx, col_idx] = -np.inf
            nn_idx[start:end] = np.argmax(sim, axis=1)
        elif metric == "euclidean":
            # Minimize squared Euclidean distance
            dist2 = np.sum(xb * xb, axis=1, keepdims=True) + x_sq[None, :] - 2.0 * (xb @ x.T)
            row_idx = np.arange(end - start)
            col_idx = np.arange(start, end)
            dist2[row_idx, col_idx] = np.inf
            nn_idx[start:end] = np.argmin(dist2, axis=1)
        else:
            raise ValueError(f"Unsupported metric '{metric}'; choose 'cosine' or 'euclidean'.")
    return nn_idx


def _finch_step(feats: np.ndarray, metric: str = "cosine", desc: str | None = None) -> tuple[np.ndarray, int]:
    """Run one FINCH merge step using 1-NN symmetric + transitive adjacency."""
    n = feats.shape[0]
    first_nb = _first_neighbor_indices(feats, metric=metric, desc=desc)

    # Adjacency A[i, j] = 1 if j == nn(i) or i == nn(j) or nn(i) == nn(j)
    rows = np.arange(n, dtype=np.int64)
    adj = csr_matrix((np.ones(n, dtype=np.int8), (rows, first_nb)), shape=(n, n))
    sym_adj = adj + adj.T

    # Shared-neighbor links: samples sharing the exact same first neighbor
    inv_map: dict[int, int] = {}
    shared_rows: list[int] = []
    shared_cols: list[int] = []
    for i, nb in enumerate(first_nb.tolist()):
        prev = inv_map.get(nb)
        if prev is None:
            inv_map[nb] = i
        else:
            shared_rows.append(prev)
            shared_cols.append(i)
    if shared_rows:
        sh = csr_matrix(
            (np.ones(len(shared_rows), dtype=np.int8), (shared_rows, shared_cols)),
            shape=(n, n),
        )
        sym_adj = sym_adj + sh + sh.T

    num_clust, labels = connected_components(csgraph=sym_adj, directed=False, return_labels=True)
    return labels.astype(np.int64), int(num_clust)


def _cluster_means(feats: np.ndarray, labels: np.ndarray, num_clust: int) -> np.ndarray:
    sums = np.zeros((num_clust, feats.shape[1]), dtype=np.float64)
    counts = np.bincount(labels, minlength=num_clust).astype(np.float64)
    np.add.at(sums, labels, feats.astype(np.float64, copy=False))
    means = sums / np.maximum(counts[:, None], 1.0)
    return means.astype(np.float32)


def finch_cluster(
    feats: np.ndarray,
    metric: str = "cosine",
    max_levels: int = 12,
    desc: str = "FINCH clustering",
) -> tuple[list[np.ndarray], list[int]]:
    """Discover hierarchical partitions with FINCH until <2 clusters remain."""
    n = feats.shape[0]
    if n == 0:
        raise ValueError("Cannot run FINCH on empty array.")
    if n == 1:
        return [np.zeros(1, dtype=np.int64)], [1]

    partitions: list[np.ndarray] = []
    num_clusters: list[int] = []

    cur_feats = feats.astype(np.float32, copy=False)
    orig_labels: np.ndarray | None = None

    pbar = tqdm(range(max_levels), desc=desc, leave=False)
    for lvl in pbar:
        step_labels, k = _finch_step(cur_feats, metric=metric, desc=f"{desc} L{lvl + 1}")
        if k >= cur_feats.shape[0] or k < 1:
            break
        if orig_labels is None:
            orig_labels = step_labels
        else:
            orig_labels = step_labels[orig_labels]
        partitions.append(orig_labels.copy())
        num_clusters.append(k)
        pbar.set_postfix(level=lvl + 1, k=k)
        if k <= 1:
            break
        cur_feats = _cluster_means(feats, orig_labels, k)

    if not partitions:
        partitions.append(np.zeros(n, dtype=np.int64))
        num_clusters.append(1)
    return partitions, num_clusters


def select_partition(
    partitions: list[np.ndarray],
    num_clusters: list[int],
    target_k: int = 24,
    min_k: int = 4,
) -> tuple[np.ndarray, int]:
    """Select the FINCH partition whose cluster count is closest to `target_k` (>= `min_k`)."""
    valid = [(abs(k - target_k), i) for i, k in enumerate(num_clusters) if k >= min_k]
    if valid:
        _, best_idx = min(valid)
    else:
        # Fallback to finest partition available
        best_idx = int(np.argmax(num_clusters))
    return partitions[best_idx], int(num_clusters[best_idx])


def compute_centroids_and_medoids(
    feats: np.ndarray,
    labels: np.ndarray,
    num_clust: int,
    desc: str = "FINCH Medoids",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Euclidean/L2 centroids and real dataset medoid index per cluster."""
    centroids = _cluster_means(feats, labels, num_clust)
    medoids = np.zeros(num_clust, dtype=np.int64)
    for k in tqdm(range(num_clust), desc=desc, leave=False):
        members = np.flatnonzero(labels == k)
        if len(members) == 0:
            medoids[k] = 0
            continue
        sub = feats[members].astype(np.float32, copy=False)
        dists = np.linalg.norm(sub - centroids[k : k + 1], axis=1)
        medoids[k] = int(members[int(np.argmin(dists))])
    return centroids, medoids


def soft_assign_l1(
    feats: np.ndarray,
    centroids: np.ndarray,
    gamma: float | None = None,
    metric: str = "euclidean",
    batch_size: int = 8192,
    desc: str = "FINCH Soft-Assign L1",
) -> tuple[np.ndarray, float]:
    """Compute L1-normalized soft cluster assignment probabilities `probs ∈ [0, 1]^(N, K)`."""
    x = feats.astype(np.float32, copy=False)
    c = centroids.astype(np.float32, copy=False)
    n = x.shape[0]
    k_cnt = c.shape[0]
    dist2 = np.empty((n, k_cnt), dtype=np.float32)

    if metric == "cosine":
        xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        cn = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-8)
        for start in tqdm(range(0, n, batch_size), desc=desc, leave=False):
            end = min(start + batch_size, n)
            # Squared chordal distance in [0, 4]
            dist2[start:end] = np.maximum(2.0 - 2.0 * (xn[start:end] @ cn.T), 0.0)
    else:
        c_sq = np.sum(c * c, axis=1, keepdims=True).T
        for start in tqdm(range(0, n, batch_size), desc=desc, leave=False):
            end = min(start + batch_size, n)
            xb = x[start:end]
            x_sq = np.sum(xb * xb, axis=1, keepdims=True)
            dist2[start:end] = np.maximum(x_sq + c_sq - 2.0 * (xb @ c.T), 0.0)

    if gamma is None or gamma <= 0:
        min_d2 = np.min(dist2, axis=1)
        med = float(np.median(min_d2))
        gamma = max(med, 1e-3)

    logits = -dist2 / float(gamma)
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    probs = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    return probs.astype(np.float32), float(gamma)
