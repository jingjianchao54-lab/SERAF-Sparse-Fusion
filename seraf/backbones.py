"""Single-signal recommendation backbones and full-pool score caching for SERAF v1.

Reproduces all 11 single-signal models from canonical_v2_pipeline.py and q2_suite.py:
  - Prior: pop
  - Text towers: text (encoder in {minilm, blair, tfidf})
  - Collaborative backbones: itemcf, bpr, lightgcn, ease, gfcf, turbocf, multvae

Every scorer produces a float32 full-pool score matrix of shape (n_target_users, n_pool_items)
so fusion baselines and SERAF wrap the exact same cached scores.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg as sp_linalg
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from seraf.data import safe_text


def _set_torch_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def interaction_matrix(
    df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
) -> np.ndarray:
    """Dense binary user-item interaction matrix X from L_rho."""
    X = np.zeros((len(user_to_idx), len(item_to_idx)), dtype=np.float64)
    for u, i in zip(df["user_id"].astype(str), df["item_id"].astype(str)):
        if u in user_to_idx and i in item_to_idx:
            X[user_to_idx[u], item_to_idx[i]] = 1.0
    return X


def score_popularity(
    retained_df: pd.DataFrame,
    pool_items: list[str],
    target_users: list[str],
) -> np.ndarray:
    """Popularity score matrix (n_target, n_pool) from L_rho counts."""
    counts = retained_df["item_id"].astype(str).value_counts().to_dict()
    pop_vec = np.array([float(counts.get(iid, 0.0)) for iid in pool_items], dtype=np.float32)
    return np.tile(pop_vec[None, :], (len(target_users), 1))


def score_itemcf(
    retained_df: pd.DataFrame,
    pool_items: list[str],
    item_to_idx: dict[str, int],
    target_users: list[str],
    top_n: int = 20,
) -> np.ndarray:
    """Binary cosine ItemCF with top-min(20, |H_u|) mean aggregation (canonical_v2_pipeline)."""
    users = sorted(retained_df["user_id"].astype(str).unique().tolist())
    u_idx = {u: i for i, u in enumerate(users)}
    rows = [item_to_idx[i] for i in retained_df["item_id"].astype(str) if i in item_to_idx]
    cols = [u_idx[u] for u, i in zip(retained_df["user_id"].astype(str), retained_df["item_id"].astype(str)) if i in item_to_idx]
    coo = sparse.coo_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(len(pool_items), len(users))).tocsr()
    coo.data[:] = 1.0
    item_user = normalize(coo, norm="l2", axis=1)
    cf_sim = (item_user @ item_user.T).toarray().astype(np.float32)  # (n_pool, n_pool)

    hist_map = (
        retained_df.groupby("user_id")["item_id"]
        .apply(lambda s: [item_to_idx[x] for x in set(map(str, s)) if x in item_to_idx])
        .to_dict()
    )
    out = np.zeros((len(target_users), len(pool_items)), dtype=np.float32)
    for row_u, uid in enumerate(target_users):
        h_idx = hist_map.get(uid, [])
        if not h_idx:
            continue
        mat = cf_sim[:, h_idx]  # (n_pool, |H_u|)
        n = min(int(top_n), mat.shape[1])
        if n == mat.shape[1]:
            out[row_u] = mat.mean(axis=1)
        else:
            out[row_u] = np.partition(mat, mat.shape[1] - n, axis=1)[:, -n:].mean(axis=1)
    return out


def encode_reviews_and_score_text(
    retained_df: pd.DataFrame,
    pool_items: list[str],
    item_to_idx: dict[str, int],
    target_user_lists: dict[str, list[str]],
    encoder: str,
    model_dir: Path | None = None,
    device: str = "cuda",
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute text tower score matrices for each split AND per-review embeddings for SERAF reliability.

    Matches q2_suite.sbert_tower_results / blair_tower_results / canonical TF-IDF exactly.
    Returns:
        split_scores: dict mapping split_name -> float32 score matrix (n_split_users, n_pool_items)
        review_embeddings: float32 array of shape (len(retained_df), D) aligned with retained_df.reset_index()
    """
    df = retained_df.reset_index(drop=True)
    profiles = df.groupby("item_id")["review_text"].apply(lambda x: " ".join(x.astype(str).unique())).to_dict()
    item_texts = [safe_text(profiles.get(iid, "")) for iid in pool_items]
    review_texts = [safe_text(t) for t in df["review_text"]]
    hist_map = (
        df.groupby("user_id")["item_id"]
        .apply(lambda s: [item_to_idx[x] for x in s.astype(str) if x in item_to_idx])
        .to_dict()
    )

    if encoder == "minilm":
        from sentence_transformers import SentenceTransformer

        if model_dir is None or not model_dir.exists():
            raise FileNotFoundError(f"Offline MiniLM model missing: {model_dir}")
        sbert = SentenceTransformer(str(model_dir), device=device)
        item_emb = sbert.encode(
            item_texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        review_emb = sbert.encode(
            review_texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False
        ).astype(np.float32)
        split_scores = _score_mean_item_tower(item_emb, hist_map, target_user_lists)
        return split_scores, review_emb

    if encoder == "blair":
        import torch
        from transformers import AutoModel, AutoTokenizer

        if model_dir is None or not model_dir.exists():
            raise FileNotFoundError(f"Offline BLaIR model missing: {model_dir}")
        dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
        tok = AutoTokenizer.from_pretrained(str(model_dir))
        mdl = AutoModel.from_pretrained(str(model_dir)).to(dev).eval()

        def _enc_blair(texts: list[str], bs: int = 32) -> np.ndarray:
            out = []
            for start in range(0, len(texts), bs):
                batch = tok(
                    texts[start : start + bs],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                )
                batch = {k: v.to(dev) for k, v in batch.items()}
                with torch.no_grad():
                    cls_emb = mdl(**batch, return_dict=True).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(cls_emb, dim=1).cpu().numpy())
            return np.vstack(out).astype(np.float32)

        item_emb = _enc_blair(item_texts)
        review_emb = _enc_blair(review_texts)
        split_scores = _score_mean_item_tower(item_emb, hist_map, target_user_lists)
        return split_scores, review_emb

    if encoder == "tfidf":
        vec = TfidfVectorizer(stop_words="english", max_features=12000, min_df=1)
        item_tfidf = normalize(vec.fit_transform(item_texts))
        review_tfidf = normalize(vec.transform(review_texts))
        # Use dense float32 for reliability (<= 10k x 12k ~ 480 MB) or SVD? Dense 10k x 12k is fine on 251GB RAM,
        # and exact for anisotropy centring + coherence identity.
        review_emb = review_tfidf.toarray().astype(np.float32)

        user_texts = df.groupby("user_id")["review_text"].apply(lambda s: safe_text(" ".join(s.astype(str)))).to_dict()
        split_scores: dict[str, np.ndarray] = {}
        item_tfidf_T = item_tfidf.T.tocsr()
        for split_name, users in target_user_lists.items():
            u_texts = [user_texts.get(u, "empty text") for u in users]
            u_mat = normalize(vec.transform(u_texts))
            scores = (u_mat @ item_tfidf_T).toarray().astype(np.float32)
            for row_i, u in enumerate(users):
                if u not in user_texts:
                    scores[row_i] = 0.0
            split_scores[split_name] = scores
        return split_scores, review_emb

    raise ValueError(f"Unknown text encoder: {encoder}")


def _score_mean_item_tower(
    item_emb: np.ndarray,
    hist_map: dict[str, list[int]],
    target_user_lists: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    """Exact SBERT/BLaIR two-tower scoring: mean of retained history item embeddings, L2-normalised."""
    dim = item_emb.shape[1]
    out: dict[str, np.ndarray] = {}
    for split_name, users in target_user_lists.items():
        u_emb = np.zeros((len(users), dim), dtype=np.float32)
        for row_u, uid in enumerate(users):
            idxs = hist_map.get(uid, [])
            if idxs:
                v = item_emb[idxs].mean(axis=0)
                norm = float(np.linalg.norm(v))
                u_emb[row_u] = v / (norm + 1e-12) if norm > 0.0 else v
        out[split_name] = (u_emb @ item_emb.T).astype(np.float32)
    return out


def train_and_score_cf(
    model_name: str,
    retained_df: pd.DataFrame,
    train_users: list[str],
    user_to_idx: dict[str, int],
    pool_items: list[str],
    item_to_idx: dict[str, int],
    target_user_lists: dict[str, list[str]],
    config: dict[str, Any],
    seed: int,
    device: str = "cuda",
) -> dict[str, np.ndarray]:
    """Train a CF backbone on retained_df and return full-pool float32 score matrices per split."""
    if model_name == "itemcf":
        top_n = int(config.get("top_n", 20))
        return {
            split_name: score_itemcf(retained_df, pool_items, item_to_idx, users, top_n=top_n)
            for split_name, users in target_user_lists.items()
        }

    if model_name == "ease":
        X = interaction_matrix(retained_df, user_to_idx, item_to_idx)
        lam = float(config["lam"])
        G = X.T @ X
        B = np.linalg.solve(G + lam * np.eye(G.shape[0]), G)
        user_emb = X.astype(np.float32)
        item_emb = B.T.astype(np.float32)
        return _dot_splits(user_emb, item_emb, user_to_idx, target_user_lists)

    if model_name == "gfcf":
        X = interaction_matrix(retained_df, user_to_idx, item_to_idx)
        rank = int(config["rank"])
        alpha = float(config["alpha"])
        du, di = X.sum(1), X.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            du_is = np.where(du > 0, du**-0.5, 0.0)
            di_is = np.where(di > 0, di**-0.5, 0.0)
            di_s = np.where(di > 0, di**0.5, 0.0)
        Xn = X * du_is[:, None] * di_is[None, :]
        linear = Xn.T @ Xn
        try:
            _, _, Vt = np.linalg.svd(Xn, full_matrices=False)
        except np.linalg.LinAlgError:
            _, _, Vt = sp_linalg.svd(Xn, full_matrices=False, lapack_driver="gesvd")
        vt = Vt[: min(rank, Vt.shape[0])]
        ideal = (di_is[:, None] * vt.T) @ (vt * di_s[None, :])
        F = linear + alpha * ideal
        return _dot_splits(X.astype(np.float32), F.T.astype(np.float32), user_to_idx, target_user_lists)

    if model_name == "turbocf":
        X = interaction_matrix(retained_df, user_to_idx, item_to_idx)
        a = float(config["alpha"])
        s = float(config["s"])
        order = int(config["filter"])
        du, di = X.sum(1), X.sum(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            left = np.where(du > 0, du ** (-a), 0.0)
            right = np.where(di > 0, di ** (a - 1.0), 0.0)
        Rt = (X * left[:, None] * right[None, :]).astype(np.float32)
        P = np.power(Rt.T @ Rt, s)
        F = P if order == 1 else 2.0 * P - P @ P
        return _dot_splits(X.astype(np.float32), F.T.astype(np.float32), user_to_idx, target_user_lists)

    if model_name in {"bpr", "lightgcn"}:
        user_emb, item_emb = _train_bpr_or_lightgcn(
            model_name, retained_df, user_to_idx, item_to_idx, config, seed, device
        )
        return _dot_splits(user_emb, item_emb, user_to_idx, target_user_lists)

    if model_name == "multvae":
        user_emb, item_emb = _train_multvae(retained_df, user_to_idx, item_to_idx, config, seed, device)
        return _dot_splits(user_emb, item_emb, user_to_idx, target_user_lists)

    raise ValueError(f"Unknown CF model: {model_name}")


def _dot_splits(
    user_emb: np.ndarray,
    item_emb: np.ndarray,
    user_to_idx: dict[str, int],
    target_user_lists: dict[str, list[str]],
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for split_name, users in target_user_lists.items():
        idxs = np.array([user_to_idx[u] for u in users], dtype=np.int64)
        out[split_name] = (user_emb[idxs] @ item_emb.T).astype(np.float32)
    return out


def _train_bpr_or_lightgcn(
    model_name: str,
    df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    config: dict[str, Any],
    seed: int,
    device_str: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    _set_torch_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    pairs = df[["user_id", "item_id"]].astype(str).drop_duplicates()
    u = np.array([user_to_idx[x] for x in pairs["user_id"] if x in user_to_idx], dtype=np.int64)
    i = np.array([item_to_idx[x] for x in pairs["item_id"] if x in item_to_idx], dtype=np.int64)
    seen: dict[int, set[int]] = {}
    for uu, ii in zip(u.tolist(), i.tolist()):
        seen.setdefault(uu, set()).add(ii)

    n_users = len(user_to_idx)
    n_items = len(item_to_idx)
    dim = int(config["embedding_dim"])
    epochs = int(config["epochs"])
    lr = float(config["lr"])
    reg = float(config["reg"])

    if model_name == "bpr":
        user_w = torch.nn.Embedding(n_users, dim).to(dev)
        item_w = torch.nn.Embedding(n_items, dim).to(dev)
        torch.nn.init.normal_(user_w.weight, std=0.05)
        torch.nn.init.normal_(item_w.weight, std=0.05)
        params = list(user_w.parameters()) + list(item_w.parameters())

        def get_emb() -> tuple[Any, Any]:
            return user_w.weight, item_w.weight
    else:
        left = np.concatenate([u, n_users + i])
        right = np.concatenate([n_users + i, u])
        deg = np.bincount(left, minlength=n_users + n_items).astype(np.float64)
        val = 1.0 / np.sqrt(np.maximum(deg[left], 1.0) * np.maximum(deg[right], 1.0))
        idx_t = torch.tensor(np.vstack([left, right]), dtype=torch.long, device=dev)
        val_t = torch.tensor(val, dtype=torch.float32, device=dev)
        adj = torch.sparse_coo_tensor(idx_t, val_t, (n_users + n_items, n_users + n_items), device=dev).coalesce()
        emb_layer = torch.nn.Embedding(n_users + n_items, dim).to(dev)
        torch.nn.init.normal_(emb_layer.weight, std=0.05)
        params = list(emb_layer.parameters())

        def get_emb() -> tuple[Any, Any]:
            x = emb_layer.weight
            xs = [x]
            for _ in range(2):
                x = torch.sparse.mm(adj, x)
                xs.append(x)
            out = torch.stack(xs, dim=0).mean(dim=0)
            return out[:n_users], out[n_users:]

    optimizer = torch.optim.Adam(params, lr=lr)
    order = np.arange(len(u))
    for _epoch in range(epochs):
        rng.shuffle(order)
        uu = u[order]
        ii = i[order]
        jj = rng.integers(0, n_items, size=len(uu), dtype=np.int64)
        bad = np.array([jj[k] in seen[int(uid)] for k, uid in enumerate(uu)])
        while bad.any():
            jj[bad] = rng.integers(0, n_items, size=int(bad.sum()), dtype=np.int64)
            bad = np.array([jj[k] in seen[int(uid)] for k, uid in enumerate(uu)])
        total = 0.0
        for start in range(0, len(uu), 2048):
            ub = torch.tensor(uu[start : start + 2048], dtype=torch.long, device=dev)
            ib = torch.tensor(ii[start : start + 2048], dtype=torch.long, device=dev)
            jb = torch.tensor(jj[start : start + 2048], dtype=torch.long, device=dev)
            ue, ie = get_emb()
            pos = (ue[ub] * ie[ib]).sum(1)
            neg = (ue[ub] * ie[jb]).sum(1)
            reg_loss = (ue[ub].pow(2).sum() + ie[ib].pow(2).sum() + ie[jb].pow(2).sum()) / max(1, len(ub))
            loss = torch.nn.functional.softplus(-(pos - neg)).mean() + reg * reg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(ub)
        if not np.isfinite(total):
            raise RuntimeError(f"Non-finite {model_name} loss")

    with torch.no_grad():
        ue, ie = get_emb()
    return ue.detach().cpu().numpy().astype(np.float32), ie.detach().cpu().numpy().astype(np.float32)


def _train_multvae(
    df: pd.DataFrame,
    user_to_idx: dict[str, int],
    item_to_idx: dict[str, int],
    config: dict[str, Any],
    seed: int,
    device_str: str,
) -> tuple[np.ndarray, np.ndarray]:
    import torch

    _set_torch_seed(seed)
    dev = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    X = interaction_matrix(df, user_to_idx, item_to_idx)
    n_users, n_items = X.shape
    hidden_dim = int(config.get("hidden_dim", 600))
    latent_dim = int(config["latent_dim"])
    beta = float(config["beta"])
    lr = float(config.get("lr", 1e-3))
    epochs = int(config.get("epochs", 80))

    enc = torch.nn.Sequential(
        torch.nn.Linear(n_items, hidden_dim),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_dim, 2 * latent_dim),
    ).to(dev)
    dec = torch.nn.Sequential(
        torch.nn.Linear(latent_dim, hidden_dim),
        torch.nn.Tanh(),
        torch.nn.Linear(hidden_dim, n_items),
    ).to(dev)
    optimizer = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)

    for _ in range(epochs):
        enc.train()
        dec.train()
        h_enc = enc(Xt)
        mu, logvar = h_enc[:, :latent_dim], h_enc[:, latent_dim:]
        recon = dec(mu)
        log_sm = torch.log_softmax(recon, dim=-1)
        nll = -(Xt * log_sm).sum(dim=-1).mean()
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
        loss = nll + beta * kl
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite MultVAE loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    enc.eval()
    dec.eval()
    with torch.no_grad():
        mu = enc(Xt)[:, :latent_dim]
        h = torch.tanh(dec[0](mu))
        W_out = dec[-1].weight.data
        b_out = dec[-1].bias.data
    user_emb = np.concatenate([h.cpu().numpy(), np.ones((n_users, 1), dtype=np.float32)], axis=1)
    item_emb = np.concatenate([W_out.cpu().numpy(), b_out.cpu().numpy()[:, None]], axis=1)
    return user_emb.astype(np.float32), item_emb.astype(np.float32)


def save_score_cache(
    cache_path: Path,
    scores: np.ndarray,
    user_ids: list[str],
    item_ids: list[str],
) -> None:
    """Save float32 score matrix .npy and sidecar .json of user/item ID orders."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, np.asarray(scores, dtype=np.float32))
    sidecar = cache_path.with_suffix(".json")
    sidecar.write_text(json.dumps({"user_ids": user_ids, "item_ids": item_ids}), encoding="utf-8")


def load_score_cache(cache_path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    """Load cached score matrix and verify sidecar shape."""
    scores = np.load(cache_path).astype(np.float32)
    meta = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
    if scores.shape != (len(meta["user_ids"]), len(meta["item_ids"])):
        raise ValueError(f"Cache shape mismatch in {cache_path}")
    return scores, meta["user_ids"], meta["item_ids"]
