#!/usr/bin/env python3
"""去干擾 × 特徵融合實驗（油畫 458 件）。

去干擾：raw（不處理）、center（依題材置中）、leace（LEACE 移除題材）。
表示法：單一特徵、直接串接、平衡串接、SNF 融合。
指標：ARI／AMI（vs 時期）、題材 AMI、kNN 準確率、date_rho。
也提供其他程式共用的函式：load、std_pca、deconf_leace。
用法：python deconf_fusion.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

REPO = Path.home() / "project/vangogh/nstc-painter"
FEATS = ["clip", "csd", "dinov3"]
SEEDS = range(10)
K_CLUSTERS = 5
K_NN = 5


# ---- 資料
def load(art: Path, subset_index: Path):
    labels = pd.read_csv(art / "labels/labels-v1/labels.csv").set_index("qid")
    keep_qids = set(pd.read_csv(subset_index)["qid"])
    X, qids_ref = {}, None
    for f in FEATS:
        d = art / f"features/{f}-whole-v1"
        qids = json.loads((d / "meta.json").read_text())["qids"]
        arr = np.load(d / f"{f}_whole.npy").astype(np.float64)
        assert arr.shape[0] == len(qids), f"{f}: {arr.shape} vs {len(qids)} qids"
        if qids_ref is None:
            qids_ref = qids
        else:
            assert qids == qids_ref, f"{f} 的 qid 順序和 {FEATS[0]} 不同"
        X[f] = arr
    lab = labels.loc[qids_ref]
    mask = (
        np.array([q in keep_qids for q in qids_ref])
        & lab["period_reliable"].astype(str).eq("True").to_numpy()
        & lab["period5"].ne("unknown").to_numpy()
    )
    lab = lab[mask].copy()
    X = {f: v[mask] for f, v in X.items()}
    return X, lab


# ---- 前處理與去干擾
def std_pca(x, n=50):
    z = StandardScaler().fit_transform(x)
    return PCA(n_components=min(n, z.shape[0] - 1), random_state=0).fit_transform(z)


def deconf_center(z, genre):
    z = z.copy()
    known = genre != "unknown"
    for g in np.unique(genre[known]):
        m = genre == g
        z[m] -= z[m].mean(axis=0)
    # 各題材分別置中，未知題材也移到同一中心
    if (~known).any():
        z[~known] -= z[~known].mean(axis=0)
    return z


def deconf_leace(z, genre, eps=1e-6):
    """LEACE 閉式解：在白化空間投影掉與題材共變的方向。"""
    known = genre != "unknown"
    zk = z[known]
    cats = np.unique(genre[known])
    onehot = (genre[known][:, None] == cats[None, :]).astype(float)
    mu = zk.mean(axis=0)
    xc = zk - mu
    oc = onehot - onehot.mean(axis=0)
    sigma = xc.T @ xc / len(xc) + eps * np.eye(z.shape[1])
    evals, evecs = np.linalg.eigh(sigma)
    W = evecs @ np.diag(evals ** -0.5) @ evecs.T        # Σ^{-1/2}
    W_inv = evecs @ np.diag(evals ** 0.5) @ evecs.T     # Σ^{1/2}
    cross = xc.T @ oc / len(xc)                         # d × c
    U, s, _ = np.linalg.svd(W @ cross, full_matrices=False)
    U = U[:, s > 1e-10]
    P = U @ U.T
    return z - ((z - mu) @ W @ P @ W_inv.T)             # x - W⁺ P W (x - μ)


DECONF = {
    "raw": lambda z, g: z,
    "center": deconf_center,
    "leace": deconf_leace,
}


# ---- SNF
def affinity(z, k=20, mu=0.5):
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    d = np.sqrt(np.maximum(d2, 0))
    knn_mean = np.sort(d, axis=1)[:, 1:k + 1].mean(axis=1)
    eps = (knn_mean[:, None] + knn_mean[None, :] + d) / 3
    return np.exp(-d2 / (2 * (mu * eps) ** 2))


def snf(Ws, k=20, t=20):
    def full(W):
        P = W / (2 * (W.sum(1, keepdims=True) - np.diag(W)[:, None]))
        np.fill_diagonal(P, 0.5)
        return P

    def local(W):
        S = np.zeros_like(W)
        idx = np.argsort(-W, axis=1)[:, :k]
        rows = np.arange(len(W))[:, None]
        S[rows, idx] = W[rows, idx]
        return S / S.sum(1, keepdims=True)

    Ps = [full(W) for W in Ws]
    Ss = [local(W) for W in Ws]
    for _ in range(t):
        new = []
        for i in range(len(Ps)):
            others = sum(Ps[j] for j in range(len(Ps)) if j != i) / (len(Ps) - 1)
            P = Ss[i] @ others @ Ss[i].T
            new.append(full((P + P.T) / 2))
        Ps = new
    F = sum(Ps) / len(Ps)
    return (F + F.T) / 2


# ---- 評估
def knn_from_sim(S, y_period, date_mid):
    S = S.copy()
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :K_NN]
    pred = []
    for row in nn:
        vals, cnt = np.unique(y_period[row], return_counts=True)
        pred.append(vals[np.argmax(cnt)])
    bacc = balanced_accuracy_score(y_period, pred)
    date_pred = date_mid[nn].mean(axis=1)
    ok = ~np.isnan(date_mid) & ~np.isnan(date_pred)
    rho = spearmanr(date_pred[ok], date_mid[ok]).statistic
    mae = np.abs(date_pred[ok] - date_mid[ok]).mean() * 12
    return bacc, rho, mae


def cosine_sim(z):
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return zn @ zn.T


def cluster_scores(labels_list, y_period, genre):
    known = genre != "unknown"
    return (
        np.mean([ari(y_period, c) for c in labels_list]),
        np.mean([ami(y_period, c) for c in labels_list]),
        np.mean([ami(genre[known], c[known]) for c in labels_list]),
    )


def evaluate_vectors(z, y, genre, date_mid):
    cl = [KMeans(K_CLUSTERS, n_init=10, random_state=s).fit_predict(z) for s in SEEDS]
    a, ap, ag = cluster_scores(cl, y, genre)
    b, r, m = knn_from_sim(cosine_sim(z), y, date_mid)
    return dict(method="kmeans", ARI=a, AMI_period=ap, AMI_genre=ag, kNN_bacc=b, date_rho=r, date_mae_m=m)


def evaluate_graph(F, y, genre, date_mid):
    cl = [SpectralClustering(K_CLUSTERS, affinity="precomputed", random_state=s).fit_predict(F) for s in SEEDS]
    a, ap, ag = cluster_scores(cl, y, genre)
    b, r, m = knn_from_sim(F, y, date_mid)
    return dict(method="spectral", ARI=a, AMI_period=ap, AMI_genre=ag, kNN_bacc=b, date_rho=r, date_mae_m=m)


# ---- 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--subset", type=Path,
                    default=REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/deconf/results")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    X, lab = load(args.artifacts, args.subset)
    y = lab["period5"].to_numpy()
    genre = lab["genre"].fillna("unknown").to_numpy()
    date_mid = pd.to_numeric(lab["date_mid"], errors="coerce").to_numpy()
    print(f"樣本數 n = {len(y)}（預期 458）")
    print("時期：", pd.Series(y).value_counts().to_dict())
    print("題材：", pd.Series(genre).value_counts().to_dict())
    print()

    Z = {f: std_pca(X[f]) for f in FEATS}
    raw_concat = np.hstack([StandardScaler().fit_transform(X[f]) for f in FEATS])

    rows = []
    for dname, dfn in DECONF.items():
        Zd = {f: dfn(Z[f], genre) for f in FEATS}

        for f in FEATS:
            rows.append(dict(deconf=dname, rep=f, **evaluate_vectors(Zd[f], y, genre, date_mid)))

        # 直接串接：去干擾作用在串接後的 PCA50 上
        zn = dfn(std_pca(raw_concat), genre)
        rows.append(dict(deconf=dname, rep="concat_naive(all)", **evaluate_vectors(zn, y, genre, date_mid)))

        for combo in [("csd", "dinov3"), ("clip", "csd", "dinov3")]:
            name = "+".join(combo)
            blocks = [Zd[f] / np.sqrt((Zd[f] ** 2).sum(1).mean()) for f in combo]
            rows.append(dict(deconf=dname, rep=f"concat_bal({name})",
                             **evaluate_vectors(np.hstack(blocks), y, genre, date_mid)))
            F = snf([affinity(Zd[f]) for f in combo])
            rows.append(dict(deconf=dname, rep=f"snf({name})", **evaluate_graph(F, y, genre, date_mid)))
        print(f"[done] {dname}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "results.csv", index=False)
    pd.set_option("display.width", 200)
    print()
    print(df.round(3).to_string(index=False))
    print(f"\n結果寫到 {args.out / 'results.csv'}")


if __name__ == "__main__":
    main()
