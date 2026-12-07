#!/usr/bin/env python3
"""統計檢定、穩定度與混淆矩陣（接續 deconf_fusion.py）。

1. 配對 bootstrap（1,000 次）：和 raw CSD、以及同一表示法不去干擾的結果比較，95% 區間不跨 0 才算顯著。
2. 穩定度：隨機抽 90% 作品重新分群 20 次，算兩兩 ARI。
3. 重點設定的混淆矩陣。
用法：python stats_bootstrap.py
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

import deconf_fusion as base

N_BOOT = 1000
N_STAB = 20
KEY_CONFIGS = [
    ("raw", "csd"),
    ("raw", "clip"),
    ("center", "clip"),
    ("leace", "concat_bal(clip+csd+dinov3)"),
]


def build_configs(X, genre):
    """和 deconf_fusion.py 相同的設定。"""
    Z = {f: base.std_pca(X[f]) for f in base.FEATS}
    raw_concat = np.hstack([StandardScaler().fit_transform(X[f]) for f in base.FEATS])
    cfg = {}
    for dname, dfn in base.DECONF.items():
        Zd = {f: dfn(Z[f], genre) for f in base.FEATS}
        for f in base.FEATS:
            cfg[(dname, f)] = ("vec", Zd[f])
        cfg[(dname, "concat_naive(all)")] = ("vec", dfn(base.std_pca(raw_concat), genre))
        for combo in [("csd", "dinov3"), ("clip", "csd", "dinov3")]:
            name = "+".join(combo)
            blocks = [Zd[f] / np.sqrt((Zd[f] ** 2).sum(1).mean()) for f in combo]
            cfg[(dname, f"concat_bal({name})")] = ("vec", np.hstack(blocks))
            cfg[(dname, f"snf({name})")] = ("graph", base.snf([base.affinity(Zd[f]) for f in combo]))
    return cfg


def cluster(kind, data, seed, idx=None):
    if kind == "vec":
        d = data if idx is None else data[idx]
        return KMeans(base.K_CLUSTERS, n_init=10, random_state=seed).fit_predict(d)
    d = data if idx is None else data[np.ix_(idx, idx)]
    return SpectralClustering(base.K_CLUSTERS, affinity="precomputed", random_state=seed).fit_predict(d)


def knn_preds(kind, data, y, date_mid):
    S = base.cosine_sim(data) if kind == "vec" else data.copy()
    np.fill_diagonal(S, -np.inf)
    nn = np.argsort(-S, axis=1)[:, :base.K_NN]
    pred = []
    for row in nn:
        vals, cnt = np.unique(y[row], return_counts=True)
        pred.append(vals[np.argmax(cnt)])
    return np.array(pred), date_mid[nn].mean(axis=1)


def metrics_on(idx, clusters, pred, date_pred, y, genre, date_mid):
    """在重抽樣的索引上算指標（分群指派固定）。"""
    yy, gg = y[idx], genre[idx]
    known = gg != "unknown"
    out = {
        "ARI": np.mean([ari(yy, c[idx]) for c in clusters]),
        "AMI_period": np.mean([ami(yy, c[idx]) for c in clusters]),
        "AMI_genre": np.mean([ami(gg[known], c[idx][known]) for c in clusters]),
        "kNN_bacc": balanced_accuracy_score(yy, pred[idx]),
    }
    dm, dp = date_mid[idx], date_pred[idx]
    ok = ~np.isnan(dm) & ~np.isnan(dp)
    out["date_rho"] = spearmanr(dp[ok], dm[ok]).statistic
    out["date_mae_m"] = np.abs(dp[ok] - dm[ok]).mean() * 12
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/deconf/results")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    X, lab = base.load(args.artifacts, args.subset)
    y = lab["period5"].to_numpy()
    genre = lab["genre"].fillna("unknown").to_numpy()
    date_mid = pd.to_numeric(lab["date_mid"], errors="coerce").to_numpy()
    n = len(y)
    print(f"n = {n}")

    cfg = build_configs(X, genre)
    print(f"{len(cfg)} 個設定，先在全資料上分群與算 kNN …", flush=True)
    fitted = {}
    for key, (kind, data) in cfg.items():
        clusters = [cluster(kind, data, s) for s in base.SEEDS]
        pred, date_pred = knn_preds(kind, data, y, date_mid)
        fitted[key] = (clusters, pred, date_pred)

    # ---- 1. 配對 bootstrap
    print(f"配對 bootstrap {args.n_boot} 次 …", flush=True)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    full = np.arange(n)
    point = {k: metrics_on(full, *fitted[k], y, genre, date_mid) for k in cfg}
    samples = {k: [metrics_on(b, *fitted[k], y, genre, date_mid) for b in boots] for k in cfg}
    names = list(point[("raw", "csd")].keys())

    rows = []
    for key in cfg:
        dname, rep = key
        row = {"deconf": dname, "rep": rep}
        for m in names:
            row[m] = point[key][m]
        for tag, ref in [("vs_csd", ("raw", "csd")), ("vs_raw", ("raw", rep))]:
            if ref == key:
                continue
            for m in names:
                diff = np.array([a[m] - b[m] for a, b in zip(samples[key], samples[ref])])
                lo, hi = np.percentile(diff, [2.5, 97.5])
                d0 = point[key][m] - point[ref][m]
                mark = "▲" if lo > 0 else ("▼" if hi < 0 else "")
                row[f"{m}_{tag}"] = f"{d0:+.3f} [{lo:+.3f},{hi:+.3f}]{mark}"
        rows.append(row)
    bdf = pd.DataFrame(rows)
    bdf.to_csv(args.out / "bootstrap.csv", index=False)

    # ---- 2. 穩定度
    print(f"穩定度：抽 90% × {N_STAB} 次 …", flush=True)
    srng = np.random.default_rng(1)
    subs = [np.sort(srng.choice(n, int(0.9 * n), replace=False)) for _ in range(N_STAB)]
    stab_rows = []
    for key, (kind, data) in cfg.items():
        labs = [cluster(kind, data, i, idx) for i, idx in enumerate(subs)]
        pair = []
        for i, j in itertools.combinations(range(N_STAB), 2):
            common, ii, jj = np.intersect1d(subs[i], subs[j], return_indices=True)
            pair.append(ari(labs[i][ii], labs[j][jj]))
        stab_rows.append({"deconf": key[0], "rep": key[1], "stability_ARI": np.mean(pair)})
    sdf = pd.DataFrame(stab_rows)
    sdf.to_csv(args.out / "stability.csv", index=False)

    # ---- 3. 混淆矩陣
    periods = ["dutch", "paris", "arles", "saint_remy", "auvers"]
    for key in KEY_CONFIGS:
        clusters, pred, _ = fitted[key]
        c0 = clusters[0]
        ct = pd.crosstab(pd.Categorical(y, periods), c0, rownames=["period"], colnames=["cluster"])
        kt = pd.crosstab(pd.Categorical(y, periods), pd.Categorical(pred, periods),
                         rownames=["true"], colnames=["kNN_pred"], dropna=False)
        tag = f"{key[0]}_{key[1]}".replace("(", "_").replace(")", "").replace("+", "-")
        ct.to_csv(args.out / f"confusion_cluster_{tag}.csv")
        kt.to_csv(args.out / f"confusion_knn_{tag}.csv")

    # ---- 摘要
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 40)
    lines = []
    lines.append("=== 和 raw CSD 比（▲ 顯著較高、▼ 顯著較低，95% 配對 bootstrap）===")
    lines.append(bdf[["deconf", "rep", "ARI_vs_csd", "AMI_period_vs_csd", "kNN_bacc_vs_csd",
                      "date_rho_vs_csd"]].to_string(index=False))
    lines.append("\n=== 去干擾本身的效果（和同一表示法的 raw 比）===")
    sub = bdf[bdf.deconf != "raw"]
    lines.append(sub[["deconf", "rep", "ARI_vs_raw", "AMI_period_vs_raw", "AMI_genre_vs_raw",
                      "kNN_bacc_vs_raw"]].to_string(index=False))
    lines.append("\n=== 穩定度（越高越不受抽樣影響）===")
    lines.append(sdf.round(3).to_string(index=False))
    for key in KEY_CONFIGS:
        clusters, pred, _ = fitted[key]
        lines.append(f"\n=== 時期 × 群（{key[0]} / {key[1]}，種子 0）===")
        lines.append(pd.crosstab(pd.Categorical(y, periods), clusters[0],
                                 rownames=["period"], colnames=["cluster"]).to_string())
    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n全部寫到 {args.out}")


if __name__ == "__main__":
    main()
