#!/usr/bin/env python3
"""比較三種降維方法（PCA、t-SNE、UMAP），輸入是各視圖的 50 維表示（和網頁相同）。

指標：trust5（trustworthiness）、keep5（50 維前 5 近鄰在 2D 仍是前 5 近鄰的比例）、
same2d（2D 前 5 近鄰同時期的比例）、pca_var2（PCA 前 2 個主成分的變異比例）。
輸出：coords_oil.csv、coords_drw.csv、metrics.csv（不畫圖）。
用法：python dr_compare.py
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.neighbors import NearestNeighbors

import deconf_fusion as base
import export_a4dr as oil
import export_drawings as drw

K = 5
warnings.filterwarnings("ignore")   # 隱藏 UMAP 的版本警告


def neighbors(z, metric):
    nn = NearestNeighbors(n_neighbors=K + 1, metric=metric).fit(z)
    return nn.kneighbors(z, return_distance=False)[:, 1:]   # 去掉自己


def reduce(z, method):
    if method == "pca":
        p = PCA(2, random_state=0).fit(z)
        total = z.var(axis=0, ddof=1).sum()
        return p.transform(z), float(p.explained_variance_.sum() / total)
    if method == "tsne":
        return TSNE(2, perplexity=30, init="pca", random_state=42).fit_transform(z), None
    import umap
    return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(z), None


def run(dataset, views, ids, y5, out):
    coords = pd.DataFrame({"qid": ids, "period": y5})
    rows = []
    for key, z in views.items():
        hi = neighbors(z, "cosine")                     # 和網頁的近鄰相同
        same50 = (y5[hi] == y5[:, None]).mean()
        for method in ("pca", "tsne", "umap"):
            t0 = time.time()
            xy, var2 = reduce(z, method)
            sec = time.time() - t0
            lo = neighbors(xy, "euclidean")
            keep = np.mean([len(set(a) & set(b)) / K for a, b in zip(hi, lo)])
            r = {
                "dataset": dataset, "view": key, "method": method,
                "trust5": round(float(trustworthiness(z, xy, n_neighbors=K, metric="cosine")), 3),
                "keep5": round(float(keep), 3),
                "same2d": round(float((y5[lo] == y5[:, None]).mean()), 3),
                "same50": round(float(same50), 3),
                "pca_var2": None if var2 is None else round(var2, 3),
                "sec": round(sec, 1),
            }
            rows.append(r)
            print("  ", r, flush=True)
            coords[f"x_{key}_{method}"] = np.round(xy[:, 0], 4)
            coords[f"y_{key}_{method}"] = np.round(xy[:, 1], 4)
    coords.to_csv(out / f"coords_{dataset}.csv", index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--drw-artifacts", type=Path, default=None, help="素描的 artifacts（預設和 --artifacts 相同）")
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/a4dr/dr_compare")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    # 油畫三個視圖
    X, lab = base.load(args.artifacts, args.subset)
    genre = lab["genre"].fillna("unknown").to_numpy()
    print(f"油畫 n = {len(lab)}", flush=True)
    rows += run("oil", oil.build_views(X, genre), lab.index.to_numpy(), lab["period5"].to_numpy(), out)

    # 素描四個視圖
    X, lab = drw.load(args.drw_artifacts or args.artifacts)
    kind = lab["kind"].astype(str).to_numpy()
    sb = lab["sketchbook"].fillna("none").astype(str).to_numpy()
    Z = {f: base.std_pca(X[f]) for f in ("clip", "csd")}
    csd_k = base.deconf_leace(Z["csd"], kind)
    views = {"clip": Z["clip"], "csd": Z["csd"], "csd_k": csd_k, "csd_ks": base.deconf_leace(csd_k, sb)}
    print(f"素描 n = {len(lab)}", flush=True)
    rows += run("drw", views, lab.index.to_numpy(), lab["period5"].to_numpy(), out)

    m = pd.DataFrame(rows)
    m.to_csv(out / "metrics.csv", index=False)
    print("\n" + m.drop(columns="sec").to_string(index=False))
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"\n完成：{out}（{size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
