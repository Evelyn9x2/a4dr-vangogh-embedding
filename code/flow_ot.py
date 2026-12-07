#!/usr/bin/env python3
"""風格流：參考 Stylistic Flows（Ma et al., ICCV 2025）的精簡版。

在 50 維表示上，對相鄰兩期（荷蘭→巴黎→亞爾→聖雷米→奧維）的作品求熵正則化最佳傳輸（Sinkhorn），
不訓練生成模型。輸出每件作品在下一期最對應的 3 幅作品與權重，以及各次轉換的傳輸指標。
用法：python flow_ot.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import KMeans

import deconf_fusion as base
import export_a4dr as oil
import export_drawings as drw

ORDER = ["dutch", "paris", "arles", "saint_remy", "auvers"]
TOP = 3


def sinkhorn(C, eps, iters=3000, tol=1e-9):
    """熵正則化最佳傳輸（log-domain），兩邊都是均勻分布。回傳傳輸計畫 P（列和 1/nA、行和 1/nB）。"""
    nA, nB = C.shape
    la, lb = np.full(nA, -np.log(nA)), np.full(nB, -np.log(nB))
    f, g = np.zeros(nA), np.zeros(nB)
    for _ in range(iters):
        f = eps * (la - logsumexp((g[None, :] - C) / eps, axis=1))
        g_new = eps * (lb - logsumexp((f[:, None] - C) / eps, axis=0))
        if np.abs(g_new - g).max() < tol:
            g = g_new
            break
        g = g_new
    return np.exp((f[:, None] + g[None, :] - C) / eps)


def run(dataset, views, ids, y5, out, eps):
    flow = pd.DataFrame({"qid": ids, "period": y5})
    rows = []
    for key, z in views.items():
        k5 = KMeans(5, n_init=10, random_state=0).fit_predict(z)   # 和網頁相同
        to_col, w_col = [""] * len(ids), [""] * len(ids)
        for a, b in zip(ORDER[:-1], ORDER[1:]):
            ia, ib = np.where(y5 == a)[0], np.where(y5 == b)[0]
            C = ((z[ia, None, :] - z[None, ib, :]) ** 2).sum(-1)   # 50 維的平方歐氏距離
            scale = np.median(C)
            P = sinkhorn(C / scale, eps)
            err = max(np.abs(P.sum(1) - 1 / len(ia)).max() * len(ia), np.abs(P.sum(0) - 1 / len(ib)).max() * len(ib))
            for r, i in enumerate(ia):
                w = P[r] / P[r].sum()
                top = np.argsort(-w)[:TOP]
                to_col[i] = ";".join(ids[ib[j]] for j in top)
                w_col[i] = ";".join(f"{w[j]:.3f}" for j in top)
            r = {
                "dataset": dataset, "view": key, "from": a, "to": b, "n_from": len(ia), "n_to": len(ib),
                "ot_dist": round(float(np.sqrt((P * C).sum())), 4),          # 傳輸距離（該視圖的單位）
                "ot_rel": round(float((P * C).sum() / C.mean()), 3),         # 相對成本：除以隨機配對的平均距離
                "same_cluster": round(float((P * (k5[ia][:, None] == k5[ib][None, :])).sum()), 3),
                "marginal_err": round(float(err), 4),
            }
            rows.append(r)
            print("  ", r, flush=True)
        flow[f"ot_to_{key}"] = to_col
        flow[f"ot_w_{key}"] = w_col
    flow.to_csv(out / f"flow_{dataset}.csv", index=False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--drw-artifacts", type=Path, default=None)
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/a4dr/flow")
    ap.add_argument("--eps", type=float, default=0.02, help="熵正則化強度（相對於中位數距離）")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    X, lab = base.load(args.artifacts, args.subset)
    genre = lab["genre"].fillna("unknown").to_numpy()
    print(f"油畫 n = {len(lab)}", flush=True)
    rows += run("oil", oil.build_views(X, genre), lab.index.to_numpy(), lab["period5"].to_numpy(), out, args.eps)

    X, lab = drw.load(args.drw_artifacts or args.artifacts)
    kind = lab["kind"].astype(str).to_numpy()
    sb = lab["sketchbook"].fillna("none").astype(str).to_numpy()
    Z = {f: base.std_pca(X[f]) for f in ("clip", "csd")}
    csd_k = base.deconf_leace(Z["csd"], kind)
    views = {"clip": Z["clip"], "csd": Z["csd"], "csd_k": csd_k, "csd_ks": base.deconf_leace(csd_k, sb)}
    print(f"素描 n = {len(lab)}", flush=True)
    rows += run("drw", views, lab.index.to_numpy(), lab["period5"].to_numpy(), out, args.eps)

    m = pd.DataFrame(rows)
    m.to_csv(out / "metrics.csv", index=False)
    print("\n" + m.drop(columns=["n_from", "n_to"]).to_string(index=False))
    size = sum(p.stat().st_size for p in out.iterdir())
    print(f"\n完成：{out}（{size / 1024:.0f} KB）")


if __name__ == "__main__":
    main()
