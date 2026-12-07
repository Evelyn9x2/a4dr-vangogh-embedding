#!/usr/bin/env python3
"""三大階段評估（k=3）：dutch、paris、south（arles＋saint_remy＋auvers）。

24 個設定改分 3 群，算 ARI3／AMI3、題材 AMI、kNN 準確率與穩定度，
並對 raw CSD 做配對 bootstrap，存重點設定的混淆矩陣。
用法：python macro3.py
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari
from sklearn.metrics import balanced_accuracy_score

import deconf_fusion as base
import stats_bootstrap as sb

MACRO = {"dutch": "dutch", "paris": "paris", "arles": "south", "saint_remy": "south", "auvers": "south"}
ORDER = ["dutch", "paris", "south"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/deconf/results/macro3")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    base.K_CLUSTERS = 3  # stats_bootstrap.cluster() 會讀這個值

    X, lab = base.load(args.artifacts, args.subset)
    y5 = lab["period5"].to_numpy()
    y = np.array([MACRO[p] for p in y5])
    genre = lab["genre"].fillna("unknown").to_numpy()
    known = genre != "unknown"
    date_mid = pd.to_numeric(lab["date_mid"], errors="coerce").to_numpy()
    n = len(y)
    print(f"n = {n}，三大階段：{pd.Series(y).value_counts().to_dict()}", flush=True)

    cfg = sb.build_configs(X, genre)
    fitted = {}
    for key, (kind, data) in cfg.items():
        clusters = [sb.cluster(kind, data, s) for s in base.SEEDS]
        pred, _ = sb.knn_preds(kind, data, y, date_mid)
        fitted[key] = (clusters, pred)
    print("分群完成，開始 bootstrap 與穩定度 …", flush=True)

    def scores(idx, clusters, pred):
        yy, kk = y[idx], known[idx]
        return {
            "ARI3": np.mean([ari(yy, c[idx]) for c in clusters]),
            "AMI3": np.mean([ami(yy, c[idx]) for c in clusters]),
            "kNN3_bacc": balanced_accuracy_score(yy, pred[idx]),
        }

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    full = np.arange(n)
    ref = ("raw", "csd")
    ref_samples = [scores(b, *fitted[ref]) for b in boots]

    srng = np.random.default_rng(1)
    subs = [np.sort(srng.choice(n, int(0.9 * n), replace=False)) for _ in range(20)]

    rows = []
    for key, (kind, data) in cfg.items():
        clusters, pred = fitted[key]
        p = scores(full, clusters, pred)
        row = {"deconf": key[0], "rep": key[1], **p,
               "AMI_genre": np.mean([ami(genre[known], c[known]) for c in clusters])}
        if key != ref:
            samples = [scores(b, clusters, pred) for b in boots]
            for m in ["ARI3", "AMI3", "kNN3_bacc"]:
                diff = np.array([a[m] - b[m] for a, b in zip(samples, ref_samples)])
                lo, hi = np.percentile(diff, [2.5, 97.5])
                mark = "▲" if lo > 0 else ("▼" if hi < 0 else "")
                row[f"{m}_vs_csd"] = f"{p[m] - scores(full, *fitted[ref])[m]:+.3f} [{lo:+.3f},{hi:+.3f}]{mark}"
        labs = [sb.cluster(kind, data, i, idx) for i, idx in enumerate(subs)]
        pair = []
        for i, j in itertools.combinations(range(len(subs)), 2):
            _, ii, jj = np.intersect1d(subs[i], subs[j], return_indices=True)
            pair.append(ari(labs[i][ii], labs[j][jj]))
        row["stability"] = np.mean(pair)
        rows.append(row)
        print(f"  {key[0]:6s} {key[1]:28s} ARI3={p['ARI3']:.3f} AMI3={p['AMI3']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "macro3.csv", index=False)

    pd.set_option("display.width", 250)
    lines = ["=== 三大階段（k=3）===",
             df[["deconf", "rep", "ARI3", "AMI3", "AMI_genre", "kNN3_bacc", "stability"]].round(3).to_string(index=False),
             "\n=== 和 raw CSD 比（配對 bootstrap 95%）===",
             df[["deconf", "rep", "ARI3_vs_csd", "AMI3_vs_csd", "kNN3_bacc_vs_csd"]].to_string(index=False)]
    for key in sb.KEY_CONFIGS:
        c0 = fitted[key][0][0]
        lines.append(f"\n=== 三大階段 × 群（{key[0]} / {key[1]}，種子 0）===")
        ct3 = pd.crosstab(pd.Categorical(y, ORDER), c0, rownames=["macro"], colnames=["cluster"])
        lines.append(ct3.to_string())
        lines.append("（細分五期）")
        ct5 = pd.crosstab(pd.Categorical(y5, ["dutch", "paris", "arles", "saint_remy", "auvers"]), c0,
                          rownames=["period"], colnames=["cluster"])
        lines.append(ct5.to_string())
        tag = f"{key[0]}_{key[1]}".replace("(", "_").replace(")", "").replace("+", "-")
        ct3.to_csv(args.out / f"confusion_macro3_{tag}.csv")
    text = "\n".join(lines)
    (args.out / "summary_macro3.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"\n全部寫到 {args.out}")


if __name__ == "__main__":
    main()
