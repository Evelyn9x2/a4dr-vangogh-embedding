#!/usr/bin/env python3
"""TURTLE 重點設定的配對 bootstrap（k=5 與 k=3），並存下分群結果。

用法：python turtle_boot.py（需要 torch）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari

import deconf_fusion as base
from turtle_vg import turtle

MACRO = {"dutch": "dutch", "paris": "paris", "arles": "south", "saint_remy": "south", "auvers": "south"}
# (去干擾, 表示空間, γ)：取 turtle.log 中各組最佳的 γ
CONFIGS = [
    ("raw", ("csd",), 3.0),
    ("leace", ("csd",), 3.0),
    ("leace", ("csd", "dinov3"), 10.0),
    ("leace", ("clip", "csd", "dinov3"), 3.0),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/deconf/results/turtle_boot")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--outer-steps", type=int, default=2000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}", flush=True)

    X, lab = base.load(args.artifacts, args.subset)
    y5 = lab["period5"].to_numpy()
    y3 = np.array([MACRO[p] for p in y5])
    genre = lab["genre"].fillna("unknown").to_numpy()
    n = len(y5)
    Z = {f: base.std_pca(X[f]) for f in base.FEATS}

    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(args.n_boot)]

    rows, saved = [], {}
    for k, y in [(5, y5), (3, y3)]:
        ref = [KMeans(k, n_init=10, random_state=s).fit_predict(Z["csd"]) for s in base.SEEDS]

        def score(idx, cl):
            return (np.mean([ari(y[idx], c[idx]) for c in cl]),
                    np.mean([ami(y[idx], c[idx]) for c in cl]))

        ref_b = [score(b, ref) for b in boots]
        ref_p = score(np.arange(n), ref)
        rows.append(dict(k=k, setting="raw CSD + KMeans（基準）", ARI=ref_p[0], AMI=ref_p[1]))

        for dname, space, gamma in CONFIGS:
            Zd = {f: base.DECONF[dname](Z[f], genre) for f in space}
            Zd = {f: z / np.sqrt((z ** 2).sum(1).mean()) for f, z in Zd.items()}
            cl = [turtle([Zd[f] for f in space], k, gamma, s, outer_steps=args.outer_steps, device=device)
                  for s in base.SEEDS]
            name = f"TURTLE {dname} {'+'.join(space)} γ={gamma:g}"
            saved[f"k{k}_{dname}_{'-'.join(space)}"] = np.array(cl)
            p = score(np.arange(n), cl)
            row = dict(k=k, setting=name, ARI=p[0], AMI=p[1])
            for i, m in enumerate(["ARI", "AMI"]):
                diff = np.array([score(b, cl)[i] - r[i] for b, r in zip(boots, ref_b)])
                lo, hi = np.percentile(diff, [2.5, 97.5])
                mark = "▲" if lo > 0 else ("▼" if hi < 0 else "")
                row[f"{m}_vs_csd"] = f"{p[i] - ref_p[i]:+.3f} [{lo:+.3f},{hi:+.3f}]{mark}"
            rows.append(row)
            print(f"k={k} {name:40s} ARI={p[0]:.3f} {row['ARI_vs_csd']}  AMI={p[1]:.3f} {row['AMI_vs_csd']}",
                  flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "turtle_bootstrap.csv", index=False)
    np.savez(args.out / "turtle_labels.npz", qids=lab.index.to_numpy(), **saved)
    pd.set_option("display.width", 250)
    print("\n" + df.round(3).to_string(index=False))
    print(f"\n結果寫到 {args.out}")


if __name__ == "__main__":
    main()
