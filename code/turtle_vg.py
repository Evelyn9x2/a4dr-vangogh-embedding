#!/usr/bin/env python3
"""TURTLE 多表示空間分群（Gadetsky et al., ICML 2024）的精簡重寫版，非官方程式。

找一種分群，讓每個表示空間的線性分類器都能學會；熵正則項 γ 讓群大小分散。
設定：{csd, csd+dinov3, clip+csd+dinov3} × {raw, leace} × γ {3, 10, 30}，各 10 個種子。
用法：python turtle_vg.py（需要 torch）
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari

import deconf_fusion as base

SPACES = [("csd",), ("csd", "dinov3"), ("clip", "csd", "dinov3")]
DECONFS = ["raw", "leace"]
GAMMAS = [3.0, 10.0, 30.0]


def turtle(zs, C, gamma, seed, outer_steps=2000, inner_steps=10, outer_lr=1e-3, inner_lr=1e-3,
           device="cpu"):
    torch.manual_seed(seed)
    zs = [torch.tensor(z, dtype=torch.float32, device=device) for z in zs]
    heads = [torch.nn.utils.parametrizations.weight_norm(torch.nn.Linear(z.shape[1], C)).to(device)
             for z in zs]
    opt = torch.optim.Adam([p for h in heads for p in h.parameters()], lr=outer_lr)
    inner = [torch.zeros(z.shape[1], C, device=device, requires_grad=True) for z in zs]
    inner_b = [torch.zeros(C, device=device, requires_grad=True) for _ in zs]
    inner_opt = torch.optim.Adam(inner + inner_b, lr=inner_lr)

    for _ in range(outer_steps):
        probs = [F.softmax(h(z), dim=1) for h, z in zip(heads, zs)]
        tau = torch.stack(probs).mean(0)

        # 內層：固定 τ，訓練各空間的線性分類器
        for _ in range(inner_steps):
            inner_opt.zero_grad()
            loss_in = sum(F.cross_entropy(z @ w + b, tau.detach()) for z, w, b in zip(zs, inner, inner_b))
            loss_in.backward()
            inner_opt.step()

        # 外層：讓 τ 容易被學會，並保持群大小分散
        pred_err = sum(F.cross_entropy(z @ w.detach() + b.detach(), tau)
                       for z, w, b in zip(zs, inner, inner_b))
        entr = 0.0
        for p in probs:
            m = p.mean(0)
            entr = entr + (-(m * torch.log(m + 1e-12)).sum())
        loss = pred_err - gamma * entr
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        tau = torch.stack([F.softmax(h(z), dim=1) for h, z in zip(heads, zs)]).mean(0)
    return tau.argmax(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/deconf/results")
    ap.add_argument("--outer-steps", type=int, default=2000)
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")

    X, lab = base.load(args.artifacts, args.subset)
    y = lab["period5"].to_numpy()
    genre = lab["genre"].fillna("unknown").to_numpy()
    known = genre != "unknown"
    Z = {f: base.std_pca(X[f]) for f in base.FEATS}

    rows = []
    for dname in DECONFS:
        Zd = {f: base.DECONF[dname](Z[f], genre) for f in base.FEATS}
        # 各空間縮放成平均範數 1
        Zd = {f: z / np.sqrt((z ** 2).sum(1).mean()) for f, z in Zd.items()}
        for space in SPACES:
            for gamma in GAMMAS:
                labs = [turtle([Zd[f] for f in space], base.K_CLUSTERS, gamma, s,
                               outer_steps=args.outer_steps, device=device)
                        for s in range(args.seeds)]
                sizes = np.mean([np.sort(np.bincount(l, minlength=base.K_CLUSTERS))[::-1] for l in labs], 0)
                row = dict(
                    deconf=dname, space="+".join(space), gamma=gamma,
                    ARI=np.mean([ari(y, l) for l in labs]),
                    ARI_sd=np.std([ari(y, l) for l in labs]),
                    AMI_period=np.mean([ami(y, l) for l in labs]),
                    AMI_genre=np.mean([ami(genre[known], l[known]) for l in labs]),
                    n_clusters_used=np.mean([len(np.unique(l)) for l in labs]),
                    cluster_sizes="/".join(f"{s:.0f}" for s in sizes),
                )
                rows.append(row)
                print(f"{dname:6s} {row['space']:18s} γ={gamma:<4} ARI={row['ARI']:.3f}±{row['ARI_sd']:.3f} "
                      f"AMI_p={row['AMI_period']:.3f} AMI_g={row['AMI_genre']:.3f} 群大小={row['cluster_sizes']}",
                      flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / "turtle.csv", index=False)
    print(f"\n參考：真實時期件數 {pd.Series(y).value_counts().to_dict()}")
    print(f"結果寫到 {args.out / 'turtle.csv'}")


if __name__ == "__main__":
    main()
