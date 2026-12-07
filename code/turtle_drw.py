#!/usr/bin/env python3
"""素描的 TURTLE（對應油畫的 turtle_vg.py＋turtle_boot.py）。

干擾因素換成媒材（kind）和速寫本（sketchbook）：LEACE 先去媒材、再去速寫本，和網頁的 csd_ks 相同。
1. γ 掃描：表示空間 {csd, csd+dinov3, 三種} × 去干擾 {raw, leace} × γ {3, 10, 30}，k=5，各 10 個種子。
2. 每組取 ARI 最高的 γ，再跑 k=3；和 K-means 做配對 bootstrap（1,000 次）。
   基準是 raw CSD + K-means（和油畫相同），另列同一輸入的 K-means 方便對照。
輸出（--out，預設 ~/project/tzuling/a4dr/turtle_drw/，約 1 MB）：
  sweep.csv    γ 掃描
  boot.csv     各組最佳 γ vs 基準（k=5、k=3）
  labels.npz   每組 10 個種子的分群
和 deconf_fusion.py、export_a4dr.py、export_drawings.py、turtle_vg.py 放在同一個資料夾。
用法：
  ~/.local/bin/uv run --offline --no-project --with numpy,pandas,scipy,scikit-learn,torch python turtle_drw.py
約 40–60 分鐘；趕時間可加 --seeds 5（約一半時間）。
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari

import deconf_fusion as base
import export_drawings as drw
from export_a4dr import MACRO
from turtle_vg import turtle

SPACES = [("csd",), ("csd", "dinov3"), ("clip", "csd", "dinov3")]
DECONFS = ["raw", "leace"]
GAMMAS = [3.0, 10.0, 30.0]


def unit(z):
    return z / np.sqrt((z ** 2).sum(1).mean())   # 平均範數縮成 1，和油畫相同


def sizes(labs, k):
    return "/".join(f"{s:.0f}" for s in np.mean([np.sort(np.bincount(l, minlength=k))[::-1] for l in labs], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/a4dr/turtle_drw")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--outer-steps", type=int, default=2000)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = range(args.seeds)

    X, lab = drw.load(args.artifacts)
    ids = lab.index.to_numpy()
    y5 = lab["period5"].to_numpy()
    y3 = np.array([MACRO[p] for p in y5])
    kind = lab["kind"].astype(str).to_numpy()
    sb = lab["sketchbook"].fillna("none").astype(str).to_numpy()
    n = len(y5)
    print(f"device = {device}，素描 n = {n}", flush=True)

    Z = {f: base.std_pca(X[f]) for f in base.FEATS}
    rep = {"raw": {f: unit(Z[f]) for f in base.FEATS},
           "leace": {f: unit(base.deconf_leace(base.deconf_leace(Z[f], kind), sb)) for f in base.FEATS}}

    def run(d, space, k, gamma):
        return [turtle([rep[d][f] for f in space], k, gamma, s, outer_steps=args.outer_steps, device=device)
                for s in seeds]

    def nuis(labs):
        return (np.mean([ami(sb, l) for l in labs]), np.mean([ami(kind, l) for l in labs]))

    # 1. γ 掃描（k=5）
    rows, saved, best = [], {}, {}
    total, done, t0 = len(DECONFS) * len(SPACES) * len(GAMMAS), 0, time.time()
    for d in DECONFS:
        for space in SPACES:
            for gamma in GAMMAS:
                labs = run(d, space, 5, gamma)
                saved[f"k5_{d}_{'-'.join(space)}_g{gamma:g}"] = np.array(labs)
                a = [ari(y5, l) for l in labs]
                sb_ami, kind_ami = nuis(labs)
                row = dict(deconf=d, space="+".join(space), gamma=gamma, ARI=np.mean(a), ARI_sd=np.std(a),
                           AMI_period=np.mean([ami(y5, l) for l in labs]),
                           AMI_sketchbook=sb_ami, AMI_kind=kind_ami, cluster_sizes=sizes(labs, 5))
                rows.append(row)
                if row["ARI"] > best.get((d, space), (None, -1))[1]:
                    best[(d, space)] = (gamma, row["ARI"])
                done += 1
                left = (time.time() - t0) / done * (total - done)
                print(f"[{done}/{total}] {d:5s} {row['space']:16s} γ={gamma:<4g} ARI={row['ARI']:.3f}±{row['ARI_sd']:.3f} "
                      f"AMI={row['AMI_period']:.3f} 速寫本={sb_ami:.3f} 媒材={kind_ami:.3f} 群={row['cluster_sizes']}"
                      f"（預估剩 {left / 60:.0f} 分）", flush=True)
    pd.DataFrame(rows).round(4).to_csv(args.out / "sweep.csv", index=False)

    # 2. 最佳 γ：k=5 沿用掃描結果，k=3 重跑；和 K-means 配對 bootstrap
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(args.n_boot)]
    out = []
    for k, y in [(5, y5), (3, y3)]:
        def score(idx, cl):
            return (np.mean([ari(y[idx], c[idx]) for c in cl]), np.mean([ami(y[idx], c[idx]) for c in cl]))

        ref = [KMeans(k, n_init=10, random_state=s).fit_predict(Z["csd"]) for s in seeds]
        ref_b = [score(b, ref) for b in boots]
        ref_p = score(np.arange(n), ref)
        out.append(dict(k=k, setting="raw CSD + K-means（基準）", ARI=ref_p[0], AMI=ref_p[1],
                        AMI_sketchbook=nuis(ref)[0], AMI_kind=nuis(ref)[1], cluster_sizes=sizes(ref, k)))
        for (d, space), (gamma, _) in best.items():
            x = np.hstack([rep[d][f] for f in space])
            cands = {}
            if (d, space) != ("raw", ("csd",)):   # raw CSD 的 K-means 就是基準
                cands[f"K-means {d} {'+'.join(space)}"] = [KMeans(k, n_init=10, random_state=s).fit_predict(x)
                                                           for s in seeds]
            tl = saved[f"k5_{d}_{'-'.join(space)}_g{gamma:g}"] if k == 5 else np.array(run(d, space, 3, gamma))
            if k == 3:
                saved[f"k3_{d}_{'-'.join(space)}_g{gamma:g}"] = tl
            cands[f"TURTLE {d} {'+'.join(space)} γ={gamma:g}"] = list(tl)
            for name, cl in cands.items():
                p = score(np.arange(n), cl)
                row = dict(k=k, setting=name, ARI=p[0], AMI=p[1], AMI_sketchbook=nuis(cl)[0], AMI_kind=nuis(cl)[1],
                           cluster_sizes=sizes(cl, k))
                cl_b = [score(b, cl) for b in boots]
                for i, m in enumerate(["ARI", "AMI"]):
                    diff = np.array([c[i] - r[i] for c, r in zip(cl_b, ref_b)])
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    mark = "▲" if lo > 0 else ("▼" if hi < 0 else "")
                    row[f"{m}_vs_base"] = f"{p[i] - ref_p[i]:+.3f} [{lo:+.3f},{hi:+.3f}]{mark}"
                out.append(row)
                print(f"k={k} {name:38s} ARI={p[0]:.3f} {row['ARI_vs_base']}  AMI={p[1]:.3f} {row['AMI_vs_base']}",
                      flush=True)

    df = pd.DataFrame(out)
    df.round(4).to_csv(args.out / "boot.csv", index=False)
    np.savez_compressed(args.out / "labels.npz", ids=ids, period=y5, **saved)
    pd.set_option("display.width", 250)
    print("\n" + df.round(3).to_string(index=False))
    print(f"\n真實時期件數 {pd.Series(y5).value_counts().to_dict()}")
    print(f"完成：{args.out}（共 {(time.time() - t0) / 60:.0f} 分）")


if __name__ == "__main__":
    main()
