#!/usr/bin/env python3
"""比較圖 3：LEACE 去干擾後的表示法在 PCA、t-SNE、UMAP 下的投影。

用法：python fig3_dr_methods.py <dr_compare 資料夾> <輸出資料夾> [dpi]
"""
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Noto Sans CJK TC"

drdir, out = Path(sys.argv[1]), Path(sys.argv[2])
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 200
out.mkdir(parents=True, exist_ok=True)

m = pd.read_csv(drdir / "metrics.csv").set_index(["dataset", "view", "method"])
PER = {"dutch": ("荷蘭", "#6b4226"), "paris": ("巴黎", "#2a9d8f"), "arles": ("亞爾", "#e9b730"),
       "saint_remy": ("聖雷米", "#3a6fb0"), "auvers": ("奧維", "#d1495b")}
DRN = {"pca": "PCA", "tsne": "t-SNE", "umap": "UMAP"}
rows = [("oil", "fus", "油畫・CSD＋DINOv3（LEACE 去題材後合併）"),
        ("drw", "csd_ks", "素描・CSD（LEACE 去媒材＋速寫本）")]

fig, axs = plt.subplots(2, 3, figsize=(12.5, 8.2))
for i, (ds, v, name) in enumerate(rows):
    co = pd.read_csv(drdir / f"coords_{ds}.csv")
    for j, meth in enumerate(["pca", "tsne", "umap"]):
        ax, r = axs[i, j], m.loc[(ds, v, meth)]
        ax.scatter(co[f"x_{v}_{meth}"], co[f"y_{v}_{meth}"], c=[PER[p][1] for p in co["period"]],
                   s=8, lw=0.2, edgecolors="white")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#ccc")
        ax.set_title(f"{DRN[meth]}\n可信度 {r.trust5:.3f} · 近鄰保留 {r.keep5 * 100:.0f}% · 圖上同時期 {r.same2d * 100:.0f}%",
                     fontsize=10)
        if j == 0:
            ax.set_ylabel(name, fontsize=10.5)
fig.suptitle("LEACE 去干擾後的表示法，三種降維方法的投影（依創作時期著色）", fontsize=12.5)
h = [Line2D([], [], marker="o", ls="", color=c, label=n, markersize=6) for n, c in PER.values()]
fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=9.5)
fig.tight_layout(rect=(0, 0.04, 1, 0.96))
fig.savefig(out / "fig3_dr_methods.png", dpi=dpi)
plt.close(fig)
print("完成：", out)
