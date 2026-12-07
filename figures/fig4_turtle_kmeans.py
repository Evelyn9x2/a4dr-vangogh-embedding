#!/usr/bin/env python3
"""比較圖 4：K-means 與 TURTLE 的分群比較，上排油畫、下排素描。

左：ARI／AMI（研究結果，10 個種子平均；油畫取自 turtle_boot.py，素描取自 turtle_drw.py）；右：k=5 的群大小。
顏色代表分群方法（K-means 藍、TURTLE 橘），斜線代表原始 CSD、實心代表 LEACE 去干擾後的表示。
用法：python fig4_turtle_kmeans.py <site 資料夾> <輸出資料夾> [dpi]
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "Noto Sans CJK TC"
plt.rcParams["hatch.linewidth"] = 1.2

site, out = Path(sys.argv[1]), Path(sys.argv[2])
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 200
out.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, INK, MUTED = "#3a6fb0", "#e07a24", "#222222", "#6b6b6b"
METRICS = ["五期 ARI\n(k=5)", "五期 AMI\n(k=5)", "三大階段 ARI\n(k=3)", "三大階段 AMI\n(k=3)"]
# (名稱, 顏色, 是否原始 CSD, [ARI5, AMI5, ARI3, AMI3])
OIL = [("K-means 原始 CSD", BLUE, True, [0.218, 0.367, 0.364, 0.426]),
       ("TURTLE 原始 CSD", ORANGE, True, [0.217, 0.311, 0.376, 0.437]),
       ("K-means LEACE 去題材後合併", BLUE, False, [0.246, 0.325, 0.525, 0.452]),
       ("TURTLE LEACE 去題材後合併", ORANGE, False, [0.278, 0.320, 0.291, 0.336])]
DRW = [("K-means 原始 CSD", BLUE, True, [0.340, 0.336, 0.212, 0.187]),
       ("TURTLE 原始 CSD", ORANGE, True, [0.311, 0.320, 0.226, 0.205]),
       ("K-means CSD 去媒材＋速寫本", BLUE, False, [0.127, 0.132, 0.085, 0.075]),
       ("TURTLE CSD 去媒材＋速寫本", ORANGE, False, [0.133, 0.157, 0.077, 0.069])]

o = pd.read_csv(site / "data.csv")
d = pd.read_csv(site / "drawings.csv")
desc = lambda s: sorted(s.value_counts().tolist(), reverse=True)
SIZES = {
    "oil": [("真實五期", INK, "o", desc(o["period"])),
            ("K-means LEACE 去題材後合併（網頁）", BLUE, "s", desc(o["k5_fus"])),
            ("TURTLE LEACE 去題材後合併", ORANGE, "^", [103, 95, 91, 87, 82])],
    "drw": [("真實五期", INK, "o", desc(d["period"])),
            ("K-means 原始 CSD", BLUE, "s", [208, 154, 120, 95, 58]),
            ("TURTLE 原始 CSD", ORANGE, "^", [176, 149, 118, 102, 90])],
}


def bars(ax, methods, title):
    x, w = np.arange(len(METRICS)), 0.2
    for i, (name, c, raw, v) in enumerate(methods):
        kw = dict(facecolor="white", edgecolor=c, hatch="///", lw=1.4) if raw else dict(color=c)
        rs = ax.bar(x + (i - 1.5) * w, v, w * 0.9, label=name, **kw)
        for r, t in zip(rs, v):
            ax.text(r.get_x() + r.get_width() / 2, t + 0.008, f"{t:.3f}", ha="center", fontsize=7.6, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(METRICS, fontsize=9.5)
    ax.set_ylim(0, 0.62)
    ax.set_title(title, fontsize=11.5, loc="left", color=INK)
    ax.legend(fontsize=8.6, frameon=False, loc="upper left", ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)


def sizes(ax, key, title):
    for name, c, mk, s in SIZES[key]:
        ax.plot(range(1, 6), s, marker=mk, color=c, label=name, lw=1.8)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([f"第 {i} 大" for i in range(1, 6)])
    ax.set_ylabel("件數", color=MUTED); ax.set_ylim(0, 260)
    ax.set_title(title, fontsize=11.5, loc="left", color=INK)
    ax.legend(fontsize=8.6, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)


fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), gridspec_kw={"width_ratios": [1.45, 1]})
bars(axes[0, 0], OIL, "油畫（458 件）：五期 ARI 最高是 TURTLE＋LEACE 合併，三大階段最高是 K-means＋LEACE 合併")
sizes(axes[0, 1], "oil", "油畫 k=5 群大小：TURTLE 把各群分得差不多大")
bars(axes[1, 0], DRW, "素描（635 件）：五期最高仍是 K-means＋原始 CSD；TURTLE 只在三大階段略高（不顯著）")
sizes(axes[1, 1], "drw", "素描 k=5 群大小：真實五期很不平均（亞爾 37 件）")
fig.text(0.01, 0.005, "ARI／AMI 為研究結果的 10 個種子平均。顏色＝分群方法，斜線＝原始 CSD，實心＝LEACE 去干擾後。"
         "油畫的 LEACE 是 CSD、DINOv3 各自去題材後合併；素描合併後更差，所以用 CSD 去媒材＋速寫本。TURTLE 為依論文重寫的精簡版。",
         fontsize=8.8, color=MUTED)
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig(out / "fig4_turtle_kmeans.png", dpi=dpi)
plt.close(fig)
print("完成：", out)
