#!/usr/bin/env python3
"""比較圖 4：K-means 與 TURTLE 的分群比較（油畫）。

左：ARI／AMI，取自研究結果（10 個種子平均）；右：k=5 的群大小。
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

site, out = Path(sys.argv[1]), Path(sys.argv[2])
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 200
out.mkdir(parents=True, exist_ok=True)

methods = ["K-means 原始 CSD", "K-means LEACE 去題材後合併", "TURTLE LEACE 去題材後合併"]
colors = ["#9ca3af", "#3a6fb0", "#e07a24"]
vals = {"五期 ARI\n(k=5)": [0.218, 0.246, 0.278], "五期 AMI\n(k=5)": [0.367, 0.325, 0.320],
        "三大階段 ARI\n(k=3)": [0.364, 0.525, 0.291], "三大階段 AMI\n(k=3)": [0.426, 0.452, 0.336]}
turtle_sizes = [103, 95, 91, 87, 82]   # 研究結果：TURTLE LEACE 去題材後合併，k=5

o = pd.read_csv(site / "data.csv")
sizes = {
    "真實五期": sorted(o["period"].value_counts().tolist(), reverse=True),
    "K-means（網頁，LEACE 去題材後合併）": sorted(o["k5_fus"].value_counts().tolist(), reverse=True),
    "TURTLE（研究，LEACE 去題材後合併）": turtle_sizes,
}

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.9), gridspec_kw={"width_ratios": [1.35, 1]})
x, w = np.arange(len(vals)), 0.26
for i, (name, c) in enumerate(zip(methods, colors)):
    v = [vals[k][i] for k in vals]
    bars = a1.bar(x + (i - 1) * w, v, w, color=c, label=name)
    for r, t in zip(bars, v):
        a1.text(r.get_x() + r.get_width() / 2, t + 0.008, f"{t:.3f}", ha="center", fontsize=8.5)
a1.set_xticks(x); a1.set_xticklabels(list(vals), fontsize=10); a1.set_ylim(0, 0.6)
a1.set_title("分群方法比較（油畫，研究結果的 10 個種子平均）", fontsize=11.5)
a1.legend(fontsize=9, frameon=False, loc="upper left")
a1.spines[["top", "right"]].set_visible(False)

for (name, s), c, mk in zip(sizes.items(), ["#111827", "#3a6fb0", "#e07a24"], ["o", "s", "^"]):
    a2.plot(range(1, 6), s, marker=mk, color=c, label=name, lw=1.8)
a2.set_xticks(range(1, 6)); a2.set_xticklabels([f"第 {i} 大" for i in range(1, 6)])
a2.set_ylabel("件數"); a2.set_ylim(0, 190)
a2.set_title("k=5 的群大小：TURTLE 傾向把各群分得一樣大", fontsize=11.5)
a2.legend(fontsize=9, frameon=False)
a2.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
fig.savefig(out / "fig4_turtle_kmeans.png", dpi=dpi)
plt.close(fig)
print("完成：", out)
