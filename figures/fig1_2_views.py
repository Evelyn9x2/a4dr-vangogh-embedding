#!/usr/bin/env python3
"""比較圖 1、2：油畫與素描各視圖的 t-SNE 投影。

用法：python fig1_2_views.py <site 資料夾> <輸出資料夾> [dpi]
"""
import json
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams["font.family"] = "Noto Sans CJK TC"   # 需要中文字型

site, out = Path(sys.argv[1]), Path(sys.argv[2])
dpi = int(sys.argv[3]) if len(sys.argv) > 3 else 200
out.mkdir(parents=True, exist_ok=True)

o = pd.read_csv(site / "data.csv")
d = pd.read_csv(site / "drawings.csv", dtype={"sketchbook": str})
mo = json.loads((site / "meta.json").read_text(encoding="utf-8"))["views"]
md = json.loads((site / "meta_drawings.json").read_text(encoding="utf-8"))["views"]

PER = {"dutch": ("荷蘭", "#6b4226"), "paris": ("巴黎", "#2a9d8f"), "arles": ("亞爾", "#e9b730"),
       "saint_remy": ("聖雷米", "#3a6fb0"), "auvers": ("奧維", "#d1495b")}
SB = {"none": ("非速寫本", "#c9c9c9"), "d0411": ("d0411", "#d1495b"), "d0412": ("d0412", "#2a9d8f"),
      "d0413": ("d0413", "#e9b730"), "d0414": ("d0414", "#5a3fa0")}


def panel(ax, df, view, col, pal, title):
    if col == "sketchbook":   # 速寫本內頁畫在上層
        df = df.sort_values(col, key=lambda s: s.eq("none") * -1)
    ax.scatter(df[f"x_{view}_tsne"], df[f"y_{view}_tsne"], c=[pal[c][1] for c in df[col]],
               s=9, lw=0.2, edgecolors="white")
    ax.set_title(title, fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#ccc")


def handles(pal):
    return [Line2D([], [], marker="o", ls="", color=c, label=n, markersize=6) for n, c in pal.values()]


# 比較圖 1：油畫
names = {"clip": "CLIP（原始）", "csd": "CSD（原始）", "fus": "CSD＋DINOv3（LEACE 去題材後合併）"}
fig, axs = plt.subplots(1, 3, figsize=(12, 4.3))
for ax, v in zip(axs, names):
    m = mo[v]
    panel(ax, o, v, "period", PER,
          f"{names[v]}\nARI k=5 {m['ari_k5']:.3f} · k=3 {m['ari_k3']:.3f} · 題材 AMI {m['genre_ami_k5']:.3f}")
fig.suptitle("油畫 458 件：三種表示法的 t-SNE 投影（依創作時期著色）", fontsize=12.5)
fig.legend(handles=handles(PER), loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.08, 1, 0.97))
fig.savefig(out / "fig1_oil_views.png", dpi=dpi)
plt.close(fig)

# 比較圖 2：素描
names = {"clip": "CLIP（原始）", "csd": "CSD（原始）", "csd_k": "CSD（LEACE 去媒材）", "csd_ks": "CSD（去媒材＋速寫本）"}
fig, axs = plt.subplots(2, 4, figsize=(13, 7.2))
for j, v in enumerate(names):
    m = md[v]
    panel(axs[0, j], d, v, "period", PER, f"{names[v]}\nARI k=5 {m['ari_k5']:.3f} · 媒材 AMI {m['kind_ami_k5']:.3f}")
    panel(axs[1, j], d, v, "sketchbook", SB,
          f"速寫本 AMI {m['sketchbook_ami_k5']:.3f} · 奧維近鄰同期 {m['auvers_nn_same'] * 100:.0f}%")
fig.suptitle("線條素描 635 件的 t-SNE 投影：上排依創作時期著色，下排依速寫本著色", fontsize=12.5)
fig.legend(handles=handles(PER), loc="lower left", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.05, 0.0))
fig.legend(handles=handles(SB), loc="lower right", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.97, 0.0))
fig.tight_layout(rect=(0, 0.05, 1, 0.96))
fig.savefig(out / "fig2_drawings_views.png", dpi=dpi)
plt.close(fig)
print("完成：", out)
