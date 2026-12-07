#!/usr/bin/env python3
"""把 dr_compare.py 的 t-SNE、PCA 座標與指標併進網頁資料。

用法：python merge_dr.py <dr_compare 資料夾> <site 資料夾>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

drdir, site = Path(sys.argv[1]), Path(sys.argv[2])
metrics = pd.read_csv(drdir / "metrics.csv")

for ds, csv_name, meta_name in (("oil", "data.csv", "meta.json"), ("drw", "drawings.csv", "meta_drawings.json")):
    with open(site / csv_name, newline="", encoding="utf-8") as f:   # 用 csv 模組讀寫，原有欄位不變
        rd = csv.reader(f)
        header = next(rd)
        body = list(rd)
    qid = [r[header.index("qid")] for r in body]
    co = pd.read_csv(drdir / f"coords_{ds}.csv", dtype={"qid": str}).set_index("qid")
    assert set(co.index) == set(qid), f"{ds}: dr_compare 的作品和網頁資料不同"
    co = co.loc[qid]
    meta = json.loads((site / meta_name).read_text(encoding="utf-8"))
    m = metrics[metrics["dataset"] == ds]
    for view in m["view"].unique():
        web = np.array([float(r[header.index(f"x_{view}")]) for r in body])
        diff = np.abs(co[f"x_{view}_umap"].to_numpy() - web).max()
        print(f"[{ds}/{view}] UMAP 座標和網頁的最大差 {diff:.4f}")
        for meth in ("tsne", "pca"):
            for ax in ("x", "y"):
                col = f"{ax}_{view}_{meth}"
                if col in header:   # 重跑時覆蓋
                    i = header.index(col)
                    for r, v in zip(body, co[col]): r[i] = f"{v:.4f}"
                else:
                    header.append(col)
                    for r, v in zip(body, co[col]): r.append(f"{v:.4f}")
        mv = m[m["view"] == view].set_index("method")
        dr = {}
        for meth in ("umap", "tsne", "pca"):
            r = mv.loc[meth]
            dr[meth] = {k: round(float(r[k]), 3) for k in ("trust5", "keep5", "same2d")}
            if meth == "pca" and pd.notna(r["pca_var2"]):
                dr[meth]["var2"] = round(float(r["pca_var2"]), 3)
        meta["views"][view]["dr"] = dr
        meta["views"][view]["dr_same50"] = round(float(mv["same50"].iloc[0]), 3)
    with open(site / csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(body)
    (site / meta_name).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{ds}: {len(body)} 列，{len(header)} 欄")
