#!/usr/bin/env python3
"""把 flow_ot.py 的結果併進網頁資料。

  site/data.csv、site/drawings.csv      加上 ot_to_<視圖>、ot_w_<視圖>
  site/meta.json、site/meta_drawings.json  各視圖加上 flow（相鄰兩期的傳輸指標）
用法：python merge_flow.py <flow 資料夾> <site 資料夾>
"""
import csv
import json
import sys
from pathlib import Path

import pandas as pd

fdir, site = Path(sys.argv[1]), Path(sys.argv[2])
metrics = pd.read_csv(fdir / "metrics.csv")
for ds, csv_name, meta_name in (("oil", "data.csv", "meta.json"), ("drw", "drawings.csv", "meta_drawings.json")):
    with open(site / csv_name, newline="", encoding="utf-8") as f:   # 用 csv 模組讀寫，原有欄位不變
        rd = csv.reader(f); header = next(rd); body = list(rd)
    qid = [r[header.index("qid")] for r in body]
    fl = pd.read_csv(fdir / f"flow_{ds}.csv", dtype=str, keep_default_na=False).set_index("qid")
    assert set(fl.index) == set(qid), f"{ds}: 作品不同"
    fl = fl.loc[qid]
    for col in [c for c in fl.columns if c.startswith("ot_")]:
        if col in header:
            i = header.index(col)
            for r, v in zip(body, fl[col]): r[i] = v
        else:
            header.append(col)
            for r, v in zip(body, fl[col]): r.append(v)
    with open(site / csv_name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(header); w.writerows(body)
    meta = json.loads((site / meta_name).read_text(encoding="utf-8"))
    m = metrics[metrics["dataset"] == ds]
    for view, g in m.groupby("view", sort=False):
        meta["views"][view]["flow"] = [
            {"from": r["from"], "to": r["to"], "ot_dist": round(float(r["ot_dist"]), 3),
             "ot_rel": round(float(r["ot_rel"]), 3), "same_cluster": round(float(r["same_cluster"]), 3)}
            for _, r in g.iterrows()]
    (site / meta_name).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{ds}: {len(body)} 列，{len(header)} 欄")
