#!/usr/bin/env python3
"""匯出線條素描的網頁資料。

範圍：白堊筆、鉛筆、其他素描、未分類素描（排除水彩與版畫），只留時期可靠者。
去干擾：LEACE 依序移除媒材與速寫本，只用這兩種標籤。
視圖：clip、csd、fus、csd_k（去媒材）、csd_ks（去媒材＋速寫本）、fus_ks；另算排除速寫本內頁後的近鄰同時期比例。
輸出：drawings.csv、meta_drawings.json、thumbs_d/。
用法：python export_drawings.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari

import deconf_fusion as base
from export_a4dr import MACRO, make_thumb, top_neighbors

LINE_KINDS = {"chalk_drawing", "pencil_drawing", "other_drawing", "drawing"}
FEATS = ["clip", "csd", "dinov3"]
VIEWS = {
    "clip": "CLIP（原始）",
    "csd": "CSD（原始）",
    "fus": "CSD＋DINOv3（平衡串接）",
    "csd_k": "CSD（LEACE 去媒材）",
    "csd_ks": "CSD（LEACE 去媒材＋速寫本）",
    "fus_ks": "CSD＋DINOv3（LEACE 去媒材＋速寫本後平衡串接）",
}


def load(art):
    lab = pd.read_csv(art / "labels/drawings-v1/labels.csv")
    X, ids_ref = {}, None
    for f in FEATS:
        d = art / f"features/{f}-drawings-v1"
        meta = json.loads((d / "meta.json").read_text())
        ids = [str(i) for i in meta.get("qids", meta.get("ids"))]
        arr = np.load(next(d.glob("*.npy"))).astype(np.float64)
        assert arr.shape[0] == len(ids), f"{f}: {arr.shape} vs {len(ids)}"
        if ids_ref is None:
            ids_ref = ids
        else:
            assert ids == ids_ref, f"{f} 的作品順序和 clip 不同"
        X[f] = arr
    # 沒有 Wikidata 編號的素描用館藏編號當 id
    key = "id" if set(ids_ref) <= set(lab["id"].astype(str)) else "qid"
    lab = lab.set_index(lab[key].astype(str)).loc[ids_ref]
    mask = (lab["kind"].isin(LINE_KINDS) & lab["period_reliable"].astype(str).eq("True")
            & lab["period5"].ne("unknown")).to_numpy()
    return {f: v[mask] for f, v in X.items()}, lab[mask].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--images", type=Path, default=base.REPO / "data/wikidata_vangogh")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/a4dr/site")
    ap.add_argument("--skip-thumbs", action="store_true")
    args = ap.parse_args()
    import umap

    out = args.out
    (out / "thumbs_d").mkdir(parents=True, exist_ok=True)
    X, lab = load(args.artifacts)
    ids = lab.index.to_numpy()
    y5 = lab["period5"].to_numpy()
    y3 = np.array([MACRO[p] for p in y5])
    sb = lab["sketchbook"].fillna("none").astype(str).to_numpy()
    in_sb = sb != "none"
    print(f"n = {len(ids)}（速寫本內頁 {in_sb.sum()} 件）", flush=True)
    print("時期：", pd.Series(y5).value_counts().to_dict(), flush=True)

    safe = [i.replace("/", "_") for i in ids]
    rows = pd.DataFrame({
        "qid": ids,
        "title": lab["title"].fillna("").values,
        "date": lab["date"].astype(str).values,
        "year": pd.to_numeric(lab["date_mid"], errors="coerce").round(2).values,
        "place": lab["place"].fillna("").values,
        "collection": lab["collection"].fillna("").values,
        "jh": "",
        "period": y5,
        "stage": y3,
        "genre": "unknown",
        "kind": lab["kind"].values,
        "sketchbook": sb,
        "thumb": [f"thumbs_d/{s}.jpg" for s in safe],
    })

    kind = lab["kind"].astype(str).to_numpy()
    Z = {f: base.std_pca(X[f]) for f in FEATS}
    bal = lambda zs: np.hstack([z / np.sqrt((z ** 2).sum(1).mean()) for z in zs])
    erase_k = {f: base.deconf_leace(Z[f], kind) for f in ("csd", "dinov3")}
    erase_ks = {f: base.deconf_leace(erase_k[f], sb) for f in ("csd", "dinov3")}   # sb 的 "none" 也是一類
    views = {
        "clip": Z["clip"], "csd": Z["csd"], "fus": bal([Z["csd"], Z["dinov3"]]),
        "csd_k": erase_k["csd"], "csd_ks": erase_ks["csd"], "fus_ks": bal([erase_ks["csd"], erase_ks["dinov3"]]),
    }

    meta = {"n": int(len(ids)), "n_sketchbook": int(in_sb.sum()),
            "umap": {"n_neighbors": 15, "min_dist": 0.1, "random_state": 42}, "views": {}}
    for key, z in views.items():
        print(f"[{key}] UMAP、K-means、近鄰 …", flush=True)
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42).fit_transform(z)
        rows[f"x_{key}"] = np.round(xy[:, 0], 4)
        rows[f"y_{key}"] = np.round(xy[:, 1], 4)
        km5 = KMeans(5, n_init=10, random_state=0).fit_predict(z)
        km3 = KMeans(3, n_init=10, random_state=0).fit_predict(z)
        rows[f"k5_{key}"] = km5
        rows[f"k3_{key}"] = km3
        nn, sim = top_neighbors(z)
        rows[f"nn_{key}"] = [";".join(ids[j] for j in r) for r in nn]
        rows[f"sim_{key}"] = [";".join(f"{v:.3f}" for v in r) for r in sim]
        # 只在非速寫本作品之間重找近鄰
        keep = ~in_sb
        nn2, _ = top_neighbors(z[keep])
        y_keep = y5[keep]
        auv = y5 == "auvers"
        meta["views"][key] = {
            "name": VIEWS[key],
            "ari_k5": round(float(ari(y5, km5)), 3),
            "ami_k5": round(float(ami(y5, km5)), 3),
            "ari_k3": round(float(ari(y3, km3)), 3),
            "sketchbook_ami_k5": round(float(ami(sb, km5)), 3),
            "kind_ami_k5": round(float(ami(kind, km5)), 3),
            "nn_same_period": round(float((y5[nn] == y5[:, None]).mean()), 3),
            "nn_same_period_no_sb": round(float((y_keep[nn2] == y_keep[:, None]).mean()), 3),
            "auvers_nn_same": round(float((y5[nn][auv] == "auvers").mean()), 3),
            "auvers_nn_same_no_sb": round(float((y_keep[nn2][y_keep == "auvers"] == "auvers").mean()), 3),
        }
        print("   ", meta["views"][key], flush=True)

    rows.to_csv(out / "drawings.csv", index=False)
    clean = json.loads(json.dumps(meta), parse_constant=lambda c: None)   # NaN 轉成 null
    (out / "meta_drawings.json").write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.skip_thumbs:
        print("縮圖 …", flush=True)
        for i, (q, s) in enumerate(zip(ids, safe)):
            dst = out / "thumbs_d" / f"{s}.jpg"
            if dst.exists():
                continue
            try:
                rel = Path(str(lab.loc[q, "image"]))
                src = next((p for p in (args.images / rel, args.images / "drawings" / rel, args.images / "drawings/images" / rel.name) if p.exists()), args.images / rel)
                make_thumb(src, dst)
            except Exception as e:
                print(f"  [skip] {q}: {e}")
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(ids)}", flush=True)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\n完成：{out}（網站資料夾合計 {size / 1024 / 1024:.1f} MB）")


if __name__ == "__main__":
    main()
