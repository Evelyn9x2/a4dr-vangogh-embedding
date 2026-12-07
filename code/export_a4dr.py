#!/usr/bin/env python3
"""匯出油畫的網頁資料。

視圖：clip、csd、fus（CSD 與 DINOv3 各自 LEACE 去題材後合併）。
每個視圖：UMAP 2D 座標、K-means（k=5、k=3）、cosine 前 5 近鄰，後兩者在 50 維表示上計算。
輸出：data.csv、meta.json、thumbs/（長邊 128 px）。
用法：python export_a4dr.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami
from sklearn.metrics import adjusted_rand_score as ari

import deconf_fusion as base

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

MACRO = {"dutch": "dutch", "paris": "paris", "arles": "south", "saint_remy": "south", "auvers": "south"}
VIEWS = {
    "clip": "CLIP（原始）",
    "csd": "CSD（原始）",
    "fus": "CSD＋DINOv3（LEACE 去干擾後平衡串接）",
}


def build_views(X, genre):
    Z = {f: base.std_pca(X[f]) for f in base.FEATS}
    leace = {f: base.deconf_leace(Z[f], genre) for f in ("csd", "dinov3")}
    blocks = [leace[f] / np.sqrt((leace[f] ** 2).sum(1).mean()) for f in ("csd", "dinov3")]
    return {"clip": Z["clip"], "csd": Z["csd"], "fus": np.hstack(blocks)}


def top_neighbors(z, k=5):
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    s = zn @ zn.T
    np.fill_diagonal(s, -np.inf)
    idx = np.argsort(-s, axis=1)[:, :k]
    return idx, np.take_along_axis(s, idx, axis=1)


def make_thumb(src, dst, edge=128):
    with Image.open(src) as im:
        im.draft("RGB", (edge * 4, edge * 4))   # 先低解析度解碼，加快大圖
        im = im.convert("RGB")
        im.thumbnail((edge, edge), Image.LANCZOS)
        im.save(dst, "JPEG", quality=82, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", type=Path, default=base.REPO / "vangogh-cluster/artifacts")
    ap.add_argument("--subset", type=Path,
                    default=base.REPO / "data/wikidata_vangogh/clean_no_reproduction/index.csv")
    ap.add_argument("--out", type=Path, default=Path.home() / "project/tzuling/a4dr/site")
    ap.add_argument("--skip-thumbs", action="store_true")
    args = ap.parse_args()
    import umap

    out = args.out
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    X, lab = base.load(args.artifacts, args.subset)
    idx_df = pd.read_csv(args.subset).set_index("qid")
    qids = lab.index.to_numpy()
    y5 = lab["period5"].to_numpy()
    y3 = np.array([MACRO[p] for p in y5])
    genre = lab["genre"].fillna("unknown").to_numpy()
    known = genre != "unknown"
    print(f"n = {len(qids)}", flush=True)

    rows = pd.DataFrame({
        "qid": qids,
        "title": idx_df.loc[qids, "title"].values,
        "date": idx_df.loc[qids, "date"].astype(str).values,
        "year": pd.to_numeric(lab["date_mid"], errors="coerce").round(2).values,
        "place": idx_df.loc[qids, "place"].fillna("").values,
        "collection": idx_df.loc[qids, "collection"].fillna("").values,
        "jh": idx_df.loc[qids, "jh_number"].fillna("").values,
        "period": y5,
        "stage": y3,
        "genre": genre,
        "thumb": [f"thumbs/{q}.jpg" for q in qids],
    })

    views = build_views(X, genre)
    meta = {"n": int(len(qids)), "umap": {"n_neighbors": 15, "min_dist": 0.1, "random_state": 42}, "views": {}}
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
        rows[f"nn_{key}"] = [";".join(qids[j] for j in r) for r in nn]
        rows[f"sim_{key}"] = [";".join(f"{v:.3f}" for v in r) for r in sim]
        same = (y5[nn] == y5[:, None]).mean()
        meta["views"][key] = {
            "name": VIEWS[key],
            "ari_k5": round(float(ari(y5, km5)), 3),
            "ami_k5": round(float(ami(y5, km5)), 3),
            "ari_k3": round(float(ari(y3, km3)), 3),
            "genre_ami_k5": round(float(ami(genre[known], km5[known])), 3),
            "nn_same_period": round(float(same), 3),
        }
        print("   ", meta["views"][key], flush=True)

    rows.to_csv(out / "data.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.skip_thumbs:
        img_root = args.subset.parent
        print("縮圖 …", flush=True)
        for i, q in enumerate(qids):
            dst = out / "thumbs" / f"{q}.jpg"
            if dst.exists():
                continue
            try:
                make_thumb(img_root / idx_df.loc[q, "image"], dst)
            except Exception as e:
                print(f"  [skip] {q}: {e}")
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(qids)}", flush=True)

    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"\n完成：{out}（合計 {size / 1024 / 1024:.1f} MB）")


if __name__ == "__main__":
    main()
