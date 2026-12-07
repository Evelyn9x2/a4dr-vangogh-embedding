# 梵谷作品的風格地圖：Embedding 降維視覺化

資訊視覺化課程作業 A4dr（Embedding 降維視覺化）的程式。

用三種影像 embedding（CLIP、CSD、DINOv3）表示梵谷的油畫與線條素描，以 LEACE 去除題材、媒材、速寫本等干擾，再降到 2D，用 D3 做成可以互動的風格地圖。網頁本體與完整的文字說明在作業繳交檔中，這個 repo 放的是產生資料與比較結果的程式。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `code/` | 產生網頁資料與研究數字的 Python 程式 |
| `figures/` | 作業 3.4 比較圖的繪圖程式；`png/` 是輸出的四張圖 |
| `results/` | 網頁使用的指標（`meta_oil.json`、`meta_drawings.json`）、降維比較的指標（`dr_metrics.csv`）、風格流的指標（`flow_metrics.csv`），以及素描 TURTLE 的結果（`turtle_drw_sweep.csv`、`turtle_drw_boot.csv`，由執行紀錄整理，小數 3 位） |

## 流程

1. **特徵**：使用實驗室國科會計畫已抽好的整張影像特徵：CLIP ViT-L/14（768 維）、CSD ViT-L（768 維）、DINOv3 ViT-L（1,024 維）。
2. **前處理**：每種特徵先標準化（StandardScaler），再用 PCA 降到 50 維。之後的步驟都在這個 50 維表示上計算。
3. **去干擾（LEACE）**：油畫移除題材的線性資訊；素描依序移除媒材與速寫本。只用這些干擾標籤，不用時期標籤。
4. **合併**：CSD 與 DINOv3 各自縮放到相同的平均長度後並排。
5. **分群與近鄰**：K-means k=5（對應五期）與 k=3（對應三大階段），以及 cosine 相似度的前 5 近鄰。
6. **降維（只用來畫圖）**：t-SNE（網頁預設）、UMAP、PCA。
7. **風格流**：參考 Stylistic Flows（Ma et al., ICCV 2025），在 50 維表示上對相鄰兩期求最佳傳輸（精簡版，不訓練生成模型）。
8. **網頁**：D3 v7。

## 程式

| 檔案 | 用途 | 用在哪裡 |
|---|---|---|
| `code/deconf_fusion.py` | 共用函式（讀資料、標準化＋PCA、LEACE），以及去干擾 × 特徵融合的主實驗 | 網頁資料、3.4 |
| `code/export_a4dr.py` | 產生油畫的網頁資料（`data.csv`、`meta.json`、縮圖） | 網頁資料 |
| `code/export_drawings.py` | 產生線條素描的網頁資料（`drawings.csv`、`meta_drawings.json`、縮圖） | 網頁資料 |
| `code/dr_compare.py` | 計算 PCA、t-SNE、UMAP 的 2D 座標與 trustworthiness、近鄰保留等指標 | 網頁資料、3.3、3.4 |
| `code/merge_dr.py` | 把 `dr_compare.py` 的結果併進網頁資料 | 網頁資料 |
| `code/flow_ot.py` | 風格流：相鄰兩期的最佳傳輸（Sinkhorn） | 網頁資料、3.4 |
| `code/merge_flow.py` | 把 `flow_ot.py` 的結果併進網頁資料 | 網頁資料 |
| `code/turtle_vg.py` | TURTLE 分群（依論文重寫的精簡版）的參數掃描 | 3.4 |
| `code/turtle_boot.py` | TURTLE 重點設定的配對 bootstrap 檢定 | 3.4 |
| `code/turtle_drw.py` | 素描的 TURTLE：參數掃描與配對 bootstrap（干擾因素為媒材與速寫本） | 3.4 |
| `code/stats_bootstrap.py` | K-means 各設定的配對 bootstrap 檢定、穩定度、混淆矩陣 | 3.4 |
| `code/macro3.py` | 三大階段（k=3）的評估 | 3.4 |
| `figures/fig1_2_views.py` | 比較圖 1、2：各視圖的 t-SNE 投影 | 3.4 |
| `figures/fig3_dr_methods.py` | 比較圖 3：LEACE 去干擾後的表示法在三種降維下的投影 | 3.4 |
| `figures/fig4_turtle_kmeans.py` | 比較圖 4：K-means 與 TURTLE 的分群比較（上排油畫、下排素描） | 3.4 |

## 執行方式

程式需要實驗室內部的資料集與特徵，這些不在 repo 裡，所以無法直接重現；放在這裡是為了說明方法。在實驗室主機上，把 `code/` 的程式放在同一個資料夾執行：

```sh
uv run --no-project --with numpy,pandas,scipy,scikit-learn,umap-learn,pillow python export_a4dr.py
uv run --no-project --with numpy,pandas,scipy,scikit-learn,umap-learn,pillow python export_drawings.py
uv run --no-project --with numpy,pandas,scipy,scikit-learn,umap-learn,pillow python dr_compare.py
python merge_dr.py <dr_compare 輸出資料夾> <網站資料夾>
uv run --no-project --with numpy,pandas,scipy,scikit-learn,umap-learn,pillow python flow_ot.py
python merge_flow.py <flow 輸出資料夾> <網站資料夾>
```

TURTLE 的三支程式（`turtle_vg.py`、`turtle_boot.py`、`turtle_drw.py`）另外需要 `torch`。繪圖程式需要 `matplotlib` 與中文字型（預設 Noto Sans CJK TC）：

```sh
python figures/fig1_2_views.py <網站資料夾> figures/png
python figures/fig3_dr_methods.py <dr_compare 輸出資料夾> figures/png
python figures/fig4_turtle_kmeans.py <網站資料夾> figures/png
```

## 資料

- **油畫**：實驗室整理的「Wikidata 梵谷油畫資料集」共 869 件。排除低解析度、黑白翻拍、元資料不全、作者有爭議與沒有目錄編號的作品後剩 757 件，再排除不是原作照片的影像剩 473 件，最後只留創作時期可靠的作品，共 458 件。影像來源：Wikimedia Commons 217 件、梵谷美術館 205 件、大都會藝術博物館 17 件、美國國家藝廊 10 件、芝加哥藝術博物館 9 件。
- **線條素描**：素描標籤共 814 件。排除水彩 78 件與版畫 25 件後剩 711 件，再排除時期不可靠或標為不明的作品，共 635 件，其中 609 件為梵谷美術館館藏（「VGM 梵谷資料集」）。
- **授權**：作品本身為公有領域；Wikidata 元資料為 CC0；影像依各來源的標示使用，梵谷美術館的影像依其要求註明出處。這個 repo 不含任何作品影像。

## 結果摘要

網頁使用的 K-means 結果（50 維表示，單一隨機種子；換種子會變動，10 個種子平均如油畫 LEACE 去題材後合併為 0.246、素描 CSD 去媒材＋速寫本為 0.127）：

| 資料 | 視圖 | 五期 ARI | 三大階段 ARI | 干擾 AMI |
|---|---|---|---|---|
| 油畫 | CLIP（原始） | 0.158 | 0.368 | 題材 0.559 |
| 油畫 | CSD（原始） | 0.219 | 0.363 | 題材 0.237 |
| 油畫 | CSD＋DINOv3（LEACE 去題材後合併） | 0.215 | 0.514 | 題材 0.046 |
| 素描 | CLIP（原始） | 0.106 | 0.133 | 速寫本 0.185 |
| 素描 | CSD（原始） | 0.340 | 0.209 | 速寫本 0.297 |
| 素描 | CSD（LEACE 去媒材） | 0.232 | 0.156 | 速寫本 0.238 |
| 素描 | CSD（LEACE 去媒材＋速寫本） | 0.171 | 0.085 | 速寫本 0.029 |

降維方法比較（7 個視圖的平均；三個指標越高越好）：

| 方法 | 可信度（trustworthiness, k=5） | 近鄰保留 | 圖上同時期 |
|---|---|---|---|
| t-SNE | 0.975 | 58% | 71% |
| UMAP | 0.962 | 47% | 69% |
| PCA | 0.804 | 10% | 45% |

K-means 與 TURTLE（研究結果，10 個種子平均；五期 ARI／三大階段 ARI）：

| 資料 | 表示法 | K-means | TURTLE |
|---|---|---|---|
| 油畫 | CSD（原始） | 0.218／0.364 | 0.217／0.376 |
| 油畫 | CSD＋DINOv3（LEACE 去題材後合併） | 0.246／0.525 | **0.278**／0.291 |
| 素描 | CSD（原始） | **0.340**／0.212 | 0.311／0.226 |
| 素描 | CSD（LEACE 去媒材＋速寫本） | 0.127／0.085 | 0.133／0.077 |

TURTLE 只在油畫五期較好；它傾向把各群分得差不多大，在件數不平均的油畫三大階段與素描都沒有比 K-means 好。

![比較圖 1](figures/png/fig1_oil_views.png)
![比較圖 2](figures/png/fig2_drawings_views.png)
![比較圖 3](figures/png/fig3_dr_methods.png)
![比較圖 4](figures/png/fig4_turtle_kmeans.png)

## 參考與說明

- LEACE：Belrose et al., "LEACE: Perfect linear concept erasure in closed form", NeurIPS 2023。
- TURTLE：Gadetsky et al., "Let Go of Your Labels with Unsupervised Transfer", ICML 2024。本 repo 的版本是依論文重寫的精簡版，不是官方程式。
- CSD：Somepalli et al., "Measuring Style Similarity in Diffusion Models", 2024。
- Stylistic Flows：Ma et al., "Stochastic Interpolants for Revealing Stylistic Flows across the History of Art", ICCV 2025。本 repo 的風格流只參考其想法，用相鄰兩期的最佳傳輸做精簡版。
- 程式由 Claude（Anthropic）協助撰寫，經本人執行與驗證；詳見作業繳交檔的 AI 使用紀錄。
