# 太陽能板瑕疵檢測與根因分析（AI CUP 2026）

對成對的無人機可見光（EO）與熱影像（IR）做太陽能模組的實例分割，並為每一片有瑕疵的模組產生一句繁體中文根因說明。

**最終成績：Private 0.8243（第 86 名／368 隊），Public 0.84976（第 118 名／362 隊）。**
最終提交檔可以用本 repository 的程式逐位元組重現（見[可重現性](#可重現性)）。

## 任務

| | |
|---|---|
| 輸入 | 1,046 個訓練場景與 696 個測試場景；每個場景有一張 EO 影像（1920×1080）和一張 IR 影像（640×512），以檔名配對，沒有像素對位 |
| 輸出 | 每片模組一個多邊形，類別為 `solar_panel`、`crack`（EO）或 `hotspot`（IR）；`crack` 和 `hotspot` 另需一句根因說明 |
| 評分 | 0.7 × F1_TIoU（多邊形重疊程度，三個類別平均）＋ 0.3 × F1_TEXT（根因文字的 BERTScore，只計算配對成功的瑕疵） |

瑕疵很少：每張影像約有 25 片模組，其中只有 1～2% 有瑕疵
（EO：正常 29,553 片／裂痕 352 片；IR：正常 26,257 片／熱斑 444 片）。

## 方法

最終流程分成三部分：分割模型、建立在分割結果上的熱斑規則，以及利用測試影像製作方式的後處理。

**1. 分割。** 每個模態各一個 YOLO11s-seg 模型（EO imgsz 1280、IR imgsz 640，50 個 epoch，seed 0），
以場景為單位切分訓練集與驗證集（`splits/split_v1.json`）。

**2. 測試集的域偏移。** 696 張測試 IR 影像中有 200 張是偽彩色，而訓練影像全部是灰階
（`src/data/check_ir_palette.py`）。推論前先把它們轉成灰階，分數從 0.6788 提升到 0.7308。
IR 推論尺寸從 640 改為 1280，hotspot F1 從 0.094 提升到 0.247。

**3. 熱斑判定。** 分割模型很會找模組，但很不會找熱斑，所以逐片模組重新判定是否為熱斑：
- 以模組切圖訓練的 YOLO11s-cls 分類器（`src/hotcls/`），套用在偽彩色影像的模組上；
- 殘差亮點規則（`src/hotcls/spot2.py`）：每片模組縮放、扣除亮度平面後，和同張影像所有模組的中位數
  （「典型」模組）比較；殘差中有強烈亮點的模組升為熱斑，亮點太弱的則降為正常。
  這是單一改動中提升最多的一項（hotspot F1 0.380 → 0.478）。

**4. 根因文字。** 訓練集的根因句子可以依「同場景的另一個模態是否也有瑕疵」分成幾組，
因此使用四句模板（`configs/reason_templates.json`）。
若熱斑呈條帶狀、且配對的 EO 影像沒有裂痕，就改用旁路二極體的句子
（`src/text/diode_reasons.py`），F1_TEXT 因此從 0.923 提升到 1.0。

**5. 塗黑背景後處理。** 測試影像中，標準答案多邊形以外的區域都被塗黑，相鄰模組之間也以黑線分隔。
`src/submit/mask_cleanup.py` 與 `src/submit/snap_components.py` 利用這一點：刪除落在黑色區域的框、
補上未被覆蓋的模組大小區塊、把框裁到非黑色像素範圍內、把框擴展到附近未覆蓋的像素，
最後以框所在的非黑色連通區塊的凸包取代該框。

### 分數演進（Public）

| 步驟 | 提交 | 分數 |
|---|---|---|
| YOLO11s-seg 基線 | #2 | 0.6569 |
| 去除重複框 | #3 | 0.6788 |
| 偽彩色 IR 轉灰階、熱斑優先 | #6、#9 | 0.7308 → 0.7496 |
| IR 以 1280 推論，保留 #9 的熱斑以維持文字分數 | #19 | 0.7604 |
| 熱斑分類器 | #22 | 0.7624 |
| 亮點規則 v1、旁路二極體句子 | #31、#32 | 0.7843 → 0.8073 |
| 殘差亮點規則 v2 | #43 | 0.8406 |
| 官方 baseline 的灰階熱斑、補漏框 | #51、#54 | 0.8410 → 0.8416 |
| 塗黑背景清理、裁框、擴框 | #57、#62、#68 | 0.84166 → 0.8449 → 0.84950 |
| 框對齊非黑色連通區塊（最終版） | #72 | **0.84976** |

最終 Public 細項：F1_TIoU 0.7854、F1_TEXT 1.0；各類別 F1：solar_panel 0.9282、crack 0.9444、hotspot 0.4835。

### 沒有效果的方法

IR 以 1280 重新訓練、翻轉測試時增強（TTA）、整片模組亮度規則與偏熱模組規則、殘差 CNN 分類器、
以 BERTScore 對照訓練句子挑選根因句子、官方 baseline 的偽彩色熱斑與 EO 裂痕，以及用 EO 裂痕推測 IR 熱斑。
每一項都保留在 commit 歷史中，並附上否決它的 Public 結果。

## Repository 結構

```
.
├── configs/        # 根因句子模板（reason_templates.json）與試過的候選句
├── docs/           # experiments.md 實驗紀錄、submissions.md 每次提交的設定與 Public 分數
├── official/       # 主辦單位的提交檔工具與格式範例
├── splits/         # 以場景為單位的訓練／驗證切分
└── src/
    ├── data/       # 資料集統計、驗證集切分、IR 色板判定
    ├── baseline/   # YOLO11s-seg 訓練與推論
    ├── hotcls/     # 熱斑分類器與亮點規則
    ├── text/       # 根因句子
    ├── submit/     # 產生提交檔與塗黑背景後處理
    └── eval/       # 本地評測與診斷
```

不在 repository 中：`data/`（競賽資料）、`weights/`、`outputs/`、`runs/`。

每一次提交的指令、參數與 Public 細項都記錄在 `docs/submissions.md`，
沒有採用的實驗與原因記錄在 `docs/experiments.md`。

## 重現最終提交檔

### 1. 環境

```bash
python3.13 -m venv venv && source venv/bin/activate
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics==8.4.184 opencv-python==5.0.0.93 numpy==2.5.2 pillow==12.3.0 shapely==2.2.0
```

原始環境：Python 3.13.5、PyTorch 2.11.0 + CUDA 12.8、Ultralytics 8.4.184、OpenCV 5.0.0、
NumPy 2.5.2、RTX 5090（驅動 580.95.05）。
RTX 50 系列 GPU 需要以 CUDA 12.8 編譯的 PyTorch，所以 PyTorch 要從上面的套件來源安裝。

### 2. 資料

向主辦單位下載競賽資料，解壓縮到 `data/`
（`data/train/{EO,IR}/{image,label}`、`data/test/{EO,IR}/image`）。所有指令都在 repository 根目錄執行。

### 3. 訓練

```bash
python src/baseline/labelme_to_yolo.py --split splits/split_v1.json
# EO 分割模型（GPU 記憶體不足時改 batch=4）
yolo segment train model=yolo11s-seg.pt data=outputs/yolo/EO/data.yaml \
    epochs=50 imgsz=1280 batch=8 seed=0 deterministic=True project=$PWD/runs name=eo_baseline
# IR 分割模型
yolo segment train model=yolo11s-seg.pt data=outputs/yolo/IR/data.yaml \
    epochs=50 imgsz=640 batch=16 seed=0 deterministic=True project=$PWD/runs name=ir_baseline
# 熱斑分類器
python src/hotcls/make_crops.py
yolo classify train model=yolo11s-cls.pt data=$PWD/outputs/hotcls_data \
    epochs=30 batch=64 imgsz=128 optimizer=AdamW lr0=0.001667 warmup_bias_lr=0.0 \
    flipud=0.5 erasing=0.0 seed=0 deterministic=True project=$PWD/runs name=hotcls_v1
```

`project` 要用絕對路徑（`$PWD/runs`），否則 Ultralytics 8.4 會把結果放到全域的 `runs_dir` 底下。
三個模型的最終權重都是 `runs/<name>/weights/best.pt`。

以下指令以 `EO_W`、`IR_W`、`CLS_W` 代表三個權重檔。

### 4. 測試集預測

```bash
python src/data/check_ir_palette.py --out outputs/ir_palette.csv
python src/baseline/predict_yolo.py --set test --ir-gray --eo-weights $EO_W --ir-weights $IR_W \
    --out outputs/pred_ir640.json
python src/baseline/predict_yolo.py --set test --ir-gray --imgsz-ir 1280 --eo-weights $EO_W --ir-weights $IR_W \
    --out outputs/pred_ir1280.json
```

### 5. 基礎提交檔

`sub14`（IR 以 1280 推論）是後續步驟的起點；`sub09`（IR 以 640 推論）只在第 6 步提供額外的灰階熱斑。

```bash
POST="--thr solar_panel=0.3 crack=0.25 hotspot=0.15 --priority hotspot"
python src/submit/make_submission_file.py --pred outputs/pred_ir640.json  --out outputs/sub09.json $POST
python src/submit/make_submission_file.py --pred outputs/pred_ir1280.json --out outputs/sub14.json $POST
```

### 6. 熱斑判定與根因文字（#43）

```bash
python src/hotcls/apply_hotcls.py --sub outputs/sub14.json --model $CLS_W --thr 0.5 --only color --out outputs/s1.json
python src/hotcls/spot2.py        --sub outputs/s1.json --promote 250 --demote 200 --out outputs/s2.json
python src/submit/add_hotspots.py --base outputs/s2.json --donor outputs/sub09.json --dedupe --only gray --out outputs/s3.json
python src/text/diode_reasons.py  --sub outputs/s3.json --thr-gray 35 --thr-color 999 \
    --sentence "推測旁路二極體處於導通狀態，造成該電池串電流繞流而發熱。" --out outputs/s4.json
```

### 7. 官方 baseline 的熱斑與補漏框（#54）

`outputs/baseline_sub.json` 是主辦單位官方 baseline（PRB-FPN 偵測器，輸入 1280，輸出矩形框；
根因文字由 Qwen2.5-0.5B 產生）的輸出。baseline 的偵測器採用 GPL-3.0 授權，沒有放進本 repository，
需要在它自己的 Python 3.12 環境中執行（約 3 分鐘）：

```bash
python pipeline.py all --reason-model weights/qwen_reason \
    --train-root <本 repo>/data/train --test-root <本 repo>/data/test
```

再把它產生的 `outputs/submission.json` 複製成本 repository 的 `outputs/baseline_sub.json`。
我們只取其中的灰階熱斑與 solar_panel 框；它的偽彩色熱斑（#56）與 EO 裂痕（#59）都會降分，沒有採用。

```bash
python src/submit/add_hotspots.py --base outputs/s4.json --donor outputs/baseline_sub.json --dedupe --relabel --only gray --out outputs/s5.json
python src/submit/fill_panels.py  --base outputs/s5.json --donor outputs/baseline_sub.json --out outputs/s6.json
```

### 8. 塗黑背景後處理（#72）

```bash
python src/submit/mask_cleanup.py --sub outputs/s6.json --out outputs/s7.json        # 刪框、去重、補框
python src/submit/mask_cleanup.py --sub outputs/s7.json --out outputs/s8.json \
    --clip --clip-black-eo 50 --clip-black-ir 15 --clip-min 0.001 --no-remove --no-fill --no-dedupe
python src/submit/mask_cleanup.py --sub outputs/s8.json --out outputs/s9.json \
    --grow 0.03 --grow-min 0 --no-remove --no-fill --no-dedupe
python src/submit/snap_components.py --sub outputs/s9.json --out outputs/submission.json --black-ir 30
```

## 可重現性

我們在另一台不同於原始實驗的機器上重新執行整條流程，並和比賽期間提交的檔案比對：

- 以原始權重產生的測試集預測、每一個中間提交檔（#9、#14、#22、#43、#51、#54、#57、#62、#68）
  以及最終提交檔 #72，都和原檔**逐位元組相同**（`sn.json` 的 SHA-256 為 `bda87fed…0e590`）。
- 重新訓練的模型和原始模型非常接近：驗證集 mask mAP50-95 為 EO 0.9073（原始 0.9071）、
  IR 0.7919（原始 0.7930）；熱斑分類器驗證 F1 為 0.995（原始 0.989）。

## 團隊貢獻

兩人團隊。[molinvv](https://github.com/molinvv)負責驗證集切分、EO 與 IR 分割模型的訓練與推論、IR 色板與推論尺寸的實驗，以及賽後的流程重現及報告撰寫；隊友 [muru0323](https://github.com/muru0323) 負責資料分析、評測、熱斑規則、根因文字、後處理與提交。
