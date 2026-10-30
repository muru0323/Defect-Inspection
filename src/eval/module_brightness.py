# -*- coding: utf-8 -*-
"""測量每片 IR 模組比同張影像其他模組「熱」多少，檢查能不能用亮度找出熱斑。

背景：10/29 診斷推估測試集約有 2,100 個熱斑，大多在 200 張偽彩色遠拍影像裡（每張約 10 個），
模型只找到約 5%。如果熱斑就是「比同張其他模組明顯熱」的模組，可以用規則把它們找出來。

做法：
    1. 訓練集（標準答案）：熱斑模組和正常模組的相對亮度差多少？分得開嗎？→ 決定規則和門檻
    2. 測試集（預測框）：每張影像有幾片模組超過門檻？偽彩色那批是否接近每張約 10 片？
相對亮度＝(模組亮度 − 同張模組的中位數) ÷ 同張模組的離散程度（MAD），所以不受整張影像明暗影響。
偽彩色影像用和 predict_yolo.py --ir-gray 相同的方式轉灰階。

需要先跑過 src/data/check_ir_palette.py（產生 outputs/ir_palette.csv）。

用法（在專案根目錄執行）：
    python src/eval/module_brightness.py --pred outputs/1025_f37ddc3_pred_test_irgray.json
    python src/eval/module_brightness.py --pred outputs/1025_f37ddc3_pred_test_irgray.json --stat p90
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

try:
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
except ImportError:
    sys.exit("需要 shapely：pip install shapely")

KS = (1.5, 2.0, 3.0, 4.0)  # 相對亮度門檻
MIN_MODULES = 5            # 同張模組太少就不算（中位數不可靠）


def read_gray(path, is_color):
    img = cv2.imread(path)
    if img is None:
        sys.exit("讀不到影像：{}".format(path))
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if is_color else img[..., 0]


def module_value(gray, points, stat):
    """多邊形內的亮度：mean＝平均，p90＝第 90 百分位（對局部熱點較敏感）。"""
    pts = np.round(np.asarray(points, dtype=np.float32)).astype(np.int32)
    x0, y0 = np.maximum(pts.min(0), 0)
    x1, y1 = np.minimum(pts.max(0) + 1, [gray.shape[1], gray.shape[0]])
    if x1 <= x0 or y1 <= y0:
        return None
    crop = gray[y0:y1, x0:x1]
    mask = np.zeros(crop.shape, np.uint8)
    cv2.fillPoly(mask, [pts - [x0, y0]], 1)
    v = crop[mask > 0]
    if v.size == 0:
        return None
    return float(v.mean()) if stat == "mean" else float(np.percentile(v, 90))


def robust_z(values):
    v = np.asarray(values, dtype=float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / max(mad, 1.0)  # 下限 1 個灰階值，避免整張很均勻時放大雜訊


def dedupe(objs, thr):
    """預測框：信心 >= thr，由高到低保留，和已保留的框 IoU >= 0.5 或包含 >= 0.8 就丟掉（不分類別）。"""
    objs = sorted((o for o in objs if o.get("score", 1.0) >= thr), key=lambda o: -o.get("score", 1.0))
    kept, polys = [], []
    for o in objs:
        p = Polygon(o["points"])
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty or p.area <= 0:
            continue
        dup = False
        if polys:
            tree = STRtree(polys)
            for j in tree.query(p):
                q = polys[int(j)]
                inter = p.intersection(q).area
                if inter <= 0:
                    continue
                if inter / (p.area + q.area - inter) >= 0.5 or inter / min(p.area, q.area) >= 0.8:
                    dup = True
                    break
        if not dup:
            kept.append(o)
            polys.append(p)
    return kept


def auc(pos, neg):
    """熱斑的相對亮度高於正常模組的機率（0.5＝分不開，1＝完全分開）。"""
    if not pos or not neg:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1.0
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def q(v):
    if not len(v):
        return "—"
    v = np.sort(v)
    return " / ".join("{:.1f}".format(v[min(len(v) - 1, int(p * len(v)))]) for p in (0.1, 0.5, 0.9))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="測試集預測檔（含 score），建議用 --ir-gray 的版本")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--thr", type=float, default=0.25, help="預測框的信心門檻")
    ap.add_argument("--stat", choices=("mean", "p90"), default="mean")
    args = ap.parse_args()

    if not os.path.exists(args.palette):
        sys.exit("找不到 {}，請先執行 python src/data/check_ir_palette.py".format(args.palette))
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {(r["set"], r["file"]): r["type"] for r in csv.DictReader(f)}

    # ---------------- 1. 訓練集標準答案
    label_dir = os.path.join(args.data_root, "train", "IR", "label")
    image_dir = os.path.join(args.data_root, "train", "IR", "image")
    z_hot, z_pan = [], []
    for fn in sorted(os.listdir(label_dir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(label_dir, fn), encoding="utf-8") as f:
            shapes = json.load(f).get("shapes") or []
        img_fn = fn[:-5] + ".jpg"
        gray = read_gray(os.path.join(image_dir, img_fn), kind.get(("train", img_fn)) == "color")
        vals, labs = [], []
        for s in shapes:
            if len(s.get("points") or []) < 3:
                continue
            v = module_value(gray, s["points"], args.stat)
            if v is not None:
                vals.append(v)
                labs.append(s["label"])
        if len(vals) < MIN_MODULES:
            continue
        for z, lab in zip(robust_z(vals), labs):
            (z_hot if lab == "hotspot" else z_pan).append(z)

    print("=" * 70)
    print("[訓練集 IR 標準答案]  亮度＝{}；相對亮度（10% / 中位數 / 90%）".format(args.stat))
    print("  熱斑   {:>6} 片：{}".format(len(z_hot), q(z_hot)))
    print("  正常   {:>6} 片：{}".format(len(z_pan), q(z_pan)))
    print("  分得開的程度（AUC）：{:.3f}".format(auc(z_hot, z_pan)))
    for k in KS:
        tp = sum(z > k for z in z_hot)
        fp = sum(z > k for z in z_pan)
        print("  相對亮度 > {:<4}：熱斑抓到 {:.0%}（{} 片）；正常模組被誤抓 {} 片（{:.2%}）；抓到的裡面 {:.0%} 是熱斑".format(
            k, tp / max(len(z_hot), 1), tp, fp, fp / max(len(z_pan), 1), tp / max(tp + fp, 1)))

    # ---------------- 2. 測試集預測框
    with open(args.pred, encoding="utf-8") as f:
        pred = json.load(f)
    per_type = defaultdict(lambda: {"imgs": 0, "mods": 0, "hot_pred": 0, "over": defaultdict(int),
                                    "hot_over": defaultdict(int), "img_counts": defaultdict(list)})
    for key, objs in pred.items():
        if "/IR/" not in key:
            continue
        img_fn = os.path.basename(key)
        t = kind.get(("test", img_fn))
        if t is None:
            continue
        objs = dedupe(objs, args.thr)
        gray = read_gray(os.path.join(args.data_root, key), t == "color")
        vals, labs = [], []
        for o in objs:
            v = module_value(gray, o["points"], args.stat)
            if v is not None:
                vals.append(v)
                labs.append(o["label"])
        g = per_type[t]
        g["imgs"] += 1
        g["mods"] += len(vals)
        g["hot_pred"] += sum(l == "hotspot" for l in labs)
        zs = robust_z(vals) if len(vals) >= MIN_MODULES else []
        for k in KS:
            n = int(sum(z > k for z in zs))
            g["over"][k] += n
            g["img_counts"][k].append(n)
            g["hot_over"][k] += sum(1 for z, l in zip(zs, labs) if z > k and l == "hotspot")

    print("\n[測試集 IR 預測框]（信心 ≥ {}、去重後）".format(args.thr))
    for t, name in (("gray", "灰階"), ("color", "偽彩色")):
        g = per_type.get(t)
        if not g:
            continue
        n = max(g["imgs"], 1)
        print("  {} {} 張：每張 {:.1f} 片模組；模型預測的熱斑 {} 個".format(name, g["imgs"], g["mods"] / n, g["hot_pred"]))
        for k in KS:
            c = np.array(g["img_counts"][k])
            print("    相對亮度 > {:<4}：共 {:>5} 片、每張 {:.2f} 片（每張中位數 {:.0f}、最多 {}）；其中模型已標成熱斑 {} 個".format(
                k, g["over"][k], g["over"][k] / n, np.median(c) if len(c) else 0, c.max() if len(c) else 0, g["hot_over"][k]))
    print("=" * 70)
    print("參考：10/29 由 Public 分數反推，測試集約 2,100～2,300 個熱斑，多數在偽彩色那批（每張約 10 個）。")


if __name__ == "__main__":
    main()
