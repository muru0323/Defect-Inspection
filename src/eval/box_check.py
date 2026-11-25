# -*- coding: utf-8 -*-
"""檢查偽彩色影像上的框：熱斑的框是不是比較常蓋到黑色區域、或比一般模組大？

背景：測試影像在標註框以外一律填黑。warm_rule.py（11/25）發現目前熱斑的平均亮度
反而比旁邊模組低（rel 中位數 −12），可能是熱斑的框歪了、蓋到黑色區域。
如果是這樣，就算類別判對，IoU 也可能不到 0.5，熱斑分數會被框拖累。

每片模組算：
    black  框內接近全黑的像素比例（R+G+B < 30）
    area   框面積 ÷ 同張影像模組面積的中位數

用法（在專案根目錄執行）：
    python src/eval/box_check.py --sub outputs/t250_200.json --draw 12
圖在 outputs/box_draw/：黃框＝黑色比例 ≥ 門檻的熱斑，綠框＝其他熱斑。
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter

import cv2
import numpy as np


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--only", choices=("color", "gray"), default="color")
    ap.add_argument("--black-thr", type=float, default=0.15, help="黑色比例超過多少算「蓋到黑色區域」")
    ap.add_argument("--draw", type=int, default=0)
    ap.add_argument("--draw-dir", default=os.path.join("outputs", "box_draw"))
    ap.add_argument("--palette", default=os.path.join("outputs", "ir_palette.csv"))
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--dump", default=os.path.join("outputs", "box_check.csv"))
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    with open(args.palette, encoding="utf-8-sig") as f:
        kind = {r["file"]: r["type"] for r in csv.DictReader(f) if r["set"] == "test"}
    keys = [k for k in sub if "/IR/" in k and kind.get(os.path.basename(k)) == args.only]

    rows = []  # key, i, label, black, area_ratio
    for n, key in enumerate(keys, 1):
        img = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), dtype=np.uint8), cv2.IMREAD_COLOR)
        dark = img.astype(np.int32).sum(axis=2) < 30
        idx = [i for i, o in enumerate(sub[key]) if o["label"] in ("solar_panel", "hotspot")]
        areas = []
        blacks = []
        for i in idx:
            pts = np.round(np.asarray(sub[key][i]["points"], np.float32)).astype(np.int32)
            m = np.zeros(dark.shape, np.uint8)
            cv2.fillPoly(m, [pts], 1)
            a = int(m.sum())
            areas.append(a)
            blacks.append(float(dark[m > 0].mean()) if a else 1.0)
        med = np.median(areas) if areas else 1
        for i, a, b in zip(idx, areas, blacks):
            rows.append((key, i, sub[key][i]["label"], b, a / max(med, 1)))
        if n % 50 == 0:
            print("  已處理 {} / {} 張".format(n, len(keys)))

    lab = np.array([r[2] for r in rows])
    blk = np.array([r[3] for r in rows])
    ar = np.array([r[4] for r in rows])
    print("\n{} 影像 {} 張".format("偽彩色" if args.only == "color" else "灰階", len(keys)))
    print("              片數    黑色比例中位數  黑色 ≥{:.0%}   黑色 ≥40%   面積 ≥1.5 倍   面積 ≤0.6 倍".format(args.black_thr))
    for name, m in (("熱斑", lab == "hotspot"), ("正常模組", lab == "solar_panel")):
        k = max(int(m.sum()), 1)
        print("  {:<8} {:6d}      {:6.1%}       {:5.1%}      {:5.1%}       {:5.1%}        {:5.1%}".format(
            name, int(m.sum()), float(np.median(blk[m])) if m.any() else 0,
            (blk[m] >= args.black_thr).sum() / k, (blk[m] >= 0.4).sum() / k, (ar[m] >= 1.5).sum() / k, (ar[m] <= 0.6).sum() / k))

    with open(args.dump, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "index", "label", "black", "area_ratio"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], "{:.3f}".format(r[3]), "{:.2f}".format(r[4])])

    if args.draw:
        os.makedirs(args.draw_dir, exist_ok=True)
        bad = Counter(r[0] for r in rows if r[2] == "hotspot" and r[3] >= args.black_thr)
        pick = [k for k, _ in bad.most_common(args.draw)]
        for key in pick:
            img = cv2.imdecode(np.fromfile(os.path.join(args.data_root, key), dtype=np.uint8), cv2.IMREAD_COLOR)
            big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            out = big.copy()
            for r in rows:
                if r[0] != key or r[2] != "hotspot":
                    continue
                pts = (np.asarray(sub[key][r[1]]["points"], np.float32) * 2).round().astype(np.int32)
                cv2.polylines(out, [pts], True, (0, 255, 255) if r[3] >= args.black_thr else (0, 255, 0), 1)
            ok, buf = cv2.imencode(".png", np.hstack([big, out]))
            buf.tofile(os.path.join(args.draw_dir, os.path.basename(key).replace(".jpg", ".png")))
        print("畫了 {} 張（左：原圖，右：黃框＝黑色比例 ≥ {:.0%} 的熱斑、綠框＝其他熱斑）→ {}".format(
            len(pick), args.black_thr, args.draw_dir))
    print("每片模組的數值 → {}".format(args.dump))


if __name__ == "__main__":
    main()
