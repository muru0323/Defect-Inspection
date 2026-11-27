# -*- coding: utf-8 -*-
"""修掉壞掉的框：多邊形拉出一大塊三角形或尖刺，蓋到旁邊的模組。

11/27 看灰階測試圖（test_056、test_417、test_634）發現有些框是 YOLO 分割輸出的多邊形繞錯，
拉出很長的尖角。定位分數依重疊程度給部分分數，蓋到別片模組也會扣分，所以把它們修成正常的四邊形。

判斷：凸包面積 ÷ 多邊形實際面積 > --ratio（正常的模組框接近 1）。
修法：
    1. donor（例如官方 baseline）同張影像裡和這個框 IoU ≥ --min-iou 的框 → 用 donor 的框
    2. 沒有的話，預設保留原樣；加 --rect-fallback 才會把多邊形畫成遮罩、用開運算去掉細長的尖刺，
       取最大的一塊換成最小外接矩形（尖角很粗時可能修錯，所以預設不開）
類別和根因都不變。

用法（在專案根目錄執行）：
    python src/submit/fix_polys.py --sub outputs/fa.json --donor outputs/baseline_sub.json --out outputs/fx.json
"""
import argparse
import json
import sys
from collections import Counter

import cv2
import numpy as np


def mask_of(pts, off, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(pts - off).astype(np.int32)], 1)
    return m


def iou_masks(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum()) / u if u else 0.0


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--donor")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ratio", type=float, default=1.25)
    ap.add_argument("--min-iou", type=float, default=0.4)
    ap.add_argument("--rect-fallback", action="store_true", help="donor 沒有對應的框時，改用去尖刺後的最小外接矩形")
    args = ap.parse_args()

    with open(args.sub, encoding="utf-8") as f:
        sub = json.load(f)
    donor = {}
    if args.donor:
        with open(args.donor, encoding="utf-8") as f:
            donor = json.load(f)

    stats = Counter()
    for key, objs in sub.items():
        mod = "EO" if "/EO/" in key else "IR"
        for o in objs:
            pts = np.asarray(o["points"], np.float32)
            if len(pts) < 4:
                continue
            hull = cv2.convexHull(pts)
            hull_area = cv2.contourArea(hull)
            x0, y0 = np.floor(pts.min(axis=0)) - 2
            x1, y1 = np.ceil(pts.max(axis=0)) + 2
            off = np.array([x0, y0], np.float32)
            shape = (int(y1 - y0) + 1, int(x1 - x0) + 1)
            m = mask_of(pts, off, shape)
            area = int(m.sum())
            if area == 0 or hull_area / area <= args.ratio:
                continue
            stats[(mod, "壞框")] += 1
            new = None
            if donor.get(key):
                best, best_iou = None, 0.0
                for d in donor[key]:
                    dp = np.asarray(d["points"], np.float32)
                    if dp[:, 0].max() < x0 or dp[:, 0].min() > x1 or dp[:, 1].max() < y0 or dp[:, 1].min() > y1:
                        continue
                    v = iou_masks(m, mask_of(dp, off, shape))
                    if v > best_iou:
                        best, best_iou = dp, v
                if best is not None and best_iou >= args.min_iou:
                    new = best
                    stats[(mod, "換成 donor 的框")] += 1
            if new is None and not args.rect_fallback:
                stats[(mod, "修不了，保留")] += 1
                continue
            if new is None:
                k = max(3, int(round(min(shape) * 0.08)) | 1)
                mo = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
                n, lab, st, _ = cv2.connectedComponentsWithStats(mo)
                if n <= 1:
                    stats[(mod, "修不了，保留")] += 1
                    continue
                j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
                ys, xs = np.nonzero(lab == j)
                rect = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
                new = cv2.boxPoints(rect) + off
                stats[(mod, "換成最小外接矩形")] += 1
            o["points"] = [[round(float(x), 1), round(float(y), 1)] for x, y in new]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(sub, f, ensure_ascii=False)
    for mod in ("EO", "IR"):
        print("{}：壞框 {}（換成 donor 的框 {}、換成最小外接矩形 {}、修不了 {}）".format(
            mod, stats[(mod, "壞框")], stats[(mod, "換成 donor 的框")], stats[(mod, "換成最小外接矩形")], stats[(mod, "修不了，保留")]))
    print("→ {}".format(args.out))


if __name__ == "__main__":
    main()
