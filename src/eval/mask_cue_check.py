# -*- coding: utf-8 -*-
"""檢查「塗黑」有沒有洩漏類別：熱斑／裂痕的標準答案框，周圍的黑線是不是和正常模組不一樣？

12/03 發現：塗黑時相鄰模組之間也留下了黑線，所以「沒塗黑的區塊」常常就是一片模組。
如果標註時熱斑、裂痕是另外畫的（例如框畫得比較內縮、旁邊比較常留黑線），
那麼「這片模組是不是自己一塊、旁邊黑線多不多」就會和類別有關，可以拿來判斷測試集的熱斑。

訓練集影像也一樣有塗黑，所以直接用訓練集的標註來檢查，不用上傳。

每個標準答案框算：
    isolated  它所在的非黑色區塊（4 連通）是不是只有它自己
    ring      框外面一圈（2 像素）有多少比例是黑色
    shrink    框裡面有多少比例是黑色（框畫得比實際亮的區域大）

12/03 第二版：另外把每個框的數值存成 outputs/mask_cues_IR.csv、mask_cues_EO.csv，
並算「同場景有異常的影像裡，異常 vs 正常模組」的 AUC（0.5 = 完全分不出來，1 = 完全分得開）。
外圈另外算 1、2、3 像素三種寬度，和每一邊各自的黑色比例（取四邊最大值、最小值）。

用法（在專案根目錄執行）：
    python src/eval/mask_cue_check.py
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import csv

import cv2
import numpy as np


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # 同分取平均名次
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def side_black(m, nb, w):
    """框的上下左右四邊外側 w 像素各自的黑色比例（用框的外接矩形近似）。"""
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    H, W = m.shape
    out = []
    for sl in ((slice(max(y0 - w, 0), y0), slice(x0, x1 + 1)), (slice(y1 + 1, min(y1 + 1 + w, H)), slice(x0, x1 + 1)),
               (slice(y0, y1 + 1), slice(max(x0 - w, 0), x0)), (slice(y0, y1 + 1), slice(x1 + 1, min(x1 + 1 + w, W)))):
        r = nb[sl]
        out.append(float((r == 0).mean()) if r.size else 1.0)
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--black", type=int, default=30)
    ap.add_argument("--ring", type=int, default=2)
    args = ap.parse_args()

    for mod in ("IR", "EO"):
        files = sorted(glob.glob(os.path.join(args.data_root, "train", mod, "label", "*.json")))
        stats = defaultdict(list)  # (label, scene) -> list of (isolated, ring, inner_black)
        rows = []
        masked_imgs = 0
        for n, lp in enumerate(files, 1):
            with open(lp, encoding="utf-8") as f:
                shapes = [s for s in json.load(f).get("shapes", []) if s.get("label") in ("solar_panel", "hotspot", "crack")]
            if not shapes:
                continue
            stem = os.path.splitext(os.path.basename(lp))[0]
            img = cv2.imdecode(np.fromfile(os.path.join(args.data_root, "train", mod, "image", stem + ".jpg"), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            H, W = img.shape[:2]
            nb = (img.astype(np.int32).sum(axis=2) >= args.black).astype(np.uint8)
            if 1 - nb.mean() < 0.02:
                continue
            masked_imgs += 1
            _, comp = cv2.connectedComponents(nb, connectivity=4)
            dom = []
            masks = []
            for s in shapes:
                m = np.zeros((H, W), np.uint8)
                cv2.fillPoly(m, [np.round(np.asarray(s["points"], np.float32)).astype(np.int32)], 1)
                masks.append(m)
                c, k = np.unique(comp[m > 0], return_counts=True)
                k = k[c > 0]
                c = c[c > 0]
                dom.append(int(c[np.argmax(k)]) if len(c) else 0)
            cnt = defaultdict(int)
            for d in dom:
                cnt[d] += 1
            scene_has_anom = any(s["label"] != "solar_panel" for s in shapes)
            k = np.ones((2 * args.ring + 1, 2 * args.ring + 1), np.uint8)
            for s, m, d in zip(shapes, masks, dom):
                a = m.sum()
                if a == 0:
                    continue
                ring = cv2.dilate(m, k) - m
                ring_black = float((nb[ring > 0] == 0).mean()) if ring.any() else 0.0
                inner_black = float((nb[m > 0] == 0).mean())
                iso = d != 0 and cnt[d] == 1
                rings = []
                for w in (1, 2, 3):
                    rr = cv2.dilate(m, np.ones((2 * w + 1, 2 * w + 1), np.uint8)) - m
                    rings.append(float((nb[rr > 0] == 0).mean()) if rr.any() else 0.0)
                sb = side_black(m, nb, 2)
                rows.append([stem, s["label"], int(scene_has_anom), len(shapes), int(iso)] + rings + [min(sb), max(sb), inner_black])
                group = s["label"] if s["label"] != "solar_panel" else ("solar_panel（同場景有異常）" if scene_has_anom else "solar_panel（同場景沒異常）")
                stats[group].append((iso, ring_black, inner_black))
            if n % 200 == 0:
                print("  {} 已處理 {} / {}".format(mod, n, len(files)))
        cols = ["stem", "label", "scene_anom", "n_shapes", "isolated", "ring1", "ring2", "ring3", "side_min", "side_max", "inner_black"]
        os.makedirs("outputs", exist_ok=True)
        with open(os.path.join("outputs", "mask_cues_{}.csv".format(mod)), "w", encoding="utf-8-sig", newline="") as f:
            w_ = csv.writer(f)
            w_.writerow(cols)
            w_.writerows(rows)
        print("\n訓練集 {}：有塗黑的影像 {} 張".format(mod, masked_imgs))
        print("  {:<26} {:>6} {:>10} {:>12} {:>12}".format("類別", "個數", "自己一塊", "外圈黑色", "框內黑色"))
        for g, v in sorted(stats.items()):
            v = np.array(v, float)
            print("  {:<26} {:6d} {:9.1%} {:11.1%} {:11.2%}".format(g, len(v), v[:, 0].mean(), v[:, 1].mean(), v[:, 2].mean()))
        anom = "hotspot" if mod == "IR" else "crack"
        R = [r for r in rows if r[2] == 1]
        if R:
            print("  同場景有異常的影像裡，{} vs solar_panel 的 AUC（越接近 1 或 0 越分得開；0.5 = 分不出來）：".format(anom))
            for ci, name in ((4, "自己一塊"), (5, "外圈 1 像素黑色"), (6, "外圈 2 像素黑色"), (7, "外圈 3 像素黑色"),
                             (8, "四邊中最少黑的一邊"), (9, "四邊中最黑的一邊"), (10, "框內黑色")):
                pos = [r[ci] for r in R if r[1] == anom]
                neg = [r[ci] for r in R if r[1] == "solar_panel"]
                print("    {:<16} {:.3f}".format(name, auc(pos, neg)))
            for lo, hi in ((1, 20), (20, 60), (60, 999)):
                RR = [r for r in R if lo <= r[3] < hi]
                pos = [r[6] for r in RR if r[1] == anom]
                neg = [r[6] for r in RR if r[1] == "solar_panel"]
                if pos and neg:
                    print("    影像框數 {}～{}：{} {} 個，外圈 2 像素黑色 AUC {:.3f}".format(lo, hi - 1, anom, len(pos), auc(pos, neg)))


if __name__ == "__main__":
    main()
